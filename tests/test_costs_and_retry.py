"""The cost arithmetic and the patient retry."""

import pandas as pd
import pytest

from analysis.costs import cost_table, dollars
from analysis.env import ToyClips
from analysis.loop import Settings, play
from analysis.retry import OutOfPatience, Patience
from analysis.system1 import StubSystem1
from analysis.system2 import StubSystem2
from analysis.trigger import ConfidenceTrigger

PRICES = {"fast": {"input_per_mtok": 0.5, "output_per_mtok": 0.0},
          "slow": {"input_per_mtok": 2.0, "output_per_mtok": 10.0}}


def test_dollars():
    assert dollars(2_000_000, 0, PRICES["fast"]) == pytest.approx(1.0)
    assert dollars(1_000_000, 500_000, PRICES["slow"]) == pytest.approx(7.0)


def clip_row(**values):
    row = {"condition": "s1s2", "subject": "sub-xx", "decisions": 10, "system1": "fast",
           "s1_calls": 12, "s1_input_tokens": 1_000_000, "s1_latency_s": 1800.0,
           "system2": "slow", "s2_calls": 2, "s2_input_tokens": 500_000,
           "s2_output_tokens": 100_000, "s2_latency_s": 3600.0, "s1_retries": 1,
           "s1_waited_s": 7200.0, "s2_retries": 0, "s2_waited_s": 0.0}
    return {**row, **values}


def logs_dirs(tmp_path):
    return {condition: tmp_path / condition / "logs" for condition in ("s1", "s1s2")}


def test_cost_table_from_a_finished_and_a_running_condition(tmp_path):
    logs_dirs(tmp_path)["s1"].mkdir(parents=True)
    pd.DataFrame([clip_row(), clip_row()]).to_csv(tmp_path / "s1s2_clips.csv", index=False)
    pd.DataFrame([clip_row(condition="s1", system2="none")]).to_csv(
        logs_dirs(tmp_path)["s1"] / "s1_clips_progress.csv", index=False)
    table = cost_table(tmp_path, logs_dirs(tmp_path), PRICES).set_index(["condition", "model"])
    assert len(table) == 3  # no row for a System 2 that was not there
    assert not table.loc[("s1", "fast"), "finished"]
    fast, slow = table.loc[("s1s2", "fast")], table.loc[("s1s2", "slow")]
    assert (fast["calls"], slow["calls"], fast["clips"]) == (24, 4, 2)
    assert fast["dollars"] == pytest.approx(1.0)
    assert slow["dollars"] == pytest.approx(2.0 + 2.0)
    assert (fast["latency_hours"], fast["waited_hours"], fast["retries"]) == (1.0, 4.0, 2)


def test_costs_of_the_process_are_counted_once(tmp_path):
    used = [{"wall_s": 3600.0, "cpu_s": 1800.0, "peak_rss_mb": 300.0},
            {"wall_s": 7200.0, "cpu_s": 1800.0, "peak_rss_mb": 500.0},
            {"wall_s": None, "cpu_s": None, "peak_rss_mb": None}]  # played before the measure
    pd.DataFrame([clip_row(**values) for values in used]).to_csv(
        tmp_path / "s1s2_clips.csv", index=False)
    table = cost_table(tmp_path, logs_dirs(tmp_path), PRICES).set_index("model")
    columns = ["wall_hours", "cpu_hours", "peak_rss_mb"]
    assert table.loc["fast", columns].tolist() == [3.0, 1.0, 500.0]
    assert table.loc["slow", columns].isna().all()


def test_costs_of_a_table_without_the_measures(tmp_path):
    pd.DataFrame([clip_row()]).to_csv(tmp_path / "s1s2_clips.csv", index=False)
    table = cost_table(tmp_path, logs_dirs(tmp_path), PRICES)
    assert table[["wall_hours", "cpu_hours", "peak_rss_mb"]].isna().all().all()
    assert table["dollars"].sum() == pytest.approx(0.5 + 2.0)


def test_unknown_model_has_no_price(tmp_path):
    pd.DataFrame([clip_row(system1="unknown")]).to_csv(tmp_path / "s1s2_clips.csv", index=False)
    with pytest.raises(KeyError, match="no price"):
        cost_table(tmp_path, logs_dirs(tmp_path), PRICES)


def test_stub_run_costs_nothing(tmp_path):
    paths = [tmp_path / "logs" / "s1s2_decisions.csv", tmp_path / "logs" / "s1s2_hints.csv",
             tmp_path / "s1s2_clips.csv"]
    play(ToyClips(n_clips=2), StubSystem1(seed=0), StubSystem2(), ConfidenceTrigger(0.6, 5),
         Settings("s1s2", 2, 1, 2, 1), *paths)
    table = cost_table(tmp_path, logs_dirs(tmp_path), {})
    assert list(table["model"]) == ["stub", "stub"]
    assert table["dollars"].sum() == 0
    clips = pd.read_csv(paths[2])
    assert table["calls"].iloc[0] == clips["decisions"].sum() + clips["s2_calls"].sum()


class Refused(Exception):
    pass


class FakeClient:
    """Refuses the first `n_refusals` calls, then answers."""

    def __init__(self, n_refusals):
        self.n_refusals, self.calls = n_refusals, 0

    def create(self):
        self.calls += 1
        if self.calls <= self.n_refusals:
            raise Refused
        return "answer"


def test_retry_waits_then_answers():
    waits, client = [], FakeClient(n_refusals=5)
    patience = Patience("fake", (Refused,), max_wait_s=60, patience_s=3600, sleep=waits.append)
    result, latency = patience.call(client.create)
    assert result == "answer" and latency >= 0
    assert waits == [5, 10, 20, 40, 60]  # growing, capped
    assert (patience.retries, patience.waited_s) == (5, 135)


def test_retry_runs_out_of_patience():
    waits, client = [], FakeClient(n_refusals=10**6)
    patience = Patience("fake", (Refused,), max_wait_s=60, patience_s=300, sleep=waits.append)
    with pytest.raises(OutOfPatience, match="run the same command again"):
        patience.call(client.create)
    assert 300 <= sum(waits) < 360


def test_other_errors_are_not_retried():
    def broken():
        raise ValueError("a bad request is not a refusal")

    patience = Patience("fake", (Refused,), sleep=lambda wait: None)
    with pytest.raises(ValueError):
        patience.call(broken)
    assert patience.retries == 0
