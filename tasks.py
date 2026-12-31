from pathlib import Path

from airoh.datalad import (  # noqa: F401  (exposes the four tasks to `invoke`)
    create_output_dataset,
    get_output_dataset,
    push_output_dataset,
    save_output_dataset,
)
from invoke import task

# Tables written in output_data/tables/<experiment>/<subject>/ (tracked in git), by step.
S1_TABLES = ["s1_clips.csv"]
CONFIDENCE_TABLES = ["s1_confidence_by_outcome.csv", "s1_confidence_quantiles.csv"]
S1S2_TABLES = ["s1s2_clips.csv"]
FRAME_PROBE_TABLES = ["frame_probe.csv"]
HINT_PROBE_TABLES = ["hint_probe.csv", "hint_probe_summary.csv"]
FORECAST_TABLES = ["s2_forecast.csv"]
# Tables computed from the clips of a condition: stale as soon as its clip table is.
TABLES_FROM_CLIPS = {"s1": [*CONFIDENCE_TABLES, *FORECAST_TABLES, "s1_replay_check.csv"],
                     "s1s2": ["s1s2_replay_check.csv"]}
COSTS_TABLES = ["costs.csv"]
LIMITS_TABLES = ["scene_limits.csv"]
BLIND_TABLES = ["blind_clips.csv", "human_habits.csv"]
# What the replay of a recording writes next to it (mario.scenes, generate_replays.py).
REPLAY_SUFFIXES = ["_recording.mp4", "_summary.json", "_variables.json"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def subject_of(c, subject=None):
    """The subject given on the command line, or the default of invoke.yaml."""
    return subject or c.config.get("subject")


def experiment_of(c, experiment=None):
    """The experiment given on the command line, or the default of invoke.yaml."""
    return experiment or c.config.get("experiment")


def tables_root(c, smoke=False, subject=None, experiment=None):
    """output_data/tables/<experiment>/<subject>/, tracked in git.

    A smoke run writes to output_data/smoke/ instead: the two never mix.
    """
    root = Path(c.config.get("output_data_dir"))
    if smoke:
        return root / "smoke"
    return root / "tables" / experiment_of(c, experiment) / subject_of(c, subject)


def condition_root(c, condition, experiment=None):
    """The folder of a condition in the dataset of an experiment: `cond-s1/`."""
    from airoh.datalad import output_dataset_path

    return output_dataset_path(c, experiment_of(c, experiment)) / f"cond-{condition}"


def existing_condition_root(c, condition, experiment=None):
    """The same, for a step that needs the dataset: a run creates none."""
    folder = condition_root(c, condition, experiment)
    if not (folder.parent / ".git").exists():
        name = experiment_of(c, experiment)
        raise FileNotFoundError(
            f"{folder.parent} is missing (the dataset of the experiment {name}): run "
            f"`invoke create-output-dataset --name {name}` first, or "
            f"`invoke get-output-dataset --name {name}` in a fresh clone.")
    return folder


def logs_root(c, condition, smoke=False, subject=None, experiment=None):
    """Logs of a condition: in the dataset, next to the recordings."""
    if smoke:
        return tables_root(c, smoke=True) / "logs"
    return condition_root(c, condition, experiment) / subject_of(c, subject) / "logs"


def log_file(path, experiment, step):
    """A log that a step reads. When it is missing, say which command brings it."""
    if path.is_symlink() and not path.exists():
        raise FileNotFoundError(
            f"the content of {path} is not on this machine: run "
            f"`invoke get-output-dataset --name {experiment} --content`.")
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `invoke {step}` first.")
    return path


def clips_played(c, condition, subject=None, experiment=None):
    """The clip table of a condition, or the progress file of a run still going, or None."""
    import pandas as pd

    from analysis.blind import conditions

    blind = tables_root(c, subject=subject, experiment=experiment) / BLIND_TABLES[0]
    for (player, number), name in conditions(blind_tries(c, experiment)).items():
        if name == condition and blind.is_file():
            clips = pd.read_csv(blind, dtype={"clip_code": str})
            clips = clips[(clips["player"] == player) & (clips["try"] == number)]
            return clips.assign(condition=condition)
    for path in (tables_root(c, subject=subject, experiment=experiment)
                 / f"{condition}_clips.csv",
                 logs_root(c, condition, subject=subject, experiment=experiment)
                 / f"{condition}_clips_progress.csv"):
        if path.is_file():
            return pd.read_csv(path, dtype={"clip_code": str})
    return None


def scenes_root(c):
    return Path(c.config.get("files")["mario_data"]["output_file"]) / "mario.scenes"


def save_folders(c, experiment, folders, message):
    """Pack the recordings of these subject folders, then save the folders in the dataset.

    Nothing else is saved: another subject may be running in the same dataset. The save
    is one commit in the dataset and one in this repository, which records the dataset's
    new commit and touches nothing else. Two runs that end together take turns: the
    lock covers both commits. Nothing is pushed.
    """
    import fcntl

    from airoh.datalad import _output_dataset_entry, save_output_dataset_at

    from analysis.recordings import pack_gamelogs

    entry = _output_dataset_entry(c.config, experiment_of(c, experiment))
    dataset = Path(entry["path"])
    for folder in folders:
        pack_gamelogs(folder)
    with (Path(c.config.get("output_data_dir")) / ".save.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ignored = dataset / ".gitignore"
        if not ignored.exists():
            ignored.write_text("# Packed in gamelogs.tar, one per session.\ngamelogs/\n")
        head = save_output_dataset_at(
            Path.cwd(), entry, message,
            paths=[".gitignore", *(folder.relative_to(dataset) for folder in folders)])
    print(f"💾 {entry['name']} saved at {head[:7]}")


def save_recordings(c, condition, experiment, subject, message):
    """Write the events tables of the clips played so far, then save the subject's folder."""
    from analysis.recordings import write_events

    folder = existing_condition_root(c, condition, experiment)
    subject = subject_of(c, subject)
    clips = clips_played(c, condition, subject, experiment)
    if clips is not None:
        for path in write_events(clips, scenes_root(c), folder):
            print(f"✅ {path}")
    if (folder / subject).is_dir():  # not when stopped before anything was written
        save_folders(c, experiment, [folder / subject], message)


def rules_of(c, experiment=None):
    """Which clips an experiment plays, and their limit: `experiments:` in invoke.yaml."""
    from analysis.scoring import LIMIT_RULES

    name = experiment_of(c, experiment)
    rules = (c.config.get("experiments") or {}).get(name)
    if rules is None:
        raise KeyError(f"no rules for {name}: add it under `experiments:` in invoke.yaml.")
    if rules["limit"] not in LIMIT_RULES:
        raise ValueError(f"unknown limit rule: {rules['limit']!r} (expected one of {LIMIT_RULES})")
    return rules


def blind_tries(c, experiment=None):
    """How many times the players that see nothing play each clip; 0 for none."""
    return rules_of(c, experiment).get("blind_tries", 0)


def starts_with_a_call(c, smoke=False, experiment=None):
    """Whether System 2 is called at the start of each clip; always in a smoke run."""
    return smoke or rules_of(c, experiment).get("system2_at_start", False)


def waits_first(c, smoke=False, experiment=None):
    """Whether the game runs for one decision before anyone plays; always in a smoke run."""
    return smoke or rules_of(c, experiment).get("wait_first", False)


def limits_of(c, subject=None, experiment=None):
    """Frames by scene, or None when the limit is the human's time on each clip."""
    import pandas as pd

    if rules_of(c, experiment)["limit"] == "human":
        return None
    path = tables_root(c, subject=subject, experiment=experiment) / LIMITS_TABLES[0]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `invoke run-scene-limits` first.")
    return pd.read_csv(path).set_index("scene_id")["limit_frames"].to_dict()


def env_of(c, smoke, max_clips, subject=None, record_dir=None, experiment=None):
    """The made-up game for a smoke run, MariHA's clips otherwise: the class, its options."""
    from analysis.env import MarioClips, ToyClips

    if smoke:
        return ToyClips, {"n_clips": int(max_clips) if max_clips else 3}
    return MarioClips, dict(
        mariha_dir=c.config.get("files")["mariha"]["output_file"],
        data_root=c.config.get("files")["mario_data"]["output_file"],
        subject=subject_of(c, subject),
        n_runs=c.config.get("n_runs"),
        max_clips=int(max_clips) if max_clips else None,
        record_dir=record_dir,
        clip_rule=rules_of(c, experiment)["clips"],
        clips_per_scene=rules_of(c, experiment).get("clips_per_scene"),
        limits=limits_of(c, subject, experiment),
        end_on_death=rules_of(c, experiment).get("end_on_death", False),
    )


def make_env(*args, **kwargs):
    """The game itself, opened: see `env_of` for the arguments."""
    env_class, options = env_of(*args, **kwargs)
    return env_class(**options)


def make_systems(c, smoke, with_system2):
    """System 1 and System 2 from invoke.yaml; stubs for a smoke run."""
    from analysis.system1 import make_system1
    from analysis.system2 import make_system2

    s1, s2, retry = c.config.get("system1"), c.config.get("system2"), c.config.get("retry")
    system1 = make_system1("stub" if smoke else s1["kind"], s1["model"], s1["resolution"],
                           s1["seed"], s1["backend"], s1["project"], s1["location"],
                           retry["max_wait_s"], retry["patience_s"])
    system2 = None
    if with_system2:
        system2 = make_system2("stub" if smoke else s2["kind"], s2["model"], s2["effort"],
                               s2["max_tokens"], retry["max_wait_s"], retry["patience_s"])
    return system1, system2


def play_condition(c, condition, smoke, max_clips, subject=None, triggers=None,
                   experiment=None):
    """Play the clips for one condition and write its logs and its clip table.

    Saved clip by clip: a run that was stopped resumes where it stopped. Every attempt
    is recorded in the dataset of the experiment, next to the logs, and the dataset is
    saved when the run ends or stops. A smoke run records nothing.

    Skipped when the clip table holds every clip asked for. A table that lacks some (left
    by a shorter `--max-clips` run) is stale: it is removed with the tables computed from
    the same clips, and the run goes on from the clips already played.
    """
    from analysis.loop import Settings, is_fresh, play
    from analysis.recordings import unpack_gamelogs

    clips_path = tables_root(c, smoke, subject, experiment) / f"{condition}_clips.csv"
    if clips_path.is_file():
        listing = make_env(c, smoke, max_clips, subject,
                           experiment=experiment)  # lists the clips, plays nothing
        if is_fresh(clips_path, listing.clips()):
            print(f"🫧 Skipping {condition} ({clips_path} holds every clip asked for)")
            return
    record_dir = None if smoke else existing_condition_root(c, condition, experiment)
    if record_dir is not None:
        unpack_gamelogs(record_dir / subject_of(c, subject))  # saved from another machine
    logs = logs_root(c, condition, smoke, subject, experiment)
    s1, s2 = c.config.get("system1"), c.config.get("system2")
    system1, system2 = make_systems(c, smoke, with_system2=condition == "s1s2")
    settings = Settings(
        condition=condition,
        system1_n_frames=s1["n_frames"], system1_downscale=s1["downscale"],
        system2_n_frames=s2["n_frames"], system2_downscale=s2["downscale"],
        wait_first=waits_first(c, smoke, experiment),
    )
    print(f"🎮 Playing {condition} with {system1.name}"
          + (f" and {system2.name}" if system2 is not None else ""))
    env = make_env(c, smoke, max_clips, subject, record_dir=record_dir, experiment=experiment)
    limits = None if smoke else limits_of(c, subject, experiment)
    if limits is not None:
        # MariHA's loader skips a clip whose start state is missing: say what is left.
        found = len({clip.scene_id for clip in env.clips()})
        print(f"🗺️  {found} scene(s) to play, of the {len(limits)} that have a limit")
    if clips_path.is_file():
        print(f"♻️  {clips_path} lacks clips of this run: removed, played clips are kept")
        for name in (clips_path.name, *TABLES_FROM_CLIPS[condition]):
            remove(clips_path.with_name(name))
    try:
        play(env, system1, system2, triggers, settings,
             decisions_path=logs / f"{condition}_decisions.csv",
             hints_path=logs / f"{condition}_hints.csv",
             clips_path=clips_path)
    finally:
        env.close()
        if record_dir is not None:
            save_recordings(c, condition, experiment, subject,
                            f"Clips of {subject_of(c, subject)} played by {condition}")
    print(f"✅ {clips_path}")


def remove(path):
    import shutil

    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.is_symlink() or path.exists():
        path.unlink()
    else:
        return
    print(f"🧹 Removed: {path}")


def remove_tables(c, tables, subject=None, experiment=None):
    """Remove the named tables of one subject, and those of the smoke test."""
    for root in (tables_root(c, subject=subject, experiment=experiment),
                 tables_root(c, smoke=True)):
        for name in tables:
            remove(root / name)


def remove_condition(c, condition, subject=None, experiment=None):
    """Remove a subject's folder from the dataset (recordings, events tables, replays,
    logs), and the logs of the smoke test. The dataset keeps what was saved in
    its history; a dataset that is not installed here is left alone."""
    remove(condition_root(c, condition, experiment) / subject_of(c, subject))
    smoke_logs = logs_root(c, condition, smoke=True)
    for kind in ("decisions", "hints", "clips_progress"):
        remove(smoke_logs / f"{condition}_{kind}.csv")


def threshold_of(c, smoke=False, subject=None, experiment=None):
    """The confidence threshold: invoke.yaml, or the quantile of the same subject and
    experiment."""
    from analysis.confidence import threshold_at

    settings = c.config.get("trigger")
    if settings["threshold"] is not None:
        return settings["threshold"]
    quantiles = tables_root(c, smoke, subject, experiment) / CONFIDENCE_TABLES[1]
    if not quantiles.is_file():
        raise FileNotFoundError(
            f"{quantiles} is missing: run `invoke run-confidence` first, or set "
            "`trigger: threshold:` in invoke.yaml.")
    return threshold_at(quantiles, settings["quantile"])


def s1_decisions(c, smoke=False, subject=None, experiment=None):
    """The decision log of System 1 alone."""
    import pandas as pd

    return pd.read_csv(
        log_file(logs_root(c, "s1", smoke, subject, experiment) / "s1_decisions.csv",
                 experiment_of(c, experiment), "run-s1"), dtype={"clip_code": str})


def replay_of(c, decisions, smoke=False, subject=None, experiment=None):
    """A function giving the frames of a clip that System 1 played, from its recording."""
    from analysis.frame_probe import recorded_frames, toy_frames
    from analysis.recordings import unpack_gamelogs

    if smoke:
        return toy_frames(make_env(c, smoke, None), decisions)
    folder = existing_condition_root(c, "s1", experiment)
    unpack_gamelogs(folder / subject_of(c, subject))
    return recorded_frames(
        folder, decisions, Path(c.config.get("files")["mario_data"]["output_file"]) / "mario")


SMOKE_HELP = "Made-up game and stub models, written to output_data/smoke/."
EXPERIMENT_HELP = "Experiment, e.g. pilot-02 (default: `experiment` in invoke.yaml)."
CONDITION_HELP = "Condition of the experiment: s1 (default), s1s2, or a blind try (blindhuman0)."
CLIPS_HELP = "Play only the first N clips."
SUBJECT_HELP = "Subject whose clips are played, e.g. sub-03 (default: `subject` in invoke.yaml)."


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #
@task(help={"source": "An existing MariHA checkout to symlink instead of cloning."})
def fetch_mariha(c, source=None):
    """
    Make MariHA's code available in source_data/mariha, at the commit of invoke.yaml.

    Clones it, or symlinks an existing checkout given with --source (for example the
    paper hub's own clone). An existing folder or link is left alone.
    """
    entry = c.config.get("files")["mariha"]
    path = Path(entry["output_file"])
    if path.exists() or path.is_symlink():
        print(f"🫧 Skipping MariHA ({path} exists)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if source:
        path.symlink_to(Path(source).resolve(), target_is_directory=True)
        print(f"🔗 {path} -> {Path(source).resolve()}")
        return
    c.run(f"git clone --quiet {entry['url']} {path}")
    c.run(f"git -C {path} checkout --quiet {entry['commit']}")
    print(f"✅ MariHA cloned in {path} at {entry['commit'][:7]}")


@task(help={
    "source": "Folder holding `mario/` and `mario.scenes/`, to symlink.",
    "copy": "Copy the folder instead of symlinking it.",
})
def fetch_mario_data(c, source=None, copy=False):
    """
    Link the Mario data (ROM integration and scenes) into source_data/mario_data.

    The data is restricted and is never downloaded: see source_data/CONTENT.md.
    Without a source (here or in invoke.yaml), this says so and carries on.
    """
    from airoh.acquisition import fetch_data

    entry = c.config.get("files")["mario_data"]
    if not (source or entry.get("source")):
        if not Path(entry["output_file"]).exists():
            print("⚠️  No Mario data: give `--source /path` (or `source:` in invoke.yaml). "
                  "Only `--smoke` runs work without it. See source_data/CONTENT.md.")
        return
    fetch_data(c, "mario_data", source=source, copy=copy)


@task(help={
    "mariha_source": "An existing MariHA checkout to symlink instead of cloning.",
    "mario_data_source": "Folder holding `mario/` and `mario.scenes/`, to symlink.",
    "copy": "Copy the Mario data instead of symlinking it.",
})
def fetch(c, mariha_source=None, mario_data_source=None, copy=False):
    """
    Retrieve MariHA's code and link the Mario data, then record what each resolved to
    in source_data/MANIFEST.json.
    """
    from airoh.provenance import record_sources

    fetch_mariha(c, source=mariha_source)
    fetch_mario_data(c, source=mario_data_source, copy=copy)
    record_sources(c)


# --------------------------------------------------------------------------- #
# Analysis steps
# --------------------------------------------------------------------------- #
@task(help={"subject": SUBJECT_HELP, "experiment": EXPERIMENT_HELP})
def run_scene_limits(c, subject=None, experiment=None):
    """
    The longest attempt allowed in each scene, from the attempts the subject completed.

    Writes scene_limits.csv, for an experiment whose `limit:` is `scene`. Skipped when it
    exists. The rule is MariHA's (`mariha/eval/limits.py`). Calls nothing.
    """
    from analysis.env import use_mariha
    from analysis.scoring import FRAMES_PER_SECOND

    rules = rules_of(c, experiment)
    output = tables_root(c, subject=subject, experiment=experiment) / LIMITS_TABLES[0]
    if rules["limit"] == "human":
        print("🫧 Skipping scene limits (this experiment uses the human's time on each clip)")
        return
    if output.is_file():
        print(f"🫧 Skipping scene limits ({output} exists)")
        return
    files = c.config.get("files")
    use_mariha(files["mariha"]["output_file"], files["mario_data"]["output_file"])
    from mariha.eval.limits import human_attempts, scene_limits

    table = scene_limits(human_attempts(scenes_root(c), subject_of(c, subject)),
                         rules["limit_quantile"], rules["limit_multiplier"])
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    seconds = table["limit_frames"] / FRAMES_PER_SECOND
    print(f"{len(table)} scenes; limit {seconds.median():.1f} s in the median scene, "
          f"{seconds.max():.1f} s at most")
    print(f"✅ {output}")


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP, "experiment": EXPERIMENT_HELP})
def run_blind(c, smoke=False, subject=None, experiment=None):
    """
    The controls: players that never look at the game, several tries on every clip.

    Writes human_habits.csv (what the subject pressed after what) and blind_clips.csv (one
    row per player, try and clip), for an experiment that sets `blind_tries:`. No model is
    called. Every attempt is recorded in the dataset of the experiment, one folder per
    player and try (`cond-blindhuman0/`), without a video: `run-replays --condition
    blindhuman0` makes those of one try. Skipped when the tables and the folders exist.
    """
    import numpy as np

    from analysis.blind import conditions, habits_table, human_sequences, play_blind
    from analysis.recordings import unpack_gamelogs, write_events

    settings = c.config.get("blind")
    tries = 2 if smoke else blind_tries(c, experiment)
    if not tries:
        print("🫧 Skipping blind players (this experiment sets no `blind_tries:`)")
        return
    root = tables_root(c, smoke, subject, experiment)
    clips_path, habits_path = [root / name for name in BLIND_TABLES]
    folders = None if smoke else {key: existing_condition_root(c, name, experiment)
                                  for key, name in conditions(tries).items()}
    recorded = smoke or all((folder / subject_of(c, subject)).is_dir()
                            for folder in folders.values())
    if clips_path.is_file() and habits_path.is_file() and recorded:
        print(f"🫧 Skipping blind players ({clips_path} exists)")
        return
    for folder in (folders or {}).values():
        unpack_gamelogs(folder / subject_of(c, subject))  # stops here when it cannot be read
    sequences = [np.arange(9)] if smoke else human_sequences(
        scenes_root(c), subject_of(c, subject), settings["habits_sessions"])
    habits = habits_table(sequences)
    env_class, options = env_of(c, smoke, None, subject, experiment=experiment)
    clips = play_blind(env_class, options, habits, tries, settings["jobs"], folders,
                       waits_first(c, smoke, experiment))
    root.mkdir(parents=True, exist_ok=True)
    habits.to_csv(habits_path, index=False)
    clips.to_csv(clips_path, index=False)
    print(clips.assign(cleared=clips["outcome"] == "completed").groupby("player")[
        ["cleared", "within_human_time"]].mean().round(2).to_string())
    if not smoke:
        for name, folder in zip(conditions(tries).values(), folders.values()):
            write_events(clips_played(c, name, subject, experiment), scenes_root(c), folder)
        save_folders(c, experiment,
                     [folder / subject_of(c, subject) for folder in folders.values()],
                     f"Clips of {subject_of(c, subject)} played by the blind players")
    print(f"✅ {clips_path}")


@task(help={"smoke": SMOKE_HELP, "max-clips": CLIPS_HELP, "subject": SUBJECT_HELP,
            "experiment": EXPERIMENT_HELP})
def run_s1(c, smoke=False, max_clips=None, subject=None, experiment=None):
    """
    Baseline 1: System 1 alone plays the clips, one decision every 4 frames.

    Writes s1_clips.csv and, in the dataset of the experiment, one recording (.bk2) per
    clip and the decision log. The recordings are packed by session (gamelogs.tar) and the
    dataset is saved at the end.
    Saved clip by clip: the same command resumes a run that was stopped.
    Skipped when s1_clips.csv holds every clip asked for; a stale one is removed.
    """
    play_condition(c, "s1", smoke, max_clips, subject, experiment=experiment)


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP, "experiment": EXPERIMENT_HELP})
def run_confidence(c, smoke=False, subject=None, experiment=None):
    """
    Confidence of System 1 alone: by clip outcome and distance to the end of the
    clip, and its quantiles. Reads the decision log of run-s1.
    """
    from analysis.confidence import write_tables

    root = tables_root(c, smoke, subject, experiment)
    outputs = [root / name for name in CONFIDENCE_TABLES]
    if all(path.is_file() for path in outputs):
        print("🫧 Skipping confidence (tables exist)")
        return
    decisions = log_file(
        logs_root(c, "s1", smoke, subject, experiment) / "s1_decisions.csv",
        experiment_of(c, experiment), "run-s1")
    write_tables(decisions, *outputs)
    print(f"✅ {outputs[0]} and {outputs[1]}")


@task(help={"smoke": SMOKE_HELP, "max-clips": CLIPS_HELP, "subject": SUBJECT_HELP,
            "experiment": EXPERIMENT_HELP})
def run_s1s2(c, smoke=False, max_clips=None, subject=None, experiment=None):
    """
    Baseline 2: System 1 plays, and System 2 writes a hint when confidence is low or
    when Mario is stuck (`trigger:` in invoke.yaml), and at the start of each clip in an
    experiment that asks for it (`system2_at_start:`).

    The game is paused during every call. The threshold comes from invoke.yaml, or
    from the confidence quantiles of run-confidence for the same subject and experiment.
    Saved clip by clip, with one recording (.bk2) per clip in the dataset of the experiment: the
    same command resumes a run that was stopped. Skipped when s1s2_clips.csv holds every
    clip asked for; a stale one is removed.
    """
    from analysis.trigger import make_triggers

    settings = c.config.get("trigger")
    threshold = threshold_of(c, smoke, subject, experiment)
    start = starts_with_a_call(c, smoke, experiment)
    print(f"🎚️  Confidence threshold: {threshold:.3f}; stuck: {settings['stuck'] or 'off'}; "
          f"start of the clip: {'on' if start else 'off'}")
    play_condition(c, "s1s2", smoke, max_clips, subject,
                   make_triggers(threshold, settings["refractory"], settings["stuck"], start),
                   experiment)


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP, "experiment": EXPERIMENT_HELP})
def run_costs(c, smoke=False, subject=None, experiment=None):
    """
    What the runs cost: calls, tokens, dollars, hours, CPU and memory, by condition and model.

    Reads the clip tables (or the progress file of a run that is still going) and the
    prices of invoke.yaml. Calls nothing, and is rewritten every time: it is cheap, and
    it is how the cost of a long run is followed.
    """
    from analysis.costs import write_table

    root = tables_root(c, smoke, subject, experiment)
    logs = {condition: logs_root(c, condition, smoke, subject, experiment)
            for condition in ("s1", "s1s2")}
    table = write_table(root, logs, c.config.get("prices"), root / COSTS_TABLES[0])
    print(table[["condition", "model", "finished", "clips", "calls", "dollars",
                 "latency_hours", "waited_hours", "wall_hours", "cpu_hours",
                 "peak_rss_mb"]].to_string(index=False))
    print(f"✅ {root / COSTS_TABLES[0]}")


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP, "experiment": EXPERIMENT_HELP})
def run_frame_probe(c, smoke=False, subject=None, experiment=None):
    """
    Send frames of the clips of run-s1 to System 1 at several downscale factors.

    The frames come from a replay of the recordings. Not part of `run`: it is a probe made
    before the pilot, and it costs calls.
    """
    from analysis.frame_probe import frames_at, pick, probe

    output = tables_root(c, smoke, subject, experiment) / FRAME_PROBE_TABLES[0]
    if output.is_file():
        print(f"🫧 Skipping frame probe ({output} exists)")
        return
    decisions = s1_decisions(c, smoke, subject, experiment)
    replay = replay_of(c, decisions, smoke, subject, experiment)
    settings = c.config.get("frame_probe")
    frames = frames_at(pick(decisions, settings["every"], settings["max_frames"]), replay,
                       waits_first(c, experiment=experiment) and not smoke)
    system1, _ = make_systems(c, smoke, with_system2=False)
    probe(system1, frames, settings["downscales"], output)
    print(f"✅ {output}")


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP, "experiment": EXPERIMENT_HELP})
def run_hint_probe(c, smoke=False, subject=None, experiment=None):
    """
    Does System 1 follow a hint in words? Sends moments of the clips of run-s1 to System 1,
    without a hint and with each hint of analysis/prompts.py.

    The frames come from a replay of the recordings. Not part of `run`: it costs calls to
    System 1, and none to System 2.
    """
    from analysis.frame_probe import histories_at, pick
    from analysis.hint_probe import probe, write_tables

    outputs = [tables_root(c, smoke, subject, experiment) / name for name in HINT_PROBE_TABLES]
    if all(path.is_file() for path in outputs):
        print(f"🫧 Skipping hint probe ({outputs[0]} exists)")
        return
    decisions = s1_decisions(c, smoke, subject, experiment)
    settings, s1 = c.config.get("hint_probe"), c.config.get("system1")
    histories = histories_at(pick(decisions, settings["every"], settings["max_frames"]),
                             replay_of(c, decisions, smoke, subject, experiment), s1["n_frames"],
                             waits_first(c, experiment=experiment) and not smoke)
    system1, _ = make_systems(c, smoke, with_system2=False)
    summary = write_tables(probe(system1, histories, s1["downscale"]), *outputs)
    print(summary.round(3).to_string(index=False))
    print(f"✅ {outputs[0]} and {outputs[1]}")


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP, "experiment": EXPERIMENT_HELP})
def run_s2_forecast(c, smoke=False, subject=None, experiment=None):
    """
    How often would System 2 be called, and for how many dollars? Replays the triggers of
    invoke.yaml over the decision log of run-s1.

    Not part of `run`. No paid call: the input tokens come from the free token-counting
    endpoint of the Claude API, and the output tokens are assumed (`forecast:` in
    invoke.yaml). Reads the confidence quantiles of run-confidence.
    """
    from analysis.forecast import forecast_table, input_tokens_per_call, scenarios, simulate
    from analysis.frame_probe import histories_at
    from analysis.system2 import make_system2

    output = tables_root(c, smoke, subject, experiment) / FORECAST_TABLES[0]
    if output.is_file():
        print(f"🫧 Skipping forecast ({output} exists)")
        return
    trigger, settings = c.config.get("trigger"), c.config.get("forecast")
    s1, s2, retry = c.config.get("system1"), c.config.get("system2"), c.config.get("retry")
    decisions = s1_decisions(c, smoke, subject, experiment)
    simulated = {name: simulate(decisions, triggers) for name, triggers in scenarios(
        threshold_of(c, smoke, subject, experiment), trigger["refractory"],
        trigger["stuck"], starts_with_a_call(c, smoke, experiment)).items()}
    system2 = make_system2("stub" if smoke else s2["kind"], s2["model"], s2["effort"],
                           s2["max_tokens"], retry["max_wait_s"], retry["patience_s"])
    replay = replay_of(c, decisions, smoke, subject, experiment)
    tokens = {
        "s2_input": input_tokens_per_call(
            system2, list(simulated.values())[-1], decisions,
            lambda places: histories_at(places, replay, s2["n_frames"],
                                        waits_first(c, experiment=experiment) and not smoke),
            s2["downscale"], settings["max_requests"]),
        "s2_output": settings["s2_output_tokens"],
        "s1_input": decisions["s1_input_tokens"].mean(),
    }
    table = forecast_table(decisions, simulated, "stub" if smoke else s1["model"],
                           system2.name, tokens, c.config.get("prices"))
    table.to_csv(output, index=False)
    print(table[["triggers", "outcome", "clips", "clips_with_call", "calls",
                 "calls_per_decision", "dollars"]].round(4).to_string(index=False))
    print(f"✅ {output}")


@task(help={"condition": CONDITION_HELP, "subject": SUBJECT_HELP,
            "experiment": EXPERIMENT_HELP, "jobs": "Clips replayed at the same time."})
def run_replays(c, condition="s1", subject=None, experiment=None, jobs=None):
    """
    Replay the recordings of one subject: a video, a summary and the game variables
    of every frame, written next to each .bk2 by mario.scenes' generate_replays.py.
    They stay on this machine: the dataset holds the packed recordings only.

    Not part of `run`. The script runs in an environment of its own, which uv builds
    from `replays:` in invoke.yaml (the first call downloads it). A clip whose three
    files exist is skipped. The events tables are then filled from the summaries, and
    the dataset is saved.
    """
    from analysis.recordings import unpack_gamelogs

    settings = c.config.get("replays")
    folder = existing_condition_root(c, condition, experiment) / subject_of(c, subject)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is missing: no clip of this subject is recorded.")
    code = scenes_root(c) / "code" / "generate_replays"
    if not (code / "generate_replays.py").is_file():
        raise FileNotFoundError(f"{code} is missing: run `invoke fetch` first.")
    unpack_gamelogs(folder)
    stimuli = Path(c.config.get("files")["mario_data"]["output_file"]) / "mario"
    # The subject's folder, never the dataset's root: the annex under .git/ holds .bk2 files too.
    packages = " ".join(f"--with '{package}'" for package in settings["packages"])
    c.run(f"uv run --no-project --python {settings['python']} {packages} "
          f"python {code / 'generate_replays.py'} -i {folder} -sp {stimuli} "
          f"--no-skip_mp4 --no-skip_variables -nj {jobs or settings['jobs']} -v")
    # The script ends without an error code when clips failed: it leaves this file.
    errors = folder / "replay_generation_errors.log"
    if errors.is_file():
        message = errors.read_text().strip().splitlines()[-1]
        errors.unlink()
        raise RuntimeError(f"some clips could not be replayed. Last error: {message}")
    save_recordings(c, condition, experiment, subject,
                    f"Replays of {subject_of(c, subject)} played by {condition}")


@task(help={"condition": CONDITION_HELP, "subject": SUBJECT_HELP,
            "experiment": EXPERIMENT_HELP})
def run_replay_check(c, condition="s1", subject=None, experiment=None):
    """
    Compare the replay of every recording with the clip table: frames, death, distance.

    Reads the summaries written by run-replays and the clip table (or the progress
    file of a run that is still going). Writes <condition>_replay_check.csv; skipped
    when it exists.
    """
    from analysis.recordings import check_replays

    tables = tables_root(c, subject=subject, experiment=experiment)
    output = tables / f"{condition}_replay_check.csv"
    if output.is_file():
        print(f"🫧 Skipping replay check ({output} exists)")
        return
    folder = existing_condition_root(c, condition, experiment)
    clips = clips_played(c, condition, subject, experiment)
    if clips is None:
        raise FileNotFoundError(f"no clip table in {tables} and no progress file: run "
                                f"`invoke run-{condition}` first.")
    table = check_replays(clips, folder)
    tables.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    replayed = table[table["replayed"]]
    print(f"{len(replayed)} of {len(table)} clip(s) replayed; frames agree for "
          f"{int(replayed['frames_agree'].sum())}, death agrees for "
          f"{int(replayed['died_agrees'].eq(True).sum())}")
    print(f"✅ {output}")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@task(help={
    "force": "Delete every computed output first, then run from scratch.",
    "max-clips": CLIPS_HELP,
    "subject": SUBJECT_HELP,
    "experiment": EXPERIMENT_HELP,
})
def run(c, force=False, max_clips=None, subject=None, experiment=None):
    """
    The two baselines for one subject: System 1 alone, its confidence tables, System 1
    with System 2, then the cost table.

    Calls both APIs and costs money. Each step is skipped when its output exists (for the
    two baselines: when it holds every clip asked for), and a step that was stopped
    resumes; `--force` cleans the subject's outputs first. Nothing is fetched here: a
    missing input is an error that points at `invoke fetch`. The recordings and the logs
    go to the dataset of the experiment.
    """
    from airoh.provenance import record_run

    if force:
        print("💥 --force: removing every computed output before running")
        clean(c, subject=subject, experiment=experiment)
    run_scene_limits(c, subject=subject, experiment=experiment)
    run_blind(c, subject=subject, experiment=experiment)
    run_s1(c, max_clips=max_clips, subject=subject, experiment=experiment)
    run_confidence(c, subject=subject, experiment=experiment)
    run_s1s2(c, max_clips=max_clips, subject=subject, experiment=experiment)
    run_costs(c, subject=subject, experiment=experiment)
    record_run(c, tasks="run-scene-limits,run-blind,run-s1,run-confidence,run-s1s2,run-costs")
    print("all analyses completed")


@task
def run_smoke(c):
    """
    Smoke test: every step on a made-up game with stub models. No key, no data, no cost.

    Outputs go to output_data/smoke/ and are removed first, so the steps really run.
    """
    import shutil

    shutil.rmtree(tables_root(c, smoke=True), ignore_errors=True)
    run_blind(c, smoke=True)
    run_s1(c, smoke=True)
    run_confidence(c, smoke=True)
    run_s2_forecast(c, smoke=True)
    run_hint_probe(c, smoke=True)
    run_s1s2(c, smoke=True)
    run_frame_probe(c, smoke=True)
    run_costs(c, smoke=True)
    print("✅ Smoke test complete.")


@task(help={
    "skip": "Comma-separated check names to skip.",
    "strict": "Treat warnings as failures.",
})
def verify(c, skip=None, strict=False):
    """
    Check that the code, config, data and docs still agree.

    Run this before committing. It is deliberately NOT part of `run`:
    reproducing results should never depend on documentation hygiene. See
    CLAUDE.md, "Verification", for what each check covers.
    """
    from airoh.verify import verify as airoh_verify
    airoh_verify(c, skip=skip, strict=strict)


# --------------------------------------------------------------------------- #
# Clean
# --------------------------------------------------------------------------- #
CLEAN_HELP = {"subject": SUBJECT_HELP.replace("are played", "are removed"),
              "experiment": EXPERIMENT_HELP}


@task(help=CLEAN_HELP)
def clean_s1(c, subject=None, experiment=None):
    """
    Remove the outputs of run-s1: its clip table, and the subject's folder of `cond-s1/`
    in the dataset of the experiment (recordings, events tables, replays, logs). What
    the dataset saved stays in its history.
    """
    remove_tables(c, S1_TABLES, subject, experiment)
    remove_condition(c, "s1", subject, experiment)


@task(help=CLEAN_HELP)
def clean_scene_limits(c, subject=None, experiment=None):
    """
    Remove the table of run-scene-limits.
    """
    remove_tables(c, LIMITS_TABLES, subject, experiment)


@task(help=CLEAN_HELP)
def clean_blind(c, subject=None, experiment=None):
    """
    Remove the outputs of run-blind: its tables, and the subject's folder of each try in
    the dataset of the experiment. What the dataset saved stays in its history.
    """
    from analysis.blind import conditions

    remove_tables(c, BLIND_TABLES, subject, experiment)
    for name in conditions(blind_tries(c, experiment)).values():
        remove(condition_root(c, name, experiment) / subject_of(c, subject))


@task(help=CLEAN_HELP)
def clean_confidence(c, subject=None, experiment=None):
    """
    Remove the confidence tables of run-confidence.
    """
    remove_tables(c, CONFIDENCE_TABLES, subject, experiment)


@task(help=CLEAN_HELP)
def clean_s1s2(c, subject=None, experiment=None):
    """
    Remove the outputs of run-s1s2: its clip table, and the subject's folder of
    `cond-s1s2/` in the dataset of the experiment (recordings, events tables, replays,
    logs). What the dataset saved stays in its history.
    """
    remove_tables(c, S1S2_TABLES, subject, experiment)
    remove_condition(c, "s1s2", subject, experiment)


@task(help={"condition": CONDITION_HELP, **CLEAN_HELP})
def clean_replays(c, condition="s1", subject=None, experiment=None):
    """
    Remove the outputs of run-replays for one subject: the videos, summaries and game
    variables next to the recordings. The recordings stay.
    """
    folder = condition_root(c, condition, experiment) / subject_of(c, subject)
    files = [path for suffix in REPLAY_SUFFIXES for path in folder.rglob(f"*{suffix}")]
    for path in files:
        path.unlink()
    print(f"🧹 Removed {len(files)} replay file(s) under {folder}")


@task(help={"condition": CONDITION_HELP, **CLEAN_HELP})
def clean_replay_check(c, condition="s1", subject=None, experiment=None):
    """
    Remove the table of run-replay-check.
    """
    remove_tables(c, [f"{condition}_replay_check.csv"], subject, experiment)


@task(help=CLEAN_HELP)
def clean_frame_probe(c, subject=None, experiment=None):
    """
    Remove the table of run-frame-probe.
    """
    remove_tables(c, FRAME_PROBE_TABLES, subject, experiment)


@task(help=CLEAN_HELP)
def clean_hint_probe(c, subject=None, experiment=None):
    """
    Remove the tables of run-hint-probe.
    """
    remove_tables(c, HINT_PROBE_TABLES, subject, experiment)


@task(help=CLEAN_HELP)
def clean_s2_forecast(c, subject=None, experiment=None):
    """
    Remove the table of run-s2-forecast.
    """
    remove_tables(c, FORECAST_TABLES, subject, experiment)


@task(help=CLEAN_HELP)
def clean_costs(c, subject=None, experiment=None):
    """
    Remove the cost table of run-costs.
    """
    remove_tables(c, COSTS_TABLES, subject, experiment)


@task(help=CLEAN_HELP)
def clean(c, subject=None, experiment=None):
    """
    Remove all computed outputs of one subject in one experiment (and of the smoke
    test), its folders in the dataset of the experiment included.

    The steps are called in the body rather than declared as `pre=`, because a
    `pre=` chain only fires when invoke runs the task from the command line.
    """
    clean_scene_limits(c, subject, experiment)
    clean_blind(c, subject, experiment)
    clean_s1(c, subject, experiment)
    clean_confidence(c, subject, experiment)
    clean_s1s2(c, subject, experiment)
    clean_frame_probe(c, subject, experiment)
    clean_hint_probe(c, subject, experiment)
    clean_s2_forecast(c, subject, experiment)
    clean_costs(c, subject, experiment)
    for condition in ("s1", "s1s2"):
        clean_replay_check(c, condition, subject, experiment)


def remove_link_or_folder(path):
    import shutil

    if path.is_symlink() or path.is_file():
        path.unlink()
        print(f"🧹 Removed: {path}")
    elif path.is_dir():
        shutil.rmtree(path)
        print(f"🧹 Removed: {path}")
    else:
        print(f"🫧 Skipping: {path} does not exist.")


@task
def clean_mariha(c):
    """
    Remove the MariHA checkout (or the link to one) from source_data/.
    """
    remove_link_or_folder(Path(c.config.get("files")["mariha"]["output_file"]))


@task
def clean_mario_data(c):
    """
    Remove the link to the Mario data from source_data/. A real copy is left alone.
    """
    path = Path(c.config.get("files")["mario_data"]["output_file"])
    if path.is_symlink():
        path.unlink()
        print(f"🧹 Removed: {path}")
    else:
        print(f"🫧 Skipping: {path} is not a symlink.")


@task
def clean_source(c):
    """
    Remove the source assets. Not called by `clean` or `run --force`.
    """
    clean_mariha(c)
    clean_mario_data(c)
