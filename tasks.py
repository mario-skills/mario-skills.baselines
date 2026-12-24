from pathlib import Path

from invoke import task

# Tables written in output_data/<subject>/ (tracked in git), by step.
S1_TABLES = ["s1_clips.csv"]
CONFIDENCE_TABLES = ["s1_confidence_by_outcome.csv", "s1_confidence_quantiles.csv"]
S1S2_TABLES = ["s1s2_clips.csv"]
FRAME_PROBE_TABLES = ["frame_probe.csv"]
COSTS_TABLES = ["costs.csv"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def subject_of(c, subject=None):
    """The subject given on the command line, or the default of invoke.yaml."""
    return subject or c.config.get("subject")


def output_root(c, smoke=False, subject=None):
    """output_data/<subject>/, or output_data/smoke/ for a smoke run: they never mix."""
    root = Path(c.config.get("output_data_dir"))
    return root / "smoke" if smoke else root / subject_of(c, subject)


def make_env(c, smoke, max_clips, subject=None):
    """The made-up game for a smoke run, MariHA's clips otherwise."""
    from analysis.env import MarioClips, ToyClips

    if smoke:
        return ToyClips(n_clips=int(max_clips) if max_clips else 3)
    return MarioClips(
        mariha_dir=c.config.get("files")["mariha"]["output_file"],
        data_root=c.config.get("files")["mario_data"]["output_file"],
        subject=subject_of(c, subject),
        n_runs=c.config.get("n_runs"),
        max_clips=int(max_clips) if max_clips else None,
    )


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


def play_condition(c, condition, smoke, max_clips, subject=None, confidence_trigger=None):
    """Play the clips for one condition and write its logs and its clip table.

    Saved clip by clip: a run that was stopped resumes where it stopped.
    """
    from analysis.loop import Settings, play

    root = output_root(c, smoke, subject)
    clips_path = root / f"{condition}_clips.csv"
    if clips_path.is_file():
        print(f"🫧 Skipping {condition} ({clips_path} exists)")
        return
    s1, s2 = c.config.get("system1"), c.config.get("system2")
    system1, system2 = make_systems(c, smoke, with_system2=condition == "s1s2")
    settings = Settings(
        condition=condition,
        system1_n_frames=s1["n_frames"], system1_downscale=s1["downscale"],
        system2_n_frames=s2["n_frames"], system2_downscale=s2["downscale"],
        # Frames are saved by the System 1 run only: the frame probe reads them.
        save_frames_every=c.config.get("save_frames_every") if condition == "s1" else 0,
        frames_dir=root / "logs" / "frames",
    )
    print(f"🎮 Playing {condition} with {system1.name}"
          + (f" and {system2.name}" if system2 is not None else ""))
    play(make_env(c, smoke, max_clips, subject), system1, system2, confidence_trigger, settings,
         decisions_path=root / "logs" / f"{condition}_decisions.csv",
         hints_path=root / "logs" / f"{condition}_hints.csv",
         clips_path=clips_path)
    print(f"✅ {clips_path}")


def remove_outputs(c, tables, logs, subject=None):
    """Remove the named tables and logs, from output_data/<subject>/ and output_data/smoke/."""
    import shutil

    for root in (output_root(c, subject=subject), output_root(c, smoke=True)):
        for path in [root / name for name in tables] + [root / "logs" / name for name in logs]:
            if path.is_dir():
                shutil.rmtree(path)
                print(f"🧹 Removed: {path}")
            elif path.exists():
                path.unlink()
                print(f"🧹 Removed: {path}")


SMOKE_HELP = "Made-up game and stub models, written to output_data/smoke/."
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
@task(help={"smoke": SMOKE_HELP, "max-clips": CLIPS_HELP, "subject": SUBJECT_HELP})
def run_s1(c, smoke=False, max_clips=None, subject=None):
    """
    Baseline 1: System 1 alone plays the clips, one decision every 4 frames.

    Writes s1_clips.csv, and the decision log and sampled frames under logs/.
    Saved clip by clip: the same command resumes a run that was stopped.
    Skipped when s1_clips.csv exists.
    """
    play_condition(c, "s1", smoke, max_clips, subject)


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP})
def run_confidence(c, smoke=False, subject=None):
    """
    Confidence of System 1 alone: by clip outcome and distance to the end of the
    clip, and its quantiles. Reads the decision log of run-s1.
    """
    from analysis.confidence import write_tables

    root = output_root(c, smoke, subject)
    outputs = [root / name for name in CONFIDENCE_TABLES]
    if all(path.is_file() for path in outputs):
        print("🫧 Skipping confidence (tables exist)")
        return
    decisions = root / "logs" / "s1_decisions.csv"
    if not decisions.is_file():
        raise FileNotFoundError(f"{decisions} is missing: run `invoke run-s1` first.")
    write_tables(decisions, *outputs)
    print(f"✅ {outputs[0]} and {outputs[1]}")


@task(help={"smoke": SMOKE_HELP, "max-clips": CLIPS_HELP, "subject": SUBJECT_HELP})
def run_s1s2(c, smoke=False, max_clips=None, subject=None):
    """
    Baseline 2: System 1 plays, and System 2 writes a hint when confidence is low.

    The game is paused during every call. The threshold comes from invoke.yaml, or
    from the confidence quantiles of run-confidence for the same subject. Saved clip by
    clip: the same command resumes a run that was stopped. Skipped when s1s2_clips.csv
    exists.
    """
    from analysis.confidence import threshold_at
    from analysis.trigger import ConfidenceTrigger

    settings = c.config.get("trigger")
    threshold = settings["threshold"]
    if threshold is None:
        quantiles = output_root(c, smoke, subject) / CONFIDENCE_TABLES[1]
        if not quantiles.is_file():
            raise FileNotFoundError(
                f"{quantiles} is missing: run `invoke run-confidence` first, or set "
                "`trigger: threshold:` in invoke.yaml.")
        threshold = threshold_at(quantiles, settings["quantile"])
    print(f"🎚️  Confidence threshold: {threshold:.3f}")
    play_condition(c, "s1s2", smoke, max_clips, subject,
                   ConfidenceTrigger(threshold, settings["refractory"]))


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP})
def run_costs(c, smoke=False, subject=None):
    """
    What the runs cost: calls, tokens, dollars and hours, by condition and model.

    Reads the clip tables (or the progress file of a run that is still going) and the
    prices of invoke.yaml. Calls nothing, and is rewritten every time: it is cheap, and
    it is how the cost of a long run is followed.
    """
    from analysis.costs import write_table

    root = output_root(c, smoke, subject)
    table = write_table(root, c.config.get("prices"), root / COSTS_TABLES[0])
    print(table[["condition", "model", "finished", "clips", "calls", "dollars",
                 "latency_hours", "waited_hours"]].to_string(index=False))
    print(f"✅ {root / COSTS_TABLES[0]}")


@task(help={"smoke": SMOKE_HELP, "subject": SUBJECT_HELP})
def run_frame_probe(c, smoke=False, subject=None):
    """
    Send frames saved by run-s1 to System 1 at several downscale factors.

    Not part of `run`: it is a probe made before the pilot, and it costs calls.
    """
    from analysis.frame_probe import probe

    root = output_root(c, smoke, subject)
    output = root / FRAME_PROBE_TABLES[0]
    if output.is_file():
        print(f"🫧 Skipping frame probe ({output} exists)")
        return
    system1, _ = make_systems(c, smoke, with_system2=False)
    settings = c.config.get("frame_probe")
    probe(system1, root / "logs" / "frames", settings["downscales"], settings["max_frames"],
          output)
    print(f"✅ {output}")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@task(help={
    "force": "Delete every computed output first, then run from scratch.",
    "max-clips": CLIPS_HELP,
    "subject": SUBJECT_HELP,
})
def run(c, force=False, max_clips=None, subject=None):
    """
    The two baselines for one subject: System 1 alone, its confidence tables, System 1
    with System 2, then the cost table.

    Calls both APIs and costs money. Each step is skipped when its output exists, and a
    step that was stopped resumes; `--force` cleans the subject's outputs first. Nothing
    is fetched here: a missing input is an error that points at `invoke fetch`.
    """
    from airoh.provenance import record_run

    if force:
        print("💥 --force: removing every computed output before running")
        clean(c, subject=subject)
    run_s1(c, max_clips=max_clips, subject=subject)
    run_confidence(c, subject=subject)
    run_s1s2(c, max_clips=max_clips, subject=subject)
    run_costs(c, subject=subject)
    record_run(c, tasks="run-s1,run-confidence,run-s1s2,run-costs")
    print("all analyses completed")


@task
def run_smoke(c):
    """
    Smoke test: every step on a made-up game with stub models. No key, no data, no cost.

    Outputs go to output_data/smoke/ and are removed first, so the steps really run.
    """
    import shutil

    shutil.rmtree(output_root(c, smoke=True), ignore_errors=True)
    run_s1(c, smoke=True)
    run_confidence(c, smoke=True)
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
CLEAN_HELP = {"subject": SUBJECT_HELP.replace("are played", "are removed")}


@task(help=CLEAN_HELP)
def clean_s1(c, subject=None):
    """
    Remove the outputs of run-s1: its clip table, logs, progress file and saved frames.
    """
    remove_outputs(c, S1_TABLES, ["s1_decisions.csv", "s1_hints.csv",
                                  "s1_clips_progress.csv", "frames"], subject)


@task(help=CLEAN_HELP)
def clean_confidence(c, subject=None):
    """
    Remove the confidence tables of run-confidence.
    """
    remove_outputs(c, CONFIDENCE_TABLES, [], subject)


@task(help=CLEAN_HELP)
def clean_s1s2(c, subject=None):
    """
    Remove the outputs of run-s1s2: its clip table, logs and progress file.
    """
    remove_outputs(c, S1S2_TABLES, ["s1s2_decisions.csv", "s1s2_hints.csv",
                                    "s1s2_clips_progress.csv"], subject)


@task(help=CLEAN_HELP)
def clean_frame_probe(c, subject=None):
    """
    Remove the table of run-frame-probe.
    """
    remove_outputs(c, FRAME_PROBE_TABLES, [], subject)


@task(help=CLEAN_HELP)
def clean_costs(c, subject=None):
    """
    Remove the cost table of run-costs.
    """
    remove_outputs(c, COSTS_TABLES, [], subject)


@task(help=CLEAN_HELP)
def clean(c, subject=None):
    """
    Remove all computed outputs of one subject (and of the smoke test).

    The steps are called in the body rather than declared as `pre=`, because a
    `pre=` chain only fires when invoke runs the task from the command line.
    """
    clean_s1(c, subject)
    clean_confidence(c, subject)
    clean_s1s2(c, subject)
    clean_frame_probe(c, subject)
    clean_costs(c, subject)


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
