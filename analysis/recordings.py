"""What sits beside the recordings in the dataset of an experiment.

Each condition has its folder in the dataset (`cond-s1/`, handbook decision 0020), a tree
like `mario.scenes`: `condition_dir` below, which the paths in the tables start from.

- `write_events`: one `desc-scenes_events.tsv` per run, the table of the human clips
  with what the agent did, so that the tools of mario.scenes read the dataset as is.
- `check_replays`: the replays of the recordings (made by mario.scenes'
  `generate_replays.py`) against the clip table. It says whether the game replays
  exactly.
- `pack_gamelogs` and `unpack_gamelogs`: the recordings of a session in one
  `gamelogs.tar`, as MariHA and mario.scenes store them.

Nothing is played here.
"""

import json
import os
import tarfile
from pathlib import Path

import pandas as pd

from analysis.env import recording_name

FRAMES_PER_SECOND = 60
# Columns of the human table that describe the human's play, not the agent's. They
# are filled from the replay of the agent's recording when there is one.
GAMEPLAY_COLUMNS = ["ScoreGained", "CoinsGained", "Lives_lost", "Hits_taken",
                    "Enemies_killed", "Powerups_collected", "Bricks_smashed", "X_Traveled"]


def events_name(subject, run_id):
    """`sub-01/ses-001/func/sub-01_ses-001_task-mario_run-01_desc-scenes_events.tsv`."""
    session, run = run_id.split("_")
    name = f"{subject}_{session}_task-mario_{run}_desc-scenes_events.tsv"
    return Path(subject) / session / "func" / name


def _sessions(subject_dir):
    """Each session folder of a subject, with its archive (which may not exist)."""
    return [(folder, folder / "gamelogs.tar") for folder in sorted(Path(subject_dir).glob("ses-*"))]


def _members(archive):
    """The recordings held by an archive, by file name."""
    with tarfile.open(archive) as tar:
        return {Path(member.name).name: tar.extractfile(member).read()
                for member in tar if member.isfile() and member.name.endswith(".bk2")}


def pack_gamelogs(subject_dir):
    """Pack the recordings of each session in its `gamelogs.tar`: the `.bk2` files only.

    After `_pack_gamelogs` of MariHA's scripts/generate_model_bk2.py, copied because
    importing that script loads MariHA's TensorFlow agents: an uncompressed tar, written
    beside the archive and moved into place. An archive that already holds the same
    recordings is left alone, so that git-annex does not store it twice; a recording
    that is only in the archive is unpacked first, so that none is ever dropped.
    """
    unpack_gamelogs(subject_dir)
    for folder, archive in _sessions(subject_dir):
        loose = {path.name: path.read_bytes() for path in (folder / "gamelogs").glob("*.bk2")}
        if not loose or (archive.is_file() and _members(archive) == loose):
            continue
        partial = archive.with_name(f"{archive.name}.tmp.{os.getpid()}")
        try:
            # dereference: a recording saved one by one is a link into the annex.
            with tarfile.open(partial, "w", dereference=True) as tar:
                tar.add(folder / "gamelogs", arcname="gamelogs", filter=lambda member: (
                    member if member.isdir() or member.name.endswith(".bk2") else None))
            os.replace(partial, archive)  # replaces a link into the annex, never its file
        finally:
            partial.unlink(missing_ok=True)


def unpack_gamelogs(subject_dir):
    """Extract the recordings that are in `gamelogs.tar` and not in `gamelogs/`."""
    for folder, archive in _sessions(subject_dir):
        if archive.is_symlink() and not archive.exists():
            raise FileNotFoundError(
                f"the content of {archive} is not on this machine: run "
                "`invoke get-output-dataset --name <experiment> --content`.")
        if not archive.is_file():
            continue
        (folder / "gamelogs").mkdir(exist_ok=True)
        for name, content in _members(archive).items():
            target = folder / "gamelogs" / name
            if not (target.is_symlink() or target.exists()):
                partial = target.with_name(f"{name}.tmp.{os.getpid()}")
                partial.write_bytes(content)
                partial.replace(target)  # a file cut short never passes for a recording


def summary_of(recording):
    """The `_summary.json` written next to a recording by its replay, or None."""
    path = Path(str(recording)[:-len(".bk2")] + "_summary.json")
    return json.loads(path.read_text()) if path.is_file() else None


def _agent_events(human, played, condition_dir):
    """The human rows of the clips the agent played, with the agent's attempt in them."""
    events = human[human["clip_code"].isin(played.index)].copy()
    agent = played.loc[events["clip_code"]]
    stim_files = [recording_name(row.subject, row.run_id, row.scene_id, code)
                  for code, row in agent.iterrows()]
    events["human_outcome"] = events["outcome"]
    events["outcome"] = agent["outcome"].to_numpy()
    events["stim_file"] = [path.as_posix() for path in stim_files]
    events["frame_start"] = events["frame_start"].astype(int)
    events["frame_stop"] = events["frame_start"] + agent["frames"].to_numpy()
    events["duration"] = (agent["frames"].to_numpy() / FRAMES_PER_SECOND).round(3)
    summaries = [summary_of(Path(condition_dir) / path) or {} for path in stim_files]
    for column in GAMEPLAY_COLUMNS:
        if column in events:
            events[column] = [summary.get(column) for summary in summaries]
    return events


def write_events(clips, scenes_root, condition_dir):
    """Write the events table of every run in `clips` into the folder of the condition.

    `clips` is the clip table (or the progress file) of one condition. Each table
    holds the rows of the human table for the clips played: `onset`, `frame_start`,
    `phase`, `rep_index` and `level` are the human's, since the agent starts where
    the human did; `stim_file`, `outcome`, `duration` and `frame_stop` are the
    agent's; `human_outcome` is added. The gameplay columns come from the replay of
    the recording, and are empty until `run-replays` has made it.
    """
    written = []
    played = clips.set_index("clip_code")
    for (subject, run_id), _ in clips.groupby(["subject", "run_id"], sort=False):
        relative = events_name(subject, run_id)
        human_path = Path(scenes_root) / relative
        if not human_path.is_file():
            raise FileNotFoundError(f"{human_path} is missing: run `invoke fetch` first.")
        human = pd.read_csv(human_path, sep="\t", dtype={"clip_code": str})
        events = _agent_events(human, played, condition_dir)
        target = Path(condition_dir) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # An earlier table may be a link into the annex: replace the link itself.
        if target.is_symlink() or target.exists():
            target.unlink()
        events.to_csv(target, sep="\t", index=False, na_rep="n/a")
        written.append(target)
    return written


def check_replays(clips, condition_dir):
    """One row per clip: what the clip table says against what the replay shows.

    `frames_agree`: the replay has as many frames as were played. `died_agrees`: a
    life was lost in the replay exactly when the outcome is `died`; it is left empty for a
    death with a `death_kind`, whose recording stops before the life is lost. `x_difference`:
    the distance of the replay (`X_Traveled`, from the scroll registers) minus the
    distance of the clip table (`x_traveled`, from Mario's position after the first
    decision to his position at the end). The two are not the same measure.
    """
    rows = []
    for clip in clips.itertuples():
        recording = Path(condition_dir) / recording_name(clip.subject, clip.run_id,
                                                        clip.scene_id, clip.clip_code)
        summary = summary_of(recording)
        row = {"condition": clip.condition, "subject": clip.subject, "run_id": clip.run_id,
               "clip_code": clip.clip_code, "scene_id": clip.scene_id,
               "outcome": clip.outcome, "frames": clip.frames, "x_traveled": clip.x_traveled,
               "replayed": summary is not None}
        # Absent from the tables of older experiments, and empty (NaN) without a death.
        ended_at_death = isinstance(getattr(clip, "death_kind", None), str)
        if summary is not None:
            replay_frames = summary["EndFrame"] - summary["StartFrame"]
            row.update(
                replay_frames=replay_frames, replay_lives_lost=summary["Lives_lost"],
                replay_x_traveled=summary["X_Traveled"],
                frames_agree=replay_frames == clip.frames,
                died_agrees=None if ended_at_death else (
                    (summary["Lives_lost"] > 0) == (clip.outcome == "died")),
                x_difference=summary["X_Traveled"] - clip.x_traveled)
        rows.append(row)
    columns = ["condition", "subject", "run_id", "clip_code", "scene_id", "outcome",
               "frames", "x_traveled", "replayed", "replay_frames", "replay_lives_lost",
               "replay_x_traveled", "frames_agree", "died_agrees", "x_difference"]
    return pd.DataFrame(rows, columns=columns)
