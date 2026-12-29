"""The recordings of a session in one `gamelogs.tar`: packing, resuming from it, saving it."""

import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
from invoke import Config, Context

import tasks
from analysis.env import ToyClips, recording_name
from analysis.frame_probe import frames_at, pick, toy_frames
from analysis.loop import Settings, play
from analysis.recordings import pack_gamelogs, unpack_gamelogs
from analysis.system1 import StubSystem1


class RecordingToyClips(ToyClips):
    """The made-up game, leaving a small file where a recording would go."""

    def __init__(self, record_dir, **kwargs):
        super().__init__(**kwargs)
        self._record_dir, self.played = record_dir, []

    def recording(self, clip):
        return self._record_dir / recording_name(clip.subject, clip.run_id, clip.scene_id,
                                                 clip.clip_code)

    def step(self, action):
        frame, reward, done, info = super().step(action)
        if done:
            path = self.recording(self._clip)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self._clip.clip_code.encode())
            self.played.append(self._clip.clip_code)
        return frame, reward, done, info


def play_recorded(root, n_clips):
    """Play in `root` as a run does; returns the clips really played, and the clip table."""
    unpack_gamelogs(root / "sub-toy")
    env = RecordingToyClips(root, n_clips=n_clips)
    logs = [root / "sub-toy" / "logs" / f"s1_{kind}.csv" for kind in ("decisions", "hints")]
    play(env, StubSystem1(seed=0), None, None, Settings("s1", 2, 1, 2, 1), *logs,
         root / "s1_clips.csv")
    pack_gamelogs(root / "sub-toy")
    return env.played, pd.read_csv(root / "s1_clips.csv")


@pytest.fixture
def stopped(tmp_path):
    """A run of two clips, packed: its folder, its loose recordings and its archive."""
    play_recorded(tmp_path, 2)
    session = tmp_path / "sub-toy" / "ses-toy"
    return tmp_path, session / "gamelogs", session / "gamelogs.tar"


def remove_loose(loose):
    for path in loose.iterdir():
        path.unlink()
    loose.rmdir()


def put_elsewhere(archive):
    """What a clone without the content shows: a link into the annex that leads nowhere."""
    archive.unlink()
    archive.symlink_to(archive.parent / "annex" / "not-on-this-machine")


def test_the_archive_holds_the_recordings_only(stopped):
    _, loose, archive = stopped
    (loose / "clip_recording.mp4").touch()
    (loose / "new.bk2").write_bytes(b"new")
    pack_gamelogs(archive.parents[1])
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert sorted(names) == ["gamelogs", *sorted(f"gamelogs/{p.name}" for p in loose.glob("*.bk2"))]
    assert len(names) == 4


def test_an_archive_is_rewritten_only_when_a_recording_changed(stopped):
    _, loose, archive = stopped
    inode = archive.stat().st_ino
    first = min(loose.glob("*.bk2"))
    first.touch()
    pack_gamelogs(archive.parents[1])
    assert archive.stat().st_ino == inode
    first.write_bytes(b"played again")
    pack_gamelogs(archive.parents[1])
    remove_loose(loose)
    unpack_gamelogs(archive.parents[1])
    assert first.read_bytes() == b"played again"


def test_an_archive_in_the_annex_is_replaced_not_followed(stopped):
    _, loose, archive = stopped
    annexed = archive.parent / "annexed.tar"
    archive.rename(annexed)
    annexed.chmod(0o444)
    archive.symlink_to(annexed)
    before = annexed.read_bytes()
    (loose / "new.bk2").write_bytes(b"new")
    pack_gamelogs(archive.parents[1])
    assert not archive.is_symlink() and annexed.read_bytes() == before


def test_loose_links_into_the_annex_are_packed_as_files(stopped):
    _, loose, archive = stopped
    target = archive.parent / "annexed"
    target.write_bytes(b"content")
    for name in ("one.bk2", "two.bk2"):  # the annex keeps one copy of two equal files
        (loose / name).symlink_to(target)
    pack_gamelogs(archive.parents[1])
    remove_loose(loose)
    unpack_gamelogs(archive.parents[1])
    assert [(loose / name).read_bytes() for name in ("one.bk2", "two.bk2")] == [b"content"] * 2


def test_packing_never_drops_a_recording(stopped):
    _, loose, archive = stopped
    names = sorted(path.name for path in loose.iterdir())
    remove_loose(loose)
    loose.mkdir()
    (loose / "new.bk2").write_bytes(b"new")
    pack_gamelogs(archive.parents[1])
    with tarfile.open(archive) as tar:
        assert len(tar.getnames()) == 1 + len(names) + 1


@pytest.mark.parametrize("from_archive", [False, True])
def test_a_run_resumes_from_loose_files_or_from_the_archive_alone(stopped, from_archive):
    root, loose, _ = stopped
    if from_archive:
        remove_loose(loose)
    played, clips = play_recorded(root, 3)
    assert played == ["toy002"] and len(clips) == 3
    assert len(list(loose.glob("*.bk2"))) == 3


def test_an_archive_whose_content_is_elsewhere_stops_the_run(stopped):
    root, loose, archive = stopped
    remove_loose(loose)
    put_elsewhere(archive)
    with pytest.raises(FileNotFoundError, match="get-output-dataset"):
        play_recorded(root, 3)
    with pytest.raises(FileNotFoundError, match="get-output-dataset"):
        pack_gamelogs(archive.parents[1])
    assert archive.is_symlink() and not loose.exists()


def test_two_participants_save_at_once_in_a_real_dataset(tmp_path, monkeypatch):
    settings = Config(project_location=str(tasks.Path(tasks.__file__).parent))
    settings.load_project()
    monkeypatch.chdir(tmp_path)
    settings["output_data_dir"] = "."
    settings["output_datasets"] = {"pilot-09": {"path": "pilot-09"}}
    subprocess.run("git init -q . && git commit -q --allow-empty -m start && "
                   "datalad -l error create -d . pilot-09", shell=True, check=True)
    folders = [tasks.Path("pilot-09/cond-s1") / subject for subject in ("sub-01", "sub-03")]
    for folder in folders:
        (folder / "ses-001" / "gamelogs").mkdir(parents=True)
        (folder / "ses-001" / "gamelogs" / "a.bk2").write_text(folder.name)
        (folder / "ses-001" / "gamelogs" / "a_recording.mp4").touch()
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda folder: tasks.save_folders(
            Context(settings), "pilot-09", [folder], f"Clips of {folder.name}"), folders))

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.split()

    tracked = [name for name in git("-C", "pilot-09", "ls-files") if not name.startswith(".")]
    assert tracked == [f"cond-s1/{subject}/ses-001/gamelogs.tar" for subject in
                       ("sub-01", "sub-03")]
    assert git("-C", "pilot-09", "status", "--porcelain") == []
    assert git("ls-tree", "HEAD", "pilot-09")[2] == git("-C", "pilot-09", "rev-parse", "HEAD")[0]
    assert len(git("log", "--format=%h", "--", "pilot-09")) == 3  # created, then two saves


def test_the_probe_replays_the_frames_it_picks():
    env = ToyClips(n_clips=2)
    actions = {"toy000": [3] * 10, "toy001": [1] * 10}
    seen = {}
    for clip in env.clips():
        frame = env.reset(clip)
        for step, action in enumerate(actions[clip.clip_code]):
            seen[f"{clip.clip_code}_{step:05d}"] = frame
            frame = env.step(action)[0]
    decisions = pd.DataFrame([{"clip_code": code, "step": step, "action": action}
                              for code, held in actions.items()
                              for step, action in enumerate(held)])
    picked = pick(decisions, every=3, max_frames=5)
    assert len(picked) == 5 and all(step % 3 == 0 for _, step in picked)
    assert picked[0] == ("toy000", 0) and picked[-1] == ("toy001", 9)
    for name, frame in frames_at(picked, toy_frames(ToyClips(n_clips=2), decisions)):
        assert (frame == seen[name]).all()
