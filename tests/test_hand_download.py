"""tools/download_hand_clips.py against a stand-in for the dataset's site: the files of a task list are written at their
paths, a task's ``object`` names its mesh folder, and a file that differs from its listed checksum is refused. A cached file
is reused only if it matches its listed checksum, and a listed path is read or written only where it resolves inside
``--out``; a cached path that is not a regular file is refused before it is opened."""

import hashlib
import io
import json
import os
import signal
import sys
import urllib.parse

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import download_hand_clips  # noqa: E402

SUITE = {
    "dataset_repository": "owner/clips",
    "revision": "0123abc",
    "robots": ["xhand"],
    "hand": "right",
    "tasks": [{"id": "stir", "dataset": "source", "task": "stir", "object": "rod", "trial": 0}],
}
LARGE = "processed/source/xhand/right/stir/0/trajectory_kinematic.npz"
FILES = {
    "processed/source/assets/objects/rod/visual.obj": b"v 0 0 0\n",
    "processed/source/xhand/right/stir/0/scene.xml": b"<mujoco/>",
    LARGE: bytes(range(256)),
    "processed/source/assets/robots/xhand/palm.stl": b"solid palm",
}


def blob(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def listing(path: str) -> dict:
    content = FILES[path]
    entry = {"type": "file", "path": path, "oid": blob(content)}
    if path == LARGE:
        # As the site lists a large file: the top-level oid is the Git blob hash of its LFS pointer, not of its content.
        sha = hashlib.sha256(content).hexdigest()
        entry["oid"] = blob(b"version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n" % (sha.encode(), len(content)))
        entry["lfs"] = {"oid": sha}
    return entry


def site(served: dict, extra: dict | None = None):
    """urlopen of the dataset's site: the file listings of FILES (plus ``extra``, folder -> entries) and the contents of
    ``served``."""

    def urlopen(url: str):
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
        if path.startswith("/api/datasets/owner/clips/tree/0123abc/"):
            folder = path.split("/tree/0123abc/")[1]
            if folder == "processed/source/assets":
                entries = [{"type": "directory", "path": "processed/source/assets/robots"}]
            else:
                entries = [listing(p) for p in FILES if p.startswith(folder + "/")] + (extra or {}).get(folder, [])
            return io.BytesIO(json.dumps(entries).encode())
        return io.BytesIO(served[path.split("/resolve/0123abc/")[1]])

    return urlopen


def run(tmp_path, monkeypatch, served: dict, extra: dict | None = None) -> str:
    tasks, out = tmp_path / "tasks.json", tmp_path / "out"
    tasks.write_text(json.dumps(SUITE))
    monkeypatch.setattr(download_hand_clips.urllib.request, "urlopen", site(served, extra))
    monkeypatch.setattr(sys, "argv", ["download_hand_clips.py", "--tasks", str(tasks), "--out", str(out)])
    download_hand_clips.main()
    return str(out)


def test_files_are_written_at_their_paths(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, FILES)
    for path, content in FILES.items():
        with open(os.path.join(out, path), "rb") as f:
            assert f.read() == content


@pytest.mark.parametrize("path", [LARGE, "processed/source/xhand/right/stir/0/scene.xml"])
def test_a_file_that_differs_from_its_checksum_is_refused(tmp_path, monkeypatch, path):
    with pytest.raises(ValueError, match="does not match the checksum"):
        run(tmp_path, monkeypatch, {**FILES, path: FILES[path] + b" "})
    assert not os.path.exists(tmp_path / "out" / path)


def test_valid_cached_files_are_not_downloaded_again(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, FILES)
    # An empty server still provides listings, but fails on any content request.
    run(tmp_path, monkeypatch, {})
    for path, content in FILES.items():
        assert (tmp_path / "out" / path).read_bytes() == content


@pytest.mark.parametrize("path", [LARGE, "processed/source/xhand/right/stir/0/scene.xml"])
def test_corrupted_cached_files_are_refused(tmp_path, monkeypatch, path):
    run(tmp_path, monkeypatch, FILES)
    cached = tmp_path / "out" / path
    cached.write_bytes(FILES[path] + b" ")
    with pytest.raises(ValueError, match="does not match the checksum"):
        run(tmp_path, monkeypatch, {})
    assert cached.read_bytes() == FILES[path] + b" "


def test_the_file_checksum_read_in_chunks_matches_the_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(download_hand_clips, "CHUNK", 7)
    for path in (LARGE, "processed/source/xhand/right/stir/0/scene.xml"):
        local = tmp_path / os.path.basename(path)
        local.write_bytes(FILES[path])
        entry = listing(path)
        assert download_hand_clips.file_checksum(str(local), entry) == download_hand_clips.checksum(FILES[path], entry)
        assert download_hand_clips.file_checksum(str(local), entry) == download_hand_clips.listed_checksum(entry)


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("where", ["relative", "absolute", "out and back"])
def test_a_listed_path_that_leaves_out_is_neither_read_nor_written(tmp_path, monkeypatch, where, exists):
    outside = tmp_path / "outside.txt"
    if exists:
        outside.write_bytes(b"kept")
    folder = "processed/source/xhand/right/stir"
    path = {
        "relative": f"{folder}/../../../../../../outside.txt",
        "absolute": str(outside),
        "out and back": "../side/../out/sub/file.bin",
    }[where]
    extra = {folder: [{"type": "file", "path": path, "oid": blob(b"new")}]}
    target = tmp_path / "out" / "sub" / "file.bin"  # where "out and back" lands once resolved
    if exists:
        target.parent.mkdir(parents=True)
        target.write_bytes(b"kept")
    with pytest.raises(ValueError, match="not a plain relative path"):
        run(tmp_path, monkeypatch, {**FILES, path: b"new"}, extra)
    assert sorted(os.listdir(tmp_path)) == sorted(["tasks.json", "out"] + (["outside.txt"] if exists else []))
    assert not exists or outside.read_bytes() == b"kept" and target.read_bytes() == b"kept"
    assert exists or not (tmp_path / "out" / "sub").exists()


def test_a_listed_mesh_path_that_leaves_out_is_neither_read_nor_written(tmp_path, monkeypatch):
    folder = "processed/source/assets/robots/xhand"
    path = f"{folder}/../../../../../../escape.bin"
    extra = {folder: [{"type": "file", "path": path, "oid": blob(b"new")}]}
    with pytest.raises(ValueError, match="not a plain relative path"):
        run(tmp_path, monkeypatch, {**FILES, path: b"new"}, extra)
    assert sorted(os.listdir(tmp_path)) == ["out", "tasks.json"]


@pytest.mark.parametrize("spelling", ["{}/", "{}/.", "./{}", "processed/source/xhand/right/stir//0/extra.bin"])
def test_another_spelling_of_a_cached_file_does_not_skip_its_check(tmp_path, monkeypatch, spelling):
    run(tmp_path, monkeypatch, FILES)
    name = "processed/source/xhand/right/stir/0/extra.bin"
    cached = tmp_path / "out" / name
    cached.write_bytes(b"old")  # differs from the listed checksum below: a run must refuse it, never replace it
    path = spelling.format(name)
    extra = {"processed/source/xhand/right/stir": [{"type": "file", "path": path, "oid": blob(b"new")}]}
    with pytest.raises(ValueError, match="not a plain relative path"):
        run(tmp_path, monkeypatch, {path: b"new"}, extra)
    assert cached.read_bytes() == b"old"


def test_a_cached_file_named_through_more_links_than_the_kernel_follows_is_still_checked(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, FILES)
    folder = tmp_path / "out" / "processed/source/xhand/right/stir/0"
    (folder / "hop").symlink_to(".")
    cached = folder / "extra.bin"
    cached.write_bytes(b"old")  # differs from the listed checksum: a run must refuse it, never replace it
    path = "processed/source/xhand/right/stir/0/" + "hop/" * 45 + "extra.bin"  # resolves to extra.bin; the kernel stops at 40 links
    extra = {"processed/source/xhand/right/stir": [{"type": "file", "path": path, "oid": blob(b"new")}]}
    with pytest.raises(ValueError, match="does not match the checksum"):
        run(tmp_path, monkeypatch, {path: b"new"}, extra)
    assert cached.read_bytes() == b"old"


@pytest.mark.parametrize(
    "listed",
    [
        "processed/source/assets/robots/xhand/./palm.stl",  # not plain as listed; maps to the plain xhand/palm.stl
        "processed/source/assets/objects/rod/visual.obj",  # plain as listed; maps outside the meshes folder, to robots/../objects
    ],
)
def test_both_the_listed_mesh_path_and_where_it_maps_must_be_plain(tmp_path, monkeypatch, listed):
    content = FILES.get(listed, FILES["processed/source/assets/robots/xhand/palm.stl"])
    extra = {"processed/source/assets/robots/xhand": [{"type": "file", "path": listed, "oid": blob(content)}]}
    with pytest.raises(ValueError, match="not a plain relative path"):
        run(tmp_path, monkeypatch, {**FILES, listed: content}, extra)


def test_files_are_written_where_a_dangling_folder_link_in_out_leads(tmp_path, monkeypatch):
    linked = tmp_path / "out" / "processed/source/xhand/right/stir"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(tmp_path / "out" / "elsewhere" / "stir")  # inside --out, not created yet
    run(tmp_path, monkeypatch, FILES)
    for path in (LARGE, "processed/source/xhand/right/stir/0/scene.xml"):
        moved = path.replace("processed/source/xhand/right/stir", "elsewhere/stir")
        assert (tmp_path / "out" / moved).read_bytes() == FILES[path]
    assert sorted(os.listdir(tmp_path)) == ["out", "tasks.json"]


@pytest.mark.parametrize(
    "kind", ["directory", pytest.param("fifo", marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs")), "dangling link"]
)
def test_a_cached_path_that_is_not_a_regular_file_is_refused(tmp_path, monkeypatch, kind):
    run(tmp_path, monkeypatch, FILES)
    cached = tmp_path / "out" / "processed/source/xhand/right/stir/0/scene.xml"
    cached.unlink()
    if kind == "directory":
        cached.mkdir()
    elif kind == "fifo":
        os.mkfifo(cached)
    else:
        cached.symlink_to(cached.parent / "missing.xml")
    if kind == "fifo":  # opening a FIFO would block: fail instead of hanging if the check ever goes

        def stuck(*_):
            raise TimeoutError("the FIFO was opened")

        previous = signal.signal(signal.SIGALRM, stuck)
        signal.alarm(10)
    try:
        with pytest.raises(ValueError, match="not a regular file"):
            run(tmp_path, monkeypatch, {})
    finally:
        if kind == "fifo":
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)


def test_a_cached_link_out_of_out_is_refused(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, FILES)
    path = "processed/source/xhand/right/stir/0/scene.xml"
    outside = tmp_path / "scene.xml"
    outside.write_bytes(FILES[path])
    cached = tmp_path / "out" / path
    cached.unlink()
    cached.symlink_to(outside)
    with pytest.raises(ValueError, match="outside --out"):
        run(tmp_path, monkeypatch, {})


def test_a_folder_linked_out_of_out_is_not_written_through(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    linked = tmp_path / "out" / "processed/source/xhand/right/stir"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(elsewhere)
    with pytest.raises(ValueError, match="outside --out"):
        run(tmp_path, monkeypatch, FILES)
    assert list(elsewhere.iterdir()) == []


def test_a_partial_download_left_as_a_link_is_refused_and_a_regular_one_replaced(tmp_path, monkeypatch):
    path = "processed/source/xhand/right/stir/0/scene.xml"
    part = tmp_path / "out" / (path + ".part")
    part.parent.mkdir(parents=True)
    outside = tmp_path / "outside.xml"
    outside.write_bytes(b"kept")
    part.symlink_to(outside)
    with pytest.raises(ValueError, match="partial download that is not a regular file"):
        run(tmp_path, monkeypatch, FILES)
    assert outside.read_bytes() == b"kept"
    part.unlink()
    part.write_bytes(b"left by an interrupted run")
    run(tmp_path, monkeypatch, FILES)
    assert (tmp_path / "out" / path).read_bytes() == FILES[path] and not part.exists()
