"""The guard reads every frame with the matrix players use (review finding 27): an untagged HD stream as BT.709,
like the model that restores it, not as ffmpeg's default BT.601."""
from pathlib import Path

import pytest

from vidimg import media
from vidimg.guard import video as gv


@pytest.fixture
def seen(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(gv.media, "run_quiet", lambda args, **k: calls.append(args))
    monkeypatch.setattr(gv, "_ffmpeg", lambda: "ffmpeg")         # CI has no ffmpeg
    return calls


def _vf(calls) -> str:
    args = calls[-1]
    return args[args.index("-vf") + 1]


def _probe(monkeypatch, **info):
    monkeypatch.setattr(gv.media, "probe", lambda p, exact=False: dict(info))


@pytest.mark.parametrize("height, tag, want", [(1080, None, "bt709"), (1080, "unknown", "bt709"),
                                               (576, None, "bt601"), (1080, "bt470bg", "bt601"),
                                               (480, "bt709", "bt709")])
def test_frames_are_read_with_the_players_matrix(monkeypatch, seen, tmp_path, height, tag, want):
    _probe(monkeypatch, height=height, color_space=tag)
    gv._frames_by_index(tmp_path / "v.mkv", [3], tmp_path, "s")
    assert _vf(seen).endswith(f"scale=in_color_matrix={want}")


def test_a_sidecar_tag_wins_over_the_height(monkeypatch, seen, tmp_path):
    src = tmp_path / "pre.nut"
    media.write_colour_sidecar(src, {"color_space": "bt470bg"})
    _probe(monkeypatch, height=1080)
    gv._frames_by_index(src, [3], tmp_path, "s", pre_vf="bwdif")
    vf = _vf(seen)
    assert vf.startswith("bwdif,") and vf.endswith("scale=in_color_matrix=bt601")


def test_luma_reads_and_explicit_filters_are_left_alone(monkeypatch, seen, tmp_path):
    _probe(monkeypatch, height=1080)
    gv._frames_by_index(tmp_path / "v.mkv", [3], tmp_path, "s", pre_vf="extractplanes=y")
    assert "in_color_matrix" not in _vf(seen)
    gv._frames_by_index(tmp_path / "v.mkv", [3], tmp_path, "s", post_vf="scale=in_color_matrix=bt601,format=rgb24")
    assert _vf(seen).count("in_color_matrix") == 1


def test_an_unreadable_file_keeps_the_old_read(monkeypatch, seen, tmp_path):
    def boom(p, exact=False):
        raise RuntimeError("no ffprobe")
    monkeypatch.setattr(gv.media, "probe", boom)
    gv._frames_by_index(tmp_path / "v.mkv", [3], tmp_path, "s")
    assert "in_color_matrix" not in _vf(seen)
