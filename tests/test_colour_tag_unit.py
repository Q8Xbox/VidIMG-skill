"""The colour tag of a result whose size makes players read it with another matrix than the source, on made clips."""

import shutil
import subprocess

import pytest

from vidimg import media
from vidimg.guard import video as gv

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed")


X264 = ("-c:v", "libx264", "-qp", "4", "-bf", "0")
CODECS = {"h264": X264, "hevc": ("-c:v", "libx265", "-crf", "10", "-x265-params", "bframes=0:log-level=error"),
          "ffv1": ("-c:v", "ffv1", "-level", "3"), "prores": ("-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le")}


def _clip(path, w, h, *tags, matrix="bt601", codec=X264):
    """A saturated test picture, its samples made with `matrix`, with only the tags that are passed."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=1", "-vf",
                        f"scale={w}:{h}:flags=bicubic,format=rgb24,scale=out_color_matrix={matrix}:out_range=tv,"
                        "format=yuv420p,setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown:range=unknown",
                        *codec, *tags, str(path)],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    assert r.returncode == 0, r.stderr
    return path


def _gate(src, dst):
    return next((g for g in gv.verify_video(src, dst, drawn_faces=True).gates if g.name == "colour_tag"), None)


def _tag(path):
    return media.colour_space(path, media.probe(path))


def _planes(path):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


@needs_ffmpeg
def test_an_enlarged_result_gets_the_tag_its_source_is_read_with(tmp_path):
    src, dst = _clip(tmp_path / "s.mkv", 640, 480), _clip(tmp_path / "d.mkv", 1280, 960)
    assert _tag(src) is None and _tag(dst) is None
    before = _planes(dst)
    assert _gate(src, dst).status == "fail"                              # players would show other colours
    assert "bt470bg" in media.fix_colour_matrix(src, dst)
    assert _tag(dst) == "bt470bg" and _planes(dst) == before             # only the header changed
    assert _gate(src, dst) is None                                       # nothing left to guess
    assert media.fix_colour_matrix(src, dst) is None


@needs_ffmpeg
@pytest.mark.parametrize("name", list(CODECS))
def test_every_codec_the_anime_models_write_gets_the_tag_without_loss(tmp_path, name):
    src = _clip(tmp_path / "s.mkv", 640, 480)
    dst = _clip(tmp_path / ("d.mov" if name == "prores" else "d.mkv"), 1280, 960, codec=CODECS[name])
    before = _planes(dst)
    note = media.fix_colour_matrix(src, dst)
    assert note and "could not" not in note
    assert _tag(dst) in ("bt470bg", "smpte170m") and _planes(dst) == before


@needs_ffmpeg
def test_no_tag_is_invented_where_the_size_does_not_change_the_reading(tmp_path):
    src, dst = _clip(tmp_path / "s.mkv", 320, 240), _clip(tmp_path / "d.mkv", 640, 480)
    assert media.fix_colour_matrix(src, dst) is None and _tag(dst) is None
    assert _gate(src, dst) is None
    hd, uhd = _clip(tmp_path / "h.mkv", 960, 720, matrix="bt709"), _clip(tmp_path / "u.mkv", 1920, 1440, matrix="bt709")
    assert media.fix_colour_matrix(hd, uhd) is None and _gate(hd, uhd) is None


@needs_ffmpeg
def test_a_result_really_converted_to_bt709_passes_without_a_tag(tmp_path):
    src, dst = _clip(tmp_path / "s.mkv", 640, 480), _clip(tmp_path / "d.mkv", 1280, 960, matrix="bt709")
    assert _gate(src, dst).status == "pass"


@needs_ffmpeg
def test_the_sources_own_tag_is_carried_and_an_existing_one_is_left(tmp_path):
    src = _clip(tmp_path / "s.mkv", 640, 480, "-bsf:v", "h264_metadata=matrix_coefficients=6")
    dst = _clip(tmp_path / "d.mkv", 1280, 960)
    assert _tag(src) == "smpte170m"
    media.fix_colour_matrix(src, dst)
    assert _tag(dst) == "smpte170m"
    other = _clip(tmp_path / "o.mkv", 1280, 960, "-bsf:v", "h264_metadata=matrix_coefficients=1")
    assert media.fix_colour_matrix(src, other) is None and _tag(other) == "bt709"


@needs_ffmpeg
def test_the_gate_compares_the_readings_of_a_tagged_source(tmp_path):
    src = _clip(tmp_path / "s.mkv", 640, 480, "-bsf:v", "h264_metadata=matrix_coefficients=5")
    assert _gate(src, _clip(tmp_path / "d.mkv", 1280, 960)).status == "fail"
