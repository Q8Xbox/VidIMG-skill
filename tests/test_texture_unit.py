"""Texture between the lines: the flat-area measure and texture return, on synthetic images (no video, no GPU)."""

import shutil
import subprocess

import cv2
import numpy as np
import pytest

from vidimg import config, media, pipeline_video, texture
from vidimg.adapters import video2x


def _drawing(h=240, w=320, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """(textured source, the same with its texture wiped) at source size: flat shapes + painted texture + lines."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w), 140.0, np.float32)
    cv2.rectangle(base, (40, 40), (200, 180), 90, -1)
    cv2.circle(base, (240, 120), 50, 190, -1)
    lines = base.copy()
    cv2.rectangle(lines, (40, 40), (200, 180), 20, 2)
    cv2.circle(lines, (240, 120), 50, 20, 2)
    paint = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), 0.8)
    return np.clip(lines + paint, 0, 255).astype(np.uint8), lines.astype(np.uint8)


def _up(img: np.ndarray, k=2) -> np.ndarray:
    return cv2.resize(img, (img.shape[1] * k, img.shape[0] * k), interpolation=cv2.INTER_CUBIC)


def test_wiped_texture_reads_as_flat_and_kept_texture_does_not():
    src, wiped = _drawing()
    ref_flat, out_flat = texture.flat_shares(src, _up(wiped))
    assert out_flat - ref_flat > 0.5                        # "denoised to death"
    ref_flat, out_flat = texture.flat_shares(src, _up(src))
    assert abs(out_flat - ref_flat) < 0.02                  # a plain upscale changes nothing


def test_texture_return_brings_the_source_texture_back_between_the_lines():
    src, wiped = _drawing()
    ref, out = _up(src).astype(np.float32), _up(wiped).astype(np.float32)
    back = texture.return_texture(ref, out, 1.0)
    b8 = np.clip(back + 0.5, 0, 255).astype(np.uint8)
    r, wiped_flat = texture.flat_shares(src, out.astype(np.uint8))
    _, o = texture.flat_shares(src, b8)
    assert o - r < 0.5 * (wiped_flat - r)                   # more than half of the lost texture is back
    # the lines themselves are left as the model drew them
    lines = texture.edges(np.clip(ref, 0, 255).astype(np.uint8))
    core = cv2.erode(lines.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(back - out)[core].max() < 1.0             # under one level (the mask fades over 2 px)
    # nothing beyond the per-pixel limit, and strength 0 is the model output
    assert np.abs(back - out).max() <= texture.GIVE_MAX + 1e-3
    assert np.array_equal(texture.return_texture(ref, out, 0.0), out)


def test_the_models_own_detail_is_never_subtracted():
    src, _ = _drawing(seed=1)
    ref = _up(src).astype(np.float32)
    rng = np.random.default_rng(5)
    out = ref + cv2.GaussianBlur(rng.normal(0, 20, ref.shape).astype(np.float32), (0, 0), 1.0)   # MORE texture
    back = texture.return_texture(ref, out, 1.0)
    bo, bb = np.abs(texture.band(out)), np.abs(texture.band(back))
    assert np.mean(bb) >= 0.9 * np.mean(bo)


def test_sixteen_bit_scale_matches_eight_bit():
    src, wiped = _drawing(seed=2)
    ref, out = _up(src).astype(np.float32), _up(wiped).astype(np.float32)
    a = texture.return_texture(ref, out, 0.7)
    b = texture.return_texture(ref * 257, out * 257, 0.7, scale=257.0) / 257
    assert np.abs(a - b).max() < 0.05


def test_encoders_and_default():
    assert "lossless" in media.ENCODERS and "hevc10-grain" in media.ENCODERS
    assert "-tune" in media.ENCODERS["hevc10-grain"] and "grain" in media.ENCODERS["hevc10-grain"]
    assert media.CPU_FALLBACK["lossless"][media.CPU_FALLBACK["lossless"].index("-qp") + 1] == "0"
    assert "lossless" in video2x.ENCODER_TO_CODEC and "lossless" in video2x.NVENC_CODEC
    assert 0 <= config.TEXTURE_STRENGTH <= 1


# ----------------------------------------------------------------------------- colours stay as they are
FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and shutil.which("ffprobe")), reason="ffmpeg is not installed")
BT709 = {"color_space": "bt709", "color_range": "tv"}


def _clip(path, size, tagged=True):
    """A short coloured clip with known planes (Y 100, Cb 90, Cr 160); tagged BT.709 or with no tags at all."""
    says, tags = media.colour_args(BT709) if tagged else ("", [])
    w, h = size
    raw = (bytes([100]) * (w * h) + bytes([90]) * (w * h // 4) + bytes([160]) * (w * h // 4)) * 5
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "25",
                    "-i", "-", "-vf", f"{says}null", "-c:v", "ffv1", *tags, str(path)], input=raw, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


def _planes(path) -> list[float]:
    i = media.probe(path)
    b = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-pix_fmt", "yuv420p16le", "-f", "rawvideo", "-"],
                       stdout=subprocess.PIPE, check=True, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL).stdout
    n = i["width"] * i["height"]
    a = np.frombuffer(b, "<u2").reshape(-1, n * 3 // 2) / 256
    return [float(a[:, :n].mean()), float(a[:, n:n + n // 4].mean()), float(a[:, n + n // 4:].mean())]


@needs_ffmpeg
def test_texture_return_does_not_move_the_colours_of_a_bt709_result(tmp_path):
    base = _clip(tmp_path / "base.mkv", (320, 240))
    restored = _clip(tmp_path / "restored.mkv", (640, 480))
    r = texture.apply(base, restored, tmp_path / "out.mkv", 1.0, encoder="lossless")
    assert r.ok, r.error
    assert np.abs(np.subtract(_planes(tmp_path / "out.mkv"), _planes(restored))).max() < 0.3
    assert texture._probe_stream(tmp_path / "out.mkv")["color_space"] == "bt709"


@needs_ffmpeg
def test_a_cut_from_an_untagged_prepass_keeps_its_colours(tmp_path):
    nut = _clip(tmp_path / "pre.nut", (320, 240), tagged=False)
    media.write_colour_sidecar(nut, BT709)
    pipeline_video._cut(nut, 0.0, 1.0, tmp_path / "cut.mkv")
    assert np.abs(np.subtract(_planes(tmp_path / "cut.mkv"), _planes(nut))).max() < 0.3
    assert texture._probe_stream(tmp_path / "cut.mkv")["color_space"] == "bt709"
