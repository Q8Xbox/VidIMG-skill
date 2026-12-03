"""The alignment gate: output frame i must stay source frame i all through a video. A frame lost at a chunk join
shifted the rest of an episode by one and the other gates let it through. No FFmpeg: frames are made here."""

import numpy as np

from vidimg.guard import video as gv


def _video(n: int, seed: int = 3) -> dict[int, np.ndarray]:
    """Moving grey frames, each held for two frames like a drawn cartoon on twos (held frames must not confuse it)."""
    rng = np.random.default_rng(seed)
    w, h = gv.ALIGN_SIZE
    base = rng.uniform(0, 255, (n // 2 + 1, h, w)).astype(np.float32)
    return {i: base[i // 2] for i in range(n)}


def _restored(src: dict[int, np.ndarray], lost: int | None = None) -> dict[int, np.ndarray]:
    """The source with a little noise (a restoration); with `lost`, frame `lost` is missing and the rest moves up."""
    rng = np.random.default_rng(9)
    order = [i for i in sorted(src) if i != lost]
    return {k: np.clip(src[i] + rng.normal(0, 4, src[i].shape), 0, 255).astype(np.float32) for k, i in enumerate(order)}


def _gate(monkeypatch, src, dst, n, joins=None):
    frames = {"s": src, "d": dst}
    monkeypatch.setattr(gv, "_grey_frames", lambda p, spans: {i: frames[p][i] for a, b in spans for i in range(a, b)
                                                              if i in frames[p]})
    return gv.alignment_gate("s", "d", n, joins)


def test_a_faithful_result_is_aligned(monkeypatch):
    src = _video(3000)
    g = _gate(monkeypatch, src, _restored(src), 3000, joins=[1000, 2000])
    assert g.status == "pass" and g.value <= gv.ALIGN_MARGIN_DB


def test_a_frame_lost_at_a_late_join_fails(monkeypatch):
    src = _video(3000)
    dst = _restored(src, lost=2700)                      # past the last evenly spaced window
    g = _gate(monkeypatch, src, dst, 2999, joins=[1000, 2000, 2700])
    assert g.status == "fail" and "+1" in g.detail
    g = _gate(monkeypatch, src, dst, 2999)               # without join positions the end window still sees it
    assert g.status == "fail"


def test_a_repeated_frame_fails_the_other_way(monkeypatch):
    src = _video(3000)
    order = list(range(1500)) + [1499] + list(range(1500, 2999))
    dst = {k: src[i] for k, i in enumerate(order)}
    g = _gate(monkeypatch, src, dst, 2999, joins=[1500])
    assert g.status == "fail" and "-1" in g.detail


def test_windows_cover_both_sides_of_every_join_and_the_end():
    starts = gv.alignment_windows(30571, joins=[2973, 27090])
    w = gv.ALIGN_WINDOW
    assert {2973 - w, 2973, 27090 - w, 27090} <= set(starts)
    assert max(starts) == 30571 - w - 1 and all(s >= 1 for s in starts)
    assert gv.alignment_windows(40) == []                # too short to judge: no gate


def test_no_frames_decoded_gives_no_gate(monkeypatch):
    monkeypatch.setattr(gv, "_grey_frames", lambda p, spans: {})
    assert gv.alignment_gate("s", "d", 3000) is None
