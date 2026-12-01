"""janai-sd is the first model for SD cartoons enlarged x2, where vs-mlrt is installed; nothing else changes."""

import pytest

from vidimg import estimate, library, mlrt_install, recipe
from vidimg import pipeline_video as pv
from vidimg.probe.video import VideoProfile, _flags

OLD = ["esrgan-v3", "cugan", "general-v3"]


def _p(height=480, width=720, **kw):
    p = VideoProfile(path="x", width=width, height=height, fps=25.0, frames=750, duration=30.0, codec="h264",
                     bitrate_kbps=None, bits_per_pixel=None, interlaced_ratio=0.0, field_order="progressive",
                     blockiness=None, blur=None, **kw)
    p.flags = _flags(p)
    return p


def _names(cands):
    return [c[0].split(" ", 1)[1] for c in cands]


def _recipe(p, **rcp):
    blocks = library.load()[0]
    return pv.recipe_candidates(p, recipe.validate({"faces": "drawn", **rcp}, blocks)[0], blocks)


@pytest.mark.parametrize("height", [384, 480, 544, 576])
def test_first_for_sd_cartoons_at_x2_and_the_old_order_follows(sd_cartoon_engine, height):
    for rcp in ({}, {"scale": 2}):
        why, cands = _recipe(_p(height), **rcp)
        assert _names(cands) == ["janai-sd", *OLD] and "personal use" in why
        st = cands[0][1]()[0]
        assert (st.model, st.height, st.engine) == (mlrt_install.SD_CARTOON, height * 2, "mlrt")
    why, cands = pv.plan_candidates(_p(height), 2, "anime")
    assert _names(cands) == ["janai-sd", *OLD] and "personal use" in why


def test_other_sizes_and_real_footage_keep_their_order(sd_cartoon_engine):
    assert _names(_recipe(_p(720, 1280))[1]) == OLD                # 720p-class
    assert _names(_recipe(_p(1080, 1440))[1]) == OLD               # HD keeps its size
    assert _names(_recipe(_p(), scale=1)[1]) == OLD
    assert _names(_recipe(_p(), scale=4)[1]) == OLD
    assert _names(pv.plan_candidates(_p(), 4, "anime")[1]) == OLD
    assert "janai-sd" not in _names(pv.plan_candidates(_p(), 2, "real")[1])


def test_without_the_engine_nothing_changes(monkeypatch, sd_cartoon_engine):
    monkeypatch.setattr(mlrt_install, "available", lambda model=None: (False, "vs-mlrt missing"))
    assert _names(_recipe(_p())[1]) == OLD
    assert _names(pv.plan_candidates(_p(), 2, "anime")[1]) == OLD
    assert pv.model_guide(_p(), 2, "anime")["suggested"] == "esrgan-v3"


def test_a_named_model_still_decides(sd_cartoon_engine):
    assert _names(_recipe(_p(), models=["esrgan-v3"], model_strict=True)[1]) == ["esrgan-v3"]
    assert _names(_recipe(_p(), models=["cugan"])[1]) == ["cugan", "janai-sd", "esrgan-v3", "general-v3"]
    _, cands = pv.plan_candidates(_p(), 2, "anime", "cugan", strict=False)
    assert _names(cands) == ["cugan", "janai-sd", "esrgan-v3", "general-v3"]
    _, cands = pv.plan_candidates(_p(), 2, "anime", "janai-sd", strict=False)
    assert _names(cands) == ["janai-sd", *OLD]                     # once, and no other model on request


def test_guide_and_estimate_say_the_same(sd_cartoon_engine):
    g = pv.model_guide(_p(), None, "anime")
    assert g["suggested"] == "janai-sd" and any("non-commercial" in r for r in g["why"])
    assert pv.model_guide(_p(1080, 1440), None, "anime")["suggested"] == "esrgan-v3"
    assert pv.model_guide(_p(), None, "auto")["suggested_if_anime"] == "janai-sd"
    for height, scale, want in ((480, None, "janai-sd"), (480, 4, "esrgan-v3"), (1080, None, "esrgan-v3")):
        r = {"faces": "drawn", "models": [], "scale": scale}
        assert estimate.first_model(r, 1000, 720, height) == f"anime {want}"


def test_a_guide_pick_does_not_block_a_size_it_cannot_make():
    # the survey picks before anyone asks for x4; the pick is dropped, a person's insistence is refused
    d = {"content": "anime", "model": "janai-sd", "scale": 4}
    assert recipe.from_decision(d, [])["models"] == []
    assert recipe.validate(recipe.from_decision(d, []))[0]["scale"] == 4
    assert recipe.from_decision({**d, "scale": 2}, [])["models"] == ["janai-sd"]
    with pytest.raises(ValueError, match="not x4"):
        recipe.validate(recipe.from_decision({**d, "model_strict": True}, []))
