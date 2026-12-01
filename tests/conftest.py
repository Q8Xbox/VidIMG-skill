"""The tests read the same on every machine: the usual order of cartoon models depends on whether vs-mlrt is
installed, so it counts as absent here. test_sd_cartoon_unit.py says what happens where it is there."""

import pytest

from vidimg import mlrt_install

real_sd_cartoon_first = mlrt_install.sd_cartoon_first


@pytest.fixture(autouse=True)
def no_vsmlrt_by_default(monkeypatch):
    monkeypatch.setattr(mlrt_install, "sd_cartoon_first", lambda height, scale: False)


@pytest.fixture
def sd_cartoon_engine(monkeypatch):
    """vs-mlrt is installed: the real rule, with the engine answering yes."""
    monkeypatch.setattr(mlrt_install, "sd_cartoon_first", real_sd_cartoon_first)
    monkeypatch.setattr(mlrt_install, "available", lambda model=None: (True, "ok"))
