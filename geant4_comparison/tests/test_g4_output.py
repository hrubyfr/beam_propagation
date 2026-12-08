"""Event selection of the Geant4 reader, on a small hand-made ROOT file."""

import sys
from pathlib import Path

import numpy as np
import pytest
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g4_output import load_primaries_at_planes  # noqa: E402


def _write(path: Path, with_trigger: bool = True):
    # 3 events; event 1 does not trigger. Rows: (eventID, planeID, trackID, pz)
    rows = [(0, 0, 1, 1.), (0, 1, 1, 1.), (0, 1, 2, 1.),   # secondary: never selected
            (1, 0, 1, 1.), (1, 1, 1, -1.),                  # backward at plane 1: not selected
            (2, 0, 1, 1.), (2, 1, 1, 1.)]
    ev, pl, tr, pz = (np.array(c) for c in zip(*rows))
    n = len(rows)
    planes = {"eventID": ev.astype(np.int32), "planeID": pl.astype(np.int32),
              "planeZ": np.where(pl == 0, -100., 100.), "trackID": tr.astype(np.int32),
              "x": np.arange(n, dtype=float), "y": np.zeros(n), "px": np.zeros(n),
              "py": np.zeros(n), "pz": pz, "ekin": np.ones(n)}
    primaries = {"eventID": np.array([0, 1, 2], dtype=np.int32)}
    if with_trigger:
        primaries["triggerAll"] = np.array([1, 0, 1], dtype=np.int32)
    with uproot.recreate(path) as f:
        f["planes"] = planes
        f["primaries"] = primaries


def test_trigger_selection(tmp_path):
    path = tmp_path / "scan_proton_500MeVc.root"
    _write(path)
    every = load_primaries_at_planes(path, "all")
    assert every["n_events"] == every["n_selected"] == 3
    assert list(every["planes"][0]["x"]) == [0., 3., 5.]
    assert list(every["planes"][1]["x"]) == [1., 6.]

    trig = load_primaries_at_planes(path, "all_scints")
    assert trig["n_events"] == 3 and trig["n_selected"] == 2
    assert list(trig["planes"][0]["x"]) == [0., 5.]
    assert list(trig["planes"][1]["x"]) == [1., 6.]


def test_trigger_needs_branch(tmp_path):
    path = tmp_path / "scan_proton_500MeVc.root"
    _write(path, with_trigger=False)
    assert load_primaries_at_planes(path, "all")["n_selected"] == 3
    with pytest.raises(RuntimeError, match="triggerAll"):
        load_primaries_at_planes(path, "all_scints")
    with pytest.raises(ValueError):
        load_primaries_at_planes(path, "bogus")
