"""Import/export: save_sim / load_sim round trips in .npz and .mat."""
import io
from dataclasses import replace

import numpy as np
import pytest

from sim import Jammer, default_config, load_sim, save_sim, simulate

KEYS = ("X", "S", "XJ", "XG", "XW")


def grouped_config():
    """Default scenario plus a coherent pair, to round-trip group and every field type."""
    cfg = default_config()
    cfg.jammers += [Jammer(-10.0, 50.0, "narrow", 0.3e6, group=1), Jammer(50.0, 45.0, "narrow", 0.3e6, group=1)]
    return cfg


@pytest.mark.parametrize("fmt", ["npz", "mat"])
def test_round_trip(tmp_path, fmt):
    out = simulate(grouped_config())
    path = tmp_path / f"sim.{fmt}"
    save_sim(path, out)
    back = load_sim(path)
    for k in KEYS:
        assert back[k].dtype == np.complex128 and np.array_equal(back[k], out[k]), k
    m, b = out["meta"], back["meta"]
    assert np.array_equal(b["U_true"], m["U_true"]) and b["r_true"] == m["r_true"]
    assert b["code_delay"] == m["code_delay"]
    assert b["cfg"] == m["cfg"]
    assert np.array_equal(simulate(b["cfg"], return_parts=False)["X"], out["X"])  # file is reproducible


@pytest.mark.parametrize("fmt", ["npz", "mat"])
def test_x_only_and_file_object(fmt):
    X = simulate(default_config(), return_parts=False)["X"]
    buf = io.BytesIO()
    save_sim(buf, {"X": X}, fmt=fmt)
    buf.seek(0)
    back = load_sim(buf, fmt=fmt)
    assert np.array_equal(back["X"], X)
    assert back["XJ"] is None and back["meta"]["cfg"] is None and back["meta"]["code_delay"] == {}


@pytest.mark.parametrize("fmt", ["npz", "mat"])
def test_no_jammers_empty_subspace(tmp_path, fmt):
    out = simulate(replace(default_config(), jammers=[]))
    save_sim(tmp_path / f"s.{fmt}", out)
    back = load_sim(tmp_path / f"s.{fmt}")
    assert back["meta"]["r_true"] == 0 and back["meta"]["U_true"].shape == (out["X"].shape[0], 0)


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError, match="format"):
        save_sim(tmp_path / "x.csv", {"X": np.zeros((2, 2))})
    with pytest.raises(ValueError, match="no 'X'"):
        save_sim(tmp_path / "x.npz", {"S": np.zeros((2, 2))})
    np.savez(tmp_path / "y.npz", Y=np.zeros(3))
    with pytest.raises(ValueError, match="no variable 'X'"):
        load_sim(tmp_path / "y.npz")
    with pytest.raises(ValueError, match="not a .npz archive"):
        load_sim(io.BytesIO(b"not a zip"), fmt="npz")
