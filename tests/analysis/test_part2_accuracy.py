"""p2_02: summary structure, determinism of the randomized methods, evd = svd (2 seeds, default only)."""
import numpy as np
import pytest

from analysis.common import run
from analysis.methods import find_U
from analysis.part2_accuracy import CELLS, compute, summarize
from sim import default_config


@pytest.fixture(scope="module")
def summary():
    return summarize(compute(2, names=("default",)))


def test_summary_keys_and_rates(summary):
    meth = summary["scenarios"]["default"]["methods"]
    assert set(meth) == {c[0] for c in CELLS} | {"U_true"}
    assert all(0.0 <= v["detection_rate"] <= 1.0 for v in meth.values())
    assert summary["scenarios"]["default"]["n_seeds"] == 2


@pytest.mark.parametrize("method", ["rsvd", "krylov"])
def test_deterministic(method):
    X = run(default_config(), 0)["X"]
    U1, _ = find_U(X, 11, method, p=10, q=2, seed=0)
    U2, _ = find_U(X, 11, method, p=10, q=2, seed=0)
    assert np.array_equal(U1, U2)


def test_evd_equals_svd(summary):
    """dRes(evd) < 0.01 dB on both seeds."""
    m = summary["scenarios"]["default"]["methods"]["evd"]
    assert abs(m["dres_db_max"]) < 0.01 and abs(m["dres_db_min"]) < 0.01
