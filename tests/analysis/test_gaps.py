"""P1-04: rsvd accuracy, gap subcommand parsing, BBP angle helper."""
import numpy as np

from analysis.common import parse_args, rsvd, svals
from analysis.part1_gaps import bbp_angle, gap_scenarios


def test_rsvd_low_rank_exact():
    """Exactly rank-5 matrix: rSVD with p = 5 recovers s and span(U) to machine precision even at q = 0."""
    rng = np.random.default_rng(0)
    A = (rng.standard_normal((64, 5)) + 1j * rng.standard_normal((64, 5))) @ \
        (rng.standard_normal((5, 2000)) + 1j * rng.standard_normal((5, 2000)))
    U, s = rsvd(A, 5, 5, 0, np.random.default_rng(1))
    np.testing.assert_allclose(s, svals(A)[:5], rtol=1e-10)
    assert np.linalg.norm(A - U @ (U.conj().T @ A)) / np.linalg.norm(A) < 1e-12


def test_rsvd_power_iterations_help():
    """Noisy spectrum with a slow decay: error of s_k falls with q."""
    rng = np.random.default_rng(2)
    N, K = 64, 2000
    Q1, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    Q2, _ = np.linalg.qr(rng.standard_normal((K, N)) + 1j * rng.standard_normal((K, N)))
    s_true = np.r_[np.geomspace(10, 3, 6), np.ones(N - 6)]
    A = (Q1 * s_true) @ Q2.conj().T
    errs = [np.max(np.abs(rsvd(A, 6, 5, q, np.random.default_rng(3))[1] - s_true[:6]) / s_true[:6]) for q in (0, 1, 2)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-2


def test_gap_subcommand_and_scenarios():
    assert parse_args(["gap", "--quick"], commands=("gap",)).cmd == "gap"
    assert parse_args([], commands=("gap",)).cmd is None
    sc = gap_scenarios()
    assert set(sc) == {"narrow", "wide", "default", "wide_jnr30", "wide_jnr45", "wide_jnr60", "wide_jnr75"}
    assert 7.0 < bbp_angle(sc["wide"], 10)["bbp_angle_weakest_deg"] < 7.5
