"""p3_01: krylov_ranked (rank + U from one block Krylov run)."""
import numpy as np
import pytest

from analysis.common import mp_edge, run, svals
from analysis.methods import find_U
from analysis.part1_rank_rule import db_margin, estimate_rank, gps_margin_db
from analysis.part2_stability import config_at
from analysis.part3_rank import fro2, krylov_ranked, krylov_ritz, noise_fixed_point, orth_loss
from sim import default_config


def synthetic(N, K, spikes, sigma=1.0, seed=0, flat=False):
    """X = A diag(s) B^H with an exactly known spectrum: the given spikes, then a bulk in sigma sqrt(K) [0.6, 1]
    (below the threshold (1 + margin) sqrt(sigma2 K) mp_edge, so the bulk never counts). flat=True: the whole
    bulk at sigma sqrt(K) (an invariant Krylov space: breakdown)."""
    rng = np.random.default_rng(seed)
    A = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))[0]
    B = np.linalg.qr(rng.standard_normal((K, N)) + 1j * rng.standard_normal((K, N)))[0]
    n = N - len(spikes)
    bulk = np.ones(n) if flat else np.sort(rng.uniform(0.6, 1.0, n))[::-1]
    s = np.concatenate([np.sort(spikes)[::-1], sigma * np.sqrt(K) * bulk])
    return (A * s) @ B.conj().T, s, A


@pytest.fixture(scope="module")
def seed0():
    cfg = default_config()
    return cfg, run(cfg, 0)["X"]


def test_fixed_point_on_known_spectrum():
    N, K, sigma = 64, 2000, 1.3
    spikes = sigma * np.sqrt(K) * np.array([100.0, 30.0, 10.0, 4.0, 2.5])     # all far above edge + 3.42 dB
    X, s, _ = synthetic(N, K, spikes, sigma)
    margin = db_margin(gps_margin_db())
    bulk_power = np.sum(s[5:] ** 2) / ((N - 5) * K)                          # the exact sigma2 at k = 5
    assert abs(fro2(X) / np.sum(s ** 2) - 1) < 1e-12
    # with the exact spectrum as theta: k = 5 and sigma2 = the bulk power exactly
    k, sigma2, its, conv = noise_fixed_point(s, fro2(X), N, K, margin)
    assert conv and k == 5 and abs(sigma2 / bulk_power - 1) < 1e-10 and its >= 2
    assert spikes[-1] > (1 + margin) * np.sqrt(bulk_power * K) * mp_edge(N / K) > s[5]
    # the same from the Krylov run (b (q + 1) = 48 <= 64): spikes converge, sigma2 to the bulk power
    r, U, info = krylov_ranked(X, b=16, q=2, p=10, check=True)
    assert r == 5 and not info["saturated"] and info["orth_loss"] < 1e-12
    assert abs(info["sigma2"] / bulk_power - 1) < 1e-6


def test_ritz_values_interlace(seed0):
    cfg, X = seed0
    theta = krylov_ritz(X, 32, 2, seed=0)[0]
    s = svals(X)
    assert np.all(np.diff(theta) <= 0)
    assert np.all(theta <= s[:len(theta)] * (1 + 1e-12))


def test_rank_and_U_match_seed0(seed0):
    cfg, X = seed0
    r, U, info = krylov_ranked(X, cfg_like=cfg)
    assert r == estimate_rank(X, cfg) and not info["saturated"]
    # U = the first r columns of Part 2 krylov half_qr with the same block (b = 32 -> r = b - p = 22), seed 0
    U2 = find_U(X, 22, "krylov", p=10, q=2, seed=0, half_qr=True)[0]
    assert np.abs(U - U2[:, :r]).max() < 1e-12


def test_saturation_doubles_b():
    N, K = 128, 4000
    spikes = np.sqrt(K) * np.geomspace(200.0, 4.0, 20)                       # 20 directions >= b - p = 6
    X, _, _ = synthetic(N, K, spikes)
    r, U, info = krylov_ranked(X, b=16, q=2, p=10, check=True)
    assert r == 20 and info["saturated"] and info["saturation_resolved"] and info["orth_loss"] < 1e-12
    assert [run_["b"] for run_ in info["runs"]] == [16, 32] and U.shape == (N, 20)


def test_dtype_kept_and_options_checked(seed0):
    cfg, X = seed0
    r, U, _ = krylov_ranked(X.astype(np.complex64), cfg_like=cfg)
    assert U.dtype == np.complex64 and U.shape[1] == r
    with pytest.raises(TypeError):
        krylov_ranked(X, margn_db=3.0)


def test_flat_bulk_breakdown_is_flagged():
    """Inherited from methods._krylov (frozen): an exactly flat bulk makes the Krylov space invariant after one block;
    the next blocks are normalized roundoff, Q is not orthonormal and Ritz values exceed sigma_1, so sum theta^2 can exceed
fro2: krylov_ranked raises instead of returning a rank near N."""
    N, K = 128, 4000
    X, s, _ = synthetic(N, K, np.sqrt(K) * np.array([200.0, 50.0, 10.0]), flat=True)
    theta, Q, _ = krylov_ritz(X, 16, 2, seed=0)
    assert orth_loss(Q) > 1e-3 and theta[0] > s[0] * (1 + 1e-9)
    with pytest.raises(FloatingPointError):
        krylov_ranked(X, b=16, q=2, p=10)


def test_cancelled_noise_power_raises():
    """complex64 at 80 dB: fro2 - sum theta^2 cancels (p3_01 side check: sigma2 < 0 on seed 1 -> rank 126 unguarded)."""
    cfg = config_at(80.0)
    X = run(cfg, 1)["X"].astype(np.complex64)
    with pytest.raises(FloatingPointError):
        krylov_ranked(X, seed=1, cfg_like=cfg)


def test_operator_input_matches_dense(seed0):
    """krylov_ranked on a linear operator (scipy LinearOperator: matmat / rmatmat, fro2 given) = on X itself."""
    from scipy.sparse.linalg import aslinearoperator
    cfg, X = seed0
    r, U, info = krylov_ranked(X, cfg_like=cfg)
    r_op, U_op, info_op = krylov_ranked(aslinearoperator(X), cfg_like=cfg, fro2_value=fro2(X))
    # sigma2 = fro2 - sum theta^2 amplifies the eps-level difference of the products by ~JNR (1e6): 1e-10 seen
    assert r_op == r and np.abs(U_op - U).max() < 1e-10 and abs(info_op["sigma2"] / info["sigma2"] - 1) < 1e-8
    with pytest.raises(TypeError):
        krylov_ranked(aslinearoperator(X), cfg_like=cfg)                    # no fro2
