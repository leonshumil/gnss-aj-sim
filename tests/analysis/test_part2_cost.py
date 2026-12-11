"""p2_04: theory flop counts, timing and memory harnesses."""
import numpy as np

from analysis.part2_cost import mem_call, theory_flops, theory_terms, time_call


def test_theory_scaling_in_N():
    # K >> N so the N^3 term of svd is negligible; N >> b (q+1) so krylov's N-free Rayleigh-Ritz terms are negligible.
    K, r = 10**7, 11
    assert abs(theory_flops("svd", 2 * 4096, K, r) / theory_flops("svd", 4096, K, r) - 4) < 0.05 * 4
    assert abs(theory_flops("krylov_q2", 2 * 4096, K, r) / theory_flops("krylov_q2", 4096, K, r) - 2) < 0.05 * 2
    # the N-proportional krylov terms scale by exactly 2 at any size
    a, b = theory_terms("krylov_q2", 128, 4000, r), theory_terms("krylov_q2", 256, 4000, r)
    for k in ("matvecs", "B", "qr_Nb", "gram_schmidt"):
        assert b[k] == 2 * a[k], k
    assert b["ritz_qr_BH"] == a["ritz_qr_BH"] and b["ritz_svd_R"] == a["ritz_svd_R"]


def test_time_harness():
    t = time_call(lambda: np.linalg.qr(np.ones((200, 50))), repeats=3)
    assert t["min"] > 0 and t["median"] >= t["min"] and len(t["all"]) == 3


def test_memory_harness_known_allocation():
    N, K = 128, 4000
    assert abs(mem_call(lambda: np.ones((N, K), np.complex128)) / (16 * N * K) - 1) < 0.05
