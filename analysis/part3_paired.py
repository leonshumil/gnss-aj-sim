"""Part 3 (p3_07): the pre-registered paired rule "a variant keeps detection" (report section A), and its statistics.

keeps_detection(dres, res, det_var, det_svd) -> dict, per scenario, from per-seed arrays paired on the same X:
  dres    = residual_jnr_db(variant) - residual_jnr_db(svd), dB
  res     = residual_jnr_db(variant), dB
  det_var, det_svd = per-seed detection (bool)
  1. mean(dres) <= 0.5 dB and the 95th percentile of dres <= 1.5 dB;
  2. res <= -16 dB on >= 95 % of the seeds;
  3. exact two-sided McNemar on the discordant detections: p > 0.05.
wilson_ci(k, n): Wilson 95 % interval of a rate. mcnemar_exact(b, c): exact two-sided McNemar p value.
"""
from math import comb, sqrt

import numpy as np

MEAN_DRES_MAX_DB = 0.5
P95_DRES_MAX_DB = 1.5
RES_MAX_DB = -16.0
RES_FRACTION_MIN = 0.95
MCNEMAR_ALPHA = 0.05


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test: p = min(1, 2 P(X <= min(b, c))), X ~ Bin(b + c, 1/2); 1 if b + c = 0."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def keeps_detection(dres, res, det_var, det_svd) -> dict:
    """Section A rule on one scenario. Returns every statistic, each condition and the verdict."""
    dres, res = np.asarray(dres, float), np.asarray(res, float)
    dv, ds = np.asarray(det_var, bool), np.asarray(det_svd, bool)
    assert dres.shape == res.shape == dv.shape == ds.shape and dres.ndim == 1, "paired per-seed arrays"
    n = dres.size
    b = int(np.sum(ds & ~dv))                    # svd detects, variant misses
    c = int(np.sum(dv & ~ds))                    # variant detects, svd misses
    p = mcnemar_exact(b, c)
    mean, p95 = float(np.mean(dres)), float(np.percentile(dres, 95))
    frac = float(np.mean(res <= RES_MAX_DB))
    c1 = mean <= MEAN_DRES_MAX_DB and p95 <= P95_DRES_MAX_DB
    c2 = frac >= RES_FRACTION_MIN
    c3 = p > MCNEMAR_ALPHA
    kv, ks = int(dv.sum()), int(ds.sum())
    return {"n": n, "mean_dres_db": mean, "p95_dres_db": p95, "median_res_db": float(np.median(res)),
            "frac_res_le_-16": frac, "discordant_svd_only": b, "discordant_variant_only": c, "mcnemar_p": p,
            "det_variant": kv / n, "det_variant_ci": wilson_ci(kv, n), "det_svd": ks / n, "det_svd_ci": wilson_ci(ks, n),
            "cond1_dres": bool(c1), "cond2_res": bool(c2), "cond3_mcnemar": bool(c3), "keeps": bool(c1 and c2 and c3)}
