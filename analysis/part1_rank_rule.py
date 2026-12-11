"""P1-03 blind rank rule: pick r (jammer directions to remove) from X alone, and what a wrong r costs.

Run from the repo root: python -m analysis.part1_rank_rule [gps15] [--seeds 20 | --quick] [--replot]
(gps15: GPS SNR -20 vs -15 dB margin check, merged into rank_rule_summary.json)
Part 2 imports estimate_rank(X, cfg_like) (margin from the assumed strongest GPS: gps_margin_db).

Singular values and the left basis U come from one QR-SVD per run (sim.truth.qr_svd: never forms X X^H; equals
svdvals to ~1e-16 and is ~8x faster at K = 20000). estimate_rank uses svdvals.
"""
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.common import (RESULTS, cache, gps_spikes, grade_all_r, mp_edge, parse_args, predicted_count,  # noqa: E402
                             predicted_sdb, predicted_spikes, run, savefig, sigma_hat, svals)
from sim import Jammer, default_config  # noqa: E402
from sim.provenance import stamp  # noqa: E402
from sim.sketch import COLORS  # noqa: E402
from sim.truth import qr_svd  # noqa: E402

RULES = ("mp_median", "mp_iter", "oracle_mp", "mdl", "max_gap")
DB_MARGINS = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
MARGIN_M20_DB = 2.0            # m for GPS SNR_max = -20 dB: bound 1.15 dB + ~0.85 dB buffer (highlighted in fig2)
GPS_SNR_MAX_DB = -15.0         # estimate_rank default: strongest GPS satellite assumed
BUFFER_DB = 0.5                # estimate_rank default: buffer over gps_bound_db at GPS_SNR_MAX_DB
K_GRID = (4000, 20000)
K_GPS = (4000, 100000)
D_RANGE = np.arange(-4, 13)
K_EXTRA = np.arange(1, 13)
JNRS = (30.0, 45.0, 60.0, 75.0)
BWS = (0.5e6, 1e6, 2e6)
GPS15_BASES = (4, 5, 10, 11, 14)  # grid base scenarios (mixed JNR / B) for the GPS SNR check
GPS15_SNRS = (-20.0, -15.0)
GPS15_MARGINS = (2.0, 3.0, 3.5, 4.0)
CAL_FACTOR = 10                # calibration seeds = 10 x --seeds (200 at the default)
CAL_SEED0 = 10_000             # calibration seeds do not reuse the grid's draws


# ---------- rules ----------

def db_margin(m_db: float) -> float:
    """Fractional margin on s for a threshold m dB above the edge."""
    return 10 ** (m_db / 20) - 1


def mp_count(s: np.ndarray, N: int, K: int, sigma: float, margin: float) -> int:
    """#{s > (1 + margin) sigma sqrt(K) (1 + sqrt(beta))}."""
    return int(np.sum(s > (1 + margin) * sigma * np.sqrt(K) * mp_edge(N / K)))


def rule_mp_median(s, N, K, margin):
    return mp_count(s, N, K, sigma_hat(s, N, K, 0), margin)


def rule_mp_iter(s, N, K, margin):
    """Re-estimate sigma_hat with the current r until r stops changing (<= 5 iterations)."""
    r = rule_mp_median(s, N, K, margin)
    for _ in range(5):
        r_new = mp_count(s, N, K, sigma_hat(s, N, K, min(r, N // 2)), margin)
        if r_new == r:
            break
        r = r_new
    return r


def rule_oracle_mp(s, N, K, margin, sigma=1.0):
    return mp_count(s, N, K, sigma, margin)


def rule_mdl(s, N, K, margin=None):
    """Wax-Kailath MDL on lambda = s^2/K (assumes independent snapshots; the Hankel columns of X overlap)."""
    lam = s ** 2 / K
    k = np.arange(N)
    log_lam = np.log(lam)
    tail_log = np.cumsum(log_lam[::-1])[::-1] / (N - k)          # mean log of lam[k:]
    tail_mean = np.cumsum(lam[::-1])[::-1] / (N - k)
    mdl = -K * (N - k) * (tail_log - np.log(tail_mean)) + 0.5 * k * (2 * N - k) * np.log(K)
    return int(np.argmin(mdl))


def rule_max_gap(s, N, K, margin=None):
    """r = argmax_k log(s_k / s_{k+1}) over k = 1 .. N/2 - 1 (1-based)."""
    return int(np.argmax(np.log(s[:N // 2 - 1] / s[1:N // 2]))) + 1


RULE_FN = {"mp_median": rule_mp_median, "mp_iter": rule_mp_iter, "oracle_mp": rule_oracle_mp,
           "mdl": rule_mdl, "max_gap": rule_max_gap}


def gps_bound_db(cfg) -> float:
    """Upper bound, at any K, on how far the strongest GPS spike sits above the MP edge: 10 log10(1 + ell_max).

    The expected spike is (1 + ell)(1 + beta/ell) against the edge (1 + sqrt(beta))^2, and for a visible spike
    (ell > sqrt(beta)) beta/ell <= sqrt(beta), so the ratio is <= 1 + ell; it tends to 1 + ell as K -> inf.
    """
    return float(10 * np.log10(1 + max(gps_spikes(cfg), default=0.0)))


def gps_margin_db(cfg_like=None, gps_snr_max_db: float = GPS_SNR_MAX_DB, buffer_db: float = BUFFER_DB) -> float:
    """Threshold above the MP edge that no GPS satellite up to gps_snr_max_db can cross, at any K:
    gps_bound_db of cfg_like (M, L, fs, front end, GPS Doppler) with its satellites at gps_snr_max_db, + buffer.
    Default cfg: 2.92 + 0.5 = 3.42 dB (3.09 + 0.5 = 3.59 dB with a 2 MHz front end)."""
    cfg = default_config() if cfg_like is None else cfg_like
    sats = cfg.gps or default_config().gps
    return gps_bound_db(replace(cfg, gps=[replace(g, snr_db=gps_snr_max_db) for g in sats])) + buffer_db


def estimate_rank(X: np.ndarray, cfg_like=None, gps_snr_max_db: float = GPS_SNR_MAX_DB, buffer_db: float = BUFFER_DB,
                  margin_db: float | None = None, s: np.ndarray | None = None) -> int:
    """Number of jammer directions to remove, from X alone: mp_iter with a threshold m dB above the MP edge.

    m = gps_margin_db(cfg_like, gps_snr_max_db, buffer_db) unless margin_db is given. cfg_like supplies the array
    and receiver (M, L, fs, frontend_bw_hz, GPS Doppler); None means default_config(). Its GPS SNR is ignored:
    the margin assumes the strongest satellite at gps_snr_max_db. Default -> m = 3.42 dB.

    Why: a GPS satellite is a weak spike, ell_max = M SNR eig_max(R_gps), and it sits at most 10 log10(1 + ell_max)
    above the edge at any K (gps_bound_db): 1.15 dB at -20 dB, 2.92 dB at -15 dB (3.09 dB with a 2 MHz front
    end). A margin below that bound counts the satellite as a jammer once K is large (P1-03 gps15: m = 2 at
    -15 dB, K = 20000 counts it in 100% of jammer-off runs). The price of a higher margin is more undercounts of
    weak jammer components near the r_true floor (ell ~ 1, ~1.7 dB above the edge at K = 4000): P1-03 grid at
    m = 3 dB: 7% under, detection 0.948 vs 0.950 with r_true. For GPS known to be <= -20 dB, margin_db = 2.
    """
    N, K = X.shape
    if cfg_like is not None:
        assert cfg_like.M * cfg_like.L == N, f"cfg_like has N = {cfg_like.M * cfg_like.L}, X has {N} rows"
    m = gps_margin_db(cfg_like, gps_snr_max_db, buffer_db) if margin_db is None else margin_db
    return rule_mp_iter(svals(X) if s is None else s, N, K, db_margin(m))


# ---------- scenarios ----------

def grid_scenarios() -> list[tuple[str, object]]:
    """~30 scenarios: every (narrow 0..3, wide 0..2) pair plus 3 random ones, each at K in K_GRID.

    Per scenario (fixed by its scenario seed): JNR from JNRS, B from BWS, offsets inside (-fs/2, fs/2), angles in
    [-70, 70] deg at least 5 deg apart from each other and from the GPS satellite.
    """
    base = default_config()
    rng0 = np.random.default_rng(7)
    combos = [(n, w) for n in range(4) for w in range(3)]
    combos += [(int(rng0.integers(1, 4)), int(rng0.integers(1, 3))) for _ in range(3)]
    out = []
    for i, (nn, nw) in enumerate(combos):
        rng = np.random.default_rng(100 + i)
        taken = [g.angle_deg for g in base.gps]
        angles = []
        while len(angles) < nn + nw:
            a = round(float(rng.uniform(-70, 70)), 1)
            if all(abs(a - b) >= 5 for b in taken):
                taken.append(a)
                angles.append(a)
        jams = [Jammer(angles[j], float(rng.choice(JNRS)), "narrow", offset_hz=round(float(rng.uniform(-1.5e6, 1.5e6))))
                for j in range(nn)]
        for j in range(nw):
            bw = float(rng.choice(BWS))
            lim = 1.9e6 - bw / 2
            jams.append(Jammer(angles[nn + j], float(rng.choice(JNRS)), "wide",
                               offset_hz=round(float(rng.uniform(-lim, lim))), bw_hz=bw))
        for K in K_GRID:
            out.append((f"s{i:02d}_n{nn}w{nw}_K{K}", replace(base, jammers=jams, K=K)))
    return out


def safe_window(cfg) -> dict:
    """[GPS top spike, weakest visible jammer spike] in dB above the MP edge, from predicted_spikes."""
    beta = cfg.M * cfg.L / cfg.K
    edge_db = 20 * np.log10(mp_edge(beta))
    jam = np.array(predicted_spikes(cfg, include_gps=False))
    gps = np.array(gps_spikes(cfg))
    jam_vis = jam[jam > np.sqrt(beta)]
    jam_one = jam[jam >= 1.0]
    gps_top = float(predicted_sdb(gps[0], beta) - edge_db) if len(gps) and gps[0] > np.sqrt(beta) else None
    jam_low = float(predicted_sdb(jam_vis[-1], beta) - edge_db) if len(jam_vis) else None
    jam_low1 = float(predicted_sdb(jam_one[-1], beta) - edge_db) if len(jam_one) else None
    closed = gps_top is not None and jam_low is not None and jam_low <= gps_top
    closed1 = gps_top is not None and jam_low1 is not None and jam_low1 <= gps_top
    return {"gps_top_db": gps_top, "jammer_low_db": jam_low, "closed": bool(closed),
            "jammer_low_ell_ge_1_db": jam_low1, "closed_ell_ge_1": bool(closed1),
            "predicted_jammer_count": int(len(jam_vis)), "predicted_jammer_count_ell_ge_1": int(len(jam_one)),
            "predicted_gps_count": predicted_count(gps, beta)}


# ---------- compute ----------

def _gps_dirs(out: dict, g: int) -> np.ndarray:
    """Top-g left singular vectors of the noise-free GPS part XG of this run (the true GPS directions)."""
    return qr_svd(out["XG"])[0][:, :g]


def compute_calibration(n_cal: int) -> dict:
    """Jammer-off runs at each grid K: noise only and GPS on. Singular values, plus (GPS on) the cos^2 of the top
    SVD vectors of X with the matching true GPS directions and their capture by the top-3 GPS subspace."""
    data = {}
    base = default_config()
    for K in K_GRID:
        for tag, cfg in (("noise", replace(base, jammers=[], gps=[], K=K)), ("gps", replace(base, jammers=[], K=K))):
            S, cos2, cap = [], [], []
            for seed in range(CAL_SEED0, CAL_SEED0 + n_cal):
                out = run(cfg, seed)
                U, s = qr_svd(out["X"])
                S.append(s)
                if tag == "gps":
                    G = _gps_dirs(out, 3)
                    cos2.append(np.abs(np.sum(U[:, :3].conj() * G, axis=0)) ** 2)
                    cap.append(np.sum(np.abs(G.conj().T @ U[:, :3]) ** 2, axis=0))
            data[f"s_{tag}_K{K}"] = np.array(S)
            if tag == "gps":
                data[f"cos2_K{K}"], data[f"capture_K{K}"] = np.array(cos2), np.array(cap)
    return data


def compute_gps_check(n_seeds: int) -> dict:
    """No jammers, GPS on, K in K_GPS: singular values and grades for r = 0..3 (top SVD directions of X)."""
    data = {}
    base = default_config()
    for K in K_GPS:
        cfg = replace(base, jammers=[], K=K)
        S, loss, det = [], [], []
        for seed in range(n_seeds):
            out = run(cfg, seed)
            U, s = qr_svd(out["X"])
            gr = grade_all_r(out, U)
            S.append(s)
            loss.append(gr["gps_loss_db"][:4])
            det.append(gr["detected"][:4])
        data[f"s_K{K}"], data[f"gps_loss_K{K}"], data[f"detected_K{K}"] = map(np.array, (S, loss, det))
    return data


def compute_grid(n_seeds: int) -> dict:
    """Per grid run: scenario index, seed, r_true, singular values, grades for every r, and the overlap of the
    (r_true + k)-th SVD direction with the true GPS subspace (k = 1..12)."""
    rows = {k: [] for k in ("scen", "seed", "r_true", "s", "residual_db", "gps_loss_db", "detected", "peak_ratio",
                            "gps_overlap")}
    for i, (_, cfg) in enumerate(grid_scenarios()):
        g = max(1, predicted_count(gps_spikes(cfg), cfg.M * cfg.L / cfg.K))
        for seed in range(n_seeds):
            out = run(cfg, seed)
            U, s = qr_svd(out["X"])
            gr = grade_all_r(out, U)
            r = int(out["meta"]["r_true"])
            G = _gps_dirs(out, g)
            idx = r + K_EXTRA - 1
            ov = np.full(len(K_EXTRA), np.nan)
            ok = idx < U.shape[1]
            ov[ok] = np.sum(np.abs(G.conj().T @ U[:, idx[ok]]) ** 2, axis=0)
            for k, v in (("scen", i), ("seed", seed), ("r_true", r), ("s", s), ("gps_overlap", ov), *gr.items()):
                rows[k].append(v)
        print(f"  grid {i + 1}/{len(grid_scenarios())}", flush=True)
    return {k: np.array(v) for k, v in rows.items()}


def gps15_scenarios() -> list[tuple[str, object]]:
    """GPS SNR check: jammer-off, default and 5 grid scenarios, each at K in K_GRID (GPS SNR set per run)."""
    base = default_config()
    grid = dict(grid_scenarios())
    out = []
    for K in K_GRID:
        out.append((f"gps_only_K{K}", replace(base, jammers=[], K=K)))
        out.append((f"default_K{K}", replace(base, K=K)))
        for i in GPS15_BASES:
            name = next(n for n in grid if n.startswith(f"s{i:02d}_") and n.endswith(f"_K{K}"))
            out.append((name, grid[name]))
    return out


def compute_gps15(n_seeds: int) -> dict:
    """Per run (scenario x GPS SNR x seed): r_true, singular values and grades for every r."""
    rows = {k: [] for k in ("scen", "snr", "seed", "r_true", "s", "residual_db", "gps_loss_db", "detected")}
    for i, (_, cfg) in enumerate(gps15_scenarios()):
        for snr in GPS15_SNRS:
            c = replace(cfg, gps=[replace(g, snr_db=snr) for g in cfg.gps])
            for seed in range(n_seeds):
                out = run(c, seed)
                U, s = qr_svd(out["X"])
                gr = grade_all_r(out, U)
                for k, v in (("scen", i), ("snr", snr), ("seed", seed), ("r_true", int(out["meta"]["r_true"])),
                             ("s", s), ("residual_db", gr["residual_db"]), ("gps_loss_db", gr["gps_loss_db"]),
                             ("detected", gr["detected"])):
                    rows[k].append(v)
        print(f"  gps15 {i + 1}/{len(gps15_scenarios())}", flush=True)
    return {k: np.array(v) for k, v in rows.items()}


def summarize_gps15(d: dict) -> dict:
    """Per GPS SNR and K: P(under/exact/over), detection rate, residual and GPS loss for each margin and r_true,
    jammer-off false counts, and the GPS bound; then which margins work for both SNRs."""
    scen = gps15_scenarios()
    names = np.array([scen[i][0] for i in d["scen"]])
    Ks = np.array([scen[i][1].K for i in d["scen"]])
    N = d["s"].shape[1]
    r_by_m = {m: np.array([rule_mp_iter(s, N, int(K), db_margin(m)) for s, K in zip(d["s"], Ks)])
              for m in GPS15_MARGINS}
    out = {"scenarios": [n for n, _ in scen], "margins_db": list(GPS15_MARGINS), "snr_db": list(GPS15_SNRS),
           "n_seeds": int(np.max(d["seed"]) + 1), "by_snr": {}}
    base = default_config()
    for snr in GPS15_SNRS:
        cfg = replace(base, gps=[replace(g, snr_db=snr) for g in base.gps])
        res = {"gps_bound_db": round(gps_bound_db(cfg), 3)}
        for K in K_GRID:
            jam = (d["snr"] == snr) & (Ks == K) & ~np.char.startswith(names, "gps_only")
            off = (d["snr"] == snr) & (Ks == K) & np.char.startswith(names, "gps_only")
            row = {"gps_top_db_over_edge": round(safe_window(replace(cfg, K=K))["gps_top_db"], 3)}
            for label, r in [*((f"m{m:g}", r_by_m[m]) for m in GPS15_MARGINS), ("r_true", d["r_true"])]:
                st = rule_stats(d, r, jam)
                st["jammer_off_false_count_rate"] = float(np.mean(r[off] > 0))
                st["jammer_off_detection_rate"] = float(np.mean(at_rank(d, "detected", r)[off]))
                st["mean_residual_db"] = float(np.nanmean(at_rank(d, "residual_db", r)[jam]))
                row[label] = st
            res[f"K{K}"] = row
        out["by_snr"][f"{snr:g}"] = res
    ref = {K: out["by_snr"][f"{GPS15_SNRS[0]:g}"][f"K{K}"]["r_true"]["detection_rate"] for K in K_GRID}
    works = []
    for m in GPS15_MARGINS:
        ok = all(out["by_snr"][f"{snr:g}"][f"K{K}"][f"m{m:g}"]["detection_rate"] >=
                 out["by_snr"][f"{snr:g}"][f"K{K}"]["r_true"]["detection_rate"] - 0.02
                 and out["by_snr"][f"{snr:g}"][f"K{K}"][f"m{m:g}"]["jammer_off_false_count_rate"] <= 0.01
                 for snr in GPS15_SNRS for K in K_GRID)
        if ok:
            works.append(m)
    out["criterion"] = ("margin works if, for every GPS SNR and K: detection rate >= r_true's - 0.02 and "
                        "<= 1% false counts with jammers off")
    out["margins_that_work_for_all"] = works
    b15 = out["by_snr"][f"{GPS15_SNRS[1]:g}"]
    m2 = b15[f"K{K_GRID[1]}"]["m2"]
    cost = {f"m{m:g}": round(b15[f"K{K_GRID[0]}"][f"m{m:g}"]["mean_residual_db"]
                             - b15[f"K{K_GRID[0]}"]["r_true"]["mean_residual_db"], 2) for m in GPS15_MARGINS}
    bound15 = b15["gps_bound_db"]
    drop = max(out["by_snr"][f"{snr:g}"][f"K{K}"]["r_true"]["detection_rate"]
               - out["by_snr"][f"{snr:g}"][f"K{K}"][f"m{m:g}"]["detection_rate"]
               for snr in GPS15_SNRS for K in K_GRID for m in works) if works else None
    out["answer"] = (
        f"No margin below the GPS bound works: at GPS {GPS15_SNRS[1]:g} dB the bound is {bound15:.2f} dB, and m = 2 "
        f"counts the satellite in {m2['jammer_off_false_count_rate']:.0%} of jammer-off runs at K = {K_GRID[1]} "
        f"(GPS loss {m2['mean_gps_loss_db']:.2f} dB with jammers). Margins {works} work for both SNRs here, "
        f"because they exceed that bound. So the margin is set by the strongest GPS assumed: "
        f"m = gps_bound_db(SNR_max) + buffer. The price is more undercounts of weak jammer components "
        f"(residual vs r_true at K = {K_GRID[0]}: {cost} dB); detection is at most {drop:.3f} below r_true's. "
        f"m = 3 dB sits only {3 - bound15:.2f} dB above the -15 dB bound (the K -> inf limit), and below it with a "
        f"2 MHz front end (3.09 dB), so ~3.5 dB is the safer single choice if SNR_max = -15 dB.")
    out["r_true_detection_reference_snr_minus20"] = {f"K{K}": v for K, v in ref.items()}
    return out


def run_gps15(args) -> None:
    """Subcommand gps15: compute (or load) the GPS SNR check and merge it into rank_rule_summary.json."""
    d = cache("rank_gps15", lambda: compute_gps15(args.seeds), args.replot)
    path = RESULTS / "rank_rule_summary.json"
    summary = json.loads(path.read_text())
    summary["gps_snr_check"] = summarize_gps15(d)
    summary["gps_snr_check"]["provenance"] = stamp()
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(path)


# ---------- summarize ----------

def calibrate(cal: dict) -> dict:
    """Smallest margin with <= 1% of jammer-off runs counting anything (rule 1 statistic s_1 / threshold)."""
    res = {}
    for K in K_GRID:
        N = cal[f"s_noise_K{K}"].shape[1]
        res[K] = {}
        for tag in ("noise", "gps"):
            S = cal[f"s_{tag}_K{K}"]
            t = np.array([s[0] / (sigma_hat(s, N, K, 0) * np.sqrt(K) * mp_edge(N / K)) for s in S])
            m = max(float(np.quantile(t, 0.99, method="inverted_cdf")) - 1, 0.0)
            res[K][tag] = {"margin": m, "margin_db": float(20 * np.log10(1 + m)), "n_runs": int(len(S)),
                           "false_rate_at_margin": float(np.mean(t > 1 + m)), "false_rate_margin0": float(np.mean(t > 1))}
    return res


def r_hats(grid: dict, margins: dict) -> dict:
    """Rank chosen by every rule (and every mp_db_margin m) for every grid run."""
    scen = grid_scenarios()
    out = {name: [] for name in RULES}
    out.update({f"mp_db_margin_{m:g}": [] for m in DB_MARGINS})
    for i, s in zip(grid["scen"], grid["s"]):
        cfg = scen[i][1]
        N, K = cfg.M * cfg.L, cfg.K
        for name in RULES:
            out[name].append(RULE_FN[name](s, N, K, margins[K]["gps"]["margin"]))
        for m in DB_MARGINS:
            out[f"mp_db_margin_{m:g}"].append(rule_mp_iter(s, N, K, db_margin(m)))
    return {k: np.array(v) for k, v in out.items()}


def at_rank(grid: dict, key: str, r: np.ndarray) -> np.ndarray:
    """grid[key][run, r[run]] with NaN where r is outside 0..N."""
    A = grid[key].astype(float)
    ok = (r >= 0) & (r < A.shape[1])
    v = np.full(len(r), np.nan)
    v[ok] = A[np.flatnonzero(ok), r[ok]]
    return v


def rule_stats(grid: dict, r: np.ndarray, mask: np.ndarray) -> dict:
    """P(under/exact/over), detection rate, mean gps_loss_db, median residual_jnr_db (runs with jammers)."""
    err = r[mask] - grid["r_true"][mask]
    det = at_rank(grid, "detected", r)[mask]
    res = at_rank(grid, "residual_db", r)[mask]
    return {"p_under": float(np.mean(err < 0)), "p_exact": float(np.mean(err == 0)), "p_over": float(np.mean(err > 0)),
            "detection_rate": float(np.mean(det)), "mean_gps_loss_db": float(np.nanmean(at_rank(grid, "gps_loss_db", r)[mask])),
            "median_residual_db": float(np.nanmedian(res)) if np.any(~np.isnan(res)) else None,
            "n_runs": int(mask.sum())}


def margin_derivation() -> dict:
    """Physics behind MARGIN_M20_DB: GPS bound per GPS SNR / front end, and predicted GPS top above the edge."""
    base = default_config()
    out = {"rule": "m_db = gps_bound_db + buffer; gps_bound_db = 10 log10(1 + ell_gps_max), ell_gps_max from gps_spikes",
           "m_db": MARGIN_M20_DB, "cases": []}
    for snr in (-20.0, -15.0):
        for fe in (None, 2e6):
            cfg = replace(base, gps=[replace(g, snr_db=snr) for g in base.gps], frontend_bw_hz=fe)
            bound = gps_bound_db(cfg)
            out["cases"].append({
                "gps_snr_db": snr, "frontend_bw_hz": fe, "ell_gps_max": round(float(max(gps_spikes(cfg))), 3),
                "gps_bound_db": round(bound, 3), "buffer_db": round(MARGIN_M20_DB - bound, 3),
                "gps_top_db_over_edge": {f"K{K}": round(safe_window(replace(cfg, K=K))["gps_top_db"], 3)
                                         for K in (4000, 20000, 100000)},
                "m_db_suffices": bool(bound < MARGIN_M20_DB)})
    return out


def summarize(cal: dict, gpsc: dict, grid: dict) -> dict:
    margins = calibrate(cal)
    scen = grid_scenarios()
    Ks = np.array([scen[i][1].K for i in grid["scen"]])
    rh = r_hats(grid, margins)
    masks = {"all": np.ones(len(Ks), bool), **{f"K{K}": Ks == K for K in K_GRID}}
    rules = {}
    for name in (*RULES, *[f"mp_db_margin_{m:g}" for m in DB_MARGINS]):
        rules[name] = {mk: rule_stats(grid, rh[name], m) for mk, m in masks.items()}
    rules["r_true (reference)"] = {mk: rule_stats(grid, grid["r_true"], m) for mk, m in masks.items()}

    # Step B: GPS check
    base = default_config()
    gps_check = {}
    for K in K_GPS:
        N = base.M * base.L
        cfg = replace(base, jammers=[], K=K)
        Kcal = K if K in margins else max(K_GRID)
        S = gpsc[f"s_K{K}"]
        beta = N / K
        gps_check[f"K{K}"] = {
            "count_rule1_margin0": [int(rule_mp_median(s, N, K, 0.0)) for s in S],
            "count_rule1_calibrated": [int(rule_mp_median(s, N, K, margins[Kcal]["gps"]["margin"])) for s in S],
            "calibrated_margin_from_K": int(Kcal),
            "count_mp_db_margin": {f"{m:g}": float(np.mean([rule_mp_iter(s, N, K, db_margin(m)) for s in S]))
                                   for m in DB_MARGINS},
            "predicted_gps_db_over_edge": [round(float(x), 3) for x in
                                           predicted_sdb(np.array(gps_spikes(cfg)[:5]), beta) - 20 * np.log10(mp_edge(beta))],
            "gps_loss_db_mean_r0_3": [float(x) for x in gpsc[f"gps_loss_K{K}"].mean(axis=0)],
            "detection_rate_r0_3": [float(x) for x in gpsc[f"detected_K{K}"].mean(axis=0)],
            "n_seeds": int(len(S)),
        }

    # Step D: cost vs d, GPS overlap vs k
    cost = {}
    for mk, m in masks.items():
        c = {"d": D_RANGE.tolist()}
        for key in ("residual_db", "gps_loss_db"):
            V = np.array([at_rank(grid, key, grid["r_true"] + d) for d in D_RANGE])[:, m]
            with np.errstate(invalid="ignore"):
                c[f"{key}_mean"] = [None if np.all(np.isnan(v)) else float(np.nanmean(v)) for v in V]
        c["detection_rate"] = [float(np.nanmean(at_rank(grid, "detected", grid["r_true"] + d)[m])) for d in D_RANGE]
        ov = grid["gps_overlap"][m]
        c["gps_overlap_k"] = K_EXTRA.tolist()
        c["gps_overlap_mean"] = [float(x) for x in np.nanmean(ov, axis=0)]
        cost[mk] = c
    noise_ref = {f"K{K}": max(1, predicted_count(gps_spikes(replace(base, K=K)), base.M * base.L / K)) / (base.M * base.L)
                 for K in K_GRID}

    # BBP cos^2 for the GPS spikes (jammer off)
    bbp = {}
    for K in K_GRID:
        beta = base.M * base.L / K
        ell = np.array(gps_spikes(base)[:3])
        bbp[f"K{K}"] = {"ell": [round(float(x), 3) for x in ell],
                        "cos2_predicted": [round(float(x), 3) for x in (1 - beta / ell ** 2) / (1 + beta / ell)],
                        "cos2_measured_mean": [round(float(x), 3) for x in cal[f"cos2_K{K}"].mean(axis=0)],
                        "capture_by_gps_top3_mean": [round(float(x), 3) for x in cal[f"capture_K{K}"].mean(axis=0)]}

    windows = {name: safe_window(cfg) for name, cfg in scen}
    return {
        "margins": {f"K{K}": v for K, v in margins.items()},
        "rules": rules,
        "gps_check": gps_check,
        "cost": cost,
        "gps_overlap_noise_reference": noise_ref,
        "bbp_gps": bbp,
        "safe_windows": windows,
        "safe_windows_closed": [k for k, v in windows.items() if v["closed"]],
        "safe_windows_closed_ell_ge_1": [k for k, v in windows.items() if v["closed_ell_ge_1"]],
        "scenarios": {name: {"K": cfg.K, "jammers": [vars(j) for j in cfg.jammers]} for name, cfg in scen},
        "recommended": {"rule": "mp_db_margin via estimate_rank",
                        "margin": "gps_margin_db = gps_bound_db(cfg at GPS SNR_max) + buffer",
                        "gps_snr_max_db": GPS_SNR_MAX_DB, "buffer_db": BUFFER_DB,
                        "m_db_default": round(gps_margin_db(), 3),
                        "m_db_default_frontend_2mhz": round(gps_margin_db(replace(default_config(), frontend_bw_hz=2e6)), 3),
                        "m_db_if_gps_max_minus20": MARGIN_M20_DB},
        "margin_derivation": margin_derivation(),
        "notes": [
            "Exact vs r_true is partly by construction: r_true counts jammer components with ell > 1 (singular "
            "value of XJ above one noise direction, floor_db = 0), i.e. at >= ~1.7 dB above the MP edge at K = 4000 "
            "(~2.4 dB at K = 20000). A rule thresholding near that level agrees with r_true almost by definition, "
            "and the MP rules' 'over' counts are mostly jammer components with sqrt(beta) < ell < 1 that cost "
            "nothing. The primary metric is the detection rate (then residual JNR and GPS loss).",
            "Singular values and U for the experiments come from sim.truth.qr_svd (no X X^H; equal to svdvals to "
            "~1e-16); estimate_rank uses svdvals.",
        ],
        "n_seeds_grid": int(np.max(grid["seed"]) + 1),
    }


# ---------- figures ----------

def _style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _per_scenario_band(values: np.ndarray, scen: np.ndarray) -> tuple[float, float]:
    """10-90% band over scenarios of the per-scenario mean."""
    per = [np.mean(v) for i in np.unique(scen) if len(v := values[scen == i][~np.isnan(values[scen == i])])]
    return tuple(np.percentile(per, [10, 90])) if per else (np.nan, np.nan)


def plot_rules(grid: dict, summary: dict) -> list[Path]:
    margins = {int(k[1:]): v for k, v in summary["margins"].items()}
    rh = r_hats(grid, margins)
    best = f"mp_db_margin_{MARGIN_M20_DB:g}"
    names = [*RULES, best]
    fig = plt.figure(figsize=(14, 6.4))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.15, 1.6], hspace=0.55, wspace=0.35)
    bins = np.arange(-6.5, 14.5)
    for n, name in enumerate(names):
        ax = fig.add_subplot(gs[n // 3, n % 3])
        err = np.clip(rh[name] - grid["r_true"], -6, 13)
        for K, col in zip(K_GRID, (COLORS["after"], COLORS["jammer"])):
            m = np.array([grid_scenarios()[i][1].K == K for i in grid["scen"]])
            ax.hist(err[m], bins=bins, histtype="step", lw=1.6, color=col, density=True, label=f"K = {K}")
        ax.axvline(0, color="black", lw=0.8)
        st = summary["rules"][name]["all"]
        ax.set_title(f"{name.replace('_' + f'{MARGIN_M20_DB:g}', f' {MARGIN_M20_DB:g} dB')}\n"
                     f"under {st['p_under']:.0%}  exact {st['p_exact']:.0%}  over {st['p_over']:.0%}", fontsize=9)
        ax.set_xlim(-6.5, 13.5)
        ax.set_xlabel("r_hat - r_true (clipped)", fontsize=8)
        ax.tick_params(labelsize=8)
        _style(ax)
    fig.axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    ax_d = fig.add_subplot(gs[0, 4])
    ax_r = fig.add_subplot(gs[1, 4])
    labels = [*names, "r_true (reference)"]
    y = np.arange(len(labels))
    scen = grid["scen"]
    for ax, key, stat, xl in ((ax_d, "detected", "detection_rate", "detection rate"),
                              (ax_r, "residual_db", "median_residual_db", "median residual JNR [dB]")):
        vals, lo, hi = [], [], []
        for name in labels:
            r = grid["r_true"] if name.startswith("r_true") else rh[name]
            v = at_rank(grid, key, r)
            vals.append(summary["rules"][name]["all"][stat])
            if key == "detected":
                b = _per_scenario_band(v, scen)
            else:
                per = [np.nanmedian(v[scen == i]) for i in np.unique(scen) if np.any(~np.isnan(v[scen == i]))]
                b = tuple(np.percentile(per, [10, 90]))
            lo.append(b[0])
            hi.append(b[1])
        vals = np.array([np.nan if v is None else v for v in vals], float)
        ax.barh(y, vals, color=COLORS["after"], height=0.6)
        ax.hlines(y, lo, hi, color="black", lw=1.2)
        ax.set_yticks(y, [n.replace("mp_db_margin_", "mp_db_margin ") for n in labels], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(xl + "  (bar: all runs, whisker: 10-90% over scenarios)", fontsize=8)
        ax.tick_params(labelsize=8)
        _style(ax)
    fig.suptitle(f"Blind rank rules on {len(np.unique(scen))} scenarios x {summary['n_seeds_grid']} seeds "
                 f"(margin calibrated on GPS-on, jammer-off runs)", fontsize=11)
    paths = savefig(fig, "fig2_rank_rule")
    plt.close(fig)
    return paths


def plot_db_margin(grid: dict, summary: dict) -> list[Path]:
    scen_list = grid_scenarios()
    Ks = np.array([scen_list[i][1].K for i in grid["scen"]])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    m = np.array(DB_MARGINS)
    colors = {"p_under": COLORS["jammer"], "p_exact": COLORS["after"], "p_over": COLORS["noise"]}
    for K, ls in zip(K_GRID, ("-", "--")):
        st = [summary["rules"][f"mp_db_margin_{x:g}"][f"K{K}"] for x in DB_MARGINS]
        for key, col in colors.items():
            axes[0].plot(m, [s[key] for s in st], ls, marker="o", ms=4, color=col, lw=2,
                         label=f"{key[2:]}, K={K}")
        det = [s["detection_rate"] for s in st]
        rh = r_hats(grid, {int(k[1:]): v for k, v in summary["margins"].items()})
        bands = [_per_scenario_band(at_rank(grid, "detected", rh[f"mp_db_margin_{x:g}"])[Ks == K].astype(float),
                                    grid["scen"][Ks == K]) for x in DB_MARGINS]
        axes[1].fill_between(m, [b[0] for b in bands], [b[1] for b in bands], color=COLORS["after"], alpha=0.15, lw=0)
        axes[1].plot(m, det, ls, marker="o", ms=4, color=COLORS["after"], lw=2, label=f"K = {K}")
        axes[2].plot(m, [s["mean_gps_loss_db"] for s in st], ls, marker="o", ms=4, color=COLORS["gps"], lw=2,
                     label=f"K = {K}")
    axes[0].set_ylabel("fraction of runs")
    axes[0].legend(fontsize=7, frameon=False, ncol=2)
    axes[1].set_ylabel("detection rate (band: 10-90% over scenarios)")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8, frameon=False)
    axes[2].set_ylabel("mean GPS loss [dB]")
    axes[2].legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.set_xlabel("m: threshold above the MP edge [dB]")
        _style(ax)
    fig.suptitle("mp_db_margin: count s above edge + m dB (sigma from the mp_iter fixed point)", fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    paths = savefig(fig, "fig2b_db_margin")
    plt.close(fig)
    return paths


def plot_cost(grid: dict, summary: dict) -> list[Path]:
    scen_list = grid_scenarios()
    Ks = np.array([scen_list[i][1].K for i in grid["scen"]])
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for K, col in zip(K_GRID, (COLORS["after"], COLORS["jammer"])):
        m = Ks == K
        for ax, key in ((axes[0], "residual_db"), (axes[1], "gps_loss_db")):
            V = np.array([at_rank(grid, key, grid["r_true"] + d)[m] for d in D_RANGE])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(V, axis=1)
                lo, hi = np.nanpercentile(V, [10, 90], axis=1)
            ax.fill_between(D_RANGE, lo, hi, color=col, alpha=0.2, lw=0)
            ax.plot(D_RANGE, mean, color=col, lw=2, marker="o", ms=3, label=f"K = {K}")
        det = np.array([at_rank(grid, "detected", grid["r_true"] + d)[m] for d in D_RANGE])
        bands = [_per_scenario_band(row, grid["scen"][m]) for row in det]
        axes[2].fill_between(D_RANGE, [b[0] for b in bands], [b[1] for b in bands], color=col, alpha=0.2, lw=0)
        axes[2].plot(D_RANGE, np.nanmean(det, axis=1), color=col, lw=2, marker="o", ms=3, label=f"K = {K}")
        ov = grid["gps_overlap"][m]
        lo, hi = np.nanpercentile(ov, [10, 90], axis=0)
        axes[3].fill_between(K_EXTRA, lo, hi, color=col, alpha=0.2, lw=0)
        axes[3].plot(K_EXTRA, np.nanmean(ov, axis=0), color=col, lw=2, marker="o", ms=3, label=f"K = {K}")
        axes[3].axhline(summary["gps_overlap_noise_reference"][f"K{K}"], color=col, ls=":", lw=1.2,
                        label=f"noise level g/N, K = {K}")
        b = summary["bbp_gps"][f"K{K}"]
        k3 = np.arange(1, 4) + (0.1 if K == K_GRID[1] else -0.1)
        axes[4].plot(k3, b["cos2_predicted"], "D", ms=8, mfc="none", mec=col, mew=1.5, label=f"BBP, K = {K}")
        axes[4].plot(k3, b["cos2_measured_mean"], "o", ms=6, color=col, label=f"measured, K = {K}")
    axes[0].set_ylabel("residual JNR [dB]")
    axes[1].set_ylabel("GPS loss [dB]")
    axes[2].set_ylabel("detection rate (band: 10-90% over scenarios)")
    axes[2].set_ylim(0, 1.02)
    for ax in axes[:3]:
        ax.set_xlabel("d = r - r_true")
        ax.axvline(0, color="black", lw=0.8)
    axes[3].set_xlabel("k: direction r_true + k")
    axes[3].set_ylabel("||G^H u||^2, overlap with GPS subspace")
    axes[4].set_xlabel("GPS spike k (jammer off)")
    axes[4].set_ylabel("cos^2(SVD vector, true GPS direction)")
    axes[4].set_xticks([1, 2, 3])
    axes[4].set_ylim(0, 1)
    for ax in axes[:5]:
        ax.legend(fontsize=8, frameon=False)
        _style(ax)
    axes[5].axis("off")
    gc = summary["gps_check"]
    lines = [f"GPS check (no jammers, {gc[f'K{K_GPS[0]}']['n_seeds']} seeds)", ""]
    for K in K_GPS:
        g = gc[f"K{K}"]
        lines += [f"K = {K}: rule-1 count margin 0: {np.mean(g['count_rule1_margin0']):.2f}, "
                  f"calibrated: {np.mean(g['count_rule1_calibrated']):.2f}",
                  "  r = 0..3: GPS loss " + ", ".join(f"{x:.2f}" for x in g["gps_loss_db_mean_r0_3"]) + " dB",
                  "  detection " + ", ".join(f"{x:.2f}" for x in g["detection_rate_r0_3"]), ""]
    axes[5].text(0, 1, "\n".join(lines), va="top", fontsize=8.5, family="monospace", transform=axes[5].transAxes)
    fig.suptitle("Cost of a wrong r (mean, band 10-90% over runs unless noted) and what the extra directions are",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    paths = savefig(fig, "fig3_cost")
    plt.close(fig)
    return paths


def main(argv=None) -> None:
    args = parse_args(argv, description=__doc__, commands=("gps15",))
    if args.cmd == "gps15":
        run_gps15(args)
        return
    cal = cache("rank_calibration", lambda: compute_calibration(CAL_FACTOR * args.seeds), args.replot)
    print("calibration done", flush=True)
    gpsc = cache("rank_gps_check", lambda: compute_gps_check(args.seeds), args.replot)
    print("gps check done", flush=True)
    grid = cache("rank_grid", lambda: compute_grid(args.seeds), args.replot)
    summary = summarize(cal, gpsc, grid)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "rank_rule_summary.json"
    out.write_text(json.dumps({**summary, "provenance": stamp()}, indent=2) + "\n")
    for p in plot_rules(grid, summary) + plot_db_margin(grid, summary) + plot_cost(grid, summary) + [out]:
        print(p)


if __name__ == "__main__":
    main()
