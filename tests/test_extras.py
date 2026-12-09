"""Part 10: jammer capture, rank cutoff floor_db, GPS front-end filter, provenance stamp."""
import re
from dataclasses import replace

import numpy as np

from sim import Config, Gps, build_X, default_config, load_sim, metrics, save_sim, simulate
from sim.build import streams
from sim.provenance import stamp
from sim.truth import gram_svd

FILTER_BW = 2.046e6  # +-1.023 MHz: the C/A main lobe


def test_jammer_capture():
    out = simulate(default_config())
    XJ, U_true = out["XJ"], out["meta"]["U_true"]
    assert metrics.jammer_capture(XJ, U_true) >= 0.999
    assert metrics.jammer_capture(XJ, U_true[:, :0]) == 0
    Uhat = gram_svd(out["X"])[0]
    caps = [metrics.jammer_capture(XJ, Uhat[:, :k]) for k in range(Uhat.shape[1] + 1)]
    print(f"\ncapture with Uhat, r = 0..15: {np.round(caps[:16], 4)}")
    assert all(b >= a - 1e-12 for a, b in zip(caps, caps[1:])) and caps[-1] > 1 - 1e-9


def test_floor_db_orders_rank():
    r = {f: simulate(default_config(), floor_db=f)["meta"]["r_true"] for f in (-10.0, 0.0, 10.0)}
    print(f"\nr_true by floor_db: {r}")
    assert r[-10.0] >= r[0.0] >= r[10.0]
    assert simulate(default_config(), floor_db=10.0)["meta"]["floor_db"] == 10.0


def one_sat(bw: float | None) -> Config:
    """Single satellite, no jammers, optional front-end filter."""
    return Config(gps=[Gps(1, 10.0, doppler_hz=1e3)], frontend_bw_hz=bw)


def test_frontend_filter_rank_and_power():
    counts, power = {}, {}
    for bw in (None, FILTER_BW):
        S_G = streams(one_sat(bw))[1]
        s = gram_svd(build_X(S_G, 16))[1]
        counts[bw] = int((s / s[0] > 1e-3).sum())
        power[bw] = np.mean(np.abs(S_G) ** 2)
    print(f"\nnoise-free GPS rank: unfiltered {counts[None]}, filtered {counts[FILTER_BW]}")
    assert counts[FILTER_BW] < counts[None]
    assert abs(power[FILTER_BW] / power[None] - 1) < 1e-6 and abs(power[None] / 0.01 - 1) < 1e-12


def test_frontend_filter_check4_still_detected():
    cfg = replace(default_config(), jammers=[], frontend_bw_hz=FILTER_BW)
    g = cfg.gps[0]
    out = simulate(cfg, return_parts=False)
    d = metrics.detect(out["X"][0], g.prn, cfg.fs, g.doppler_hz, out["meta"]["code_delay"][g.prn])
    print(f"\nfiltered, no jammers: peak_ratio = {d['peak_ratio']:.1f}")
    assert d["detected"]


def test_print_filtered_loss_next_to_wideband():
    for bw in (None, FILTER_BW):
        cfg = replace(default_config(), frontend_bw_hz=bw)
        cfg.gps[0].angle_deg = -38.0
        out = simulate(cfg)
        loss = metrics.gps_loss_db(out["XG"], out["meta"]["U_true"])
        print(f"\nGPS at -38 deg, filter {bw}: gps_loss_db = {loss:.2f}")


def test_stamp_and_saved_provenance(tmp_path):
    s = stamp()
    assert re.fullmatch(r"[0-9a-f]{40}", s["git_commit"]) and isinstance(s["git_dirty"], bool)
    save_sim(tmp_path / "s.npz", simulate(default_config()))
    meta = load_sim(tmp_path / "s.npz")["meta"]
    assert meta["provenance"]["git_commit"] == s["git_commit"] and meta["floor_db"] == 0.0
