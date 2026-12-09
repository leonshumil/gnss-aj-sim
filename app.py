"""Streamlit UI: edit a scenario, choose a removal subspace, and see its effect. Run: streamlit run app.py"""
import io
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sim import Config, Gps, Jammer, default_config, load_sim, metrics, save_sim, simulate
from sim.truth import gram_svd

JAM_COLS = ["kind", "angle_deg", "jnr_db", "offset_hz", "bw_hz", "group", "rate_deg_s"]
GPS_COLS = ["prn", "angle_deg", "snr_db", "doppler_hz"]
ANGLES = np.linspace(-90, 90, 721)


def jammer_rows(df: pd.DataFrame) -> tuple[tuple, ...]:
    """Table rows -> hashable jammer tuples; raises ValueError naming the bad row."""
    rows = []
    for i, r in df.dropna(how="all").iterrows():
        if r["kind"] not in ("narrow", "wide") or r[JAM_COLS[1:5] + ["rate_deg_s"]].isna().any():
            raise ValueError(f"jammer row {i}: kind must be narrow/wide and angle, JNR, offset, bw, rate must be set")
        group = None if pd.isna(r["group"]) else int(r["group"])
        rows.append((r["kind"], float(r["angle_deg"]), float(r["jnr_db"]), float(r["offset_hz"]),
                     float(r["bw_hz"]), group, float(r["rate_deg_s"])))
    return tuple(rows)


def gps_rows(df: pd.DataFrame) -> tuple[tuple, ...]:
    """Table rows -> hashable GPS tuples; raises ValueError naming the bad row."""
    rows = []
    for i, r in df.dropna(how="all").iterrows():
        if r[GPS_COLS].isna().any() or not 1 <= r["prn"] <= 10:
            raise ValueError(f"GPS row {i}: all fields must be set and prn must be 1-10")
        rows.append((int(r["prn"]), float(r["angle_deg"]), float(r["snr_db"]), float(r["doppler_hz"])))
    return tuple(rows)


def make_config(M: int, L: int, K: int, seed: int, jams: tuple, sats: tuple) -> Config:
    """Plain tuples -> Config."""
    return Config(M=M, L=L, K=K, seed=seed,
                  jammers=[Jammer(a, j, k, offset_hz=o, bw_hz=b, group=g, rate_deg_s=v)
                           for k, a, j, o, b, g, v in jams],
                  gps=[Gps(p, a, snr_db=s, doppler_hz=d) for p, a, s, d in sats])


def analyze(cfg: Config, out: dict) -> dict:
    """SVDs the r slider needs, plus row 0 of the same scenario without jammers."""
    U_X, s_X = gram_svd(out["X"])
    U_J, s_J = gram_svd(out["XJ"])
    clean = simulate(replace(cfg, jammers=[]), return_parts=False)["X"][0]
    return {"cfg": cfg, "X": out["X"], "XJ": out["XJ"], "XG": out["XG"], "meta": out["meta"],
            "U_X": U_X, "s_X": s_X, "U_J": U_J, "s_J": s_J,
            "s_W": gram_svd(out["XW"])[1], "clean_row0": clean}


@st.cache_data(show_spinner="Simulating...", max_entries=4)
def run(M: int, L: int, K: int, seed: int, jams: tuple, sats: tuple) -> dict:
    """Simulate and analyze once per scenario."""
    cfg = make_config(M, L, K, seed, jams, sats)
    return analyze(cfg, simulate(cfg))


@st.cache_data(show_spinner="Loading file...", max_entries=2)
def run_file(data: bytes, name: str) -> dict:
    """Load and analyze an uploaded export; it must hold X, XJ, XG, XW, U_true and the config."""
    out = load_sim(io.BytesIO(data), fmt=Path(name).suffix.lstrip(".").lower())
    cfg = out["meta"]["cfg"]
    missing = [k for k in ("XJ", "XG", "XW") if out[k] is None]
    missing += [k for k, v in (("U_true", out["meta"]["U_true"]), ("cfg_json", cfg)) if v is None]
    if missing:
        raise ValueError(f"{name} lacks {', '.join(missing)}; the UI needs a full export (save_sim of simulate(cfg))")
    if out["X"].shape != (cfg.M * cfg.L, cfg.K):
        raise ValueError(f"X has shape {out['X'].shape}, but its config says {(cfg.M * cfg.L, cfg.K)}")
    return analyze(cfg, out)


def export_bytes(cfg: Config, fmt: str) -> bytes:
    """Re-simulate cfg (deterministic, same X as shown) and serialize it for download."""
    buf = io.BytesIO()
    save_sim(buf, simulate(cfg), fmt=fmt)
    return buf.getvalue()


def table(df: pd.DataFrame, cols: dict, key: str) -> pd.DataFrame:
    """Editable table with add/remove rows."""
    return st.data_editor(df, column_config=cols, num_rows="dynamic", hide_index=True, key=key)


def sidebar() -> tuple[tuple, str, object, object]:
    """Draw the sidebar; return the scenario tuple, removal method, uploaded file (or None), import/export box."""
    d = default_config()
    sb = st.sidebar
    box = sb.expander("Import / export")
    upload = box.file_uploader("Import .npz / .mat (from Export or sim.save_sim)", type=["npz", "mat"])
    sb.header("Array")
    M = sb.slider("M (antennas)", 2, 32, d.M)
    L = sb.slider("L (taps)", 4, 64, d.L)
    K = sb.selectbox("K (snapshots)", [4000, 8000, 20000, 100000])
    seed = int(sb.number_input("seed", value=d.seed, step=1))
    sb.caption(f"fs = {d.fs / 1e6:g} MHz, fc = {d.fc / 1e9:.5f} GHz (fixed)")
    with sb:
        st.header("Jammers")
        jam_df = pd.DataFrame([[j.kind, j.angle_deg, j.jnr_db, j.offset_hz, j.bw_hz, j.group, j.rate_deg_s]
                               for j in d.jammers],
                              columns=JAM_COLS).astype({"group": "float"})
        jam_df = table(jam_df, {
            "kind": st.column_config.SelectboxColumn("kind", options=["narrow", "wide"], required=True),
            "angle_deg": st.column_config.NumberColumn("angle_deg", min_value=-90, max_value=90),
            "group": st.column_config.NumberColumn("group", min_value=0, step=1, help="blank = independent"),
        }, "jammers")
        st.header("GPS")
        gps_df = pd.DataFrame([[g.prn, g.angle_deg, g.snr_db, g.doppler_hz] for g in d.gps], columns=GPS_COLS)
        gps_df = table(gps_df, {
            "prn": st.column_config.NumberColumn("prn", min_value=1, max_value=10, step=1),
            "snr_db": st.column_config.NumberColumn(
                "snr_db", help="dB re noise per sample: -20 dB = worst case (min -128.5 dBm), -15 dB typical"),
            "angle_deg": st.column_config.NumberColumn("angle_deg", min_value=-90, max_value=90),
        }, "gps")
        st.header("Removal")
        method = st.radio("subspace U", ["U_true", "Uhat (top-r SVD of X)"])
    try:
        scenario = (M, L, int(K), seed, jammer_rows(jam_df), gps_rows(gps_df))
    except ValueError as e:
        st.error(str(e))
        st.stop()
    return scenario, method, upload, box


def plot_spectrum(res: dict, r: int) -> plt.Figure:
    """Singular values of X, XJ, XW with the chosen r marked."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    curves = [(res["s_X"], "X", "-"), (res["s_J"], "XJ (jammers)", "--"), (res["s_W"], "XW (noise)", ":")]
    for s, label, style in curves:
        ax.semilogy(np.arange(1, s.size + 1), np.maximum(s, 1e-12), style, label=label)
    ax.axvline(r + 0.5, color="k", lw=0.8)
    ax.set(xlabel="index i", ylabel="sigma_i", title=f"Singular values (line: r = {r})")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_correlation(prn: int, panels: list[tuple[str, dict]], code_delay: float) -> plt.Figure:
    """GPS code-phase correlation for one PRN: no jammer / jammed / projected."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.8))
    for ax, (title, d) in zip(axes, panels):
        y = np.sqrt(d["corr"])
        f = max(1, y.size // 1000)  # max-envelope to ~1000 points: keeps the peak, draws 4x faster
        ax.plot(np.arange(0, y.size - y.size % f, f), y[: y.size - y.size % f].reshape(-1, f).max(axis=1), lw=0.6)
        ax.axvline(code_delay, color="r", lw=0.8, ls="--")
        ax.set_title(f"PRN {prn} {title}\npeak_ratio {d['peak_ratio']:.1f}, detected {d['detected']}", fontsize=9)
        ax.set_xlabel("code phase (samples)")
    axes[0].set_ylabel("|corr|")
    fig.tight_layout()
    return fig


def plot_spatial(before: np.ndarray, after: np.ndarray, cfg: Config) -> plt.Figure:
    """Beam power vs angle for X and project(X, U), with source angles marked."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(ANGLES, before, label="X")
    ax.plot(ANGLES, after, label="project(X, U)")
    t_end = (cfg.K + cfg.L - 2) / cfg.fs
    for j in cfg.jammers:
        ax.axvline(j.angle_deg, color="r", lw=0.8, ls="--")
        if j.rate_deg_s:  # moving: shade the sweep, dotted line at the end angle
            end = j.angle_deg + j.rate_deg_s * t_end
            ax.axvspan(min(j.angle_deg, end), max(j.angle_deg, end), color="r", alpha=0.08)
            ax.axvline(end, color="r", lw=0.8, ls=":")
    for g in cfg.gps:
        ax.axvline(g.angle_deg, color="g", lw=0.8, ls=":")
    ax.set(xlabel="angle (deg)", ylabel="dB re noise",
           title="Spatial response, tap 0 (red: jammers, dotted = end of sweep; green: GPS)")
    ax.legend()
    fig.tight_layout()
    return fig


def show(fig: plt.Figure) -> None:
    """Render a figure at 110 dpi and free it (st.pyplot's fixed 200 dpi + tight crop costs ~0.3 s per rerun)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    st.image(buf)


def fmt(x: float | None, unit: str = "") -> str:
    """Metric text, n/a when undefined."""
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}{unit}"


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="GNSS anti-jamming simulator", layout="wide")
    st.title("GNSS anti-jamming simulator")
    scenario, method, upload, box = sidebar()
    try:
        res = run_file(upload.getvalue(), upload.name) if upload else run(*scenario)
    except Exception as e:  # bad table values or an unreadable / incomplete file
        st.error(f"Invalid {'file' if upload else 'scenario'}: {e}")
        st.stop()
    cfg, meta, X = res["cfg"], res["meta"], res["X"]
    if upload:
        st.info(f"Showing imported file {upload.name}: the sidebar scenario is ignored until you remove it.")
    else:
        box.caption("Export holds X, S, XJ, XG, XW, U_true, code delays, the config and the indexing rule. "
                    "Python: sim.load_sim(path). MATLAB: load('gnss_sim.mat').")
        for f in ("npz", "mat"):
            box.download_button(f"Export .{f}", data=lambda f=f: export_bytes(cfg, f), file_name=f"gnss_sim.{f}",
                                mime="application/octet-stream", on_click="ignore")
    r_true = meta["r_true"]
    N = X.shape[0]
    r_max = min(N, 60)
    r = st.sidebar.slider("r", 0, r_max, min(r_true, r_max))
    U = (res["U_J"] if method == "U_true" else res["U_X"])[:, :r]
    P = metrics.project(X, U)

    have_jam = r_true > 0
    c = st.columns(5)
    c[0].metric("r_true", r_true)
    c[1].metric("r used", r)
    c[2].metric("max_angle (deg)", fmt(np.degrees(metrics.max_angle(U, meta["U_true"]))
                                       if have_jam and r > 0 else None))
    c[3].metric("residual_jnr_db", fmt(metrics.residual_jnr_db(res["XJ"], U) if have_jam else None, " dB"))
    c[4].metric("gps_loss_db", fmt(metrics.gps_loss_db(res["XG"], U) if cfg.gps else None, " dB"))
    if method == "U_true":
        st.caption("U_true here = top-r singular vectors of XJ (equals meta['U_true'] at r = r_true).")

    left, right = st.columns(2)
    with left:
        show(plot_spectrum(res, r))
    with right:
        show(plot_spatial(metrics.spatial_response(X, cfg.M, cfg.L, cfg.fc, ANGLES),
                          metrics.spatial_response(P, cfg.M, cfg.L, cfg.fc, ANGLES), cfg))

    for g in cfg.gps:
        cd = meta["code_delay"][g.prn]
        panels = [(name, metrics.detect(y, g.prn, cfg.fs, g.doppler_hz, cd))
                  for name, y in [("no jammer", res["clean_row0"]), ("jammed", X[0]), ("projected", P[0])]]
        show(plot_correlation(g.prn, panels, cd))

    with st.expander("What am I looking at"):
        st.markdown(
            "X stacks L delayed samples from each of M antennas, so jammers occupy a few strong directions "
            "(left plot: X follows XJ down to the noise floor at about r_true). "
            "Removing the chosen r-dimensional subspace U puts nulls at the jammer angles (right plot) "
            "while leaving the noise floor elsewhere near 0 dB. "
            "The GPS signal sits 20 dB below the noise, so it only shows up after correlating 1 ms with its "
            "C/A code (bottom plots): a sharp peak at the red line means the satellite is detected. "
            "Steer a GPS satellite onto a jammer angle, or choose r too large, and the projection removes GPS "
            "too: gps_loss_db grows and the projected peak drops.")


main()
