"""Streamlit UI: set up a scenario, press Run, see whether removing the jammer subspace saves GPS.

Run: streamlit run app.py
"""
import io
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from sim import Config, Gps, Jammer, default_config, load_sim, metrics, save_sim, simulate  # noqa: E402
from sim.fileio import config_to_json  # noqa: E402
from sim.metrics import DETECT_THR  # noqa: E402
from sim.provenance import footer, png_metadata, stamp  # noqa: E402
from sim.sketch import COLORS, draw_scenario, sweep_end  # noqa: E402
from sim.truth import gram_svd  # noqa: E402

ss = st.session_state
ANGLES = np.linspace(-90, 90, 721)
K_CHOICES = [4000, 8000, 20000, 100000]
R_MAX = 60
METHODS = ["U_true", "Estimated (SVD of X)"]
JAM_COLS = ["kind", "angle_deg", "jnr_db", "offset_mhz", "bw_mhz", "group", "rate_deg_s"]
GPS_COLS = ["prn", "angle_deg", "snr_db", "doppler_hz"]
TABS = ["Jammer structure", "Directions", "GPS detection"]


# ---------- scenarios and form <-> Config ----------

def presets() -> dict[str, Config]:
    """Named starting scenarios (fresh objects every call)."""
    narrow, wide, near, four = default_config(), default_config(), default_config(), default_config()
    narrow.jammers = narrow.jammers[:1]
    wide.jammers = wide.jammers[1:]
    near.gps[0].angle_deg = -38.0  # 2 deg from the wideband jammer: removal takes the GPS with it
    four.jammers += [Jammer(-10.0, 50.0, "narrow", offset_hz=-1.3e6),
                     Jammer(60.0, 55.0, "wide", offset_hz=1.0e6, bw_hz=0.5e6)]
    four.gps.append(Gps(7, -60.0, doppler_hz=-2500.0))
    moving = replace(default_config(), K=20000)
    moving.jammers[0].rate_deg_s = 1000.0  # 5 deg sweep over 5 ms
    return {"Default": default_config(), "Narrowband only": narrow, "Wideband only": wide,
            "GPS next to wideband jammer": near, "4 jammers": four, "Moving jammer": moving}


def jam_frame(cfg: Config) -> pd.DataFrame:
    """Jammers of cfg as an editable table (MHz)."""
    rows = [[j.kind, j.angle_deg, j.jnr_db, j.offset_hz / 1e6, j.bw_hz / 1e6, j.group, j.rate_deg_s]
            for j in cfg.jammers]
    return pd.DataFrame(rows, columns=JAM_COLS).astype({"group": "float"})


def gps_frame(cfg: Config) -> pd.DataFrame:
    """GPS satellites of cfg as an editable table."""
    return pd.DataFrame([[g.prn, g.angle_deg, g.snr_db, g.doppler_hz] for g in cfg.gps], columns=GPS_COLS)


def form_to_config(M: int, L: int, K: int, seed: int, jam: pd.DataFrame, gps: pd.DataFrame) -> Config:
    """Form values -> Config; raises ValueError naming the bad table row."""
    jammers = []
    for i, r in jam.dropna(how="all").reset_index(drop=True).iterrows():
        if r["kind"] not in ("narrow", "wide") or r[JAM_COLS[1:5] + ["rate_deg_s"]].isna().any():
            raise ValueError(f"Jammer row {i + 1}: choose a type and fill angle, power, offset, bandwidth and rate.")
        jammers.append(Jammer(float(r["angle_deg"]), float(r["jnr_db"]), r["kind"],
                              offset_hz=float(r["offset_mhz"]) * 1e6, bw_hz=float(r["bw_mhz"]) * 1e6,
                              group=None if pd.isna(r["group"]) else int(r["group"]),
                              rate_deg_s=float(r["rate_deg_s"])))
    sats = []
    for i, r in gps.dropna(how="all").reset_index(drop=True).iterrows():
        if r[GPS_COLS].isna().any() or not 1 <= r["prn"] <= 10:
            raise ValueError(f"GPS row {i + 1}: fill every field; PRN must be 1-10.")
        sats.append(Gps(int(r["prn"]), float(r["angle_deg"]), snr_db=float(r["snr_db"]),
                        doppler_hz=float(r["doppler_hz"])))
    return Config(M=int(M), L=int(L), K=int(K), seed=int(seed), jammers=jammers, gps=sats)


def load_into_form(cfg: Config) -> None:
    """Fill the form widgets with cfg (call before the form is drawn, e.g. from a callback)."""
    ss.form_cfg = cfg
    ss.M, ss.L, ss.K, ss.seed = cfg.M, cfg.L, cfg.K, cfg.seed
    ss.form_ver = ss.get("form_ver", 0) + 1  # new table keys -> tables restart from cfg


def on_preset() -> None:
    """Preset chosen: fill the form; results stay until Run."""
    load_into_form(presets()[ss.preset])
    ss.form_dirty = True


# ---------- computation (only on Run or import) ----------

def analyze(cfg: Config, out: dict) -> dict:
    """Everything later views need: X, parts' spectra, both bases, and row 0 without jammers."""
    U_X, s_X = gram_svd(out["X"])
    U_J, s_J = gram_svd(out["XJ"])
    clean = simulate(replace(cfg, jammers=[]), return_parts=False)["X"][0]
    return {"cfg": cfg, "X": out["X"], "XJ": out["XJ"], "XG": out["XG"], "meta": out["meta"],
            "U_X": U_X, "s_X": s_X, "U_J": U_J, "s_J": s_J, "s_W": gram_svd(out["XW"])[1], "clean_row0": clean}


def evaluate(res: dict, method: str, r: int) -> dict:
    """Project with the chosen r directions; metrics and detections for the banner and details."""
    cfg, meta, X = res["cfg"], res["meta"], res["X"]
    r = min(r, X.shape[0])
    U = (res["U_J"] if method == METHODS[0] else res["U_X"])[:, :r]
    row0 = X[0] - U[0] @ (U.conj().T @ X)  # row 0 of project(X, U), without forming the whole matrix
    dets = {g.prn: [metrics.detect(y, g.prn, cfg.fs, g.doppler_hz, meta["code_delay"][g.prn])
                    for y in (res["clean_row0"], X[0], row0)] for g in cfg.gps}
    jam = bool(cfg.jammers) and np.any(res["XJ"])
    return {"method": method, "r": r, "U": U, "dets": dets,
            "jam_left": metrics.residual_jnr_db(res["XJ"], U) if jam else None,
            "captured": 100 * metrics.jammer_capture(res["XJ"], U) if jam else None,
            "gps_lost": -metrics.gps_loss_db(res["XG"], U) if cfg.gps else None,
            "angle": np.degrees(metrics.max_angle(U, meta["U_true"])) if meta["r_true"] > 0 and r > 0 else None}


def show_result(res: dict, method: str, r: int, source: str, reused: bool, seconds: float) -> None:
    """Store a finished run: results, evaluation, sketch; clears the 'inputs changed' note."""
    ss.res, ss.view, ss.stamp = res, evaluate(res, method, r), stamp()
    ss.sketch_png = render(lambda: draw_scenario(res["cfg"]))
    ss.run_id = ss.get("run_id", 0) + 1
    ss.details = {}
    ss.run_info = {"source": source, "reused": reused, "seconds": seconds}
    ss.form_dirty = False


def run_form(cfg: Config, method: str, r: int, floor_db: float) -> None:
    """Run button: simulate cfg (reused if unchanged); r resets to r_true when the scenario changed."""
    key = f"{config_to_json(cfg)}|{floor_db}"
    t = time.perf_counter()
    reused = ss.get("sim_key") == key and "res" in ss
    if reused:
        res = ss.res
    else:
        res = analyze(cfg, simulate(cfg, floor_db=floor_db))
        ss.sim_key = key
        r = min(res["meta"]["r_true"], R_MAX)
        ss.pending_r = r  # the slider shows r_true after the rerun
    show_result(res, method, r, "form", reused, time.perf_counter() - t)


def run_upload(name: str, data: bytes) -> None:
    """Import: load a save_sim file, show it, and fill the form with its scenario."""
    out = load_sim(io.BytesIO(data), fmt=Path(name).suffix.lstrip(".").lower())
    cfg = out["meta"]["cfg"]
    missing = [k for k in ("XJ", "XG", "XW") if out[k] is None]
    missing += [k for k, v in (("U_true", out["meta"]["U_true"]), ("cfg_json", cfg)) if v is None]
    if missing:
        raise ValueError(f"it lacks {', '.join(missing)}; the UI needs a full export (save_sim of simulate(cfg)).")
    if out["X"].shape != (cfg.M * cfg.L, cfg.K):
        raise ValueError(f"X has shape {out['X'].shape}, but its config says {(cfg.M * cfg.L, cfg.K)}.")
    t = time.perf_counter()
    res = analyze(cfg, out)
    floor_db = out["meta"]["floor_db"] or 0.0
    ss.sim_key = f"{config_to_json(cfg)}|{floor_db}"
    load_into_form(cfg)
    ss.floor_db = floor_db
    r = min(res["meta"]["r_true"], R_MAX)
    ss.r, ss.method = r, METHODS[0]
    show_result(res, METHODS[0], r, f"file {name}", False, time.perf_counter() - t)


def export_bytes(cfg: Config, fmt: str) -> bytes:
    """Re-simulate cfg (deterministic, same X as shown) and serialize it for download."""
    buf = io.BytesIO()
    save_sim(buf, simulate(cfg), fmt=fmt)
    return buf.getvalue()


# ---------- plot style (used by every figure) ----------

def plot_rc() -> dict:
    """Matplotlib settings from the active Streamlit theme: transparent, theme text, thin grid, open frame."""
    dark = st.get_option("theme.base") != "light"
    text, grid = ("#FAFAFA", "#3A3F4B") if dark else ("#31333F", "#E2E4E9")
    return {"figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
            "text.color": text, "axes.labelcolor": text, "axes.titlecolor": text, "xtick.color": text,
            "ytick.color": text, "legend.labelcolor": text, "axes.edgecolor": grid, "axes.spines.top": False,
            "axes.spines.right": False, "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.5,
            "legend.frameon": False, "font.size": 9, "axes.titlesize": 9}


def render(draw: Callable[[], Figure]) -> bytes:
    """Draw a figure in the app style and return it as PNG bytes."""
    with plt.rc_context(plot_rc()):
        fig = draw()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, metadata=png_metadata(ss.get("stamp") or stamp()))
        plt.close(fig)
    return buf.getvalue()


def fig_spectrum(res: dict, r: int) -> Figure:
    """Singular values of X, XJ, XW with the removed count r."""
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    fg = plt.rcParams["text.color"]
    for s, label, color, style in [(res["s_X"], "X (received)", fg, "-"),
                                   (res["s_J"], "jammers only", COLORS["jammer"], "--"),
                                   (res["s_W"], "noise only", COLORS["noise"], ":")]:
        ax.semilogy(np.arange(1, s.size + 1), np.maximum(s, 1e-12), style, color=color, label=label, lw=1.4)
    ax.axvline(r + 0.5, color=COLORS["after"], lw=1.2, label=f"removed: r = {r}")
    ax.set(xlabel="direction index i", ylabel="singular value",
           title=f"Jammer structure: r_true = {res['meta']['r_true']} directions above the noise")
    fig.legend(loc="outside right upper")
    return fig


def fig_spatial(res: dict, U: np.ndarray) -> Figure:
    """Beam power vs angle before and after removal, with jammer and GPS directions."""
    cfg, X = res["cfg"], res["X"]
    before = metrics.spatial_response(X, cfg.M, cfg.L, cfg.fc, ANGLES)
    after = metrics.spatial_response(metrics.project(X, U), cfg.M, cfg.L, cfg.fc, ANGLES)
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    ax.plot(ANGLES, before, color=plt.rcParams["text.color"], lw=1.2, label="received X")
    ax.plot(ANGLES, after, color=COLORS["after"], lw=1.4, label="after removal")
    for i, j in enumerate(cfg.jammers):
        ax.axvline(j.angle_deg, color=COLORS["jammer"], lw=0.9, ls="--", label="jammer" if i == 0 else None)
        if j.rate_deg_s:
            end = sweep_end(j, cfg)
            ax.axvspan(min(j.angle_deg, end), max(j.angle_deg, end), color=COLORS["jammer"], alpha=0.15, lw=0)
            ax.axvline(end, color=COLORS["jammer"], lw=0.9, ls=":")
    for i, g in enumerate(cfg.gps):
        ax.axvline(g.angle_deg, color=COLORS["gps"], lw=0.9, ls=":", label="GPS" if i == 0 else None)
    ax.set(xlabel="angle (deg)", ylabel="beam power (dB over noise)",
           title="Directions: nulls appear at the jammer angles (dotted jammer line = end of a sweep)")
    fig.legend(loc="outside right upper")
    return fig


def fig_correlation(res: dict, dets: dict) -> Figure:
    """Per PRN: code correlation without jammer, jammed, and after removal."""
    cfg = res["cfg"]
    fig, axes = plt.subplots(len(cfg.gps), 3, figsize=(10, 2.7 * len(cfg.gps)), layout="constrained",
                             squeeze=False)  # own y scale per panel: jammed power is ~1e6 x the others
    fg = plt.rcParams["text.color"]
    for row, g in zip(axes, cfg.gps):
        for ax, name, color, d in zip(row, ["no jammer", "jammed", "after removal"],
                                      [fg, COLORS["jammer"], COLORS["after"]], dets[g.prn]):
            y = d["corr"]
            f = max(1, y.size // 1000)  # max-envelope to ~1000 points: keeps the peak
            ax.plot(np.arange(0, y.size - y.size % f, f), y[: y.size - y.size % f].reshape(-1, f).max(axis=1),
                    color=color, lw=0.7)
            ax.axvline(res["meta"]["code_delay"][g.prn], color=COLORS["gps"], lw=1, ls="--")
            verdict = "detected" if d["detected"] else "lost"
            ax.set_title(f"PRN {g.prn}, {name}\npeak {d['peak_ratio']:.1f} (threshold {DETECT_THR:g}): {verdict}")
            ax.set_xlabel("code phase (samples)")
        row[0].set_ylabel("correlation power")
    return fig


# ---------- page ----------

def sidebar() -> None:
    """Preset picker and import / export."""
    sb = st.sidebar
    sb.selectbox("Preset", list(presets()), key="preset", on_change=on_preset,
                 help="Fills the scenario form. Press Run simulation to compute it.")
    sb.caption("Edit the scenario in the main panel, then press **Run simulation**.")
    with sb.expander("Import / export"):
        upload = st.file_uploader("Import .npz / .mat (from Export or sim.save_sim)", type=["npz", "mat"])
        if upload is not None and ss.get("upload_id") != upload.file_id:
            ss.upload_id = upload.file_id
            try:
                run_upload(upload.name, upload.getvalue())
            except Exception as e:  # unreadable or incomplete file: report, keep the current results
                ss.upload_error = f"Could not import {upload.name}: {e}"
        if "res" in ss:
            st.caption("Export holds X, S, XJ, XG, XW, U_true, code delays, the config and the indexing rule. "
                       "Python: sim.load_sim(path). MATLAB: load('gnss_sim.mat').")
            cfg = ss.res["cfg"]
            for f in ("npz", "mat"):
                st.download_button(f"Export .{f}", data=lambda f=f: export_bytes(cfg, f),
                                   file_name=f"gnss_sim.{f}", mime="application/octet-stream", on_click="ignore")


def scenario_form() -> tuple[bool, tuple]:
    """The one form holding every input; returns (Run pressed, raw form values)."""
    cfg, ver = ss.form_cfg, ss.form_ver
    with st.expander("Scenario", expanded=True), st.form("scenario", border=False):
        c_arr, c_jam, c_gps = st.columns([1, 3, 1.8], gap="medium")
        with c_arr:
            st.markdown("**Array**")
            M = st.number_input("Antennas M", min_value=2, max_value=64, step=1, key="M")
            L = st.number_input("Taps L", min_value=2, max_value=128, step=1, key="L")
            K = st.selectbox("Snapshots K", sorted(set(K_CHOICES) | {ss.K}), key="K",
                             format_func=lambda k: f"{k} ({k / cfg.fs * 1e3:g} ms)")
            seed = st.number_input("Seed", step=1, key="seed")
            st.caption(f"fs = {cfg.fs / 1e6:g} MHz, fc = {cfg.fc / 1e6:.2f} MHz (fixed)")
        with c_jam:
            st.markdown("**Jammers**")
            jam = st.data_editor(jam_frame(cfg), key=f"jam_{ver}", num_rows="dynamic", hide_index=True, column_config={
                "kind": st.column_config.SelectboxColumn("Type", options=["narrow", "wide"], required=True),
                "angle_deg": st.column_config.NumberColumn("Angle (deg)", min_value=-90, max_value=90),
                "jnr_db": st.column_config.NumberColumn("Power (dB over noise)"),
                "offset_mhz": st.column_config.NumberColumn("Offset (MHz)", format="%.3g"),
                "bw_mhz": st.column_config.NumberColumn("Bandwidth (MHz)", min_value=0, format="%.3g",
                                                        help="Used by wide jammers only"),
                "group": st.column_config.NumberColumn("Group", min_value=0, step=1,
                                                       help="Same number = one shared waveform (multipath). "
                                                            "Blank = independent."),
                "rate_deg_s": st.column_config.NumberColumn("Rate (deg/s)", help="Angle sweep speed; 0 = fixed"),
            })
        with c_gps:
            st.markdown("**GPS satellites**")
            gps = st.data_editor(gps_frame(cfg), key=f"gps_{ver}", num_rows="dynamic", hide_index=True, column_config={
                "prn": st.column_config.NumberColumn("PRN", min_value=1, max_value=10, step=1),
                "angle_deg": st.column_config.NumberColumn("Angle (deg)", min_value=-90, max_value=90),
                "snr_db": st.column_config.NumberColumn(
                    "Power (dB, -20 = worst case)",
                    help="dB re noise per sample: -20 dB = worst case (min -128.5 dBm), -15 dB typical"),
                "doppler_hz": st.column_config.NumberColumn("Doppler (Hz)"),
            })
        c_m, c_f, c_r, c_run = st.columns([1.3, 1.2, 2.4, 1.1], gap="medium", vertical_alignment="bottom")
        method = c_m.radio("Directions", METHODS, key="method", horizontal=True,
                           help="U_true: the true jammer directions. Estimated: top-r singular vectors of X.")
        floor_db = c_f.number_input("Rank cutoff (dB over one noise direction)", step=1.0, key="floor_db",
                                    help="A jammer direction counts toward r_true if its energy exceeds one noise "
                                         "direction by this much. 0 dB = the default.")
        r = c_r.slider("Removed directions r", 0, R_MAX, key="r", help="Set to r_true after each new scenario")
        run = c_run.form_submit_button("Run simulation", type="primary", width="stretch")
    return run, (M, L, K, seed, jam, gps, method, r, floor_db)


def banner(res: dict, view: dict) -> None:
    """One line: is GPS detected after removal?"""
    if not res["cfg"].gps:
        st.info("No GPS satellites in this scenario.")
        return
    after = {prn: d[2] for prn, d in view["dets"].items()}
    peaks = ", ".join(f"PRN {p} peak {d['peak_ratio']:.1f}" for p, d in after.items())
    if all(d["detected"] for d in after.values()):
        st.success(f"GPS detected after removal ({peaks}, threshold {DETECT_THR:g})")
    else:
        lost = ", ".join(f"PRN {p}" for p, d in after.items() if not d["detected"])
        st.error(f"GPS lost after removal: {lost} ({peaks}, threshold {DETECT_THR:g})")


def metric_row(res: dict, view: dict) -> None:
    """Six headline numbers with plain-word tooltips."""
    def num(x: float | None, fmt: str) -> str:
        return "n/a" if x is None else fmt.format(x)

    c = st.columns(6)
    c[0].metric("Jammer directions", res["meta"]["r_true"],
                help="How many independent directions the jammers take up above the noise (true value).")
    c[1].metric("Removed", view["r"], help="How many directions were projected out of the received data.")
    c[2].metric("Jammer left", num(view["jam_left"], "{:.1f} dB"),
                help="Jammer power remaining after removal, relative to the noise. Below 0 dB = buried in noise.")
    c[3].metric("Jammer captured (%)", num(view["captured"], "{:.2f} %"),
                help="Share of the jammer energy that lies in the removed directions. 100 % = all of it.")
    c[4].metric("GPS lost", num(view["gps_lost"], "{:.2f} dB"),
                help="How much GPS energy the removal also took. 0 dB = none.")
    c[5].metric("Subspace error", num(view["angle"], "{:.1f} deg"),
                help="Largest angle between the removed directions and the true jammer directions. 0 = exact.")


def details(res: dict, view: dict) -> None:
    """Collapsed plots; each is drawn only when its tab is open, once per run."""
    with st.expander("Details", key="details_open", on_change="rerun") as box:
        if not box.open:
            return
        for name, tab in zip(TABS, st.tabs(TABS, key="details_tab", on_change="rerun")):
            if not tab.open:
                continue
            with tab:
                if name == "GPS detection" and not res["cfg"].gps:
                    st.info("No GPS satellites in this scenario.")
                    continue
                if name not in ss.details:
                    draw = {"Jammer structure": lambda: fig_spectrum(res, view["r"]),
                            "Directions": lambda: fig_spatial(res, view["U"]),
                            "GPS detection": lambda: fig_correlation(res, view["dets"])}[name]
                    ss.details[name] = render(draw)
                st.image(ss.details[name], width="stretch")


def main() -> None:
    """Page layout: sidebar, scenario form, banner, metrics, sketch, details."""
    st.set_page_config(page_title="GNSS anti-jamming simulator", layout="wide")
    if "form_cfg" not in ss:
        load_into_form(default_config())
        ss.method, ss.r, ss.floor_db = METHODS[0], 0, 0.0
    if "pending_r" in ss:
        ss.r = ss.pop("pending_r")
    st.title("GNSS anti-jamming simulator")
    sidebar()
    run, (M, L, K, seed, jam, gps, method, r, floor_db) = scenario_form()
    if ss.get("form_dirty"):
        st.caption("Inputs changed, press Run")
    if ss.get("upload_error"):
        st.error(ss.pop("upload_error"))
    if run or "res" not in ss:  # Run pressed, or first page load
        try:
            run_form(form_to_config(M, L, K, seed, jam, gps), method, r, floor_db)
        except Exception as e:  # bad table values or an invalid scenario: keep the previous results
            st.error(f"Cannot run this scenario: {e}")
        if "pending_r" in ss:
            st.rerun()
    if "res" not in ss:
        return
    res, view, info = ss.res, ss.view, ss.run_info
    banner(res, view)
    metric_row(res, view)
    how = "same scenario, simulation reused" if info["reused"] else f"computed in {info['seconds']:.1f} s"
    st.caption(f"Run {ss.run_id}: {'imported ' + info['source'][5:] if info['source'] != 'form' else how}")
    st.image(ss.sketch_png, width="stretch")
    details(res, view)
    st.caption(footer(ss.stamp))


main()
