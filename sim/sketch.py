"""Scenario sketch drawn from a Config alone (no simulation): array, sources on the sky, and their spectra."""
import string

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle
from matplotlib.text import Text

from .config import Config, Jammer

COLORS = {"jammer": "#D85A30", "gps": "#1D9E75", "noise": "#888780", "after": "#378ADD"}
CA_HALF_WIDTH_MHZ = 1.023
LABEL_R0, LABEL_DR = 1.07, 0.11  # first label radius and radial step when labels would collide
MIN_SWEEP_DEG = 4.0  # shortest drawn sweep arrow, so slow movers stay visible


def _sky(angle_deg: float | np.ndarray, r: float | np.ndarray = 1.0) -> tuple:
    """Point(s) on the sky half-circle: angle from broadside (straight up), radius r."""
    a = np.deg2rad(angle_deg)
    return r * np.sin(a), r * np.cos(a)


def _fmt_mhz(hz: float) -> str:
    """Frequency in MHz, signed, compact."""
    return f"{hz / 1e6:+g} MHz"


def sweep_end(j: Jammer, cfg: Config) -> float:
    """Angle of a moving jammer at the end of the record, clipped to [-90, 90] deg."""
    return float(np.clip(j.angle_deg + j.rate_deg_s * (cfg.K + cfg.L - 2) / cfg.fs, -90, 90))


def _jammer_label(i: int, j: Jammer, cfg: Config, letter: str | None) -> str:
    """Label text of jammer i (1-based)."""
    tag = f"J{i}" + (f" [{letter}]" if letter else "")
    angle = f"{j.angle_deg:g} to {sweep_end(j, cfg):.3g} deg" if j.rate_deg_s else f"{j.angle_deg:g} deg"
    at = f" at {_fmt_mhz(j.offset_hz)}" if j.offset_hz else ""
    band = _fmt_mhz(j.offset_hz) if j.kind == "narrow" else f"{j.bw_hz / 1e6:g} MHz{at}"
    return f"{tag} {j.kind}, {angle}, {j.jnr_db:g} dB, {band}"


def _overlaps(a: Text, placed: list[Text], renderer) -> bool:
    """True if text a's box overlaps any already placed text."""
    box = a.get_window_extent(renderer).expanded(1.04, 1.15)
    return any(box.overlaps(p.get_window_extent(renderer)) for p in placed)


def _place_sky_labels(ax: plt.Axes, items: list[tuple[float, str, str]], renderer,
                      obstacles: list[Text]) -> list[Text]:
    """Labels at their angles; neighbours within 10 deg alternate heights, then step outward until clear."""
    placed: list[Text] = list(obstacles)
    prev_angle, prev_level = None, -1
    for angle, text, color in sorted(items, key=lambda it: it[0]):
        level = (prev_level + 1) % 2 if prev_angle is not None and angle - prev_angle < 10 else 0
        prev_angle, prev_level = angle, level
        ha = "center" if abs(angle) < 8 else ("left" if angle > 0 else "right")
        t = ax.text(0, 0, text, color=color, fontsize=8, ha=ha, va="bottom" if abs(angle) < 60 else "center",
                    gid="label")
        r = LABEL_R0 + level * LABEL_DR
        for _ in range(12):
            t.set_position(_sky(angle, r))
            if not _overlaps(t, placed, renderer):
                break
            r += LABEL_DR
        placed.append(t)
    return placed


def _draw_sky(ax: plt.Axes, cfg: Config, fg: str, renderer) -> None:
    """Upper panel: arc, broadside, array, jammer and GPS directions with labels."""
    ax.set(xlim=(-2.3, 2.3), ylim=(-0.3, 1.55), aspect="equal")
    ax.axis("off")
    ax.apply_aspect()  # fix the final data->pixel mapping before labels are measured
    arc = np.linspace(-90, 90, 361)
    ax.plot(*_sky(arc), color=fg, lw=0.8, alpha=0.5)
    ax.plot([0, 0], [0, 1], color=fg, lw=0.8, ls="--", alpha=0.5)
    obstacles = [ax.text(*_sky(a, 1.03), f"{a:+d}", color=fg, fontsize=7, alpha=0.7, ha="center", va="bottom")
                 for a in (-90, 90)]
    ax.plot(np.linspace(-0.12, 0.12, cfg.M), np.zeros(cfg.M), "s", color=fg, ms=4)
    caption = f"{cfg.M} antennas, λ/2 apart, L = {cfg.L} taps, K = {cfg.K} ({cfg.K / cfg.fs * 1e3:g} ms)"
    obstacles.append(ax.text(0, -0.1, caption, color=fg, fontsize=8, ha="center", va="top"))

    groups = sorted({j.group for j in cfg.jammers if j.group is not None})
    letters = {g: string.ascii_uppercase[k % 26] for k, g in enumerate(groups)}
    items = []
    for i, j in enumerate(cfg.jammers, 1):
        c, letter = COLORS["jammer"], letters.get(j.group)
        if j.kind == "wide":  # symbolic width: wider band, wider wedge
            half = float(np.clip(1.5 + 2 * j.bw_hz / 1e6, 2, 8))
            edge = np.linspace(j.angle_deg - half, j.angle_deg + half, 30)
            ax.add_patch(Polygon(np.column_stack([np.r_[0, _sky(edge)[0]], np.r_[0, _sky(edge)[1]]]),
                                 closed=True, color=c, alpha=0.25, lw=0))
        ax.plot(*zip((0, 0), _sky(j.angle_deg)), color=c, lw=1.0 if j.kind == "narrow" else 1.6)
        ax.plot(*_sky(j.angle_deg), marker=f"${letter}$" if letter else "o", color=c, ms=9 if letter else 6)
        if j.rate_deg_s:
            end = sweep_end(j, cfg)
            drawn = j.angle_deg + np.sign(end - j.angle_deg) * max(abs(end - j.angle_deg), MIN_SWEEP_DEG)
            path = np.linspace(j.angle_deg, drawn, 40)
            ax.plot(*_sky(path, 0.93), color=c, lw=1.2)
            ax.annotate("", xy=_sky(path[-1], 0.93), xytext=_sky(path[-4], 0.93),
                        arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.2})
        items.append((j.angle_deg, _jammer_label(i, j, cfg, letter), c))
    for g in cfg.gps:
        c = COLORS["gps"]
        ax.plot(*zip((0, 0), _sky(g.angle_deg)), color=c, lw=1.0, ls="--")
        ax.plot(*_sky(g.angle_deg), "o", mfc="none", mec=c, ms=7, mew=1.3)
        items.append((g.angle_deg, f"PRN {g.prn}, {g.angle_deg:g} deg, {g.snr_db:g} dB, {g.doppler_hz / 1e3:g} kHz", c))
    _place_sky_labels(ax, items, renderer, obstacles)


def _draw_spectrum(ax: plt.Axes, cfg: Config, fg: str, renderer) -> None:
    """Lower strip: frequency axis with the GPS main lobe and each jammer's spike or band."""
    half = cfg.fs / 2e6
    ax.set(xlim=(-half, half), ylim=(0, 2.4), yticks=[], xlabel="frequency offset from L1 (MHz)")
    if cfg.gps:
        f = np.linspace(-CA_HALF_WIDTH_MHZ, CA_HALF_WIDTH_MHZ, 201)
        ax.plot(f, np.sinc(f / CA_HALF_WIDTH_MHZ) ** 2, color=COLORS["gps"], lw=1.3)
        ax.text(-CA_HALF_WIDTH_MHZ, 0.45, "GPS C/A ", color=COLORS["gps"], fontsize=8, ha="right")
    slots: dict[tuple, list[str]] = {}  # jammers occupying the same spectral slot share one label
    for i, j in enumerate(cfg.jammers, 1):
        slots.setdefault((j.kind, j.offset_hz, j.bw_hz), []).append(f"J{i}")
    placed: list[Text] = []
    for (kind, offset_hz, bw_hz), names in slots.items():
        c, f0 = COLORS["jammer"], offset_hz / 1e6
        if kind == "narrow":
            ax.plot([f0, f0], [0, 1.25], color=c, lw=1.4)
            y = 1.3
        else:
            ax.add_patch(Rectangle((f0 - bw_hz / 2e6, 0), bw_hz / 1e6, 0.85, color=c, alpha=0.3, lw=0))
            y = 0.9
        t = ax.text(f0, y, " ".join(names), color=c, fontsize=8, ha="center", va="bottom", gid="label")
        for _ in range(3):
            if not _overlaps(t, placed, renderer):
                break
            y += 0.45
            t.set_y(y)
        placed.append(t)
    ax.xaxis.label.set_color(fg)
    ax.tick_params(axis="x", colors=fg, labelsize=8)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(fg)
    ax.grid(False)


def draw_scenario(cfg: Config) -> Figure:
    """Sketch of cfg: sky half-circle with array, jammers and satellites on top, their spectra below."""
    fig = plt.figure(figsize=(11, 5.6))
    renderer = fig.canvas.get_renderer()
    fg = plt.rcParams["text.color"]
    _draw_sky(fig.add_axes((0.0, 0.25, 1.0, 0.75)), cfg, fg, renderer)
    _draw_spectrum(fig.add_axes((0.08, 0.08, 0.84, 0.15)), cfg, fg, renderer)
    return fig
