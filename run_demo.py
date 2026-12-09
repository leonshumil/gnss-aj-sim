"""Demo on the default scenario: singular-value spectrum, GPS correlation, and the check-6 table."""
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from sim import default_config, metrics, simulate  # noqa: E402
from sim.provenance import footer, png_metadata, stamp  # noqa: E402

FIGS = Path(__file__).parent / "figs"


def save(fig: plt.Figure, path: Path, prov: dict) -> None:
    """Save with the provenance stamp as a footer line and as PNG metadata."""
    fig.text(0.995, 0.005, footer(prov), fontsize=6, color="gray", ha="right", va="bottom")
    fig.savefig(path, dpi=120, metadata=png_metadata(prov))
    plt.close(fig)


def plot_spectrum(out: dict, path: Path, prov: dict) -> None:
    """Singular values of X, XJ and XW on a log axis, with r_true marked."""
    r = out["meta"]["r_true"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, label, style in [("X", "X", "-"), ("XJ", "XJ (jammers)", "--"), ("XW", "XW (noise)", ":")]:
        s = np.linalg.svd(out[key], compute_uv=False)
        ax.semilogy(np.arange(1, s.size + 1), s, style, label=label)
    ax.axvline(r + 0.5, color="k", lw=0.8)
    ax.text(r + 1.5, ax.get_ylim()[1] / 10, f"r_true = {r}")
    ax.axhline(np.sqrt(out["meta"]["cfg"].K), color="gray", lw=0.8)
    ax.set(xlabel="index i", ylabel="sigma_i", title="Singular values (gray: sqrt(K), one noise direction)")
    ax.legend()
    fig.tight_layout()
    save(fig, path, prov)


def plot_correlation(panels: list[tuple[str, dict]], code_delay: float, path: Path, prov: dict) -> None:
    """GPS code-phase correlation, one panel per (title, detect result)."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 7), sharex=True)
    for ax, (title, d) in zip(axes, panels):
        ax.plot(d["corr"] / np.median(d["corr"]), lw=0.6)
        ax.axvline(code_delay, color="r", lw=0.8, ls="--")
        ax.set_title(f"{title}: peak_ratio {d['peak_ratio']:.1f}, detected {d['detected']}")
        ax.set_ylabel("corr / median")
    axes[-1].set_xlabel("code phase (samples); red: true code delay")
    fig.tight_layout()
    save(fig, path, prov)


def main() -> None:
    """Run the default scenario, print the check-6 table, save both figures."""
    t = time.perf_counter()
    cfg = default_config()
    g = cfg.gps[0]
    out = simulate(cfg)
    clean = simulate(replace(cfg, jammers=[]))
    meta = out["meta"]
    U_true, r, cd = meta["U_true"], meta["r_true"], meta["code_delay"][g.prn]

    def detect(X: np.ndarray) -> dict:
        return metrics.detect(X[0], g.prn, cfg.fs, g.doppler_hz, cd)

    Uhat = np.linalg.svd(out["X"], full_matrices=False)[0][:, :r]
    ref, jammed, cleaned = detect(clean["X"]), detect(out["X"]), detect(metrics.project(out["X"], U_true))

    print(f"r_true = {r}; peak_ratio no jammer {ref['peak_ratio']:.1f}, jammed {jammed['peak_ratio']:.1f}")
    print(f"{'method':>7} {'r':>3} {'max_angle':>10} {'resid_jnr':>10} {'gps_loss':>9} {'peak':>7}"
          f" {'detected':>9}")
    for name, U in [("U_true", U_true), ("Uhat", Uhat)]:
        d = detect(metrics.project(out["X"], U))
        print(f"{name:>7} {U.shape[1]:>3} {np.degrees(metrics.max_angle(U, U_true)):>9.2f}d"
              f" {metrics.residual_jnr_db(out['XJ'], U):>8.1f}dB {metrics.gps_loss_db(out['XG'], U):>7.2f}dB"
              f" {d['peak_ratio']:>7.1f} {d['detected']!s:>9}")

    FIGS.mkdir(exist_ok=True)
    prov = stamp()
    plot_spectrum(out, FIGS / "spectrum.png", prov)
    plot_correlation([("no jammer", ref), ("jammer on", jammed), ("jammer on + project(X, U_true)", cleaned)],
                     cd, FIGS / "correlation.png", prov)
    print(footer(prov))
    print(f"saved {FIGS / 'spectrum.png'} and {FIGS / 'correlation.png'} in {time.perf_counter() - t:.1f} s")


if __name__ == "__main__":
    main()
