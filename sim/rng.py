"""Independent random streams for noise, each jammer and each GPS satellite."""
import numpy as np

from .config import Config


def make_rngs(cfg: Config) -> dict:
    """Spawn noise / per-jammer / per-satellite generators from cfg.seed."""
    noise_ss, jam_ss, gps_ss = np.random.SeedSequence(cfg.seed).spawn(3)
    return {
        "noise": np.random.default_rng(noise_ss),
        "jam": [np.random.default_rng(s) for s in jam_ss.spawn(len(cfg.jammers))],
        "gps": [np.random.default_rng(s) for s in gps_ss.spawn(len(cfg.gps))],
    }
