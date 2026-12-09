"""Part 9: scenario sketch draws for typical and crowded configs, with no overlapping labels."""
from dataclasses import replace
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from sim import Gps, Jammer, default_config  # noqa: E402
from sim.sketch import draw_scenario  # noqa: E402


def four_jammers_two_sats():
    cfg = default_config()
    cfg.jammers += [Jammer(-10.0, 50.0, "narrow", offset_hz=-1.3e6, group=1),
                    Jammer(60.0, 55.0, "wide", offset_hz=1.0e6, bw_hz=0.5e6)]
    cfg.jammers[0].rate_deg_s = 1000.0
    cfg.gps.append(Gps(7, -60.0, doppler_hz=-2500.0))
    return cfg


def crowded():
    cfg = four_jammers_two_sats()
    cfg.jammers += [Jammer(a, 40.0, "narrow", offset_hz=0.2e6, group=1) for a in (32.0, 35.0, 88.0)]
    cfg.gps += [Gps(3, 28.0), Gps(4, -88.0), Gps(5, 2.0)]
    return cfg


CASES = {"default": default_config, "no jammers": lambda: replace(default_config(), jammers=[]),
         "4 jammers + 2 sats": four_jammers_two_sats, "crowded": crowded}


@pytest.mark.parametrize("name", CASES)
def test_draw_scenario(name):
    fig = draw_scenario(CASES[name]())
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()
    labels = [t for ax in fig.axes for t in ax.texts if t.get_gid() == "label"]
    boxes = [t.get_window_extent(renderer) for t in labels]
    clashes = [(a.get_text(), b.get_text()) for (a, ba), (b, bb) in combinations(zip(labels, boxes), 2)
               if ba.overlaps(bb)]
    plt.close(fig)
    assert labels and not clashes
