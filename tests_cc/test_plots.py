import numpy as np
from circuit_council.sim.plots import scope_scale


def test_scope_centres_on_an_offset_signal():
    t = np.linspace(0, 1e-3, 1001)
    v = 4.5 + 0.1 * np.sin(2 * np.pi * 5e3 * t)  # single-supply signal riding on 4.5 V
    vdiv, centre = scope_scale(t, [v])
    assert vdiv <= 0.05 and abs(centre - 4.5) <= vdiv
    assert centre - 4 * vdiv <= v.min() and v.max() <= centre + 4 * vdiv
    # two channels: both stay on screen
    w = 0.5 * np.sin(2 * np.pi * 5e3 * t)
    vdiv2, centre2 = scope_scale(t, [v, w])
    assert centre2 - 4 * vdiv2 <= w.min() and v.max() <= centre2 + 4 * vdiv2
    # a flat trace still gets a sensible screen around its level
    vdiv3, centre3 = scope_scale(t, [np.full_like(t, 2.0)])
    assert centre3 - 4 * vdiv3 <= 2.0 <= centre3 + 4 * vdiv3
