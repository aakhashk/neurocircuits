"""Pure design equations (SPEC 8.1): E-series generation, kit rounding, MFB band-pass, TIA, gain, detector.

No SPICE, no Pydantic models beyond what the callers pass in; everything here is unit-tested in isolation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

__all__ = [
    "E12",
    "E24",
    "E_SERIES",
    "MfbResistors",
    "mfb_gain_at",
    "mfb_inverse",
    "mfb_inverse_unequal",
    "mfb_resistors",
    "nearest_available",
    "noninverting_gain",
    "noninverting_rf",
    "peak_detector_tau",
    "relative_error",
    "ceil_series_value",
    "series_values",
    "tia_bandwidth_hz",
    "tia_gain_v_per_a",
    "total_rounding_error",
]

E12: tuple[float, ...] = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)
E24: tuple[float, ...] = (
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
)  # fmt: skip
E_SERIES: dict[str, tuple[float, ...]] = {"E12": E12, "E24": E24}


def series_values(series: str = "E12", v_min: float = 100.0, v_max: float = 1e6) -> list[float]:
    """Every ``series`` value in ``[v_min, v_max]`` across decades, ascending (``100 .. 1e6`` -> 49 E12 values).

    Values are rounded to 12 significant digits so that ``1e-8`` style capacitor lists compare equal.
    """
    try:
        base = E_SERIES[series.upper()]
    except KeyError:
        raise ValueError(f"unknown series {series!r}; choose one of {sorted(E_SERIES)}") from None
    if v_min <= 0 or v_max < v_min:
        raise ValueError("series_values needs 0 < v_min <= v_max")
    out: list[float] = []
    lo = math.floor(math.log10(v_min)) - 1
    hi = math.ceil(math.log10(v_max)) + 1
    for exp in range(lo, hi + 1):
        for b in base:
            v = float(f"{b * 10.0**exp:.12g}")
            if v_min * (1 - 1e-9) <= v <= v_max * (1 + 1e-9):
                out.append(v)
    return out


def ceil_series_value(value: float, series: str = "E12") -> float:
    """The smallest ``series`` value at or above ``value`` (``8.23e-12`` -> ``1e-11``, ``2.2e-11`` -> ``2.2e-11``)."""
    if not (value > 0 and math.isfinite(value)):
        raise ValueError("ceil_series_value needs a positive finite value")
    for v in series_values(series, value / 10.0, value * 10.0):
        if v >= value * (1 - 1e-9):
            return v
    raise ValueError(f"no {series} value at or above {value:g}")  # pragma: no cover - a decade always has one


def relative_error(chosen: float, ideal: float) -> float:
    """``|chosen - ideal| / ideal`` (0 when ideal is 0 and chosen is 0; inf when only ideal is 0)."""
    if ideal == 0:
        return 0.0 if chosen == 0 else math.inf
    return abs(chosen - ideal) / abs(ideal)


def nearest_available(value: float, available: Iterable[float]) -> float:
    """The kit value with the smallest relative error to ``value`` (ties -> the smaller value)."""
    best: float | None = None
    best_err = math.inf
    for v in sorted(float(a) for a in available):
        err = relative_error(v, value)
        if err < best_err:
            best, best_err = v, err
    if best is None:
        raise ValueError("nearest_available needs a non-empty list of available values")
    return best


def total_rounding_error(ideal: Sequence[float], chosen: Sequence[float]) -> float:
    """Sum of relative rounding errors over matched pairs."""
    if len(ideal) != len(chosen):
        raise ValueError("ideal and chosen must have the same length")
    return float(sum(relative_error(c, i) for i, c in zip(ideal, chosen, strict=True)))


# --- MFB band-pass, equal capacitors (SPEC 8.1) --------------------------------------------------------


class MfbResistors(tuple[float, float, float]):
    """``(R1, R2, R3)`` in ohms, with named access."""

    __slots__ = ()

    @property
    def r1(self) -> float:
        return self[0]

    @property
    def r2(self) -> float:
        return self[1]

    @property
    def r3(self) -> float:
        return self[2]


def mfb_resistors(f0: float, q: float, gain: float, c: float) -> MfbResistors:
    """Ideal ``R1, R2, R3`` for the equal-C multiple-feedback band-pass (SPEC 8.1):

    ``w0 = 2*pi*f0; R1 = Q/(w0*C*gain); R2 = Q/(w0*C*(2*Q^2 - gain)); R3 = 2*Q/(w0*C)``.
    Requires ``2*Q^2 > gain``; ``gain`` is the mid-band magnitude (positive number).
    """
    if f0 <= 0 or q <= 0 or gain <= 0 or c <= 0:
        raise ValueError("mfb_resistors needs f0, Q, gain and C all > 0")
    if 2 * q * q <= gain:
        raise ValueError(f"MFB band-pass needs 2*Q^2 > gain (Q={q:g}, gain={gain:g})")
    w0 = 2 * math.pi * f0
    r1 = q / (w0 * c * gain)
    r2 = q / (w0 * c * (2 * q * q - gain))
    r3 = 2 * q / (w0 * c)
    return MfbResistors((r1, r2, r3))


def mfb_inverse(r1: float, r2: float, r3: float, c: float) -> tuple[float, float, float]:
    """``(f0, Q, gain)`` realised by ``R1, R2, R3`` with equal capacitors ``C`` (exact inverse of
    :func:`mfb_resistors`; also valid for rounded values).

    From the MFB transfer function ``H(s) = -(s/(R1 C)) / (s^2 + s*2/(R3 C) + (R1+R2)/(R1 R2 R3 C^2))``:
    ``w0^2 = (R1+R2)/(R1 R2 R3 C^2)``, ``Q = w0 R3 C / 2``, ``gain = R3 / (2 R1)``.
    """
    if min(r1, r2, r3, c) <= 0:
        raise ValueError("mfb_inverse needs R1, R2, R3 and C all > 0")
    return mfb_inverse_unequal(r1, r2, r3, c, c)


def mfb_inverse_unequal(r1: float, r2: float, r3: float, c1: float, c2: float) -> tuple[float, float, float]:
    """``(f0, Q, gain)`` of the MFB band-pass with ``C1`` from the R1/R2 junction to the output and ``C2`` from
    that junction to the inverting input (the template's netlist), for any ``C1``, ``C2``.

    ``H(s) = -(s/(R1 C1)) / (s^2 + s (C1+C2)/(C1 C2 R3) + (R1+R2)/(R1 R2 R3 C1 C2))``, so
    ``w0^2 = (R1+R2)/(R1 R2 R3 C1 C2)``, ``Q = w0 R3 C1 C2/(C1+C2)``, ``gain = R3 C2/(R1 (C1+C2))``;
    with ``C1 = C2`` these reduce to :func:`mfb_inverse` (SPEC 8.1). Faulted and Monte Carlo stages have
    unequal capacitors, where a geometric-mean ``C`` gets ``f0`` right but ``Q`` and ``gain`` wrong.
    """
    if min(r1, r2, r3, c1, c2) <= 0:
        raise ValueError("mfb_inverse_unequal needs R1, R2, R3, C1 and C2 all > 0")
    w0 = math.sqrt((r1 + r2) / (r1 * r2 * r3 * c1 * c2))
    f0 = w0 / (2 * math.pi)
    q = w0 * r3 * c1 * c2 / (c1 + c2)
    gain = r3 * c2 / (r1 * (c1 + c2))
    return f0, q, gain


def mfb_gain_at(f_hz: float, f0: float, q: float, gain: float) -> float:
    """Magnitude of a band-pass with centre ``f0``, quality ``q`` and mid-band ``gain`` at ``f_hz``:
    ``gain / sqrt(1 + Q^2 (f/f0 - f0/f)^2)``."""
    if f_hz <= 0 or f0 <= 0 or q <= 0:
        raise ValueError("mfb_gain_at needs f, f0 and Q > 0")
    x = f_hz / f0 - f0 / f_hz
    return gain / math.sqrt(1 + (q * x) ** 2)


# --- TIA, gain stage, detector -----------------------------------------------------------------------


def tia_gain_v_per_a(rf: float) -> float:
    """Transimpedance: volts out per ampere in (``V(tia_out) - vref = -I * Rf``)."""
    if rf <= 0:
        raise ValueError("Rf must be > 0")
    return rf


def tia_bandwidth_hz(rf: float, cf: float | None) -> float:
    """-3 dB corner of the TIA set by the feedback capacitor (``inf`` without one)."""
    if cf is None or cf <= 0:
        return math.inf
    return 1 / (2 * math.pi * rf * cf)


def noninverting_gain(rf: float, rg: float) -> float:
    """``1 + Rf/Rg`` (``rf = 0`` is a follower)."""
    if rg <= 0 or rf < 0:
        raise ValueError("noninverting_gain needs Rg > 0 and Rf >= 0")
    return 1 + rf / rg


def noninverting_rf(gain: float, rg: float) -> float:
    """``Rf = (gain - 1) * Rg`` (SPEC 8.1)."""
    if gain < 1:
        raise ValueError("a non-inverting stage cannot have gain < 1")
    return (gain - 1) * rg


def peak_detector_tau(r: float, c: float) -> float:
    """Envelope time constant ``R * C`` in seconds."""
    if r <= 0 or c <= 0:
        raise ValueError("peak_detector_tau needs R and C > 0")
    return r * c
