"""Turn a payload holding Pydantic models, paths, datetimes, numpy arrays or scalars into plain JSON types.

Used by :class:`app.domain.events.Event` so that every event sink (the JSONL log and the list-backed fakes
in tests) sees the same plain-JSON payload, and by :mod:`app.runs` before writing a line.
"""

from __future__ import annotations

from typing import Any

from pydantic_core import to_jsonable_python


def _is_complex_array(value: Any) -> bool:
    dtype = getattr(value, "dtype", None)
    return dtype is not None and getattr(dtype, "kind", "") == "c"


def _complex_pair(value: Any) -> dict[str, Any]:
    return {"re": value.real, "im": value.imag}


def _pre(value: Any) -> Any:
    """Walk containers and replace complex scalars/arrays with ``{"re", "im"}`` before pydantic sees them.

    pydantic_core serializes ``complex`` as ``"1+2j"`` strings; the explicit pair is easier for the frontend
    and the report to consume and does not lose precision.
    """
    if isinstance(value, dict):
        return {k: _pre(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_pre(v) for v in value]
    if isinstance(value, complex):  # also numpy complex scalars (they subclass complex)
        return _complex_pair(value)
    if _is_complex_array(value):
        return {"re": value.real.tolist(), "im": value.imag.tolist()}
    return value


def _fallback(value: Any) -> Any:
    """Called by pydantic_core for anything it cannot serialize: numpy arrays and scalars, then ``str``."""
    tolist = getattr(value, "tolist", None)  # numpy arrays (any shape) and numpy scalars
    if callable(tolist):
        return _pre(tolist())
    return str(value)


def jsonable(payload: Any) -> Any:
    """Serialize ``payload`` to plain JSON types (dicts, lists, str, int, float, bool, None)."""
    return to_jsonable_python(_pre(payload), fallback=_fallback)
