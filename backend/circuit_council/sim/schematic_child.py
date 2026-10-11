"""Child process for :mod:`circuit_council.sim.schematic`: reads ``{"code", "path"}`` as JSON on stdin, runs the
(already checked) schemdraw code, saves the SVG and prints one JSON line ``{"ok", "labels", "error"}``.

The code sees only proxies: ``elm`` holds just the allowed element classes, ``Drawing`` is a factory that passes
on drawing options only, and ``d`` is the drawing; the schemdraw modules themselves are never in scope. Before
the code runs the process lowers its own limits (CPU time, file size, open files, no new processes). It is
started with ``python -I`` (and on macOS under ``sandbox-exec``) by the parent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

SAFE_BUILTINS = {
    "range": range, "len": len, "enumerate": enumerate, "zip": zip, "min": min, "max": max, "abs": abs,
    "round": round, "str": str, "float": float, "int": int, "list": list, "dict": dict, "tuple": tuple,
    "bool": bool, "True": True, "False": False, "None": None,
}  # fmt: skip
CPU_S = 15
MAX_FILE_BYTES = 20_000_000
MAX_MEMORY_BYTES = 2_000_000_000


def limit_resources() -> None:
    """Lower this process's limits before untrusted code runs (each one best effort: macOS ignores some)."""
    try:
        import resource
    except ImportError:  # pragma: no cover - not on POSIX
        return
    for name, value in (("RLIMIT_CPU", CPU_S), ("RLIMIT_FSIZE", MAX_FILE_BYTES), ("RLIMIT_NOFILE", 64), ("RLIMIT_NPROC", 0), ("RLIMIT_AS", MAX_MEMORY_BYTES)):
        res = getattr(resource, name, None)
        if res is None:
            continue
        try:
            soft, hard = resource.getrlimit(res)
            cap = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(res, (cap, cap))
        except (ValueError, OSError):
            pass


def main() -> int:
    req = json.loads(sys.stdin.read() or "{}")
    code, path = str(req.get("code", "")), str(req.get("path", ""))
    try:
        import schemdraw
        import schemdraw.elements as elements

        from circuit_council.sim.schematic import DRAWING_KWARGS, check_code, element_names

        reason = check_code(code)  # checked again here: the child never runs code the parent would refuse
        if reason:
            print(json.dumps({"ok": False, "error": reason}))
            return 0
        schemdraw.use("svg")
        allowed = element_names()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        limit_resources()

        def drawing_factory(**kw: object) -> schemdraw.Drawing:
            return schemdraw.Drawing(**{k: v for k, v in kw.items() if k in DRAWING_KWARGS})

        elm = SimpleNamespace(**{n: getattr(elements, n) for n in sorted(allowed)})
        d = drawing_factory()
        ns: dict[str, object] = {"__builtins__": dict(SAFE_BUILTINS), "elm": elm, "d": d, "Drawing": drawing_factory}
        exec(compile(code, "<schematic>", "exec"), ns)  # noqa: S102 - allowlisted by check_code, proxies only
        drawing = ns.get("d")
        if not isinstance(drawing, schemdraw.Drawing):
            print(json.dumps({"ok": False, "error": "the code must leave the drawing in a variable named d"}))
            return 0
        if not drawing.elements:
            print(json.dumps({"ok": False, "error": "the drawing has no elements"}))
            return 0
        drawing.save(path)
        labels: list[str] = []
        for e in drawing.elements:
            for lab in getattr(e, "_userlabels", []) or []:
                text = getattr(lab, "label", None)
                if isinstance(text, str):
                    labels.append(text)
        print(json.dumps({"ok": True, "labels": labels}))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"schematic code failed: {type(exc).__name__}: {exc}"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
