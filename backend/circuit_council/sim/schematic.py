"""Render an agent's schemdraw code to SVG inside a sandbox.

The code is model-written, so it is checked against an allowlist before it runs:

- statements: expressions, assignments to plain names, ``with`` / ``for`` / ``if`` blocks; no imports, function or
  class definitions, lambdas, comprehensions, ``del`` or attribute assignment;
- names: the drawing ``d``, ``elm``, ``Drawing`` and a few builtins (called, never passed around), plus names the
  code assigns itself; ``schemdraw`` itself is not available;
- ``elm.<Name>`` only for schemdraw element classes (and ``IcPin``); a method call only for the drawing and
  chaining methods in :data:`METHODS`; any other attribute only as a one-hop anchor read on a drawn element
  (``op.out``, ``R1.end``, ``d.here``), never private, never a file or format method.

It then runs in a fresh ``python -I`` subprocess that receives proxies (only the element classes and a Drawing
factory, not the schemdraw modules), lowers its own resource limits, and on macOS runs under ``sandbox-exec``
with no network, no process creation and writes only into the output directory. The child saves the SVG at the
path we chose and reports the labels it drew.
"""

from __future__ import annotations

import ast
import functools
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_NODES: tuple[type, ...] = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.With, ast.withitem, ast.For, ast.If,
    ast.Call, ast.Attribute, ast.Name, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Compare, ast.List, ast.Tuple,
    ast.Dict, ast.keyword, ast.Load, ast.Store, ast.JoinedStr, ast.FormattedValue, ast.Subscript, ast.Slice,
    ast.BoolOp, ast.IfExp, ast.Pass, ast.Starred, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Break, ast.Continue,
)  # fmt: skip
SAFE_BUILTINS = {
    "range": range, "len": len, "enumerate": enumerate, "zip": zip, "min": min, "max": max, "abs": abs,
    "round": round, "str": str, "float": float, "int": int, "list": list, "dict": dict, "tuple": tuple,
    "bool": bool, "True": True, "False": False, "None": None,
}  # fmt: skip
_CONSTANT_NAMES = frozenset({"True", "False", "None"})
#: the names the code may call (never pass around or reassign)
CALLABLE_NAMES = frozenset((set(SAFE_BUILTINS) - _CONSTANT_NAMES) | {"Drawing"})
BASE_NAMES = frozenset({"elm", "d", "Drawing"} | set(SAFE_BUILTINS))
#: drawing and chaining methods an element or the drawing may call
METHODS = frozenset({
    "add", "anchor", "at", "color", "config", "delta", "dot", "down", "drop", "endpoints", "fill", "flip",
    "gradient_fill", "hold", "idot", "label", "left", "length", "linestyle", "linewidth", "move", "move_from",
    "pin", "pop", "push", "reverse", "right", "scale", "scalex", "scaley", "set_anchor", "shift", "side", "tap",
    "theta", "to", "tox", "toy", "undo", "up", "zorder",
})  # fmt: skip
#: element classes that read files or wrap other drawings: never offered
DENIED_ELEMENTS = frozenset({"ElementImage", "ElementDrawing", "Container", "ElementCompound", "Element", "Element2Term", "ElementTwoport"})
#: helper classes of the element module that are not elements but are needed to draw ICs
EXTRA_ELEMENTS = frozenset({"IcPin"})
#: attributes that reach files, code or object internals (also refused as anchors)
DENIED_ATTRS = frozenset({"save", "format", "format_map", "mro", "subclasses", "get_imagedata", "draw", "open", "write", "read", "exec", "eval", "import_module", "use", "container", "add_svgdef", "interactive", "setup"})
DENIED_KWARGS = frozenset({"file", "fname", "filename", "path", "backend", "canvas", "image", "imgfmt", "key"})
#: keyword arguments the Drawing factory passes on
DRAWING_KWARGS = frozenset({"unit", "fontsize", "font", "color", "lw", "ls", "fill", "margin", "inches_per_unit", "lblofst", "lblsize", "transparent"})
TIMEOUT_S = 20.0
MAX_CODE_CHARS = 12_000
_LABEL_RE = re.compile(r"\.label\(\s*['\"]([^'\"]+)['\"]")
SANDBOX_EXEC = "/usr/bin/sandbox-exec"


@functools.cache
def element_names() -> frozenset[str]:
    """Element classes of ``schemdraw.elements`` the code may use as ``elm.<Name>``."""
    import inspect

    import schemdraw.elements as elm

    names = {
        n for n in dir(elm)
        if not n.startswith("_") and inspect.isclass(getattr(elm, n)) and issubclass(getattr(elm, n), elm.Element)
    }  # fmt: skip
    return frozenset((names - DENIED_ELEMENTS) | {n for n in EXTRA_ELEMENTS if hasattr(elm, n)})


@dataclass
class SchematicResult:
    ok: bool
    svg_path: str | None = None
    labels: list[str] = field(default_factory=list)
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


def _parents(tree: ast.AST) -> dict[int, ast.AST]:
    out: dict[int, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            out[id(child)] = node
    return out


def _attr_problem(node: ast.Attribute, parent: ast.AST | None, assigned: set[str]) -> str | None:
    attr = node.attr
    if attr.startswith("_") or attr in DENIED_ATTRS:
        return f"schematic code may not use .{attr}"
    if isinstance(node.ctx, ast.Store):
        return "schematic code may not assign attributes"
    base = node.value
    if isinstance(base, ast.Name) and base.id == "elm":
        if attr not in element_names():
            return f"elm.{attr} is not a schemdraw element the schematic may use"
        return None
    if isinstance(parent, ast.Call) and parent.func is node:
        if attr not in METHODS:
            return f"schematic code may not call .{attr}() (drawing methods only: up, down, left, right, at, to, label, anchor, ...)"
        return None
    # a data read: only a one-hop anchor of a drawn element or of the drawing (op.out, R1.end, d.here)
    if isinstance(base, ast.Name) and (base.id == "d" or (base.id in assigned and base.id not in BASE_NAMES)):
        return None
    return f"schematic code may only read anchors of a drawn element (e.g. op.out), not .{attr} of an expression"


def _name_problem(node: ast.Name, parent: ast.AST | None, assigned: set[str]) -> str | None:
    name = node.id
    if name.startswith("_"):
        return "schematic code may not use underscore names"
    if isinstance(node.ctx, ast.Store):
        if name in BASE_NAMES and name != "d":
            return f"schematic code may not reassign {name}"
        return None
    if name == "schemdraw":
        return "schemdraw itself is not available: draw on d with elm.<Element>() (Drawing() makes a new drawing)"
    if name not in BASE_NAMES and name not in assigned:
        return f"unknown name {name!r} in schematic code (only elm, d, Drawing and simple builtins are available)"
    if name == "elm" and not (isinstance(parent, ast.Attribute) and parent.value is node):
        return "elm may only be used as elm.<Element>"
    if name in CALLABLE_NAMES and not (isinstance(parent, ast.Call) and parent.func is node):
        return f"{name} may only be called, not passed around"
    return None


def check_code(code: str) -> str | None:
    """Return a reason the code is not allowed, or None."""
    if len(code) > MAX_CODE_CHARS:
        return f"schematic code is too long ({len(code)} chars)"
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"syntax error in schematic code: {exc.msg} (line {exc.lineno})"
    assigned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
    parents = _parents(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            return f"schematic code may not use {type(node).__name__}"
        parent = parents.get(id(node))
        if isinstance(node, ast.Attribute) and (why := _attr_problem(node, parent, assigned)):
            return why
        if isinstance(node, ast.Name) and (why := _name_problem(node, parent, assigned)):
            return why
        if isinstance(node, ast.Call):
            f = node.func
            unknown = isinstance(f, ast.Name) and f.id not in BASE_NAMES and f.id not in assigned  # reported as a name
            if not (unknown or isinstance(f, ast.Attribute) or (isinstance(f, ast.Name) and f.id in CALLABLE_NAMES)):
                return "schematic code may only call elm.<Element>(...), drawing methods and simple builtins"
        if isinstance(node, ast.keyword) and (node.arg is None or node.arg in DENIED_KWARGS):
            return f"schematic code may not pass {node.arg}=" if node.arg else "schematic code may not pass **kwargs"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "{" in node.value and "}" in node.value and "." in node.value:
            return "schematic code may not use format fields in strings"
    return None


def _sandbox_profile(out_dir: Path, pkg_root: str) -> str:
    """macOS seatbelt profile: no network, no new processes, writes only into ``out_dir``, and nothing under the
    home directory is readable except the Python install, the package and ``out_dir``."""

    def lit(p: str) -> str:
        return json.dumps(p)  # a double-quoted string with backslashes and quotes escaped

    exe = {sys.executable, os.path.realpath(sys.executable)}
    readable = {os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix), os.path.realpath(pkg_root), os.path.realpath(out_dir)}
    home = os.path.realpath(os.path.expanduser("~"))
    return "\n".join([
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny process-fork)",
        "(deny process-exec*)",
        "(allow process-exec* " + " ".join(f"(literal {lit(e)})" for e in sorted(exe)) + ")",
        "(deny file-write*)",
        f"(allow file-write* (subpath {lit(os.path.realpath(out_dir))}) (literal \"/dev/null\"))",
        f"(deny file-read* (subpath {lit(home)}))",
        "(allow file-read* " + " ".join(f"(subpath {lit(p)})" for p in sorted(readable)) + ")",
    ])  # fmt: skip


def _command(out_dir: Path, pkg_root: str) -> list[str]:
    cmd = [sys.executable, "-I", "-B", "-m", "circuit_council.sim.schematic_child"]
    if sys.platform == "darwin" and os.path.exists(SANDBOX_EXEC) and os.environ.get("CC_SCHEMATIC_SANDBOX", "1") != "0":
        return [SANDBOX_EXEC, "-p", _sandbox_profile(out_dir, pkg_root), *cmd]
    return cmd


def render_schematic(code: str, path: Path, timeout_s: float = TIMEOUT_S) -> SchematicResult:
    """Check the code, then run it in a fresh, sandboxed ``python -I`` subprocess (killed after ``timeout_s``)."""
    reason = check_code(code)
    if reason:
        return SchematicResult(ok=False, error=reason)
    path = Path(path).resolve()
    out_dir = path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_root = str(Path(__file__).resolve().parents[2])  # .../backend, so the child can import circuit_council
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": pkg_root, "HOME": str(out_dir), "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(out_dir), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            _command(out_dir, pkg_root), input=json.dumps({"code": code, "path": str(path)}), capture_output=True,
            text=True, timeout=timeout_s, env=env, cwd=str(out_dir),
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return SchematicResult(ok=False, error=f"schematic code did not finish in {timeout_s:g} s")
    except OSError as exc:
        return SchematicResult(ok=False, error=f"could not start the schematic process: {exc}")
    line = (proc.stdout or "").strip().splitlines()
    if not line:
        return SchematicResult(ok=False, error=f"schematic process ended without a result: {(proc.stderr or '')[-300:]}")
    try:
        result = json.loads(line[-1])
    except json.JSONDecodeError:
        return SchematicResult(ok=False, error="schematic process returned no JSON")
    if not result.get("ok"):
        return SchematicResult(ok=False, error=result.get("error", "schematic failed"))
    labels = [str(x)[:200] for x in (result.get("labels") or _LABEL_RE.findall(code))][:200]
    return SchematicResult(ok=True, svg_path=str(path), labels=labels)


def sandbox_available() -> bool:
    return sys.platform == "darwin" and shutil.which(SANDBOX_EXEC) is not None


def labels_match(labels: list[str], refs: list[str]) -> list[str]:
    """Netlist refs that never appear as a label in the drawing (a warning for the agent)."""
    low = {lab.strip().lower() for lab in labels}
    return [r for r in refs if r.lower() not in low and not any(r.lower() in lab for lab in low)]
