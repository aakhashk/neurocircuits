"""Netlists written by agents: parse, check, and assemble into a deck ngspice may run.

Policy: a deck may only simulate. ``.control`` blocks, ``.include``/``.lib`` (the library is inlined), ``.exec``
and friends are refused. Analysis lines in the agent's text are recorded and stripped: the brief decides which
analyses run. Output-only commands (``.print``, ``.plot``, ``.meas`` ...) are dropped with a warning.

ngspice's XSPICE code models can read files (``filesource``, ``d_source``, ``d_state``, ``table2d`` ...), start
programs (``d_process``) or load libraries (``d_cosim``), so ``.model`` types are an allowlist (the SPICE device
types plus a few pure code models), any ``file=`` parameter is refused, and an A element must use an allowed code
model. The title is cleaned to one line, and the assembled deck is scanned again line by line
(:func:`check_deck`) right before ngspice runs it, so no path into the deck can skip these rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from circuit_council.domain.circuit import Part
from circuit_council.domain.errors import DeckRefused
from circuit_council.sim.library import known_models, library_text

ANALYSIS_WORDS = frozenset({".tran", ".ac", ".op", ".dc", ".noise", ".tf", ".pz", ".disto", ".sens", ".four"})
DROP_WORDS = frozenset({".print", ".plot", ".probe", ".meas", ".measure", ".width", ".save", ".end", ".backanno"})
ALLOWED_WORDS = frozenset(
    {".model", ".subckt", ".ends", ".param", ".params", ".func", ".option", ".options", ".ic", ".nodeset", ".temp",
     ".global", ".title"}
)  # fmt: skip
REFUSED_WORDS = frozenset({".control", ".endc", ".include", ".inc", ".lib", ".exec", ".csparam", ".spiceinit"})
ELEMENT_LETTERS = "RCLDQMJXVIEGFHBSKAOTUWYZN"
#: SPICE device model types (``.model NAME TYPE(...)``)
DEVICE_MODEL_TYPES = frozenset(
    {"r", "c", "l", "res", "cap", "ind", "d", "npn", "pnp", "lpnp", "nmos", "pmos", "njf", "pjf", "nmf", "pmf",
     "vdmos", "sw", "csw", "vswitch", "iswitch", "ltra", "urc", "txl", "cpl"}
)  # fmt: skip
#: XSPICE code models that only compute (no files, processes or libraries); the only ones an A element may use
CODE_MODEL_TYPES = frozenset(
    {"gain", "summer", "mult", "divide", "limit", "climit", "pwl", "int", "d_dt", "s_xfer", "slew", "hyst",
     "sine", "triangle", "square", "aswitch", "zener", "adc_bridge", "dac_bridge", "d_and", "d_nand", "d_or",
     "d_nor", "d_xor", "d_xnor", "d_buffer", "d_inverter", "d_tristate", "d_pullup", "d_pulldown", "d_dff",
     "d_jkff", "d_tff", "d_srff", "d_dlatch", "d_srlatch", "d_fdiv", "d_osc"}
)  # fmt: skip
MODEL_TYPES = DEVICE_MODEL_TYPES | CODE_MODEL_TYPES
_MODEL_TYPE_RE = re.compile(r"^\.model\s+(\S+)\s+([A-Za-z_][\w]*)", re.IGNORECASE)
#: ``file=``, ``input_file=``, ``state_file=`` ... (a file argument of any model or source)
_FILE_PARAM_RE = re.compile(r"\b(?:wavefile|(?:\w+_)?file)\s*=", re.IGNORECASE)
_TITLE_RE = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]+")
#: default solver options appended to every deck (agents may add their own .option lines)
DEFAULT_OPTIONS = ".option reltol=1e-3 abstol=1e-10 vntol=1e-6 gmin=1e-12 itl1=400 itl4=100"
GROUND = frozenset({"0", "gnd"})
_NUM_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?[a-z]*$", re.IGNORECASE)
_PARAM_RE = re.compile(r"^[A-Za-z_]\w*\s*=")

_NODE_COUNT: dict[str, int] = {"R": 2, "C": 2, "L": 2, "D": 2, "Q": 3, "M": 4, "J": 3, "V": 2, "I": 2, "B": 2, "S": 4, "F": 2, "H": 2, "E": 2, "G": 2}  # fmt: skip
_MODEL_KINDS = frozenset({"D", "Q", "M", "J", "S"})


@dataclass
class ParsedNetlist:
    title: str
    lines: list[str] = field(default_factory=list, repr=False)
    analyses_found: list[str] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)
    models_used: list[str] = field(default_factory=list)
    defined_models: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def body(self) -> str:
        return "\n".join(self.lines)

    @property
    def ok(self) -> bool:
        return not self.errors


def clean_title(title: str) -> str:
    """One printable line (a newline in the title would put a live line into the deck)."""
    return _TITLE_RE.sub(" ", str(title)).strip()[:80]


def _model_type(line: str) -> tuple[str, str] | None:
    m = _MODEL_TYPE_RE.match(line.strip())
    return (m.group(1).lower(), m.group(2).lower()) if m else None


def _line_refusal(line: str) -> str | None:
    """Why one non-comment deck line may not reach ngspice (dot command, model type, file argument)."""
    if _FILE_PARAM_RE.search(line):
        return "file= arguments are not allowed (models may not read files)"
    if not line.startswith("."):
        return None
    word = line.split(None, 1)[0].lower()
    if word in REFUSED_WORDS:
        return f"{word} is not allowed (the library is built in; no control blocks)"
    if word == ".model":
        mt = _model_type(line)
        if mt is None:
            return "a .model line needs a name and a type"
        if mt[1] not in MODEL_TYPES:
            return f".model type {mt[1]!r} is not allowed (only SPICE device types and pure XSPICE code models)"
    return None


def _a_element_refusal(model: str | None, model_types: dict[str, str]) -> str | None:
    if model is None:
        return "an A element needs a model"
    mtype = model_types.get(model.lower())
    if mtype is None:
        return f"A element model {model!r} is not defined by a .model line"
    if mtype not in CODE_MODEL_TYPES:
        return f"A element model type {mtype!r} is not allowed"
    return None


def check_deck(text: str) -> None:
    """Scan a complete deck (title, library, netlist, options, analysis) line by line with the same rules as
    :func:`parse_netlist`; raise :class:`DeckRefused` on the first violation. The first line is ngspice's title
    and is never interpreted."""
    lines = [ln.strip() for ln in _join_continuations(text)[1:]]
    allowed = ALLOWED_WORDS | ANALYSIS_WORDS | {".end"}
    model_types: dict[str, str] = {}
    a_models: list[str | None] = []
    for line in lines:
        if not line or line.startswith("*"):
            continue
        why = _line_refusal(line)
        if why is None and line.startswith(".") and line.split(None, 1)[0].lower() not in allowed:
            why = f"unknown dot command {line.split(None, 1)[0].lower()}"
        if why is not None:
            raise DeckRefused(f"deck refused: {why}")
        if line.lower().startswith(".model"):
            mt = _model_type(line)
            if mt is not None:
                model_types[mt[0]] = mt[1]
        elif line[0].upper() == "A":
            toks = line.split()
            a_models.append(toks[-1] if len(toks) > 1 else None)
    for model in a_models:
        why = _a_element_refusal(model, model_types)
        if why is not None:
            raise DeckRefused(f"deck refused: {why}")


def _join_continuations(text: str) -> list[str]:
    out: list[str] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.rstrip()
        if line.lstrip().startswith("+") and out:
            out[-1] = out[-1] + " " + line.lstrip()[1:].strip()
        else:
            out.append(line)
    return out


def _is_value(tok: str) -> bool:
    return bool(_NUM_RE.match(tok)) or tok.startswith("{") or tok.startswith("'")


def _looks_like_element(tokens: list[str]) -> bool:
    """True when a first line parses as a device, False when it is free text (a title)."""
    if not tokens:
        return False
    first = tokens[0]
    if not re.match(r"^[A-Za-z][A-Za-z0-9_]*$", first):
        return False
    kind = first[0].upper()
    if kind not in ELEMENT_LETTERS:
        return False
    n = _NODE_COUNT.get(kind)
    if n is None:
        return len(tokens) >= 3
    if len(tokens) < n + 2:
        return False
    extra = tokens[n + 2 :]
    if kind in ("R", "C", "L") and not _is_value(tokens[n + 1]):
        return False
    if kind in ("R", "C", "L", "V", "I") and any(not (_PARAM_RE.match(t) or _is_value(t) or "(" in t or ")" in t) for t in extra):
        return False
    return True


def _part_from(tokens: list[str]) -> Part | None:
    ref = tokens[0]
    kind = ref[0].upper()
    if kind == "X":
        rest = tokens[1:]
        idx = len(rest) - 1
        while idx > 0 and (("=" in rest[idx]) or rest[idx].upper().startswith("PARAMS")):
            idx -= 1
        if idx < 1:
            return None
        return Part(ref=ref, kind="X", nodes=[t.lower() for t in rest[:idx]], value="", model=rest[idx])
    n = _NODE_COUNT.get(kind)
    if n is None:
        return Part(ref=ref, kind="other", nodes=[], value=" ".join(tokens[1:]))
    nodes = [t.lower() for t in tokens[1 : 1 + n]]
    rest = tokens[1 + n :]
    model = None
    if kind in _MODEL_KINDS:
        for t in rest:
            if "=" not in t and not _is_value(t):
                model = t
                break
    if kind in ("E", "G") and len(rest) >= 2 and not any("=" in t for t in rest[:2]) and not _is_value(rest[0]):
        nodes += [t.lower() for t in rest[:2]]
        rest = rest[2:]
    value = " ".join(rest) if kind not in _MODEL_KINDS else " ".join(t for t in rest if t != model)
    return Part(ref=ref, kind=kind, nodes=nodes, value=value, model=model)  # type: ignore[arg-type]


def parse_netlist(text: str, title: str = "Circuit Council") -> ParsedNetlist:
    """Split an agent's netlist into checked lines, parts, nodes and the analysis lines it contained."""
    p = ParsedNetlist(title=clean_title(title))
    lines = [ln for ln in _join_continuations(text)]
    # drop leading blanks
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        p.errors.append("the netlist is empty")
        return p
    first = lines[0].strip()
    if first.startswith("*"):
        p.title = clean_title(first.lstrip("* ").strip()) or p.title
        lines = lines[1:]
    elif not first.startswith(".") and not _looks_like_element(first.split()):
        p.title = clean_title(first)
        lines = lines[1:]
    defined: list[str] = []
    model_types: dict[str, str] = {}
    a_models: list[str | None] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("*"):
            p.lines.append(line)
            continue
        if ";" in line and not line.startswith("B") and "=" not in line.split(";")[0]:
            line = line.split(";", 1)[0].rstrip()  # trailing comment
        why = _line_refusal(line)
        if why is not None:
            raise DeckRefused(f"netlist refused: {why}")
        if line.startswith("."):
            word = line.split(None, 1)[0].lower()
            if word in ANALYSIS_WORDS:
                p.analyses_found.append(line)
                continue
            if word in DROP_WORDS:
                p.warnings.append(f"dropped {word} line (the app measures the results itself)")
                continue
            if word not in ALLOWED_WORDS:
                raise DeckRefused(f"netlist refused: unknown dot command {word}")
            if word in (".model", ".subckt"):
                toks = line.split()
                if len(toks) > 1:
                    defined.append(toks[1].lower())
                mt = _model_type(line) if word == ".model" else None
                if mt is not None:
                    model_types[mt[0]] = mt[1]
            p.lines.append(line)
            continue
        tokens = line.split()
        if tokens[0][0].upper() not in ELEMENT_LETTERS:
            p.errors.append(f"not a SPICE element line: {line[:60]!r}")
            continue
        if tokens[0][0].upper() == "A":
            a_models.append(tokens[-1] if len(tokens) > 1 else None)
        part = _part_from(tokens)
        if part is None:
            p.errors.append(f"could not read element line: {line[:60]!r}")
            continue
        p.parts.append(part)
        p.lines.append(line)
    p.defined_models = defined
    for model in a_models:
        why = _a_element_refusal(model, model_types)
        if why is not None:
            raise DeckRefused(f"netlist refused: {why}")
    seen: list[str] = []
    for part in p.parts:
        for n in part.nodes:
            if n not in GROUND and n not in seen:
                seen.append(n)
    p.nodes = seen
    library = known_models()
    for part in p.parts:
        if part.model and part.model.lower() not in p.models_used:
            p.models_used.append(part.model.lower())
    unknown = [m for m in p.models_used if m not in library and m not in defined]
    for m in unknown:
        p.errors.append(f"unknown part model {m!r}: it is not in the library")
    refs = [x.ref.lower() for x in p.parts]
    dupes = sorted({r for r in refs if refs.count(r) > 1})
    for r in dupes:
        p.errors.append(f"duplicate element name {r!r}")
    if not p.parts:
        p.errors.append("the netlist has no elements")
    if "0" not in {n for part in p.parts for n in part.nodes} and "gnd" not in {n for part in p.parts for n in part.nodes}:
        p.errors.append("no ground: connect node 0 somewhere")
    return p


def build_deck(parsed: ParsedNetlist, analysis_line: str, options: str = DEFAULT_OPTIONS) -> str:
    """The full text ngspice runs: title, library, the agent's lines, options, one analysis, ``.end``."""
    head = f"* {clean_title(parsed.title)}"
    return "\n".join([head, library_text().rstrip(), parsed.body, options, analysis_line, ".end", ""])
