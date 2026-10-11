"""The bundled part library: SPICE model text and the catalogue agents are shown."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from typing import Any

import yaml

MODELS_DIR = Path(__file__).resolve().parent / "models"
_DEF_RE = re.compile(r"^\s*\.(model|subckt)\s+(\S+)", re.IGNORECASE | re.MULTILINE)


@cache
def library_text() -> str:
    """Every ``.lib`` file in ``models/``, concatenated (inlined into each deck, so the cache key covers it)."""
    parts = [p.read_text(encoding="utf-8").strip() for p in sorted(MODELS_DIR.glob("*.lib"))]
    return "\n".join(parts) + "\n"


@cache
def catalog() -> dict[str, Any]:
    return yaml.safe_load((MODELS_DIR / "catalog.yaml").read_text(encoding="utf-8"))


@cache
def known_models() -> frozenset[str]:
    """Lower-case names of every ``.model`` / ``.subckt`` in the library."""
    return frozenset(m.group(2).lower() for m in _DEF_RE.finditer(library_text()))


def part_info(name: str) -> dict[str, Any] | None:
    key = name.strip().lower()
    for entry in catalog().get("parts", []):
        if str(entry.get("name", "")).lower() == key:
            return dict(entry)
    return None


def catalog_text() -> str:
    """The catalogue as compact prompt text."""
    cat = catalog()
    lines = ["Passives:"]
    lines += [f"  {s}" for s in cat.get("passives", [])]
    lines.append("Sources:")
    lines += [f"  {s}" for s in cat.get("sources", [])]
    lines.append("Library parts (use these names exactly):")
    for e in cat.get("parts", []):
        pins = " ".join(e.get("pins", []))
        params = f" params {e['params']}" if e.get("params") else ""
        lines.append(f"  {e['name']} ({e['letter']}: {pins}){params}: {e.get('description', '')}. e.g. {e.get('line', '')}")
    lines.append("Rules:")
    lines += [f"  - {s}" for s in cat.get("rules", [])]
    return "\n".join(lines)
