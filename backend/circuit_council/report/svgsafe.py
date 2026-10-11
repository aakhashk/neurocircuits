"""Allowlist sanitiser for the schematic SVGs before they are inlined into a page or copied into a report.

The SVG comes from the schematic subprocess, which runs model-written code, so its content is untrusted. Only
plain drawing elements and presentation attributes survive; scripts, event handlers, links, external references,
``<style>``/``<foreignObject>`` and anything with ``url(...)`` are dropped. The result is rebuilt from the parsed
tree (text and attribute values escaped), never passed through as a string.
"""

from __future__ import annotations

import logging
import re
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

log = logging.getLogger(__name__)
SVG_NS = "http://www.w3.org/2000/svg"
XML_NS = "http://www.w3.org/XML/1998/namespace"
ALLOWED_TAGS = frozenset({"svg", "g", "path", "line", "polyline", "polygon", "rect", "circle", "ellipse", "text", "tspan", "title", "desc"})
ALLOWED_ATTRS = frozenset({
    "cx", "cy", "d", "dominant-baseline", "dx", "dy", "fill", "fill-opacity", "font-family", "font-size",
    "font-style", "font-weight", "height", "opacity", "points", "r", "rx", "ry", "stroke", "stroke-dasharray",
    "stroke-linecap", "stroke-linejoin", "stroke-opacity", "stroke-width", "style", "text-anchor", "transform",
    "viewBox", "width", "x", "x1", "x2", "y", "y1", "y2", "lang",
})  # fmt: skip
#: attribute values may hold numbers, colours, font names and simple transforms; nothing that can load or run
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9 \t\n.,:;#%+\-()'\"_/]*$")
_BAD_VALUE = re.compile(r"url\s*\(|expression\s*\(|javascript:|@import|\\", re.IGNORECASE)
MAX_SVG_BYTES = 2_000_000


def _local(name: str) -> str:
    return name.rsplit("}", 1)[-1] if name.startswith("{") else name


def _clean_attrs(el: ET.Element) -> str:
    out: list[str] = []
    for key, value in el.attrib.items():
        if key.startswith("{") and not key.startswith("{" + XML_NS + "}"):
            continue  # xlink:href and other namespaced attributes
        name = _local(key)
        if name not in ALLOWED_ATTRS or not _SAFE_VALUE.match(value) or _BAD_VALUE.search(value):
            continue
        out.append(f' {"xml:lang" if name == "lang" else name}="{escape(value, quote=True)}"')
    return "".join(out)


def _emit(el: ET.Element, parts: list[str], root: bool) -> None:
    tag = _local(el.tag) if isinstance(el.tag, str) else ""
    if tag not in ALLOWED_TAGS or (tag == "svg" and not root):
        return  # the element and everything inside it is dropped
    ns = f' xmlns="{SVG_NS}"' if root else ""
    parts.append(f"<{tag}{ns}{_clean_attrs(el)}>")
    if el.text:
        parts.append(escape(el.text, quote=False))
    for child in el:
        _emit(child, parts, False)
        if child.tail:
            parts.append(escape(child.tail, quote=False))
    parts.append(f"</{tag}>")


def sanitize_svg(text: str) -> str:
    """The SVG rebuilt from allowed elements and attributes only, or "" when it cannot be parsed."""
    if not text or len(text) > MAX_SVG_BYTES or "<!ENTITY" in text or "<!DOCTYPE" in text.upper():
        return ""
    i = text.find("<svg")
    if i < 0:
        return ""
    try:
        root = ET.fromstring(text[i:])
    except ET.ParseError as exc:
        log.warning("schematic SVG could not be parsed: %s", exc)
        return ""
    if _local(root.tag) != "svg":
        return ""
    parts: list[str] = []
    _emit(root, parts, True)
    return "".join(parts)


def read_safe_svg(path: str | Path | None) -> str:
    """The sanitised SVG of a file, or "" when there is none."""
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    return sanitize_svg(p.read_text(encoding="utf-8", errors="replace"))
