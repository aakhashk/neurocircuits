"""The final report: one self-contained HTML file per run (plots and schematics inlined)."""

from __future__ import annotations

import base64
import html
import logging
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from circuit_council.agents.roster import display_name
from circuit_council.domain.brief import fmt_si
from circuit_council.domain.state import RunState
from circuit_council.report.svgsafe import read_safe_svg

log = logging.getLogger(__name__)
TEMPLATES = Path(__file__).resolve().parent / "templates"


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=select_autoescape(["html", "j2"]))
    env.filters["si"] = lambda v, u="": fmt_si(v, u) if v is not None else "n/a"
    env.filters["pct"] = lambda v: f"{100 * v:.0f}%" if v is not None else "n/a"
    env.filters["score"] = lambda v: f"{v:.2f}" if v is not None else "-"
    return env


def inline_svg(path: str | None) -> str:
    """The schematic, sanitised: the SVG comes from model-written code, so only plain drawing survives."""
    return read_safe_svg(path)


def inline_png(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def report_context(st: RunState) -> dict[str, Any]:
    proposals_by_round: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for p in st.proposals:
        v = st.versions.get(p.version_id)
        if v is None:
            continue
        evs = [e for e in st.evaluations if e.proposal_id == p.id]
        proposals_by_round.setdefault((p.phase, p.round), []).append({
            "proposal": p, "version": v, "evaluations": evs, "checks": st.proposal_checks.get(p.id, []),
            "schematic": inline_svg(v.schematic_svg), "agent_name": display_name(p.agent),
        })  # fmt: skip
    rounds = []
    for r in st.rounds:
        items = proposals_by_round.get((r.phase, r.round), [])
        labels = {it["proposal"].id: it["version"].label for it in items}
        rounds.append({"result": r, "cards": items, "labels": labels, "chosen_label": labels.get(r.chosen_id or "", "")})
    verifications = []
    for ver in st.verifications:
        v = st.versions.get(ver.version_id)
        verifications.append({"verification": ver, "version": v, "plots": [{"ref": pl, "data": inline_png(pl.path)} for pl in ver.plots]})
    final = st.final_version
    history = []
    for v in sorted(st.versions.values(), key=lambda x: x.created_at):
        vers = [x for x in st.verifications if x.version_id == v.id]
        history.append({"version": v, "verified": vers[-1] if vers else None, "chosen": v.id == (st.decision.version_id if st.decision else None) or any(d.version_id == v.id for d in st.fix_decisions), "final": final is not None and v.id == final.id})
    return {
        "st": st,
        "rounds": rounds,
        "verifications": verifications,
        "final": final,
        "final_schematic": inline_svg(final.schematic_svg) if final else "",
        "final_verification": next((x for x in reversed(st.verifications) if final and x.version_id == final.id), None),
        "history": history,
        "agent_names": [display_name(a) for a in st.personas],
        "statements": st.statements,
        "fabric": st.fabric,
        "powered": "Circuit Council - Powered by Claude" if st.backend == "agent_sdk" or "claude" in st.model.lower() else "Circuit Council",
    }


def render_report(st: RunState) -> str:
    return _env().get_template("report.html.j2").render(**report_context(st))


def build_report(st: RunState, run_dir: Path) -> Path:
    path = Path(run_dir) / "report.html"
    path.write_text(render_report(st), encoding="utf-8")
    return path


def build_pdf(html_path: Path) -> Path | None:
    """Print the HTML report to PDF with Playwright's Chromium, when it is installed."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        log.warning("playwright is not installed; no PDF")
        return None
    from circuit_council.report.paper import _locked_page

    pdf = html_path.with_suffix(".pdf")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = _locked_page(browser, html_path.parent)
        page.goto(html_path.resolve().as_uri())
        page.pdf(path=str(pdf), format="A4", print_background=True, margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"})
        browser.close()
    return pdf


def escape(text: str) -> str:
    return html.escape(text or "")
