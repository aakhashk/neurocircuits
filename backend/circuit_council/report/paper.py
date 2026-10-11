"""The clean report: a paper-style document (HTML -> PDF through Chromium) plus LaTeX source and figures, written
to ``reports/<date>_<slug>/`` at the repo root so the person can open ``report.pdf`` straight away or compile
``report.tex`` on Overleaf. No transcript, no round-by-round chatter: requirements, candidate designs, the
decision, verification, revisions, the final design and why it works."""

from __future__ import annotations

import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from circuit_council.agents.roster import display_name
from circuit_council.config import REPO_ROOT
from circuit_council.domain.brief import fmt_si
from circuit_council.domain.circuit import SIM_CHECK_PREFIX
from circuit_council.domain.state import RunState
from circuit_council.report.svgsafe import read_safe_svg
from circuit_council.sim.autoschematic import draw_schematic

log = logging.getLogger(__name__)
TEMPLATES = Path(__file__).resolve().parent / "templates"
REPORTS_DIR = REPO_ROOT / "reports"
_LATEX_SPECIALS = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


def slugify(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:limit].rstrip("-") or "circuit"


def latex_escape(text: Any) -> str:
    return "".join(_LATEX_SPECIALS.get(ch, ch) for ch in str(text if text is not None else ""))


def _env_html() -> Environment:
    env = Environment(loader=FileSystemLoader(str(TEMPLATES)), autoescape=select_autoescape(["html", "j2"]))
    env.filters["si"] = lambda v, u="": fmt_si(v, u) if v is not None else "n/a"
    env.filters["score"] = lambda v: f"{v:.2f}" if v is not None else "-"
    return env


def _env_tex() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES)), autoescape=False,
        block_start_string="<%", block_end_string="%>", variable_start_string="<<", variable_end_string=">>",
        comment_start_string="<#", comment_end_string="#>",
    )  # fmt: skip
    env.filters["si"] = lambda v, u="": latex_escape(fmt_si(v, u) if v is not None else "n/a")
    env.filters["score"] = lambda v: f"{v:.2f}" if v is not None else "-"
    env.filters["tex"] = latex_escape
    return env


def _locked_page(browser: Any, allowed_dir: Path, **context_kw: Any) -> Any:
    """A Chromium page with JavaScript off that may load nothing but files under ``allowed_dir``: the report
    holds model-influenced content (labels, drawings), so printing it must not run or fetch anything."""
    context = browser.new_context(java_script_enabled=False, **context_kw)
    root = allowed_dir.resolve().as_uri().rstrip("/") + "/"

    def gate(route: Any) -> None:
        url = route.request.url
        if url.startswith(root) or url.startswith("data:"):
            route.continue_()
        else:
            route.abort()

    context.route("**/*", gate)
    return context.new_page()


def _svg_to_png(svg: Path, png: Path) -> bool:
    """Rasterise a (sanitised) schematic through Chromium (no cairo on this machine)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = _locked_page(browser, svg.parent, viewport={"width": 1000, "height": 700}, device_scale_factor=2)
            page.goto(svg.resolve().as_uri())
            el = page.query_selector("svg")
            if el is None:
                browser.close()
                return False
            el.screenshot(path=str(png), omit_background=True)
            browser.close()
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("could not rasterise %s: %s", svg, exc)
        return False


class Figures:
    def __init__(self, out_dir: Path) -> None:
        self.dir = out_dir / "figures"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.items: list[dict[str, str]] = []

    def add(self, src: str | None, name: str, caption: str) -> dict[str, str] | None:
        if not src or not Path(src).exists():
            return None
        source = Path(src)
        target = self.dir / f"{name}{source.suffix.lower()}"
        entry = {"name": name, "file": f"figures/{target.name}", "caption": caption}
        if source.suffix.lower() == ".svg":
            # the schematic was drawn by model-written code: only its sanitised copy goes into the report, and
            # the page shows it through <img> (an SVG loaded that way runs no script and fetches nothing)
            svg = read_safe_svg(source)
            if not svg:
                return None
            target.write_text(svg, encoding="utf-8")
            png = self.dir / f"{name}.png"
            if _svg_to_png(target, png):
                entry["png"] = f"figures/{png.name}"
        else:
            shutil.copy(source, target)
            entry["png"] = entry["file"]
        self.items.append(entry)
        return entry


def schematic_figure(figures: Figures, st: RunState, v: Any, name: str, caption: str) -> dict[str, Any] | None:
    """The schematic of a version, drawn afresh from its netlist (so a rebuilt report of an older run gets the
    same drawing as a new one); the version's stored drawing is the fallback."""
    brief = st.brief
    inputs = brief.nodes_with_role("input") if brief else []
    outputs = brief.nodes_with_role("output") if brief else []
    fresh = figures.dir / f"{name}.auto.svg"
    res = draw_schematic(list(v.parts), fresh, inputs, outputs) if v.parts else None
    entry = figures.add(str(fresh) if res is not None and res.ok else v.schematic_svg, name, caption)
    if fresh.exists():
        fresh.unlink()
    return entry


def fabric_summary(st: RunState) -> dict[str, Any] | None:
    """How the agents talked, for the Run details: None for runs from before the fabric existed."""
    f = st.fabric
    if f is None:
        return None
    stats = f.stats or {}
    return {
        "transport": f"the AGNTCY SLIM group session {f.channel}" if f.is_slim else "the in-process bus (not AGNTCY)",
        "messages": int(stats.get("messages", 0) or 0),
        "verified": int(stats.get("signatures_verified", 0) or 0),
        "failures": int(stats.get("signature_failures", 0) or 0),
        "dropped": int(stats.get("dropped", 0) or 0),
        "expected": int(stats.get("expected_deliveries", 0) or 0),
        # lost or late (an agent read its inbox without it) plus rejected and dropped on the wire
        "missing": int(stats.get("missing_or_late", stats.get("dropped", 0)) or 0),
        "identity": f.identity_mode,
        "directory": [d.get("cid", "") for d in f.directory or [] if d.get("cid")],
        "traces": f.observability,
    }


def paper_context(st: RunState, figures: Figures) -> dict[str, Any]:
    brief = st.brief
    candidates = []
    seen_hashes: set[str] = set()
    # one entry per distinct circuit: a design re-submitted unchanged in a later round is the same candidate
    for p in sorted(st.proposals, key=lambda x: -x.round):
        if p.phase != "design":
            continue
        v = st.versions.get(p.version_id)
        if v is None or v.netlist_hash in seen_hashes:
            continue
        seen_hashes.add(v.netlist_hash)
        fig = schematic_figure(figures, st, v, f"schematic_{len(candidates) + 1}", f"{v.label} (by {display_name(v.agent)})")
        evs = [e for e in st.evaluations if e.proposal_id == p.id]
        candidates.append({
            "n": len(candidates) + 1, "proposal": p, "version": v, "agent": display_name(v.agent), "figure": fig,
            "checks": [r for r in st.proposal_checks.get(p.id, []) if not r.check_id.startswith(SIM_CHECK_PREFIX)],
            "scores": {display_name(e.agent): e for e in evs}, "vetoes": [e for e in evs if e.hard_fail],
            "chosen": bool(st.decision and st.version_of(st.decision.proposal_id) and st.version_of(st.decision.proposal_id).netlist_hash == v.netlist_hash),
        })  # fmt: skip
    candidates.sort(key=lambda c: (c["proposal"].round, c["proposal"].agent))
    for i, c in enumerate(candidates, 1):
        c["n"] = i
    agent_names = [display_name(a) for a in st.personas]
    decision = st.decision
    decision_round = next((r for r in st.rounds if decision and r.phase == "design" and r.round == decision.round), None)
    # disagreements in prose: vetoes and dissents of the deciding round
    disagreements: list[str] = []
    if decision_round:
        for pid, reasons in decision_round.vetoed.items():
            v = st.version_of(pid)
            for reason in reasons:
                who, _, why = reason.partition(": ")
                disagreements.append(f"{display_name(who)} vetoed {v.label if v else pid}: {why}")
        for d in decision_round.dissents:
            pv = st.version_of(d.preferred_id)
            disagreements.append(f"{display_name(d.agent)} would have chosen {pv.label if pv else d.preferred_id} (its score was {d.margin:.2f} higher): {d.statement}")
    verifications = []
    for ver in st.verifications:
        v = st.versions.get(ver.version_id)
        figs = []
        for i, pl in enumerate(ver.plots, 1):
            fig = figures.add(pl.path, f"{pl.kind}_{len(verifications) + 1}_{i}", f"{pl.title}")
            if fig:
                figs.append(fig)
        verifications.append({"verification": ver, "version": v, "label": v.label if v else ver.version_id, "figures": figs, "results": [r for r in ver.results if not r.check_id.startswith(SIM_CHECK_PREFIX)]})
    revisions = []
    for d in st.fix_decisions:
        v = st.versions.get(d.version_id)
        parent = st.versions.get(v.parent_id) if v and v.parent_id else None
        before = next((x for x in st.verifications if parent and x.version_id == parent.id), None)
        after = next((x for x in reversed(st.verifications) if v and x.version_id == v.id), None)
        revisions.append({"decision": d, "version": v, "parent": parent, "before": before, "after": after, "agent": display_name(v.agent) if v else ""})
    final = st.final_version
    final_fig = schematic_figure(figures, st, final, "final_schematic", f"Final design: {final.label}") if final else None
    final_ver = next((x for x in reversed(st.verifications) if final and x.version_id == final.id), None)
    return {
        "st": st, "brief": brief, "candidates": candidates, "agent_names": agent_names, "decision": decision,
        "decision_round": decision_round, "disagreements": disagreements, "verifications": verifications,
        "revisions": revisions, "final": final, "final_fig": final_fig, "final_ver": final_ver,
        "final_results": [r for r in final_ver.results if not r.check_id.startswith(SIM_CHECK_PREFIX)] if final_ver else [],
        "date": datetime.now().strftime("%d %B %Y"), "powered": st.backend == "agent_sdk", "fabric": fabric_summary(st),
        "label_of": lambda pid: (st.version_of(pid).label if st.version_of(pid) else pid),
    }


def build_paper(st: RunState, out_dir: Path | None = None, pdf: bool = True) -> dict[str, str | None]:
    """Write report.html, report.tex, figures/ and (when Chromium is available) report.pdf. Returns the paths."""
    title = st.brief.title if st.brief else (st.request[:40] or "circuit")
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    out = Path(out_dir) if out_dir else REPORTS_DIR / f"{stamp}_{slugify(title)}"
    out.mkdir(parents=True, exist_ok=True)
    figures = Figures(out)
    ctx = paper_context(st, figures)
    html_path = out / "report.html"
    html_path.write_text(_env_html().get_template("paper.html.j2").render(**ctx), encoding="utf-8")
    tex_path = out / "report.tex"
    tex_path.write_text(_env_tex().get_template("paper.tex.j2").render(**ctx), encoding="utf-8")
    pdf_path: Path | None = None
    if pdf:
        pdf_path = _html_to_pdf(html_path)
    return {"dir": str(out), "html": str(html_path), "tex": str(tex_path), "pdf": str(pdf_path) if pdf_path else None}


def _html_to_pdf(html_path: Path) -> Path | None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        log.warning("playwright is not installed; no PDF")
        return None
    pdf = html_path.with_suffix(".pdf")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = _locked_page(browser, html_path.parent)
            page.goto(html_path.resolve().as_uri())
            page.wait_for_load_state("networkidle")
            page.pdf(path=str(pdf), format="A4", print_background=True, margin={"top": "22mm", "bottom": "22mm", "left": "22mm", "right": "22mm"}, display_header_footer=False)
            browser.close()
    except Exception as exc:  # noqa: BLE001
        log.warning("could not print the PDF: %s", exc)
        return None
    return pdf
