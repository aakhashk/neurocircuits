"""Optional ASIC report from persisted tool evidence; no agents or EDA tools are rerun."""

from __future__ import annotations

import html
import json
from pathlib import Path

from circuit_council.asic.models import AsicState
from circuit_council.domain.state import RunState


def _tex(text) -> str:
    escapes = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(escapes.get(c, c) for c in str(text))


def build_asic_report(st: RunState, run_dir: Path, pdf: bool = True) -> dict[str, str | None]:
    from circuit_council.report.paper import _html_to_pdf
    from circuit_council.report.transcript import write_transcript

    data = AsicState.model_validate(st.asic or {})
    title = data.brief.title if data.brief else "ASIC design"
    out = run_dir / "asic-report"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for proof in data.evidence.values():
        result = "UNVERIFIED" if proof.stage == "source" else "pass" if proof.passed else "FAIL"
        rows.append(f"<tr><td>{html.escape(proof.id)}</td><td>{html.escape(proof.stage)}</td><td>{result}</td><td><pre>{html.escape(json.dumps(proof.metrics, indent=2))}</pre>{html.escape('; '.join(proof.errors))}</td></tr>")
    page = f'''<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px system-ui;max-width:960px;margin:40px auto;color:#182333}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc;padding:8px;text-align:left;vertical-align:top}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}h1{{font-size:28px}}</style></head>
<body><h1>{html.escape(title)}</h1><p>{html.escape(st.request)}</p><p><b>{html.escape(st.status)}</b>: {html.escape(st.outcome)}</p>
<p>Tool image: {html.escape(data.image)}; PDK: {html.escape(data.pdk)}. Physical signoff is reported only when required measured checks pass and a GDS artifact exists.</p>
<h2>Measured evidence</h2><table><tr><th>ID</th><th>Stage</th><th>Result</th><th>Measurements and diagnostics</th></tr>{''.join(rows)}</table>
<h2>Decisions and reviews</h2><pre>{html.escape(json.dumps({'decisions': data.decisions, 'reviews': data.reviews}, indent=2))}</pre>
<h2>Artifact paths</h2><pre>{html.escape(json.dumps({p.id: p.directory for p in data.evidence.values()}, indent=2))}</pre></body></html>'''
    path = out / "report.html"
    path.write_text(page, encoding="utf-8")
    debate = run_dir / "report.html"
    debate.write_text(page, encoding="utf-8")
    tex = out / "report.tex"
    tex.write_text(r"\documentclass{article}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage[margin=25mm]{geometry}\begin{document}" + "\n" +
                   r"\section*{" + _tex(title) + "}\n" + _tex(st.request) + "\n\n" + _tex(st.outcome) + "\n\n" +
                   r"\subsection*{Tool evidence}" + "\n" + "\n\n".join(_tex(f"{p.id} ({p.stage}): {'pass' if p.passed else 'FAIL'}; {json.dumps(p.metrics)}; {'; '.join(p.errors)}") for p in data.evidence.values()) +
                   "\n" + r"\end{document}", encoding="utf-8")
    transcript = write_transcript(st, run_dir)
    printed = _html_to_pdf(path) if pdf else None
    return {"path": str(printed or path), "pdf_path": str(printed) if printed else None, "paper_dir": str(out),
            "tex_path": str(tex), "debate_path": str(debate), "transcript_path": str(transcript)}
