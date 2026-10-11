"""The full transcript of a run as Markdown, kept next to the events in ``runs/<id>/``."""

from __future__ import annotations

from pathlib import Path

from circuit_council.agents.roster import display_name
from circuit_council.domain.state import RunState


def write_transcript(st: RunState, run_dir: Path) -> Path:
    lines = [f"# Transcript of run {st.run_id}", "", f"Request: {st.request}", ""]
    current = None
    for s in st.statements:
        head = f"{s.phase}" + (f" round {s.round}" if s.round else "")
        if head != current:
            lines += [f"## {head}", ""]
            current = head
        lines.append(f"- **{display_name(s.agent)}** ({s.kind}): {s.text}")
    if st.errors:
        lines += ["", "## Problems", ""] + [f"- {e}" for e in st.errors]
    path = Path(run_dir) / "transcript.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
