"""The step prompt's data block: the contract between :mod:`app.agents.context_render`, which writes it, and
:class:`app.llm.backend_test.TestBackend`, which reads it (so the offline backend sees exactly what an LLM sees).

It lives in ``app.llm`` so the test backend does not import ``app.agents`` (which imports ``app.llm``):
the agents layer depends on the backends, never the other way round.
"""

from __future__ import annotations

import json
import re
from typing import Any

__all__ = ["FENCE_RE", "STEP_KINDS", "parse_context"]

#: the protocol steps a prompt can be for (``data["step"]``)
STEP_KINDS: tuple[str, ...] = ("propose", "evaluate", "react", "hypothesize", "bid", "update", "fix")
#: one fenced ```json block
FENCE_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)


def parse_context(prompt: str) -> dict[str, Any] | None:
    """The data of a rendered step prompt (the last fenced JSON block), or None when there is none."""
    blocks = FENCE_RE.findall(prompt or "")
    if not blocks:
        return None
    try:
        data = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and data.get("step") in STEP_KINDS else None
