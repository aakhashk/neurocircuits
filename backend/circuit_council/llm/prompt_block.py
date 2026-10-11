"""The fenced JSON block of a step prompt: written by ``agents.render``, read by the offline ``test`` backend."""

from __future__ import annotations

import json
import re
from typing import Any

from circuit_council.domain.steps import STEP_KINDS

__all__ = ["FENCE_RE", "STEP_KINDS", "parse_context"]

FENCE_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)


def parse_context(prompt: str) -> dict[str, Any] | None:
    blocks = FENCE_RE.findall(prompt or "")
    if not blocks:
        return None
    try:
        data = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and data.get("step") in STEP_KINDS else None
