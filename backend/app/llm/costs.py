"""Token -> USD estimates from an editable table (SPEC 21). Unknown models yield ``None``.

Base rates only (no prompt-cache or batch discounts). A model may declare ``tiers`` keyed by prompt length,
as Claude Haiku 5.5 does above 100k input tokens; the tier is chosen by ``input_tokens`` per call.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

COSTS_PATH = Path(__file__).with_name("costs.yaml")
_PROVIDER_PREFIXES = ("anthropic:", "openrouter:", "openai:", "ollama:", "litellm:", "google:", "groq:")


class PriceTier(BaseModel):
    over_input_tokens: int = Field(ge=0, description="applies when the call's input tokens exceed this")
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


class ModelPrice(BaseModel):
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    tiers: list[PriceTier] = Field(default_factory=list, description="longer-prompt rates, any order")

    def rates(self, input_tokens: int) -> tuple[float, float]:
        """(input, output) USD per million tokens for a call with ``input_tokens`` of prompt."""
        applicable = [t for t in self.tiers if input_tokens > t.over_input_tokens]
        if not applicable:
            return self.input_per_mtok, self.output_per_mtok
        tier = max(applicable, key=lambda t: t.over_input_tokens)
        return tier.input_per_mtok, tier.output_per_mtok


class CostTable(BaseModel):
    models: dict[str, ModelPrice] = Field(default_factory=dict)
    aliases: dict[str, str] = Field(default_factory=dict)


@lru_cache(maxsize=1)
def load_cost_table(path: Path = COSTS_PATH) -> CostTable:
    with path.open(encoding="utf-8") as fh:
        return CostTable.model_validate(yaml.safe_load(fh) or {})


def normalize_model_id(model: str, table: CostTable | None = None) -> str:
    """Lower-case, strip ``provider:`` and ``vendor/`` prefixes, and resolve aliases."""
    table = table or load_cost_table()
    m = model.strip().lower()
    for prefix in _PROVIDER_PREFIXES:
        if m.startswith(prefix):
            m = m[len(prefix) :]
            break
    if "/" in m:  # OpenRouter style "anthropic/claude-sonnet-5-5"
        m = m.rsplit("/", 1)[-1]
    return table.aliases.get(m, m)


def price_for(model: str, table: CostTable | None = None) -> ModelPrice | None:
    """Exact match first, then the longest table key the id starts with (date-suffixed ids)."""
    table = table or load_cost_table()
    m = normalize_model_id(model, table)
    if m in table.models:
        return table.models[m]
    candidates = [k for k in table.models if m.startswith(k + "-") or m.startswith(k + "@")]
    if not candidates:
        return None
    return table.models[max(candidates, key=len)]


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD for one call, or ``None`` when the model is not in the table."""
    price = price_for(model)
    if price is None:
        return None
    in_rate, out_rate = price.rates(input_tokens)
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000


def normalized_cost(model: str, input_tokens: int, output_tokens: int, reported: float | None = None) -> float | None:
    """The cost to log for one step: what the backend reported (``total_cost_usd`` and the like), else the
    table estimate for ``model``, else ``None`` (unknown model). A reported ``0.0`` (the test backend) stays 0."""
    if reported is not None:
        return float(reported)
    if not model:
        return None
    return estimate_cost(model, input_tokens, output_tokens)
