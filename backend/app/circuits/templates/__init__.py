"""Circuit templates (SPEC 8.1). Importing this package registers ``tia``, ``mfb_bpf``, ``gain``, ``peak_det``."""

from app.circuits.templates import gain, mfb_bpf, peak_det, tia  # noqa: F401  (registration side effect)
from app.circuits.templates.base import Rails, Template, all_templates, get_template, mcp6004_pin_hint

__all__ = ["Rails", "Template", "all_templates", "get_template", "mcp6004_pin_hint"]
