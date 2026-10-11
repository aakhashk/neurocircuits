"""YAML loading that reads ``1e-8`` as a number.

PyYAML follows YAML 1.1, whose float pattern requires a dot and a signed exponent, so ``1e-8`` and
``1.0e6`` come back as strings. The loader below swaps in a YAML 1.2 style float pattern.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


class _FloatSafeLoader(yaml.SafeLoader):
    pass


_FloatSafeLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:
            [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
            |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
            |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
            |[-+]?\.(?:inf|Inf|INF)
            |\.(?:nan|NaN|NAN)
        )$""",
        re.X,
    ),
    list("-+0123456789."),
)


def yaml_load(text: str) -> Any:
    return yaml.load(text, Loader=_FloatSafeLoader)  # noqa: S506 - SafeLoader subclass


def yaml_load_path(path: Path) -> Any:
    return yaml_load(path.read_text(encoding="utf-8"))
