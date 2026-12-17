from __future__ import annotations

import importlib
from typing import Any


def require(module: str, extra: str, what: str | None = None) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        purpose = what or module
        raise ImportError(
            f"{purpose} needs the optional dependency '{module.split('.')[0]}'. "
            f"Install it with: pip install 'pdfreq[{extra}]'"
        ) from exc
