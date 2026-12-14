"""不漏报优先（高召回）识别策略解析。

优先级：显式参数 > 环境变量 ``APAP_RECALL_PRIORITY`` > ``config/ui_preferences.json``
中的 ``recall_priority`` > 默认开启（True）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ENV_KEY = "APAP_RECALL_PRIORITY"
PREFERENCE_KEY = "recall_priority"
DEFAULT_RECALL_PRIORITY = True

_TRUE_VALUES = {"1", "true", "yes", "on", "high", "recall"}
_FALSE_VALUES = {"0", "false", "no", "off", "conservative", "legacy"}


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_recall_priority(explicit: bool | None = None, *, root: str | Path | None = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw_env = os.environ.get(ENV_KEY, "").strip().lower()
    if raw_env in _TRUE_VALUES:
        return True
    if raw_env in _FALSE_VALUES:
        return False
    base = Path(root) if root is not None else _default_root()
    pref_path = base / "config" / "ui_preferences.json"
    try:
        payload = json.loads(pref_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get(PREFERENCE_KEY), bool):
            return bool(payload[PREFERENCE_KEY])
    except (OSError, ValueError, UnicodeError, RecursionError):
        pass
    return DEFAULT_RECALL_PRIORITY
