from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

SUPPORTED_LOCALES = {"en", "pt_BR"}
DEFAULT_LOCALE = "en"
_LOCALES_DIR = Path(__file__).parent / "locales"


@lru_cache(maxsize=4)
def _load_locale(locale: str) -> dict:
    path = _LOCALES_DIR / f"{locale}.json"
    if not path.exists():
        path = _LOCALES_DIR / f"{DEFAULT_LOCALE}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def t(key: str, locale: str = "en", **kwargs) -> str:
    """Translate a key with optional interpolation."""
    locale = locale if locale in SUPPORTED_LOCALES else DEFAULT_LOCALE
    messages = _load_locale(locale)
    template = messages.get(key, key)
    return template.format(**kwargs) if kwargs else template


def get_locale(lang: str | None = None) -> str:
    if lang and lang in SUPPORTED_LOCALES:
        return lang
    if lang and lang.startswith("pt"):
        return "pt_BR"
    return DEFAULT_LOCALE
