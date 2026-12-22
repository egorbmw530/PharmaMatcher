"""Retrieval-only script normalization; transformed strings are never identity evidence."""

from functools import lru_cache
import re

from opencc import OpenCC
from pykakasi import kakasi
from pypinyin import lazy_pinyin
from unidecode import unidecode

from .integrity import normalize_name

_KAKASI = kakasi()
_SIMPLIFY = OpenCC("t2s")
_TRADITIONAL = OpenCC("s2t")


def scripts(name):
    patterns = {
        "latin": r"[A-Za-z]",
        "cyrillic": r"[\u0400-\u04ff]",
        "hiragana": r"[\u3040-\u309f]",
        "katakana": r"[\u30a0-\u30ff\uff66-\uff9d]",
        "han": r"[\u4e00-\u9fff]",
    }
    return [key for key, pattern in patterns.items() if re.search(pattern, name)] or [
        "other"
    ]


@lru_cache(maxsize=100000)
def search_keys(name, language=None):
    """Preserve NFKC names and numeric code components; add derived search keys only."""
    norm = normalize_name(name)
    keys = {norm}
    script = scripts(name)
    if "hiragana" in script or "katakana" in script or language == "ja":
        parts = _KAKASI.convert(norm)
        keys.add("".join(p["hepburn"] for p in parts))
        keys.add("".join(p["kana"] for p in parts))
    if "han" in script:
        simple = _SIMPLIFY.convert(norm)
        keys.update([simple, _TRADITIONAL.convert(norm)])
        keys.add("".join(lazy_pinyin(simple)))
    keys.add(unidecode(norm).casefold())
    compact = {"".join(c for c in key if c.isalnum()) for key in keys}
    return tuple(sorted(k for k in keys | compact if k))


def chinese_variant(name):
    if "han" not in scripts(name):
        return None
    simplified = _SIMPLIFY.convert(name) != name
    traditional = _TRADITIONAL.convert(name) != name
    if simplified and traditional:
        return "mixed_or_unresolved"
    if simplified:
        return "traditional_characters"
    if traditional:
        return "simplified_characters"
    return "shared_han_characters"
