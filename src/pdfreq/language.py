"""Dependency-free language identification from writing systems and stopword profiles.

Each document gets the bundled stopword list (58 languages) that explains its most frequent
words best, weighted by how specific each stopword is to one language. Scripts that settle the
question on their own (kana, Hangul, Thai, Hebrew, Greek, ...) are decided by script.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Mapping
from functools import lru_cache

from pdfreq import stopwords

UNDETERMINED = "und"

_RANGES: list[tuple[int, int, str]] = sorted(
    [
        (0x0041, 0x005A, "latin"),
        (0x0061, 0x007A, "latin"),
        (0x00C0, 0x024F, "latin"),
        (0x1E00, 0x1EFF, "latin"),
        (0x0370, 0x03FF, "greek"),
        (0x1F00, 0x1FFF, "greek"),
        (0x0400, 0x052F, "cyrillic"),
        (0x0530, 0x058F, "armenian"),
        (0x0590, 0x05FF, "hebrew"),
        (0x0600, 0x06FF, "arabic"),
        (0x0750, 0x077F, "arabic"),
        (0xFB50, 0xFDFF, "arabic"),
        (0xFE70, 0xFEFF, "arabic"),
        (0x0900, 0x097F, "devanagari"),
        (0x0980, 0x09FF, "bengali"),
        (0x0A80, 0x0AFF, "gujarati"),
        (0x0E00, 0x0E7F, "thai"),
        (0x10A0, 0x10FF, "georgian"),
        (0x1100, 0x11FF, "hangul"),
        (0x3130, 0x318F, "hangul"),
        (0xAC00, 0xD7AF, "hangul"),
        (0x3040, 0x30FF, "kana"),
        (0x31F0, 0x31FF, "kana"),
        (0x3400, 0x4DBF, "han"),
        (0x4E00, 0x9FFF, "han"),
        (0xF900, 0xFAFF, "han"),
    ]
)
_STARTS = [r[0] for r in _RANGES]
_SCRIPT_ONLY = {
    "kana": "ja",
    "hangul": "ko",
    "thai": "th",
    "hebrew": "he",
    "greek": "el",
    "armenian": "hy",
    "gujarati": "gu",
    "bengali": "bn",
}


def script_of(ch: str) -> str | None:
    cp = ord(ch)
    i = bisect.bisect_right(_STARTS, cp) - 1
    if i >= 0 and _RANGES[i][0] <= cp <= _RANGES[i][1]:
        return _RANGES[i][2]
    return None


def scripts(counts: Mapping[str, int]) -> Counter[str]:
    out: Counter[str] = Counter()
    for term, n in counts.items():
        for ch in term:
            s = script_of(ch)
            if s is not None:
                out[s] += n
    return out


@lru_cache(maxsize=1)
def _profiles() -> tuple[dict[str, frozenset[str]], dict[str, float], dict[str, str]]:
    lists = {code: stopwords.get(code) for code in stopwords.languages()}
    df: Counter[str] = Counter()
    for words in lists.values():
        df.update(words)
    n = len(lists)
    idf = {w: math.log(n / c) for w, c in df.items()}
    script = {}
    for code, words in lists.items():
        sc = scripts(dict.fromkeys(words, 1))
        script[code] = sc.most_common(1)[0][0] if sc else "latin"
    return lists, idf, script


def detect(
    counts: Mapping[str, int], min_tokens: int = 30, min_chars: int = 20, top: int = 300
) -> tuple[str, float]:
    """Return ``(language_code, confidence)`` for casefolded word counts, or ``("und", 0.0)``."""
    total = sum(counts.values())
    sc = scripts(counts)
    if not sc:
        return UNDETERMINED, 0.0
    script, script_n = sc.most_common(1)[0]
    share = script_n / max(sum(sc.values()), 1)
    if script in ("han", "kana") or script in _SCRIPT_ONLY:
        if script_n < min_chars:
            return UNDETERMINED, 0.0
        if script in _SCRIPT_ONLY:
            return _SCRIPT_ONLY[script], round(share, 3)
        kana = sc.get("kana", 0)
        han = sc.get("han", 0)
        return ("ja" if kana > 0.05 * (kana + han) else "zh"), round(share, 3)
    if total < min_tokens:
        return UNDETERMINED, 0.0
    lists, idf, lang_script = _profiles()
    candidates = [c for c, s in lang_script.items() if s == script]
    if not candidates:
        return UNDETERMINED, 0.0
    frequent = Counter(counts).most_common(top)
    mass = sum(n for _, n in frequent)
    scores = []
    for code in candidates:
        words = lists[code]
        s = sum(n * idf.get(w, 0.0) for w, n in frequent if w in words)
        scores.append((s / max(mass, 1), code))
    scores.sort(reverse=True)
    best, code = scores[0]
    if best < 0.05:
        return UNDETERMINED, 0.0
    second = scores[1][0] if len(scores) > 1 else 0.0
    confidence = (best - second) / best if best > 0 else 0.0
    return code, round(confidence * share, 3)
