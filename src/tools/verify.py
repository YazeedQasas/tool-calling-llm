"""Citation verification: a pipeline step on every model-written answer, not a
tool the model chooses. A citation counts only if its id is among the source
ids that this turn's tool results returned.

- "[PROC-5]" or "[CASE-3, PROC-5]": unsupported ids are removed from the bracket
  (the whole bracket if none are left).
- A bare id in the text ("RENT-11") that is unsupported is replaced with a marker.
- If anything was removed, a note is appended so the reader knows.
A clean answer comes back unchanged.
"""

from __future__ import annotations

import re

ID = r"[A-Z]{1,5}-\d+"
BRACKET = re.compile(rf"\[\s*({ID}(?:\s*[,،]\s*{ID})*)\s*\]")
BARE = re.compile(rf"(?<![\w\[-])({ID})(?![\w-])")
REMOVED_MARKER = "[مرجع غير موثّق]"
NOTE = "⚠️ أُزيلت {n} إشارة إلى مصادر لم ترد في نتائج البحث لهذا السؤال: {ids}."


def extract_citations(answer: str) -> list[str]:
    """Every id cited in the answer, bracketed or bare, in order of first appearance."""
    found: list[str] = []
    for m in BRACKET.finditer(answer):
        found += re.findall(ID, m.group(1))
    for m in BARE.finditer(BRACKET.sub(" ", answer)):
        found.append(m.group(1))
    return list(dict.fromkeys(found))


def verify_citations(answer: str, allowed_source_ids: list[str]) -> dict:
    allowed = set(allowed_source_ids)
    removed: list[str] = []

    def fix_bracket(m: re.Match) -> str:
        ids = re.findall(ID, m.group(1))
        keep = [i for i in ids if i in allowed]
        removed.extend(i for i in ids if i not in allowed)
        if len(keep) == len(ids):
            return m.group(0)               # untouched, byte for byte
        return f"[{', '.join(keep)}]" if keep else ""

    def fix_bare(m: re.Match) -> str:
        if m.group(1) in allowed:
            return m.group(0)
        removed.append(m.group(1))
        return REMOVED_MARKER

    # bare ids first, on the text outside brackets only
    parts, last = [], 0
    for m in BRACKET.finditer(answer):
        parts.append(BARE.sub(fix_bare, answer[last:m.start()]))
        parts.append(fix_bracket(m))
        last = m.end()
    parts.append(BARE.sub(fix_bare, answer[last:]))
    cleaned = "".join(parts)

    citations = extract_citations(answer)
    removed = list(dict.fromkeys(removed))
    if removed:
        cleaned = re.sub(r"[ \t]+([.,،:])", r"\1", cleaned)      # tidy space left before punctuation
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).rstrip()
        cleaned += "\n\n" + NOTE.format(n=len(removed), ids=", ".join(removed))
    return {
        "answer": cleaned,
        "citations": citations,
        "valid": [c for c in citations if c in allowed],
        "removed": removed,
        "flagged": bool(removed),
    }
