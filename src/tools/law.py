"""Legislation tools: search_law, get_article, check_status. Read-only, no LLM.

Article text comes from data/laws.json; search uses the BGE-M3 vector index
built by scripts/load_data.py.
"""

from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache

from src.config import ROOT, load_config
from src.embeddings import VectorIndex, embed


@lru_cache(maxsize=1)
def _laws() -> dict:
    with open(ROOT / "data" / "laws.json", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "laws": {law["id"]: law for law in data["laws"]},
        "articles": {a["id"]: a for a in data["articles"]},
        "by_number": {(a["law_id"], a["number"]): a for a in data["articles"]},
    }


@lru_cache(maxsize=1)
def _index() -> VectorIndex:
    path = ROOT / load_config()["paths"]["article_index"]
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run: python -m scripts.load_data")
    return VectorIndex.load(path)


def article_record(article_id: str) -> dict:
    """The full, model-facing view of one article."""
    a = _laws()["articles"][article_id]
    return {
        "article_id": a["id"], "law_id": a["law_id"], "law_name": _laws()["laws"][a["law_id"]]["name"],
        "number": a["number"], "title": a["title"], "text": a["text"], "status": a["status"],
    }


def article_brief(article_id: str) -> dict:
    """Id and title only, for listing articles without their text."""
    a = _laws()["articles"].get(article_id)
    return {"article_id": article_id, "title": a["title"] if a else None}


def _resolve(law_id, article_no) -> tuple[dict | None, dict | None]:
    """Find an article by law id and number. Returns (article, error)."""
    law = str(law_id).strip().upper()
    law = law if law.startswith("LAW-") else f"LAW-{law}"
    if law not in _laws()["laws"]:
        return None, {"found": False, "error": "law_not_found", "law_id": law_id,
                      "message": f"No law with id '{law_id}'. Valid: {sorted(_laws()['laws'])}."}
    m = re.fullmatch(r"\s*(\d+)\s*", str(article_no))
    if not m:
        return None, {"found": False, "error": "invalid_article_no", "article_no": article_no,
                      "message": f"'{article_no}' is not an article number."}
    a = _laws()["by_number"].get((law, int(m.group(1))))
    if a is None:
        return None, {"found": False, "error": "not_found", "law_id": law, "article_no": int(m.group(1)),
                      "message": f"{law} has no article {int(m.group(1))}."}
    return a, None


# --- tools -----------------------------------------------------------------------

def search_law(query: str, k: int | None = None) -> dict:
    """Semantic search over article text. Returns the top k articles with scores."""
    cfg = load_config()["search"]
    if not query or not str(query).strip():
        return {"found": False, "error": "empty_query", "message": "The search query is empty."}
    k = max(1, min(int(k or cfg["k"]), cfg["max_k"]))
    hits = _index().search(embed([str(query)])[0], k=k)
    results = [article_record(aid) | {"score": round(score, 4)} for aid, score in hits]
    return {"found": True, "query": query, "k": k, "results": results,
            "source_ids": [r["article_id"] for r in results]}


def get_article(law_id: str, article_no: int) -> dict:
    """Exact text of one article, with its status, history and references."""
    a, err = _resolve(law_id, article_no)
    if err:
        return err
    record = article_record(a["id"]) | {
        "effective_from": a["effective_from"],
        "repealed_on": a.get("repealed_on"),
        "refers_to": [article_brief(r) for r in a["refers_to"]],
        "amended_by": a["amended_by"],
        "history": a["history"],
    }
    return {"found": True, "article": record, "source_ids": [a["id"]]}


STATUS_AR = {"in_force": "نافذة", "amended": "معدلة", "repealed": "ملغاة", "not_yet_in_force": "غير نافذة بعد"}


def check_status(law_id: str, article_no: int, as_of_date: str | None = None) -> dict:
    """Was the article in force, amended or repealed on `as_of_date` (default: today)?"""
    a, err = _resolve(law_id, article_no)
    if err:
        return err
    try:
        as_of = date.fromisoformat(as_of_date) if as_of_date else date.today()
    except (TypeError, ValueError):
        return {"found": False, "error": "invalid_date", "as_of_date": as_of_date,
                "message": f"'{as_of_date}' is not a date in YYYY-MM-DD format."}

    amendments = [m for m in a["amended_by"] if date.fromisoformat(m["date"]) <= as_of]
    if as_of < date.fromisoformat(a["effective_from"]):
        status, why = "not_yet_in_force", f"Comes into force on {a['effective_from']}."
    elif a.get("repealed_on") and as_of >= date.fromisoformat(a["repealed_on"]):
        status, why = "repealed", f"Repealed on {a['repealed_on']}."
    elif amendments:
        status = "amended"
        why = "Amended by " + ", ".join(f"{m['article_id']} on {m['date']}" for m in amendments) \
              + "; read it together with the amending article."
    else:
        status, why = "in_force", f"In force since {a['effective_from']}, not amended as of this date."

    return {
        "found": True, "article_id": a["id"], "law_id": a["law_id"], "number": a["number"],
        "title": a["title"], "as_of_date": as_of.isoformat(), "status": status,
        "status_ar": STATUS_AR[status], "explanation": why, "amendments_in_effect": amendments,
        "source_ids": [a["id"], *(m["article_id"] for m in amendments)],
    }
