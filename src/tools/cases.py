"""Case lookup. Reads SQLite in read-only mode; never writes."""

from __future__ import annotations

import json
import re
import sqlite3

from src.config import ROOT, load_config
from src.tools.law import article_brief


def _connect() -> sqlite3.Connection:
    """Open the cases database read-only, so no tool can change data."""
    path = ROOT / load_config()["paths"]["cases_db"]
    if not path.exists():
        raise RuntimeError(f"{path} not found. Run: python -m scripts.load_data")
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _normalise_case_id(case_id) -> str | None:
    """Accept 3, "3", "CASE-3", "case 3", "٣" and return "CASE-3"."""
    text = str(case_id).strip().translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    m = re.fullmatch(r"(?i)(?:case[\s\-_]*)?(\d+)", text)
    return f"CASE-{int(m.group(1))}" if m else None


def lookup_case(case_id) -> dict:
    """Everything about one case: parties and roles, dates, status, appeal, prior rulings."""
    cid = _normalise_case_id(case_id)
    if cid is None:
        return {"found": False, "error": "invalid_case_id", "case_id": case_id,
                "message": f"'{case_id}' is not a case number. Use a number such as 3 or an id such as CASE-3."}

    con = _connect()
    try:
        row = con.execute("SELECT * FROM cases WHERE id = ?", (cid,)).fetchone()
        if row is None:
            return {"found": False, "error": "not_found", "case_id": cid,
                    "message": f"No case with id {cid}."}
        parties = con.execute(
            "SELECT p.id, p.name, p.type, cp.role, cp.role_ar FROM case_parties cp "
            "JOIN parties p ON p.id = cp.party_id WHERE cp.case_id = ? ORDER BY cp.rowid", (cid,),
        ).fetchall()
        judgment_ids = json.loads(row["prior_judgments"])
        judgments = [dict(j) | {"cites": json.loads(j["cites"])} for j in con.execute(
            f"SELECT * FROM judgments WHERE id IN ({','.join('?' * len(judgment_ids))}) ORDER BY date",
            judgment_ids)] if judgment_ids else []

        appeal = json.loads(row["appeal_json"]) if row["appeal_json"] else None
        if appeal:
            appellant = con.execute("SELECT name FROM parties WHERE id = ?",
                                    (appeal["appellant_party_id"],)).fetchone()
            appeal["appellant_name"] = appellant["name"] if appellant else None
            appeal["appellant_is_party"] = any(p["id"] == appeal["appellant_party_id"] for p in parties)
    finally:
        con.close()

    cited = json.loads(row["cited_articles"])
    case = {k: row[k] for k in ("id", "case_no", "title", "type", "court", "status", "status_ar",
                                "claim_amount", "currency", "filing_date", "judgment_date",
                                "notification_date", "next_hearing_date", "judgment_summary")}
    case["parties"] = [dict(p) for p in parties]
    case["appeal"] = appeal
    case["cited_articles"] = [article_brief(a) for a in cited]
    case["prior_judgments"] = judgments
    party_ids = [p["id"] for p in case["parties"]]
    if appeal and appeal["appellant_party_id"] not in party_ids:
        party_ids.append(appeal["appellant_party_id"])
    return {"found": True, "case": case, "source_ids": [cid, *judgment_ids, *cited, *party_ids]}
