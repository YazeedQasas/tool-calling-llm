"""Deterministic calculations: deadlines and amounts. The LLM never does date or
arithmetic math itself; it calls these. Every result shows its working.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache

import yaml

from src.config import ROOT

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]


@lru_cache(maxsize=None)
def load_rules(name: str) -> dict:
    with open(ROOT / "data" / "rules" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _calendar() -> dict:
    with open(ROOT / "data" / "holidays.json", encoding="utf-8") as f:
        data = json.load(f)
    holidays = {date.fromisoformat(h["date"]): h["name"] for h in data["holidays"]}
    return {
        "weekend": {WEEKDAYS.index(d) for d in data["weekend_days"]},
        "holidays": holidays,
        "first": min(holidays),
        "last": max(holidays),
        "source": data["source_article"],
    }


def _parse_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def day_off_reason(d: date) -> str | None:
    """Why `d` is not a working day, or None if it is one."""
    cal = _calendar()
    if d in cal["holidays"]:
        return f"عطلة رسمية: {cal['holidays'][d]}"
    if d.weekday() in cal["weekend"]:
        return f"عطلة نهاية الأسبوع ({WEEKDAYS_AR[d.weekday()]})"
    return None


def _fmt(d: date) -> str:
    return f"{d.isoformat()} ({WEEKDAYS_AR[d.weekday()]})"


# --- compute_deadline ------------------------------------------------------------

def compute_deadline(start_date: str, procedure_type: str) -> dict:
    """Last day to file, counted from `start_date` (the notification date).

    The start day is not counted (PROC-6); if the last day is a weekend or
    official holiday, the deadline moves to the next working day (PROC-7, PROC-8).
    """
    procedures = load_rules("admissibility")["procedures"]
    proc = procedures.get(str(procedure_type).strip().lower())
    if proc is None:
        return {"found": False, "error": "unknown_procedure", "procedure_type": procedure_type,
                "message": f"Unknown procedure '{procedure_type}'. Valid: {sorted(procedures)}."}
    start = _parse_date(start_date)
    if start is None:
        return {"found": False, "error": "invalid_date", "start_date": start_date,
                "message": f"'{start_date}' is not a date in YYYY-MM-DD format."}

    counting = load_rules("admissibility")["counting"]
    n = proc["period_days"]
    raw = start + timedelta(days=n) if counting["exclude_start_day"] else start + timedelta(days=n - 1)
    steps = [
        f"تاريخ التبليغ: {_fmt(start)}. لا يحسب يوم التبليغ (PROC-6)، فتبدأ المدة من {_fmt(start + timedelta(days=1))}.",
        f"مدة {proc['name_ar']}: {n} يوماً ({proc['source']}). آخر يوم في المدة: {_fmt(raw)}.",
    ]
    deadline, skipped = raw, []
    while counting["extend_if_last_day_off"] and (reason := day_off_reason(deadline)):
        skipped.append({"date": deadline.isoformat(), "reason": reason})
        steps.append(f"{_fmt(deadline)} {reason}، فتمتد المدة إلى اليوم التالي (PROC-7).")
        deadline += timedelta(days=1)
    steps.append(f"آخر موعد للتقديم: {_fmt(deadline)}.")

    cal = _calendar()
    warning = None
    if not cal["first"].replace(month=1, day=1) <= deadline <= cal["last"].replace(month=12, day=31):
        warning = (f"The holiday calendar covers {cal['first'].year}-{cal['last'].year} only; "
                   "holidays outside it are not taken into account.")
    return {
        "found": True, "procedure_type": procedure_type, "procedure_ar": proc["name_ar"],
        "start_date": start.isoformat(), "period_days": n,
        "raw_deadline": raw.isoformat(), "deadline": deadline.isoformat(),
        "deadline_weekday_ar": WEEKDAYS_AR[deadline.weekday()],
        "extended": bool(skipped), "skipped_days": skipped, "steps": steps, "warning": warning,
        "source_ids": [proc["source"], "PROC-6"] + (["PROC-7", cal["source"]] if skipped else []),
    }


# --- compute ----------------------------------------------------------------------

def _money(x: Decimal) -> float:
    return float(x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _amount(inputs: dict, key: str) -> Decimal | None:
    try:
        value = Decimal(str(inputs[key]))
    except Exception:
        return None
    return value if value >= 0 else None


def _appeal_fee(inputs: dict) -> dict:
    r = load_rules("calculations")["appeal_fee"]
    claim = _amount(inputs, "claim_amount")
    if claim is None:
        return {"error": "invalid_inputs", "message": "appeal_fee needs claim_amount (a number >= 0)."}
    raw = claim * Decimal(str(r["rate"]))
    fee = min(max(raw, Decimal(r["minimum"])), Decimal(r["maximum"]))
    steps = [f"{r['rate'] * 100:g}% × {_money(claim):g} = {_money(raw):g}"]
    if raw < r["minimum"]:
        steps.append(f"أقل من الحد الأدنى ({r['minimum']})، فيستوفى الحد الأدنى: {r['minimum']}")
    elif raw > r["maximum"]:
        steps.append(f"أكثر من الحد الأقصى ({r['maximum']})، فيستوفى الحد الأقصى: {r['maximum']}")
    return {"result": _money(fee), "steps": steps, "source_ids": [r["source"]]}


def _max_deposit(inputs: dict) -> dict:
    r = load_rules("calculations")["max_deposit"]
    rent = _amount(inputs, "monthly_rent")
    if rent is None:
        return {"error": "invalid_inputs", "message": "max_deposit needs monthly_rent (a number >= 0)."}
    result = rent * r["months_of_rent"]
    return {"result": _money(result), "steps": [f"{r['months_of_rent']} × {_money(rent):g} = {_money(result):g}"],
            "source_ids": [r["source"]]}


def _max_rent_increase(inputs: dict) -> dict:
    schedule = load_rules("calculations")["rent_increase"]["schedule"]
    rent = _amount(inputs, "annual_rent")
    renewal = _parse_date(inputs.get("renewal_date"))
    if rent is None or renewal is None:
        return {"error": "invalid_inputs",
                "message": "max_rent_increase needs annual_rent (a number >= 0) and renewal_date (YYYY-MM-DD)."}
    applicable = [s for s in schedule if s["from"] <= renewal]
    if not applicable:
        return {"error": "invalid_inputs", "message": f"No rent-increase rule in force on {renewal}."}
    rule = applicable[-1]
    increase = rent * Decimal(str(rule["rate"]))
    return {
        "result": {"max_increase": _money(increase), "max_new_rent": _money(rent + increase), "rate": rule["rate"]},
        "steps": [f"تاريخ التجديد {renewal.isoformat()}: النسبة السارية {rule['rate'] * 100:g}% ({rule['source']})",
                  f"{rule['rate'] * 100:g}% × {_money(rent):g} = {_money(increase):g}",
                  f"الأجرة القصوى الجديدة: {_money(rent):g} + {_money(increase):g} = {_money(rent + increase):g}"],
        "source_ids": [s["source"] for s in applicable],
    }


def _days_between(inputs: dict) -> dict:
    a, b = _parse_date(inputs.get("from_date")), _parse_date(inputs.get("to_date"))
    if a is None or b is None:
        return {"error": "invalid_inputs", "message": "days_between needs from_date and to_date (YYYY-MM-DD)."}
    days = (b - a).days
    return {"result": days, "steps": [f"{b.isoformat()} - {a.isoformat()} = {days} يوماً"], "source_ids": []}


COMPUTATIONS = {
    "appeal_fee": _appeal_fee,
    "max_deposit": _max_deposit,
    "max_rent_increase": _max_rent_increase,
    "days_between": _days_between,
}


def compute(type: str, inputs: dict) -> dict:
    """Fees and amounts with the working shown. `type` is one of COMPUTATIONS."""
    fn = COMPUTATIONS.get(str(type).strip().lower())
    if fn is None:
        return {"found": False, "error": "unknown_type", "type": type,
                "message": f"Unknown computation '{type}'. Valid: {sorted(COMPUTATIONS)}."}
    if not isinstance(inputs, dict):
        return {"found": False, "error": "invalid_inputs", "type": type, "message": "inputs must be an object."}
    out = fn(inputs)
    if "error" in out:
        return {"found": False, "type": type, **out}
    return {"found": True, "type": type, "inputs": inputs,
            "currency": load_rules("calculations")["currency"] if type != "days_between" else None, **out}
