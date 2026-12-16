"""Phase 2 checks: the synthetic data is complete, consistent and loads."""

import json
import sqlite3
from datetime import date

import pytest
import yaml

from src.config import ROOT, load_config

DATA = ROOT / "data"


def _json(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def d():
    return {
        "cases": _json("cases.json"),
        "laws": _json("laws.json"),
        "judgments": _json("judgments.json"),
        "holidays": _json("holidays.json"),
        "expected": yaml.safe_load(open(ROOT / "tests/fixtures/expected_admissibility.yaml", encoding="utf-8")),
    }


# --- every file is marked synthetic ------------------------------------------

@pytest.mark.parametrize("name", ["cases.json", "laws.json", "judgments.json", "holidays.json"])
def test_json_files_start_with_synthetic_note(name):
    raw = (DATA / name).read_text(encoding="utf-8")
    first_key = next(iter(json.loads(raw)))
    assert first_key == "_note"
    assert "SYNTHETIC" in json.loads(raw)["_note"]


def test_rules_file_starts_with_synthetic_note():
    first_line = (DATA / "rules/admissibility.yaml").read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("#") and "SYNTHETIC" in first_line


# --- sizes --------------------------------------------------------------------

def test_sizes(d):
    assert len(d["cases"]["cases"]) == 10
    assert len(d["laws"]["laws"]) == 2
    assert len(d["laws"]["articles"]) == 30
    assert len(d["judgments"]["judgments"]) == 6


# --- every relation points at something that exists ---------------------------

def test_all_references_resolve(d):
    articles = {a["id"] for a in d["laws"]["articles"]}
    laws = {law["id"] for law in d["laws"]["laws"]}
    parties = {p["id"] for p in d["cases"]["parties"]}
    cases = {c["id"] for c in d["cases"]["cases"]}
    judgments = {j["id"] for j in d["judgments"]["judgments"]}

    broken = []
    for a in d["laws"]["articles"]:
        broken += [(a["id"], "law_id", a["law_id"])] if a["law_id"] not in laws else []
        broken += [(a["id"], "refers_to", r) for r in a["refers_to"] if r not in articles]
        broken += [(a["id"], "amended_by", m["article_id"]) for m in a["amended_by"] if m["article_id"] not in articles]
    for c in d["cases"]["cases"]:
        broken += [(c["id"], "party", p["party_id"]) for p in c["parties"] if p["party_id"] not in parties]
        broken += [(c["id"], "cited_articles", r) for r in c["cited_articles"] if r not in articles]
        broken += [(c["id"], "prior_judgments", r) for r in c["prior_judgments"] if r not in judgments]
        if c["appeal"] and c["appeal"]["appellant_party_id"] not in parties:
            broken.append((c["id"], "appellant", c["appeal"]["appellant_party_id"]))
    for j in d["judgments"]["judgments"]:
        broken += [(j["id"], "case_id", j["case_id"])] if j["case_id"] not in cases else []
        broken += [(j["id"], "cites", r) for r in j["cites"] if r not in articles]
    assert broken == []


def test_ids_unique(d):
    for items in (d["laws"]["articles"], d["cases"]["cases"], d["cases"]["parties"], d["judgments"]["judgments"]):
        ids = [x["id"] for x in items]
        assert len(ids) == len(set(ids))


# --- the relations the plan asks for -------------------------------------------

def test_reference_chain_of_at_least_three_articles(d):
    refs = {a["id"]: a["refers_to"] for a in d["laws"]["articles"]}

    def longest(node, seen):
        return 1 + max((longest(n, seen | {n}) for n in refs[node] if n not in seen), default=0)

    assert max(longest(a, {a}) for a in refs) >= 3
    # the specific chain the later phases rely on
    assert "PROC-6" in refs["PROC-5"] and "PROC-7" in refs["PROC-6"] and "PROC-8" in refs["PROC-7"]


def test_an_amended_article(d):
    amended = [a for a in d["laws"]["articles"] if a["status"] == "amended"]
    assert amended and all(a["amended_by"] for a in amended)


def test_an_article_cited_by_two_cases(d):
    counts = {}
    for c in d["cases"]["cases"]:
        for a in c["cited_articles"]:
            counts[a] = counts.get(a, 0) + 1
    assert max(counts.values()) >= 2


def test_a_party_in_two_cases(d):
    counts = {}
    for c in d["cases"]["cases"]:
        for p in c["parties"]:
            counts[p["party_id"]] = counts.get(p["party_id"], 0) + 1
    assert max(counts.values()) >= 2


def test_judgment_case_links_agree(d):
    by_case = {c["id"]: set(c["prior_judgments"]) for c in d["cases"]["cases"]}
    for j in d["judgments"]["judgments"]:
        assert j["id"] in by_case[j["case_id"]]


# --- edge cases are present and consistent with the expected outcomes ----------

def test_every_case_has_an_expected_outcome(d):
    assert set(d["expected"]) == {c["id"] for c in d["cases"]["cases"]}


def test_edge_cases_present(d):
    cases = {c["id"]: c for c in d["cases"]["cases"]}
    exp = d["expected"]

    def filed(cid):
        return date.fromisoformat(cases[cid]["appeal"]["filed_date"])

    late = [c for c, e in exp.items() if "filed_within_deadline" in e["failed"]]
    on_day = [c for c, e in exp.items() if e["deadline"] and cases[c]["appeal"] and filed(c) == e["deadline"]
              and e["deadline"] == e["deadline_raw"]]
    holiday = [c for c, e in exp.items() if e["deadline"] and e["deadline"] != e["deadline_raw"]]
    assert late and on_day and holiday

    # the holiday case: the raw day-30 date really is a listed holiday
    hol_dates = {h["date"] for h in d["holidays"]["holidays"]}
    assert all(exp[c]["deadline_raw"].isoformat() in hol_dates for c in holiday)
    # and a naive count would have rejected it
    assert all(filed(c) > exp[c]["deadline_raw"] for c in holiday)


def test_late_appeal_is_really_late(d):
    cases = {c["id"]: c for c in d["cases"]["cases"]}
    for cid, e in d["expected"].items():
        if "filed_within_deadline" in e["failed"]:
            assert date.fromisoformat(cases[cid]["appeal"]["filed_date"]) > e["deadline"]


# --- the load script ------------------------------------------------------------

def test_load_db_and_query_case(tmp_path):
    from scripts.load_data import build_db

    db = tmp_path / "cases.db"
    build_db(db)
    con = sqlite3.connect(db)
    row = con.execute("SELECT id, status FROM cases WHERE case_no = 3").fetchone()
    n_parties = con.execute("SELECT COUNT(*) FROM case_parties WHERE case_id = 'CASE-3'").fetchone()[0]
    con.close()
    assert row == ("CASE-3", "pending")
    assert n_parties == 2


def test_article_index_search():
    from src.embeddings import VectorIndex, embed

    path = ROOT / load_config()["paths"]["article_index"]
    if not path.exists():
        pytest.skip("article index not built; run python -m scripts.load_data")
    index = VectorIndex.load(path)
    assert len(index.ids) == 30
    try:
        q = embed(["ما هي مدة الطعن بالاستئناف؟"])[0]
    except Exception as e:  # embedding server not running
        pytest.skip(f"embedding server not reachable: {e}")
    assert index.search(q, k=1)[0][0] == "PROC-5"
