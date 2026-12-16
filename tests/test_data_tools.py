"""Phase 3 checks: lookup_case, search_law, get_article, check_status, search_with_context.

Search tests need the local embedding model and are skipped when it is not running.
"""

import sqlite3

import pytest

from src.config import ROOT, load_config
from src.graph import search_with_context
from src.tools.cases import _connect, lookup_case
from src.tools.law import check_status, get_article, search_law

APPEAL_Q = "ما هي مدة الطعن بالاستئناف؟"


@pytest.fixture(scope="session", autouse=True)
def cases_db():
    """Build the SQLite file if a fresh clone has not run the load script yet."""
    path = ROOT / load_config()["paths"]["cases_db"]
    if not path.exists():
        from scripts.load_data import build_db
        build_db(path)


@pytest.fixture(scope="session")
def embeddings_up():
    if not (ROOT / load_config()["paths"]["article_index"]).exists():
        pytest.skip("article index not built; run python -m scripts.load_data")
    try:
        from src.embeddings import embed
        embed(["ping"])
    except Exception as e:
        pytest.skip(f"embedding server not reachable: {e}")


def ids(result):
    return [r["article_id"] for r in result["results"]]


# --- lookup_case -------------------------------------------------------------------

@pytest.mark.parametrize("given", [3, "3", "CASE-3", "case 3", "٣"])
def test_lookup_case_accepts_number_forms(given):
    r = lookup_case(given)
    assert r["found"] and r["case"]["id"] == "CASE-3"


def test_lookup_case_contents():
    c = lookup_case(1)["case"]
    assert c["status"] == "under_appeal" and c["notification_date"] == "2026-02-01"
    assert [(p["id"], p["role"]) for p in c["parties"]] == [("P-1", "plaintiff"), ("P-2", "defendant")]
    assert c["parties"][0]["name"] == "شركة الأفق التجريبية للعقارات"
    assert [j["id"] for j in c["prior_judgments"]] == ["JUD-1"]
    assert c["prior_judgments"][0]["cites"] == ["RENT-6", "RENT-9", "RENT-10"]
    assert c["appeal"]["filed_date"] == "2026-02-22" and c["appeal"]["appellant_is_party"]


def test_lookup_case_source_ids():
    r = lookup_case(1)
    assert r["source_ids"] == ["CASE-1", "JUD-1", "RENT-6", "RENT-9", "RENT-10", "P-1", "P-2"]


def test_lookup_case_without_judgment():
    c = lookup_case(3)["case"]
    assert c["judgment_date"] is None and c["appeal"] is None and c["prior_judgments"] == []
    assert c["next_hearing_date"] == "2027-01-12"


def test_lookup_case_flags_non_party_appellant():
    appeal = lookup_case(10)["case"]["appeal"]
    assert appeal["appellant_party_id"] == "P-20" and appeal["appellant_is_party"] is False


def test_lookup_case_not_found():
    r = lookup_case(99)
    assert r["found"] is False and r["error"] == "not_found" and r["case_id"] == "CASE-99"


@pytest.mark.parametrize("bad", ["abc", "", "CASE-", None])
def test_lookup_case_invalid_id(bad):
    r = lookup_case(bad)
    assert r["found"] is False and r["error"] == "invalid_case_id"


def test_database_is_read_only():
    con = _connect()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        con.execute("UPDATE cases SET status = 'x' WHERE id = 'CASE-1'")
    con.close()


# --- get_article -----------------------------------------------------------------------

@pytest.mark.parametrize("law", ["LAW-PROC", "PROC", "law-proc"])
def test_get_article(law):
    r = get_article(law, 7)
    assert r["found"] and r["source_ids"] == ["PROC-7"]
    a = r["article"]
    assert a["title"] == "امتداد المدة" and "عطلة رسمية" in a["text"]
    assert [x["article_id"] for x in a["refers_to"]] == ["PROC-8"]


def test_get_article_amendment_history():
    a = get_article("LAW-RENT", 8)["article"]
    assert a["status"] == "amended" and a["amended_by"] == [{"article_id": "RENT-16", "date": "2023-07-01"}]
    assert len(a["history"]) == 2


def test_get_article_not_found():
    assert get_article("LAW-PROC", 99)["error"] == "not_found"
    assert get_article("LAW-TAX", 1)["error"] == "law_not_found"
    assert get_article("LAW-PROC", "five")["error"] == "invalid_article_no"


# --- check_status -------------------------------------------------------------------------

@pytest.mark.parametrize("law,no,as_of,expected", [
    ("LAW-RENT", 8, "2023-06-30", "in_force"),          # day before the amendment
    ("LAW-RENT", 8, "2023-07-01", "amended"),           # amendment day
    ("LAW-RENT", 12, "2021-12-31", "in_force"),
    ("LAW-RENT", 12, "2022-01-01", "repealed"),
    ("LAW-RENT", 16, "2023-06-30", "not_yet_in_force"),
    ("LAW-RENT", 16, "2023-07-01", "in_force"),
    ("LAW-PROC", 5, "2026-05-01", "in_force"),
    ("LAW-PROC", 5, "2018-12-31", "not_yet_in_force"),  # before the law was enacted
])
def test_check_status(law, no, as_of, expected):
    r = check_status(law, no, as_of)
    assert r["found"] and r["status"] == expected and r["as_of_date"] == as_of


def test_check_status_amended_cites_amending_article():
    r = check_status("LAW-RENT", 8, "2024-01-01")
    assert r["source_ids"] == ["RENT-8", "RENT-16"] and r["status_ar"] == "معدلة"


def test_check_status_defaults_to_today():
    r = check_status("LAW-RENT", 12)
    assert r["status"] == "repealed"


def test_check_status_errors():
    assert check_status("LAW-RENT", 8, "01/07/2023")["error"] == "invalid_date"
    assert check_status("LAW-RENT", 99, "2024-01-01")["error"] == "not_found"


# --- search_law ----------------------------------------------------------------------------

def test_search_law_finds_appeal_deadline(embeddings_up):
    r = search_law(APPEAL_Q)
    assert r["found"] and r["k"] == 3
    assert ids(r)[0] == "PROC-5"
    assert r["results"][0]["score"] >= r["results"][1]["score"] >= r["results"][2]["score"]
    assert r["source_ids"] == ids(r)


@pytest.mark.parametrize("query,expected", [
    ("ما هي أسباب إخلاء المأجور؟", "RENT-9"),
    ("كم مبلغ التأمين الذي يجوز للمؤجر أخذه؟", "RENT-11"),
    ("رسوم تقديم لائحة الاستئناف", "PROC-12"),
])
def test_search_law_other_topics(embeddings_up, query, expected):
    assert expected in ids(search_law(query))


def test_search_law_k_is_clamped(embeddings_up):
    assert search_law(APPEAL_Q, k=50)["k"] == load_config()["search"]["max_k"]
    assert len(search_law(APPEAL_Q, k=1)["results"]) == 1


def test_search_law_empty_query():
    assert search_law("  ")["error"] == "empty_query"


# --- search_with_context --------------------------------------------------------------------

def test_context_finds_linked_articles_plain_search_misses(embeddings_up):
    """The point of the graph: PROC-6 (counting days) and PROC-7 (holiday extension)
    decide the appeal deadline, but neither is in plain search's top 3."""
    plain = ids(search_law(APPEAL_Q))
    hop1 = search_with_context(APPEAL_Q, hops=1)
    hop2 = search_with_context(APPEAL_Q, hops=2)
    assert "PROC-6" not in plain and "PROC-7" not in plain
    assert "PROC-6" in ids(hop1) and "PROC-7" not in ids(hop1)
    assert "PROC-7" in ids(hop2)

    proc7 = next(r for r in hop2["results"] if r["article_id"] == "PROC-7")
    assert proc7["origin"] == "graph" and proc7["hop"] == 2
    assert proc7["via"] == {"from": "PROC-6", "type": "REFERS_TO", "direction": "out"}
    assert proc7["expanded_from"] == "PROC-5" and "عطلة" in proc7["text"]


def test_context_keeps_search_hits_and_their_scores(embeddings_up):
    plain = search_law(APPEAL_Q)
    ctx = search_with_context(APPEAL_Q, hops=2)
    hits = [r for r in ctx["results"] if r["origin"] == "search"]
    assert [h["article_id"] for h in hits] == ids(plain)
    assert [h["score"] for h in hits] == [p["score"] for p in plain["results"]]
    assert ctx["counts"] == {"search": 3, "graph": len(ctx["results"]) - 3}


def test_context_ranked_by_score_then_hop(embeddings_up):
    res = search_with_context(APPEAL_Q, hops=2)["results"]
    hit_score = {r["article_id"]: r["score"] for r in res if r["origin"] == "search"}
    keys = [(-(r["score"] if r["origin"] == "search" else hit_score[r["expanded_from"]]), r["hop"]) for r in res]
    assert keys == sorted(keys)
    assert res[0]["article_id"] == "PROC-5"


def test_context_no_duplicates_and_articles_only(embeddings_up):
    res = search_with_context(APPEAL_Q, hops=3, max_nodes=50)["results"]
    assert len(ids({"results": res})) == len(set(ids({"results": res})))
    assert all(r["article_id"].startswith(("RENT-", "PROC-")) for r in res)


def test_context_follows_only_configured_relations(embeddings_up):
    res = search_with_context(APPEAL_Q, hops=2)["results"]
    assert {r["via"]["type"] for r in res if r["via"]} <= {"REFERS_TO", "AMENDED_BY"}


def test_context_amendment_link(embeddings_up):
    """Searching for the rent-increase cap brings in the amending article."""
    res = search_with_context("ما هي نسبة زيادة الأجرة المسموح بها عند تجديد العقد؟", hops=1)
    assert {"RENT-8", "RENT-16"} <= set(ids(res))


def test_context_empty_query():
    assert search_with_context("")["error"] == "empty_query"
