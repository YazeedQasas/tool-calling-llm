"""Phase 2b checks: the knowledge graph and get_neighbors."""

import networkx as nx
import pytest

from src.graph import INTENTIONAL_ORPHANS, build_graph, get_graph, get_neighbors


def ids(result, hop=None):
    return {n["id"] for n in result["nodes"] if hop is None or n["hop"] == hop}


# --- graph integrity -------------------------------------------------------------

def test_no_broken_links():
    assert build_graph().broken_links == []


def test_only_intentional_orphans():
    g = get_graph()
    assert {n for n in g if g.degree(n) == 0} == set(INTENTIONAL_ORPHANS)


def test_node_and_edge_counts():
    g = get_graph()
    types = [d["type"] for _, d in g.nodes(data=True)]
    assert (types.count("Law"), types.count("Article"), types.count("Case"),
            types.count("Party"), types.count("Judgment")) == (2, 30, 10, 20, 6)
    # every article is part of exactly one law
    assert sum(1 for *_, k in g.edges(keys=True) if k == "PART_OF") == 30


def test_every_node_and_edge_has_a_source():
    g = get_graph()
    assert all(d.get("source") for _, d in g.nodes(data=True))
    assert all(d.get("source") for *_, d in g.edges(data=True))


def test_case_to_articles_to_referred_articles_path():
    """What you follow by eye in graph.html: CASE-1 -> RENT-9 -> RENT-10 -> PROC-2."""
    g = get_graph()
    assert g.has_edge("CASE-1", "RENT-9", key="CITES")
    assert g.has_edge("RENT-9", "RENT-10", key="REFERS_TO")
    assert g.has_edge("RENT-10", "PROC-2", key="REFERS_TO")
    assert nx.has_path(g, "CASE-1", "PROC-2")


def test_party_role_and_amendment_date_on_edges():
    g = get_graph()
    assert g.edges["P-1", "CASE-4", "PARTY_IN"]["role"] == "plaintiff"
    assert g.edges["RENT-8", "RENT-16", "AMENDED_BY"]["date"] == "2023-07-01"


# --- get_neighbors ---------------------------------------------------------------

def test_hops_1_exact():
    r = get_neighbors("PROC-5", hops=1, max_nodes=50)
    assert r["found"] and not r["truncated"]
    assert ids(r, 0) == {"PROC-5"}
    assert ids(r, 1) == {"LAW-PROC", "PROC-2", "PROC-6", "PROC-13"}
    assert ids(r) == {"PROC-5", "LAW-PROC", "PROC-2", "PROC-6", "PROC-13"}


def test_hops_2_exact():
    r = get_neighbors("PROC-5", hops=2, max_nodes=50)
    # PROC-6 -> PROC-7 (holiday extension) is only reachable at hop 2
    assert ids(r, 2) == {"RENT-10", "PROC-7", "PROC-9", "PROC-11", "PROC-12"}
    assert len(r["nodes"]) == 10


def test_law_nodes_are_not_expanded():
    r = get_neighbors("PROC-5", hops=3, max_nodes=100)
    # PROC-1 and PROC-14 are linked only to LAW-PROC, so they must never appear
    assert "LAW-PROC" in ids(r)
    assert not {"PROC-1", "PROC-14"} & ids(r)


def test_via_says_how_each_node_was_reached():
    r = get_neighbors("PROC-5", hops=2, max_nodes=50)
    by_id = {n["id"]: n for n in r["nodes"]}
    assert by_id["PROC-5"]["via"] is None
    assert by_id["PROC-7"]["via"] == {"from": "PROC-6", "type": "REFERS_TO", "direction": "out"}
    assert by_id["PROC-13"]["via"] == {"from": "PROC-5", "type": "REFERS_TO", "direction": "in"}


def test_edges_only_between_returned_nodes():
    r = get_neighbors("PROC-5", hops=1)
    kept = ids(r)
    assert r["edges"] and all(e["source"] in kept and e["target"] in kept for e in r["edges"])
    assert all(e["from_file"] for e in r["edges"])


@pytest.mark.parametrize("limit", [1, 3, 7])
def test_max_nodes_respected_nearest_first(limit):
    r = get_neighbors("CASE-1", hops=3, max_nodes=limit)
    assert len(r["nodes"]) == limit
    assert r["truncated"]
    hops = [n["hop"] for n in r["nodes"]]
    assert hops == sorted(hops)


def test_relation_type_filter():
    r = get_neighbors("PROC-5", hops=1, relation_types=["REFERS_TO"])
    assert ids(r) == {"PROC-5", "PROC-2", "PROC-6", "PROC-13"}
    assert {e["type"] for e in r["edges"]} == {"REFERS_TO"}


def test_party_in_two_cases_links_them():
    r = get_neighbors("P-1", hops=1)
    assert ids(r, 1) == {"CASE-1", "CASE-4"}


def test_defaults_come_from_config():
    r = get_neighbors("PROC-5")
    assert (r["hops"], r["max_nodes"]) == (1, 20)


def test_unknown_id_not_found():
    r = get_neighbors("ART-999")
    assert r == {"found": False, "error": "not_found", "node_id": "ART-999",
                 "message": "No node with id 'ART-999' in the knowledge graph."}


@pytest.mark.parametrize("bad", [-1, 4])
def test_invalid_hops(bad):
    r = get_neighbors("PROC-5", hops=bad)
    assert not r["found"] and r["error"] == "invalid_hops"


def test_invalid_relation_type():
    r = get_neighbors("PROC-5", relation_types=["LIKES"])
    assert not r["found"] and r["error"] == "invalid_relation_types"
