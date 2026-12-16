"""Knowledge graph built directly from the synthetic JSON (plain code, no model).

    python -m src.graph    # writes data/graph/graph.json, graph.html, graph_report.md

Nodes:  Law, Article, Case, Party, Judgment
Edges:  PART_OF     article  -> law
        REFERS_TO   article  -> article
        AMENDED_BY  article  -> article     (date)
        CITES       case     -> article,  judgment -> article
        PARTY_IN    party    -> case        (role)
        DECIDED_IN  judgment -> case

Every node and edge records the file and field it came from.
"""

from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import networkx as nx

from src.config import ROOT, load_config

NODE_TYPES = ("Law", "Article", "Case", "Party", "Judgment")
EDGE_TYPES = ("PART_OF", "REFERS_TO", "AMENDED_BY", "CITES", "PARTY_IN", "DECIDED_IN")

# Nodes with no edges that exist on purpose. Anything else isolated is a data bug.
INTENTIONAL_ORPHANS = {
    "P-20": "Filed the appeal in CASE-10 without being a party to it (the 'appellant is not a party' edge case), so it has no PARTY_IN edge.",
}

COLORS = {"Law": "#6d28d9", "Article": "#2563eb", "Case": "#dc2626", "Party": "#16a34a", "Judgment": "#d97706"}


def _read(name: str) -> dict:
    with open(ROOT / "data" / name, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class BuildResult:
    graph: nx.MultiDiGraph
    broken_links: list[dict] = field(default_factory=list)


def build_graph() -> BuildResult:
    laws, cases, judgments = _read("laws.json"), _read("cases.json"), _read("judgments.json")
    g = nx.MultiDiGraph()
    broken: list[dict] = []

    # --- nodes -------------------------------------------------------------
    for law in laws["laws"]:
        g.add_node(law["id"], type="Law", label=law["name"], source="laws.json#laws")
    for a in laws["articles"]:
        g.add_node(a["id"], type="Article", label=f"{a['id']} {a['title']}", status=a["status"],
                   source="laws.json#articles")
    for p in cases["parties"]:
        g.add_node(p["id"], type="Party", label=p["name"], source="cases.json#parties")
    for c in cases["cases"]:
        g.add_node(c["id"], type="Case", label=f"{c['id']} {c['title']}", status=c["status"],
                   source="cases.json#cases")
    for j in judgments["judgments"]:
        g.add_node(j["id"], type="Judgment", label=f"{j['id']} {j['kind_ar']}", source="judgments.json#judgments")

    # --- edges (only to ids that exist; the rest are reported as broken) ---
    def link(src: str, dst: str, etype: str, source: str, **attrs) -> None:
        if dst not in g:
            broken.append({"from": src, "to": dst, "type": etype, "source": source})
            return
        g.add_edge(src, dst, key=etype, type=etype, source=source, **attrs)

    for a in laws["articles"]:
        link(a["id"], a["law_id"], "PART_OF", "laws.json#articles.law_id")
        for r in a["refers_to"]:
            link(a["id"], r, "REFERS_TO", "laws.json#articles.refers_to")
        for m in a["amended_by"]:
            link(a["id"], m["article_id"], "AMENDED_BY", "laws.json#articles.amended_by", date=m["date"])
    for c in cases["cases"]:
        for p in c["parties"]:
            link(p["party_id"], c["id"], "PARTY_IN", "cases.json#cases.parties", role=p["role"], role_ar=p["role_ar"])
        for r in c["cited_articles"]:
            link(c["id"], r, "CITES", "cases.json#cases.cited_articles")
        for jid in c["prior_judgments"]:
            # The edge itself comes from judgments.json; here we only check the id exists.
            if jid not in g:
                broken.append({"from": c["id"], "to": jid, "type": "DECIDED_IN", "source": "cases.json#cases.prior_judgments"})
    for j in judgments["judgments"]:
        link(j["id"], j["case_id"], "DECIDED_IN", "judgments.json#judgments.case_id")
        for r in j["cites"]:
            link(j["id"], r, "CITES", "judgments.json#judgments.cites")

    return BuildResult(g, broken)


@lru_cache(maxsize=1)
def get_graph() -> nx.MultiDiGraph:
    """The graph, built once per process from the JSON (the source of truth)."""
    return build_graph().graph


# --- retrieval ----------------------------------------------------------------

def _node_dict(g: nx.MultiDiGraph, nid: str, hop: int, via: dict | None) -> dict:
    attrs = g.nodes[nid]
    return {"id": nid, "type": attrs["type"], "label": attrs["label"], "hop": hop,
            "source": attrs["source"], "via": via}


def get_neighbors(
    node_id: str,
    hops: int | None = None,
    max_nodes: int | None = None,
    relation_types: list[str] | None = None,
) -> dict:
    """The nodes around `node_id`, breadth-first, following edges in both directions.

    - `hops`: how many levels out (default from config, 0..max_hops).
    - `max_nodes`: total nodes returned, including the start node; nearest first.
    - `relation_types`: only follow these edge types (default: all).
    Nodes of a type listed in config `graph.no_expand_types` are returned but
    not expanded through. Each node says its hop distance and the edge it was
    reached by (`via`); edges among the returned nodes are listed too.
    """
    cfg = load_config()["graph"]
    hops = cfg["hops"] if hops is None else hops
    max_nodes = cfg["max_nodes"] if max_nodes is None else max_nodes
    no_expand = set(cfg.get("no_expand_types", []))
    g = get_graph()

    if node_id not in g:
        return {"found": False, "error": "not_found", "node_id": node_id,
                "message": f"No node with id '{node_id}' in the knowledge graph."}
    if not 0 <= hops <= cfg["max_hops"]:
        return {"found": False, "error": "invalid_hops", "node_id": node_id,
                "message": f"hops must be between 0 and {cfg['max_hops']}."}
    if relation_types:
        unknown = set(relation_types) - set(EDGE_TYPES)
        if unknown:
            return {"found": False, "error": "invalid_relation_types", "node_id": node_id,
                    "message": f"Unknown relation types: {sorted(unknown)}. Valid: {list(EDGE_TYPES)}."}
    allowed = set(relation_types) if relation_types else set(EDGE_TYPES)

    def adjacent(nid: str):
        """(neighbor, via) pairs in a stable order: outgoing then incoming, sorted."""
        out = [(v, {"from": nid, "type": k, "direction": "out"}) for _, v, k in g.out_edges(nid, keys=True) if k in allowed]
        inc = [(u, {"from": nid, "type": k, "direction": "in"}) for u, _, k in g.in_edges(nid, keys=True) if k in allowed]
        return sorted(out, key=lambda x: (x[1]["type"], x[0])) + sorted(inc, key=lambda x: (x[1]["type"], x[0]))

    hop_of = {node_id: 0}
    nodes = [_node_dict(g, node_id, 0, None)]
    queue = deque([node_id])
    truncated = False
    while queue:
        current = queue.popleft()
        if hop_of[current] == hops:
            continue
        if current != node_id and g.nodes[current]["type"] in no_expand:
            continue
        for nb, via in adjacent(current):
            if nb in hop_of:
                continue
            if len(nodes) >= max_nodes:
                truncated = True
                break
            hop_of[nb] = hop_of[current] + 1
            nodes.append(_node_dict(g, nb, hop_of[nb], via))
            queue.append(nb)
        if truncated:
            break

    kept = set(hop_of)
    edges = [{"source": u, "target": v, "type": k, **{a: d[a] for a in ("role", "date") if a in d}, "from_file": d["source"]}
             for u, v, k, d in g.edges(keys=True, data=True) if u in kept and v in kept and k in allowed]
    return {"found": True, "node_id": node_id, "hops": hops, "max_nodes": max_nodes,
            "truncated": truncated, "nodes": nodes, "edges": edges}


def search_with_context(
    query: str,
    k: int | None = None,
    hops: int | None = None,
    max_nodes: int | None = None,
    relation_types: list[str] | None = None,
) -> dict:
    """search_law for the top k articles, then expand each hit through the graph.

    Graph additions inherit the score of the hit they were reached from, and
    results are ranked by that score first and hop distance second, so each
    hit is followed by the articles linked to it. Every result says whether
    it came from the search or the graph, and if the graph, via which edge.
    Only Article nodes are returned; `relation_types` defaults to config
    `graph.context_relation_types`.
    """
    from src.tools.law import article_record, search_law  # avoids an import cycle

    cfg = load_config()["graph"]
    relation_types = relation_types or cfg["context_relation_types"]
    hops = cfg["hops"] if hops is None else hops
    plain = search_law(query, k)
    if not plain["found"]:
        return plain

    # best[id] = (score, hop, rank of the hit it came from, BFS order, entry)
    best: dict[str, tuple] = {}
    for rank, hit in enumerate(plain["results"]):
        best[hit["article_id"]] = (hit["score"], 0, rank, 0, hit | {"origin": "search", "hop": 0, "via": None})

    for rank, hit in enumerate(plain["results"]):
        nb = get_neighbors(hit["article_id"], hops=hops, max_nodes=max_nodes, relation_types=relation_types)
        if not nb["found"]:
            return nb | {"query": query}
        for order, node in enumerate(nb["nodes"]):
            if node["hop"] == 0 or node["type"] != "Article":
                continue
            old = best.get(node["id"])
            if old is not None and old[4]["origin"] == "search":
                continue  # a search hit stays a search hit
            key = (-hit["score"], node["hop"], rank, order)
            if old is not None and (-old[0], old[1], old[2], old[3]) <= key:
                continue  # already reached from a better hit or by a shorter path
            entry = article_record(node["id"]) | {
                "origin": "graph", "hop": node["hop"], "score": None,
                "expanded_from": hit["article_id"], "via": node["via"],
            }
            best[node["id"]] = (hit["score"], node["hop"], rank, order, entry)

    ordered = sorted(best.values(), key=lambda t: (-t[0], t[1], t[2], t[3]))
    results = [t[4] for t in ordered]
    return {
        "found": True, "query": query, "k": plain["k"], "hops": hops, "relation_types": relation_types,
        "results": results,
        "counts": {"search": sum(r["origin"] == "search" for r in results),
                   "graph": sum(r["origin"] == "graph" for r in results)},
        "source_ids": [r["article_id"] for r in results],
    }


# --- outputs --------------------------------------------------------------------

def save_json(g: nx.MultiDiGraph, path: Path) -> None:
    data = {
        "_note": "Generated by src/graph.py from the synthetic data files. Do not edit by hand.",
        "nodes": [{"id": n, **d} for n, d in g.nodes(data=True)],
        "edges": [{"source": u, "target": v, **d} for u, v, d in g.edges(data=True)],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def save_html(g: nx.MultiDiGraph, path: Path) -> None:
    from pyvis.network import Network

    # in_line: the vis.js library is embedded, so the page opens offline.
    net = Network(height="900px", width="100%", directed=True, cdn_resources="in_line", bgcolor="#ffffff")
    for n, d in g.nodes(data=True):
        net.add_node(n, label=d["label"] if d["type"] != "Article" else n, title=f"{d['type']}: {d['label']}",
                     color=COLORS[d["type"]], shape="dot", size={"Law": 28, "Case": 18}.get(d["type"], 12))
    for u, v, d in g.edges(data=True):
        title = d["type"] + (f" ({d['role_ar']})" if "role_ar" in d else "") + (f" {d['date']}" if "date" in d else "")
        net.add_edge(u, v, label=d["type"], title=title, font={"size": 8}, color="#9ca3af", arrows="to")
    net.set_options(json.dumps({
        "physics": {"solver": "forceAtlas2Based", "forceAtlas2Based": {"springLength": 120}},
        "interaction": {"hover": True, "navigationButtons": True},
    }))
    legend = "".join(f'<span style="color:{c};margin-right:14px">&#9679; {t}</span>' for t, c in COLORS.items())
    html = net.generate_html()
    html = html.replace("<body>", f'<body><div style="font-family:sans-serif;padding:8px 12px">'
                                  f'<b>Synthetic legal knowledge graph</b> &nbsp; {legend}</div>', 1)
    path.write_text(html, encoding="utf-8")


def report_markdown(result: BuildResult) -> str:
    g = result.graph
    node_counts = Counter(d["type"] for _, d in g.nodes(data=True))
    edge_counts = Counter(k for _, _, k in g.edges(keys=True))
    top = sorted(g.degree(), key=lambda x: (-x[1], x[0]))[:10]
    orphans = sorted(n for n in g if g.degree(n) == 0)
    unexpected = [n for n in orphans if n not in INTENTIONAL_ORPHANS]
    law_only = sorted((n for n, d in g.nodes(data=True)
                       if d["type"] == "Article"
                       and all(k == "PART_OF" for *_, k in [*g.in_edges(n, keys=True), *g.out_edges(n, keys=True)])),
                      key=lambda n: (n.split("-")[0], int(n.split("-")[1])))

    lines = ["# Knowledge graph report", "",
             "_Generated by `python -m src.graph` from the synthetic data. Do not edit by hand._", "",
             f"**{g.number_of_nodes()} nodes, {g.number_of_edges()} edges.**", "",
             "## Nodes by type", "", "| Type | Count |", "|---|---|"]
    lines += [f"| {t} | {node_counts.get(t, 0)} |" for t in NODE_TYPES]
    lines += ["", "## Edges by type", "", "| Type | Count |", "|---|---|"]
    lines += [f"| {t} | {edge_counts.get(t, 0)} |" for t in EDGE_TYPES]
    lines += ["", "## Most-connected nodes", "", "| Node | Type | Degree | Label |", "|---|---|---|---|"]
    lines += [f"| {n} | {g.nodes[n]['type']} | {deg} | {g.nodes[n]['label']} |" for n, deg in top]
    lines += ["", f"## Broken links: {len(result.broken_links)}", ""]
    lines += ([f"- `{b['from']}` -> `{b['to']}` ({b['type']}, from {b['source']})" for b in result.broken_links]
              or ["None. Every relation points at an id that exists."])
    lines += ["", f"## Orphan nodes (no edges at all): {len(orphans)}", ""]
    lines += [f"- `{n}` ({g.nodes[n]['label']}): "
              + (f"intentional. {INTENTIONAL_ORPHANS[n]}" if n in INTENTIONAL_ORPHANS else "**UNEXPECTED**")
              for n in orphans] or ["None."]
    lines += ["", f"Unexpected orphans: {len(unexpected)}", "",
              f"## Articles linked only to their law: {len(law_only)}", "",
              "Not a problem: no other article, case or judgment refers to or cites them, and they refer to",
              "nothing. Listed for information, since graph expansion never reaches them (laws are not expanded).", "",
              ", ".join(f"`{n}`" for n in law_only), ""]
    return "\n".join(lines)


def main() -> None:
    out = ROOT / load_config()["paths"]["graph_dir"]
    out.mkdir(parents=True, exist_ok=True)
    result = build_graph()
    save_json(result.graph, out / "graph.json")
    save_html(result.graph, out / "graph.html")
    (out / "graph_report.md").write_text(report_markdown(result), encoding="utf-8")
    g = result.graph
    print(f"Graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges, "
          f"{len(result.broken_links)} broken links -> {out.relative_to(ROOT).as_posix()}/graph.json, graph.html, graph_report.md")


if __name__ == "__main__":
    main()
