# graph_interface.py
# CRITICAL: This file defines the contract for graph data.
# All other modules import from here. Never change the function signatures.

from typing import List, Optional, Tuple

# ─────────────────────────────────────────────
# DATA TYPES
# ─────────────────────────────────────────────


def make_node(
    node_id: str, text: str, node_type: str, entity_id: Optional[str] = None
) -> dict:
    """Factory for a graph node."""
    return {"node_id": node_id, "text": text, "type": node_type, "entity_id": entity_id}


def make_edge(src: str, dst: str, edge_type: str = "kv_link") -> dict:
    """Factory for a graph edge."""
    return {"src": src, "dst": dst, "type": edge_type}


# ─────────────────────────────────────────────
# MAIN INTERFACE (replace body when real graph arrives)
# ─────────────────────────────────────────────


def load_graph(doc_id: str, page_id: str) -> dict:
    """
    Loads the document graph for a given page.

    Args:
        doc_id  : Document identifier (e.g. '0000971160')
        page_id : Page identifier (e.g. 'page_0')

    Returns:
        {
            "nodes": [{"node_id", "text", "type"}, ...],
            "edges": [{"src", "dst", "type"}, ...]
        }

    ── WHEN REAL GRAPH IS READY ──────────────────
    Replace only this function body:
        return your_graph_loader.load(doc_id, page_id)
    ─────────────────────────────────────────────
    """
    # MOCK — simulates the expected real graph format
    return {
        "nodes": [
            make_node("n1", "Invoice Number", "question"),
            make_node("n2", "INV-00045", "answer"),
            make_node("n3", "Date", "question"),
            make_node("n4", "12/05/2021", "answer"),
            make_node("n5", "Total Amount", "question"),
            make_node("n6", "$2,450.00", "answer"),
            make_node("n7", "Company Name", "question"),
            make_node("n8", "Acme Corp", "answer"),
        ],
        "edges": [
            make_edge("n1", "n2"),
            make_edge("n3", "n4"),
            make_edge("n5", "n6"),
            make_edge("n7", "n8"),
        ],
    }


# ─────────────────────────────────────────────
# HELPER UTILITIES (used by Tasks 3, 4, 5, 6)
# ─────────────────────────────────────────────


def validate_graph(graph: dict) -> bool:
    """Checks graph has correct structure."""
    if not isinstance(graph.get("nodes"), list):
        return False
    if not isinstance(graph.get("edges"), list):
        return False
    for node in graph["nodes"]:
        if not all(k in node for k in ["node_id", "text", "type"]):
            return False
    for edge in graph["edges"]:
        if not all(k in edge for k in ["src", "dst", "type"]):
            return False
    return True


def get_node_map(graph: dict) -> dict:
    """Returns {node_id: node} for O(1) lookup."""
    return {n["node_id"]: n for n in graph["nodes"]}


def get_kv_pairs(graph: dict) -> List[Tuple[str, str]]:
    """
    Returns [(question_text, answer_text), ...] from all kv_link edges.
    This is the primary output used by Tasks 3, 4, 5, and 6.
    """
    node_map = get_node_map(graph)
    pairs = []
    for edge in graph["edges"]:
        if edge["type"] == "kv_link":
            q = node_map.get(edge["src"])
            a = node_map.get(edge["dst"])
            if q and a:
                pairs.append((q["text"], a["text"]))
    return pairs


def get_answer_for_query(query: str, graph: dict) -> Optional[str]:
    """
    Rule-based lookup: finds a question node matching the query text,
    then follows its kv_link edge to return the answer node text.
    Used directly in Task 3's select_nodes().
    """
    query_lower = query.lower()
    node_map = get_node_map(graph)

    # Build question → answer map via edges
    qa_map = {}
    for edge in graph["edges"]:
        if edge["type"] == "kv_link":
            q_node = node_map.get(edge["src"])
            a_node = node_map.get(edge["dst"])
            if q_node and q_node["type"] == "question":
                qa_map[q_node["text"].lower()] = a_node

    # Match query against question texts
    for q_text, a_node in qa_map.items():
        if any(word in q_text for word in query_lower.split()):
            return a_node
    return None


# ─────────────────────────────────────────────
# QUICK SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    graph = load_graph("doc_001", "page_001")

    assert validate_graph(graph), "❌ Graph structure is invalid!"
    print(f"✅ Graph valid | {len(graph['nodes'])} nodes | {len(graph['edges'])} edges")

    print("\n📋 KV Pairs extracted:")
    for q, a in get_kv_pairs(graph):
        print(f"   {q:20s} →  {a}")

    print("\n🔍 Query test: 'What is the invoice number?'")
    result = get_answer_for_query("What is the invoice number?", graph)
    print(f"   Answer node: {result}")
