# funsd_graph_builder.py

import glob
import json
import os
import re
from typing import Dict, List, Optional, Tuple

from chunks2graph.graph.graph_interface import get_kv_pairs, make_edge, make_node, validate_graph

# ─────────────────────────────────────────────
# CONFIG — FUNSD dataset location
# ─────────────────────────────────────────────
# Defaults to the in-repo relative path, which works both locally and on
# Colab (after `%cd` into the project root). Override with the FUNSD_ROOT
# environment variable if your dataset lives elsewhere, e.g.
#   export FUNSD_ROOT=/path/to/funsd/dataset

_FUNSD_ROOT = os.environ.get("FUNSD_ROOT", "data/funsd/dataset")
FUNSD_TRAIN_DIR = os.path.join(_FUNSD_ROOT, "training_data")
FUNSD_TEST_DIR  = os.path.join(_FUNSD_ROOT, "testing_data")

# ─────────────────────────────────────────────
# HELPER: Punctuation-safe tokenizer
# ─────────────────────────────────────────────


def tokenize(text: str) -> set:
    """Lowercase, strip ALL punctuation, then split into words."""
    return set(re.sub(r"[^\w\s]", "", text.lower()).split())


# ─────────────────────────────────────────────
# CORE: Build graph from one FUNSD annotation
# ─────────────────────────────────────────────


def build_graph_from_funsd(annotation_path: str) -> dict:
    """
    Converts a FUNSD annotation JSON into graph format
    matching the graph_interface.py contract exactly.

    Each FUNSD entity  → node
    Each FUNSD link    → kv_link edge

    Args:
        annotation_path: Path to a FUNSD .json annotation file

    Returns:
        {"nodes": [...], "edges": [...]}
    """
    with open(annotation_path, "r") as f:
        data = json.load(f)

    entities = data["form"]
    nodes = []
    edges = []
    seen_edges = set()  # prevent duplicate edges

    for entity in entities:
        entity_id = entity["id"]
        label = entity["label"]  # question / answer / header / other
        text = entity["text"].strip()

        # Skip empty entities
        if not text:
            continue

        # Build node — node_id uses entity id for traceability
        node = make_node(
            node_id=f"n{entity_id}",
            text=text,
            node_type=label,
            entity_id=str(entity_id),
        )
        nodes.append(node)

        # Build edges from linking pairs
        # linking format: [[src_id, dst_id], [src_id, dst_id], ...]
        for link_pair in entity.get("linking", []):
            src_id, dst_id = link_pair
            edge_key = (src_id, dst_id)

            if edge_key not in seen_edges:
                edge = make_edge(
                    src=f"n{src_id}", dst=f"n{dst_id}", edge_type="kv_link"
                )
                edges.append(edge)
                seen_edges.add(edge_key)

    return {"nodes": nodes, "edges": edges}


# ─────────────────────────────────────────────
# LOADER: Get all available doc_ids
# ─────────────────────────────────────────────


def get_all_doc_ids(split: str = "train") -> List[str]:
    """
    Returns all document IDs for a given split.
    split: "train" or "test"
    """
    base = FUNSD_TRAIN_DIR if split == "train" else FUNSD_TEST_DIR
    ann_dir = os.path.join(base, "annotations")
    paths = glob.glob(os.path.join(ann_dir, "*.json"))
    return [os.path.splitext(os.path.basename(p))[0] for p in sorted(paths)]


def get_annotation_path(doc_id: str, split: str = "train") -> str:
    base = FUNSD_TRAIN_DIR if split == "train" else FUNSD_TEST_DIR
    return os.path.join(base, "annotations", f"{doc_id}.json")


def get_image_path(doc_id: str, split: str = "train") -> str:
    base = FUNSD_TRAIN_DIR if split == "train" else FUNSD_TEST_DIR
    return os.path.join(base, "images", f"{doc_id}.png")


# ─────────────────────────────────────────────
# REAL load_graph() — replaces the mock in graph_interface.py
# ─────────────────────────────────────────────


def load_graph_funsd(
    doc_id: str, page_id: str = "page_0", split: str = "train"
) -> dict:
    """
    Drop-in replacement for graph_interface.load_graph().
    Loads the real FUNSD GT graph for a document.

    Usage:
        from chunks2graph.graph.funsd_graph_builder import load_graph_funsd as load_graph
    """
    ann_path = get_annotation_path(doc_id, split)
    if not os.path.exists(ann_path):
        raise FileNotFoundError(f"No annotation found: {ann_path}")
    return build_graph_from_funsd(ann_path)


# ─────────────────────────────────────────────
# TASK 3 CORE: select_nodes()
# ─────────────────────────────────────────────


def select_nodes(query: str, graph: dict, top_k: int = 3) -> List[dict]:
    """
    Rule-based graph traversal with punctuation-safe tokenization.
    Strips colons, question marks, periods etc. before keyword matching.
    """
    node_map = {n["node_id"]: n for n in graph["nodes"]}

    # Build question → answer map via kv_link edges
    q_to_a: Dict[str, str] = {}
    for edge in graph["edges"]:
        if edge["type"] == "kv_link":
            src = node_map.get(edge["src"])
            dst = node_map.get(edge["dst"])
            if src and dst and src["type"] in ("question", "header"):
                q_to_a[edge["src"]] = edge["dst"]

    # Tokenize query — strip punctuation AND stopwords
    STOPWORDS = {
        "what",
        "is",
        "the",
        "a",
        "an",
        "of",
        "for",
        "in",
        "on",
        "at",
        "this",
        "form",
        "who",
        "are",
        "was",
        "were",
        "when",
        "where",
        "which",
        "how",
    }
    query_words = tokenize(query) - STOPWORDS

    # Score each question node by overlap with cleaned query words
    scored = []
    for node in graph["nodes"]:
        if node["type"] not in ("question", "header"):
            continue
        if node["node_id"] not in q_to_a:
            continue

        # ← KEY FIX: tokenize() strips "Date:" → "date", "date?" → "date"
        node_words = tokenize(node["text"]) - STOPWORDS
        overlap = len(query_words & node_words)

        if overlap > 0:
            answer_node = node_map.get(q_to_a[node["node_id"]])
            if answer_node:
                scored.append((overlap, answer_node))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, node in scored[:top_k]]


# ─────────────────────────────────────────────
# STATS: Inspect the dataset
# ─────────────────────────────────────────────


def get_dataset_stats(split: str = "train") -> dict:
    """Prints summary stats across the full split."""
    doc_ids = get_all_doc_ids(split)
    total_nodes = total_edges = total_kv = 0

    for doc_id in doc_ids:
        graph = load_graph_funsd(doc_id, split=split)
        total_nodes += len(graph["nodes"])
        total_edges += len(graph["edges"])
        total_kv += len(get_kv_pairs(graph))

    return {
        "split": split,
        "num_docs": len(doc_ids),
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "total_kv_pairs": total_kv,
        "avg_nodes_per_doc": round(total_nodes / len(doc_ids), 1),
        "avg_kv_per_doc": round(total_kv / len(doc_ids), 1),
    }


# ─────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("FUNSD Graph Builder — Self Test")
    print("=" * 55)

    # 1. Load one document
    doc_ids = get_all_doc_ids("train")
    print(f"\n✅ Found {len(doc_ids)} training documents")

    doc_id = doc_ids[0]
    graph = load_graph_funsd(doc_id)

    assert validate_graph(graph), "❌ Graph failed validation!"
    print(f"\n📄 Document: {doc_id}")
    print(f"   Nodes : {len(graph['nodes'])}")
    print(f"   Edges : {len(graph['edges'])}")

    # 2. Show KV pairs
    kv_pairs = get_kv_pairs(graph)
    print(f"\n📋 KV Pairs ({len(kv_pairs)} total) — first 5:")
    for q, a in kv_pairs[:5]:
        print(f"   {q:30s} →  {a}")

    # 3. Test select_nodes()
    test_queries = [
        "What is the date?",
        "Who is the company?",
        "What is the total?",
    ]
    print("\n🔍 select_nodes() tests:")
    for q in test_queries:
        results = select_nodes(q, graph)
        answers = [n["text"] for n in results]
        print(f"   Q: {q}")
        print(f"   A: {answers}\n")

    # 4. Dataset stats
    print("📊 Dataset stats (train split):")
    stats = get_dataset_stats("train")
    for k, v in stats.items():
        print(f"   {k}: {v}")
