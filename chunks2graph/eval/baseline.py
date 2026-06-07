# baseline.py

import csv
import json
import os
from typing import Dict, List, Tuple

from tqdm import tqdm

from chunks2graph.eval.evaluation import (
    OUTPUT_DIR,
    evaluate_dataset,
    generate_queries_from_kv,
    is_hit,
    print_results_table,
)
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    load_graph_funsd,
    tokenize,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph


EVAL_SPLIT = 'test'
# ─────────────────────────────────────────────
# FLAT RETRIEVAL: No graph, no structure
# ─────────────────────────────────────────────


def get_flat_entities(graph: dict) -> List[dict]:
    """
    Extracts ALL entity texts from the page as a flat list.
    This simulates what an OCR/chunking pipeline would return —
    every text block on the page, with no KV structure.

    Ignores node type, ignores edges entirely.
    """
    return [
        {"node_id": n["node_id"], "text": n["text"], "type": "flat"}
        for n in graph["nodes"]
        if n["text"].strip()
    ]


def select_nodes_flat(query: str, graph: dict, top_k: int = 3) -> List[dict]:
    """
    Flat baseline retrieval — no graph traversal.

    Strategy:
      1. Get ALL entity texts as a flat pool
      2. Score each by keyword overlap with query
      3. Return top-K — regardless of whether they are
         questions, answers, headers, or other

    This is the critical difference from Task 4's select_nodes():
    Task 4 only returns answer nodes via edges.
    Task 5 returns any node that keyword-matches — flooding the
    result with question texts, headers, and irrelevant tokens.
    """
    flat_entities = get_flat_entities(graph)

    # Stopwords (same as Task 3/4 for fair comparison)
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
    scored = []

    for entity in flat_entities:
        node_words = tokenize(entity["text"]) - STOPWORDS
        overlap = len(query_words & node_words)
        if overlap > 0:
            scored.append((overlap, entity))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, node in scored[:top_k]]


# ─────────────────────────────────────────────
# EVALUATE ONE DOCUMENT (flat baseline)
# ─────────────────────────────────────────────


def evaluate_document_flat(
    doc_id: str, split: str = "train", k_values: List[int] = [1, 3, 5]
) -> dict:
    """
    Same evaluation logic as Task 4 but uses select_nodes_flat()
    instead of select_nodes().
    """
    graph = load_graph_funsd(doc_id, split=split)

    if not validate_graph(graph):
        return {"doc_id": doc_id, "error": "invalid graph"}

    kv_pairs = get_kv_pairs(graph)
    if not kv_pairs:
        return {
            "doc_id": doc_id,
            "num_queries": 0,
            **{f"recall@{k}": 0.0 for k in k_values},
        }

    # Reuse query generation from evaluation.py
    queries = generate_queries_from_kv(kv_pairs)
    per_query_results = []

    for query, target in queries:
        row = {"query": query, "target": target}
        for k in k_values:
            # ← KEY DIFFERENCE: flat retrieval, no graph traversal
            retrieved = select_nodes_flat(query, graph, top_k=k)
            hit = is_hit(target, retrieved)
            row[f"hit@{k}"] = hit
            row[f"retrieved@{k}"] = [n["text"] for n in retrieved]
        per_query_results.append(row)

    metrics = {"doc_id": doc_id, "num_queries": len(queries)}
    for k in k_values:
        hits = sum(1 for r in per_query_results if r[f"hit@{k}"])
        metrics[f"recall@{k}"] = round(hits / len(queries), 4)
    metrics["per_query"] = per_query_results

    return metrics


# ─────────────────────────────────────────────
# EVALUATE FULL DATASET (flat baseline)
# ─────────────────────────────────────────────


def evaluate_dataset_flat(
    split: str = "train", k_values: List[int] = [1, 3, 5]
) -> dict:
    """
    Runs flat baseline evaluation across all documents.
    Saves results to outputs/results/baseline_*.
    """
    doc_ids = get_all_doc_ids(split)
    all_results = []

    print(f"\n📄 Running FLAT baseline on {len(doc_ids)} docs ({split})...")
    for doc_id in tqdm(doc_ids):
        result = evaluate_document_flat(doc_id, split=split, k_values=k_values)
        all_results.append(result)

    valid = [r for r in all_results if "error" not in r and r["num_queries"] > 0]
    total_queries = sum(r["num_queries"] for r in valid)

    agg_recall = {}
    for k in k_values:
        weighted_hits = sum(r[f"recall@{k}"] * r["num_queries"] for r in valid)
        agg_recall[f"recall@{k}"] = round(weighted_hits / total_queries, 4)

    summary = {
        "split": split,
        "method": "flat_baseline",
        "num_docs": len(doc_ids),
        "valid_docs": len(valid),
        "total_queries": total_queries,
        "results": agg_recall,
    }

    # Save outputs
    json_path = os.path.join(OUTPUT_DIR, f"baseline_summary_{split}.json")
    csv_path = os.path.join(OUTPUT_DIR, f"baseline_per_doc_{split}.csv")

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    fields = ["doc_id", "num_queries"] + [f"recall@{k}" for k in k_values]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in all_results:
            if "error" not in row:
                writer.writerow(row)

    print(f"💾 Baseline summary → {json_path}")
    print(f"💾 Baseline per-doc → {csv_path}")

    return summary


# ─────────────────────────────────────────────
# COMPARISON TABLE (the paper's main table)
# ─────────────────────────────────────────────


def print_comparison_table(graph_summary: dict, flat_summary: dict):
    """
    Prints the side-by-side comparison table that goes
    directly into your paper results section.
    """
    k_values = [1, 3, 5]

    print("\n")
    print("=" * 60)
    print("📊 MAIN RESULTS TABLE — Evidence Recall@K")
    print("=" * 60)
    print(f"  {'Method':<28} {'R@1':>6}  {'R@3':>6}  {'R@5':>6}")
    print("-" * 60)

    # Flat baseline row
    fr = flat_summary["results"]
    print(
        f"  {'Flat (OCR/Chunk Baseline)':<28} "
        f"{fr['recall@1']:>6.4f}  "
        f"{fr['recall@3']:>6.4f}  "
        f"{fr['recall@5']:>6.4f}"
    )

    # Graph (GT) row
    gr = graph_summary["results"]
    print(
        f"  {'Graph (GT Structure — ours)':<28} "
        f"{gr['recall@1']:>6.4f}  "
        f"{gr['recall@3']:>6.4f}  "
        f"{gr['recall@5']:>6.4f}"
    )

    print("-" * 60)

    # Delta row
    print(
        f"  {'Δ Improvement':<28} "
        f"{gr['recall@1'] - fr['recall@1']:>+6.4f}  "
        f"{gr['recall@3'] - fr['recall@3']:>+6.4f}  "
        f"{gr['recall@5'] - fr['recall@5']:>+6.4f}"
    )
    print("=" * 60)

    # Verdict
    improvements = [gr[f"recall@{k}"] > fr[f"recall@{k}"] for k in k_values]
    if all(improvements):
        print("\n  ✅ Graph structure outperforms flat retrieval at all K.")
        print("  → This result supports the paper's core claim.\n")
    else:
        print("\n  ⚠️  Mixed results — check match_mode in is_hit().\n")


# ─────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # ── Single doc comparison ──────────────────
    print("=" * 55)
    print("Single Document: Graph vs Flat")
    print("=" * 55)

    doc_id = "0000971160"
    graph = load_graph_funsd(doc_id)
    kv = get_kv_pairs(graph)
    queries = generate_queries_from_kv(kv)

    print(f"\n{'Query':<35} {'Target':<20} {'Graph@1':>8} {'Flat@1':>8}")
    print("-" * 75)

    from chunks2graph.eval.evaluation import evaluate_document
    from chunks2graph.graph.funsd_graph_builder import select_nodes

    for query, target in queries[:8]:
        g_nodes = select_nodes(query, graph, top_k=1)
        f_nodes = select_nodes_flat(query, graph, top_k=1)
        g_hit = "✅" if is_hit(target, g_nodes) else "❌"
        f_hit = "✅" if is_hit(target, f_nodes) else "❌"
        print(f"  {query[:33]:<33} {target[:18]:<20} {g_hit:>8} {f_hit:>8}")

    # ── Full dataset comparison ────────────────
    print("\n")

    print("=" * 55)
    print("Full Dataset: Graph vs Flat")
    print("=" * 55)
    graph_summary = evaluate_dataset(split=EVAL_SPLIT, k_values=[1, 3, 5])

    flat_summary = evaluate_dataset_flat(split=EVAL_SPLIT, k_values=[1, 3, 5])

    print_comparison_table(graph_summary, flat_summary)
