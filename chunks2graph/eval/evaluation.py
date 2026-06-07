# evaluation.py

import csv
import json
import os
import re
from typing import Dict, List, Tuple

from tqdm import tqdm

from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    load_graph_funsd,
    select_nodes,
    tokenize,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

OUTPUT_DIR = "outputs/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
EVAL_SPLIT = 'test'

# ─────────────────────────────────────────────
# STEP 1: Auto-generate queries from KV pairs
# ─────────────────────────────────────────────


def generate_queries_from_kv(kv_pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """
    Converts FUNSD KV pairs into (query, target_answer) tuples.

    "Date:" , "9/3/92"  →  ("What is the Date?", "9/3/92")
    """
    queries = []
    for key, value in kv_pairs:
        # Strip trailing punctuation from key
        clean_key = re.sub(r"[^\w\s]", "", key).strip()
        if clean_key:
            query = f"What is the {clean_key}?"
            queries.append((query, value))
    return queries


# ─────────────────────────────────────────────
# STEP 2: Hit detection — is target in results?
# ─────────────────────────────────────────────


def is_hit(target: str, retrieved_nodes: List[dict], match_mode: str = "fuzzy") -> bool:
    """
    Checks if the target answer is in the retrieved nodes.

    match_mode:
      "exact"  — exact string match after lowercasing
      "fuzzy"  — target tokens are a subset of node tokens (handles
                 partial answers like "9/ 3/ 92" vs "9/3/92")
    """
    target_tokens = tokenize(target)
    if not target_tokens:
        return False

    for node in retrieved_nodes:
        node_tokens = tokenize(node["text"])
        if match_mode == "exact":
            if node["text"].strip().lower() == target.strip().lower():
                return True
        elif match_mode == "fuzzy":
            # Hit if >50% of target tokens appear in node text
            overlap = len(target_tokens & node_tokens)
            if overlap / len(target_tokens) >= 0.5:
                return True
    return False


# ─────────────────────────────────────────────
# STEP 3: Evaluate one document
# ─────────────────────────────────────────────


def evaluate_document(
    doc_id: str, split: str = "train", k_values: List[int] = [1, 3, 5]
) -> dict:
    """
    Runs evaluation for a single FUNSD document.

    Returns per-doc metrics:
    {
        "doc_id": ...,
        "num_queries": ...,
        "recall@1": ...,
        "recall@3": ...,
        "recall@5": ...,
        "per_query": [...]
    }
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

    queries = generate_queries_from_kv(kv_pairs)
    per_query_results = []

    for query, target in queries:
        row = {"query": query, "target": target}
        for k in k_values:
            retrieved = select_nodes(query, graph, top_k=k)
            hit = is_hit(target, retrieved)
            row[f"hit@{k}"] = hit
            row[f"retrieved@{k}"] = [n["text"] for n in retrieved]
        per_query_results.append(row)

    # Aggregate per-doc recall
    metrics = {"doc_id": doc_id, "num_queries": len(queries)}
    for k in k_values:
        hits = sum(1 for r in per_query_results if r[f"hit@{k}"])
        metrics[f"recall@{k}"] = round(hits / len(queries), 4)
    metrics["per_query"] = per_query_results

    return metrics


# ─────────────────────────────────────────────
# STEP 4: Evaluate full dataset
# ─────────────────────────────────────────────


def evaluate_dataset(split: str = "train", k_values: List[int] = [1, 3, 5]) -> dict:
    """
    Runs evaluation across all documents in a split.
    Saves per-doc CSV and summary JSON to outputs/results/.
    """
    doc_ids = get_all_doc_ids(split)
    all_results = []

    print(f"\n🔍 Evaluating {len(doc_ids)} documents ({split} split)...")
    for doc_id in tqdm(doc_ids):
        result = evaluate_document(doc_id, split=split, k_values=k_values)
        all_results.append(result)

    # ── Aggregate across all docs ──
    valid = [r for r in all_results if "error" not in r and r["num_queries"] > 0]
    total_queries = sum(r["num_queries"] for r in valid)

    # Weighted average recall (weighted by num queries per doc)
    agg_recall = {}
    for k in k_values:
        weighted_hits = sum(r[f"recall@{k}"] * r["num_queries"] for r in valid)
        agg_recall[f"recall@{k}"] = round(weighted_hits / total_queries, 4)

    summary = {
        "split": split,
        "num_docs": len(doc_ids),
        "valid_docs": len(valid),
        "total_queries": total_queries,
        "results": agg_recall,
    }

    # ── Save outputs ──
    _save_summary(summary, split)
    _save_per_doc_csv(all_results, split, k_values)

    return summary


# ─────────────────────────────────────────────
# SAVE HELPERS
# ─────────────────────────────────────────────


def _save_summary(summary: dict, split: str):
    path = os.path.join(OUTPUT_DIR, f"eval_summary_{split}.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n💾 Summary saved → {path}")


def _save_per_doc_csv(results: List[dict], split: str, k_values: List[int]):
    path = os.path.join(OUTPUT_DIR, f"eval_per_doc_{split}.csv")
    fields = ["doc_id", "num_queries"] + [f"recall@{k}" for k in k_values]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            if "error" not in row:
                writer.writerow(row)
    print(f"💾 Per-doc CSV saved → {path}")


# ─────────────────────────────────────────────
# PRINT RESULTS TABLE
# ─────────────────────────────────────────────


def print_results_table(summary: dict):
    print("\n" + "=" * 50)
    print("📊 EVIDENCE RECALL — MAIN RESULTS (Graph GT)")
    print("=" * 50)
    print(f"  Split         : {summary['split']}")
    print(f"  Documents     : {summary['valid_docs']}")
    print(f"  Total Queries : {summary['total_queries']}")
    print("-" * 50)
    for key, val in summary["results"].items():
        bar = "█" * int(val * 30)
        print(f"  {key.upper():12s}  {val:.4f}  {bar}")
    print("=" * 50)


# ─────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # --- Quick single-doc test first ---
    print("=" * 50)
    print("Single Document Test")
    print("=" * 50)

    doc_result = evaluate_document("0000971160", split="train")
    print(f"\n📄 Doc: 0000971160")
    print(f"   Queries  : {doc_result['num_queries']}")
    for k in [1, 3, 5]:
        print(f"   Recall@{k} : {doc_result.get(f'recall@{k}', 'N/A')}")

    print("\n   Sample query results:")
    for r in doc_result.get("per_query", [])[:3]:
        print(f"\n   Q : {r['query']}")
        print(f"   T : {r['target'][:60]}")
        print(f"   Hit@1 : {r['hit@1']}  |  Hit@5 : {r['hit@5']}")

    # --- Full dataset evaluation ---
    print("\n")
    summary = evaluate_dataset(split=EVAL_SPLIT, k_values=[1, 3, 5])
    print_results_table(summary)
