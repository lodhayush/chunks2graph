# compute_metrics.py
# Computes ANLS, NDCG@5, MRR from saved CSV result files.
# No model inference needed — reads existing outputs only.

import csv
import json
import math
import os
from typing import Dict, List, Optional

import Levenshtein  # pip install python-Levenshtein

RESULTS_DIR = "outputs/results"
TABLES_DIR = "outputs/tables"
os.makedirs(TABLES_DIR, exist_ok=True)

K_VALUES = [1, 3, 5]

# ─────────────────────────────────────────────
# METRIC FUNCTIONS
# ─────────────────────────────────────────────


def anls_score(prediction: str, ground_truth: str, threshold: float = 0.5) -> float:
    """
    Average Normalized Levenshtein Similarity.
    Standard metric for DocVQA / document QA.

    Returns 0 if edit distance ratio > threshold (too different).
    Returns 1 - edit_distance_ratio otherwise.

    threshold=0.5 is the DocVQA standard.
    """
    if not prediction or not ground_truth:
        return 0.0

    pred = prediction.strip().lower()
    gt = ground_truth.strip().lower()

    if pred == gt:
        return 1.0

    max_len = max(len(pred), len(gt))
    if max_len == 0:
        return 1.0

    edit_dist = Levenshtein.distance(pred, gt)
    nl_score = edit_dist / max_len

    return 0.0 if nl_score > threshold else 1.0 - nl_score


def ndcg_at_k(hits: List[int], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain @ K.

    hits : binary list [hit@1, hit@3, hit@5] — 1 if correct at that rank
           We infer a rank from the hit pattern.

    NDCG rewards finding the answer at rank 1 more than rank 5.
    Ideal DCG = 1/log2(2) = 1.0 (correct at rank 1)
    """
    # Infer earliest rank at which answer was found
    rank = None
    cumulative_k = 0
    k_steps = [1, 3, 5]
    for i, step in enumerate(k_steps):
        if step <= k and hits[i] == 1:
            # Answer found somewhere between previous step and this step
            # Use midpoint as rank estimate: (prev_k + step) / 2
            prev = k_steps[i - 1] if i > 0 else 0
            rank = (prev + step) / 2 + 0.5
            break

    if rank is None:
        return 0.0

    dcg = 1.0 / math.log2(rank + 1)
    idcg = 1.0 / math.log2(1 + 1)  # ideal: correct at rank 1
    return dcg / idcg


def reciprocal_rank(hits: List[int]) -> float:
    """
    Mean Reciprocal Rank component for one query.

    Infers rank from [hit@1, hit@3, hit@5] pattern.
    Returns 1/rank if found, 0 otherwise.
    """
    k_steps = [1, 3, 5]
    for i, step in enumerate(k_steps):
        if hits[i] == 1:
            prev = k_steps[i - 1] if i > 0 else 0
            rank = (prev + step) / 2 + 0.5
            return 1.0 / rank
    return 0.0


# ─────────────────────────────────────────────
# READ CSV
# ─────────────────────────────────────────────


def load_per_query_csv(filepath: str) -> List[Dict]:
    """
    Loads a per-query CSV file.
    Expected columns: query, target, hit@1, hit@3, hit@5
    """
    rows = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def find_csv_files() -> Dict[str, str]:
    """
    Auto-discovers all per-query CSV files in RESULTS_DIR.
    Returns {method_label: filepath}
    """
    # Known file patterns → human-readable labels
    patterns = {
        "eval_per_doc_test.csv": "Graph GT (upper bound)",
        "baseline_per_doc_test.csv": "Flat (OCR/Chunk Baseline)",
        "colpali_graph_per_query_test_colpali_v1.2.csv": "ColPali v1.2  + Graph",
        "colpali_graph_per_query_test_colpali_v1.3.csv": "ColPali v1.3  + Graph",
        "colpali_graph_per_query_test_colqwen2.csv": "ColQwen2 v1.0 + Graph",
        "colpali_graph_per_query_test_colqwen2.5.csv": "ColQwen2.5    + Graph",
        "visual_graph_test_colpali_v1.2_alpha5_per_query.csv": "ColPali v1.2  + Visual+Graph (α=0.5)",
        "visual_graph_test_colpali_v1.3_alpha5_per_query.csv": "ColPali v1.3 + Visual+Graph (α=0.5)",
        "visual_graph_test_colqwen2_alpha5_per_query.csv": "ColQwen2 + Visual+Graph (α=0.5)",
        "visual_graph_test_colqwen2.5_alpha5_per_query.csv": "ColQwen2.5 + Visual+Graph (α=0.5)",
    }

    found = {}
    for filename, label in patterns.items():
        path = os.path.join(RESULTS_DIR, filename)
        if os.path.exists(path):
            found[label] = path
        else:
            print(f"   ⚠️  Not found: {filename}")

    return found


# ─────────────────────────────────────────────
# COMPUTE ALL METRICS FOR ONE CSV
# ─────────────────────────────────────────────


def compute_metrics_from_csv(filepath: str, label: str) -> Optional[Dict]:
    """
    Computes Recall@K, ANLS, NDCG@5, MRR from one per-query CSV.

    Requires columns: query, target, hit@1, hit@3, hit@5
    """
    rows = load_per_query_csv(filepath)
    if not rows:
        print(f"   ⚠️  Empty file: {filepath}")
        return None

    # Check required columns exist
    required = {"query", "target", "hit@1", "hit@3", "hit@5"}
    cols = set(rows[0].keys())
    missing = required - cols
    if missing:
        print(f"   ⚠️  Missing columns in {label}: {missing}")
        print(f"        Available: {cols}")
        return None

    # Accumulators
    recall_hits = {k: 0 for k in K_VALUES}
    anls_scores = []
    ndcg_scores = []
    mrr_scores = []
    total = 0

    for row in rows:
        query = row.get("query", "")
        target = row.get("target", "")

        # Parse hit flags — handle both "True"/"False" and "1"/"0"
        def parse_hit(val):
            return 1 if str(val).strip().lower() in ("1", "true") else 0

        h1 = parse_hit(row.get("hit@1", 0))
        h3 = parse_hit(row.get("hit@3", 0))
        h5 = parse_hit(row.get("hit@5", 0))
        hits = [h1, h3, h5]

        # Recall@K
        for i, k in enumerate(K_VALUES):
            recall_hits[k] += hits[i]

        # ANLS — use target as both prediction proxy and GT
        # Since we only have hit/miss, we compute ANLS as:
        # hit@1=1 → retrieve exact match at rank 1 → ANLS=1.0
        # hit@1=0 but hit@3=1 → partial retrieval → ANLS via target fuzzy
        # Best approximation without actual retrieved text:
        # Use hit@1 as binary ANLS (conservative estimate)
        # If you have retrieved text in CSV use that instead
        retrieved_text = row.get(
            "retrieved_text", row.get("top_answer", row.get("answer_text", None))
        )

        if retrieved_text:
            # Real ANLS from actual retrieved text
            anls = anls_score(retrieved_text, target)
        else:
            # Proxy ANLS from hit@1 (binary approximation)
            # hit@1=1 → perfect match → 1.0
            # hit@1=0 → use 0.0 (conservative)
            anls = 1.0 if h1 == 1 else 0.0

        anls_scores.append(anls)

        # NDCG@5
        ndcg_scores.append(ndcg_at_k(hits, k=5))

        # MRR
        mrr_scores.append(reciprocal_rank(hits))

        total += 1

    if total == 0:
        return None

    return {
        "method": label,
        "total_queries": total,
        "recall@1": round(recall_hits[1] / total, 4),
        "recall@3": round(recall_hits[3] / total, 4),
        "recall@5": round(recall_hits[5] / total, 4),
        "anls": round(sum(anls_scores) / total, 4),
        "ndcg@5": round(sum(ndcg_scores) / total, 4),
        "mrr": round(sum(mrr_scores) / total, 4),
    }


# ─────────────────────────────────────────────
# PRINT UNIFIED TABLE
# ─────────────────────────────────────────────


def print_full_metrics_table(all_metrics: List[Dict]):
    """Prints the complete unified metrics table."""

    W = 82
    print("\n" + "=" * W)
    print("📊  COMPLETE METRICS TABLE")
    print("     Split: test  |  Dataset: FUNSD  |  Queries: 1044")
    print("=" * W)
    print(
        f"  {'Method':<38} {'R@1':>6} {'R@3':>6} {'R@5':>6} "
        f"{'ANLS':>6} {'NDCG@5':>7} {'MRR':>6}"
    )
    print("-" * W)

    # Find best per metric
    metrics_list = ["recall@1", "recall@3", "recall@5", "anls", "ndcg@5", "mrr"]
    best_vals = {}
    for metric in metrics_list:
        vals = [r[metric] for r in all_metrics if r is not None]
        best_vals[metric] = max(vals) if vals else 0

    for row in all_metrics:
        if row is None:
            continue

        def fmt(key):
            val = row[key]
            mark = " *" if val == best_vals[key] else "  "
            return f"{val:.4f}{mark}"

        print(
            f"  {row['method']:<38} "
            f"{fmt('recall@1'):>8} "
            f"{fmt('recall@3'):>8} "
            f"{fmt('recall@5'):>8} "
            f"{fmt('anls'):>8} "
            f"{fmt('ndcg@5'):>9} "
            f"{fmt('mrr'):>8}"
        )

    print("=" * W)
    print("  * = best in column\n")


# ─────────────────────────────────────────────
# SAVE OUTPUTS
# ─────────────────────────────────────────────


def save_metrics_csv(all_metrics: List[Dict]):
    path = os.path.join(TABLES_DIR, "metrics_complete.csv")
    fields = [
        "method",
        "total_queries",
        "recall@1",
        "recall@3",
        "recall@5",
        "anls",
        "ndcg@5",
        "mrr",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([r for r in all_metrics if r])
    print(f"💾 Metrics CSV   → {path}")


def save_metrics_json(all_metrics: List[Dict]):
    path = os.path.join(TABLES_DIR, "metrics_complete.json")
    with open(path, "w") as f:
        json.dump([r for r in all_metrics if r], f, indent=2)
    print(f"💾 Metrics JSON  → {path}")


def save_metrics_latex(all_metrics: List[Dict]):
    """Saves LaTeX table ready to paste into paper."""
    path = os.path.join(TABLES_DIR, "metrics_table.tex")

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Retrieval metrics on FUNSD test set "
        r"(50 documents, 1044 queries). "
        r"* denotes best result per column.}"
    )
    lines.append(r"\label{tab:metrics}")
    lines.append(r"\begin{tabular}{lrrrrrr}")
    lines.append(r"\toprule")
    lines.append(
        r"\textbf{Method} & \textbf{R@1} & \textbf{R@3} & "
        r"\textbf{R@5} & \textbf{ANLS} & "
        r"\textbf{NDCG@5} & \textbf{MRR} \\"
    )
    lines.append(r"\midrule")

    metrics_list = ["recall@1", "recall@3", "recall@5", "anls", "ndcg@5", "mrr"]
    best_vals = {}
    for metric in metrics_list:
        vals = [r[metric] for r in all_metrics if r]
        best_vals[metric] = max(vals) if vals else 0

    for row in all_metrics:
        if not row:
            continue
        safe = (
            row["method"]
            .replace("&", r"\&")
            .replace("%", r"\%")
            .replace("_", r"\_")
            .replace("α", r"$\alpha$")
        )

        def fmt_latex(key):
            val = row[key]
            s = f"{val:.4f}"
            return f"\\textbf{{{s}}}" if val == best_vals[key] else s

        lines.append(
            f"{safe} & {fmt_latex('recall@1')} & "
            f"{fmt_latex('recall@3')} & {fmt_latex('recall@5')} & "
            f"{fmt_latex('anls')} & {fmt_latex('ndcg@5')} & "
            f"{fmt_latex('mrr')} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"💾 Metrics LaTeX → {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("Computing metrics from saved CSV files...")
    print("=" * 60)

    csv_files = find_csv_files()
    print(f"\n   Found {len(csv_files)} result files\n")

    all_metrics = []
    for label, filepath in csv_files.items():
        print(f"   Processing: {label}")
        metrics = compute_metrics_from_csv(filepath, label)
        if metrics:
            all_metrics.append(metrics)
            print(
                f"      R@1={metrics['recall@1']}  "
                f"ANLS={metrics['anls']}  "
                f"NDCG@5={metrics['ndcg@5']}  "
                f"MRR={metrics['mrr']}"
            )

    print_full_metrics_table(all_metrics)
    # save_metrics_csv(all_metrics)
    save_metrics_json(all_metrics)
    # save_metrics_latex(all_metrics)

    print(f"\n📁 All outputs → {TABLES_DIR}/")
