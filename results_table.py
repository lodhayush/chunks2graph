# results_table.py
# Aggregates all evaluation results into a single unified table.
# Reads all JSON result files and prints + saves the complete paper table.

import csv
import json
import os
from typing import Optional

RESULTS_DIR = "outputs/results"
OUTPUT_DIR = "outputs/tables"
os.makedirs(OUTPUT_DIR, exist_ok=True)

K_VALUES = [1, 3, 5]

# ─────────────────────────────────────────────
# All result files — add new ones here
# ─────────────────────────────────────────────

RESULT_FILES = {
    # ── Baselines ──
    "Flat (OCR/Chunk Baseline)": {
        "file": "baseline_summary_test.json",
        "section": "baseline",
        "model": "—",
    },
    # ── ColPali + Graph (text only) ──
    "ColPali v1.2  + Graph": {
        "file": "colpali_graph_summary_test_colpali_v1.2.json",
        "section": "colpali_graph",
        "model": "colpali v1.2",
    },
    "ColPali v1.3  + Graph": {
        "file": "colpali_graph_summary_test_colpali_v1.3.json",
        "section": "colpali_graph",
        "model": "colpali v1.3",
    },
    "ColQwen2 + Graph": {
        "file": "colpali_graph_summary_test_colqwen2.json",
        "section": "colpali_graph",
        "model": "colqwen2",
    },
    "ColQwen2.5    + Graph": {
        "file": "colpali_graph_summary_test_colqwen2.5.json",
        "section": "colpali_graph",
        "model": "colqwen2.5",
    },
    # ── Visual + Graph (text + visual fusion) ──
    "ColPali v1.2  + Visual + Graph (α=0.5)": {
        "file": "visual_graph_test_colpali_v1.2_alpha5_summary.json",
        "section": "visual_graph",
        "model": "colpali v1.2",
    },
    "ColPali v1.3  + Visual + Graph (α=0.5)": {
        "file": "visual_graph_test_colpali_v1.3_alpha5_summary.json",
        "section": "visual_graph",
        "model": "colpali v1.3",
    },
    "ColQwen2 + Visual + Graph (α=0.5)": {
        "file": "visual_graph_test_colqwen2_alpha5_summary.json",
        "section": "visual_graph",
        "model": "colqwen2",
    },
    "ColQwen2.5 + Visual + Graph (α=0.5)": {
        "file": "visual_graph_test_colqwen2.5_alpha5_summary.json",
        "section": "visual_graph",
        "model": "colqwen2.5",
    },
    # ── Upper bound ──
    "Graph GT (upper bound)": {
        "file": "eval_summary_test.json",
        "section": "upper_bound",
        "model": "—",
    },
}
# Section display order and divider labels
SECTION_ORDER = [
    ("baseline", None),
    ("colpali_graph", "— ColPali/ColQwen + Graph (text only) —"),
    ("visual_graph", "— Visual + Graph Fusion (text + visual) —"),
    ("upper_bound", "— Upper Bound —"),
]


# ─────────────────────────────────────────────
# LOAD ALL RESULTS
# ─────────────────────────────────────────────


def load_result(filename: str) -> Optional[dict]:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def gather_all_results() -> dict:
    """
    Loads all result files.
    Returns dict: {method_label: {r1, r3, r5, meta}}
    """
    gathered = {}
    for label, meta in RESULT_FILES.items():
        data = load_result(meta["file"])
        if data is None:
            gathered[label] = {
                "r1": None,
                "r3": None,
                "r5": None,
                "section": meta["section"],
                "model": meta["model"],
                "file": meta["file"],
                "found": False,
            }
        else:
            r = data.get("results", {})
            gathered[label] = {
                "r1": r.get("recall@1"),
                "r3": r.get("recall@3"),
                "r5": r.get("recall@5"),
                "section": meta["section"],
                "model": meta["model"],
                "file": meta["file"],
                "found": True,
                "queries": data.get("total_queries", "—"),
                "docs": data.get("num_docs", data.get("cached_docs", "—")),
            }
    return gathered


# ─────────────────────────────────────────────
# FIND BEST PER SECTION
# ─────────────────────────────────────────────


def find_best(gathered: dict, section: str) -> Optional[str]:
    """Returns the method label with highest R@1 in a given section."""
    best_label, best_r1 = None, -1.0
    for label, row in gathered.items():
        if row["section"] == section and row["found"]:
            if row["r1"] is not None and row["r1"] > best_r1:
                best_r1 = row["r1"]
                best_label = label
    return best_label


# ─────────────────────────────────────────────
# PRINT TABLE
# ─────────────────────────────────────────────


def print_results_table(gathered: dict):
    """Prints the unified results table to terminal."""

    # Find best per section for highlighting
    best_labels = {
        section: find_best(gathered, section) for section, _ in SECTION_ORDER
    }

    W = 72
    print("\n" + "=" * W)
    print("📊  COMPLETE RESULTS TABLE — Evidence Recall@K")
    print("     Split: test  |  Dataset: FUNSD  |  Queries: 1044")
    print("=" * W)
    print(f"  {'Method':<40} {'R@1':>7}  {'R@3':>7}  {'R@5':>7}  {'Status':>8}")
    print("-" * W)

    for section, divider_label in SECTION_ORDER:
        if divider_label:
            print(f"\n  {divider_label}")

        # Get all rows for this section in original order
        section_rows = [
            (label, row) for label, row in gathered.items() if row["section"] == section
        ]

        for label, row in section_rows:
            if not row["found"]:
                status = "not run"
                print(f"  {label:<40} {'—':>7}  {'—':>7}  {'—':>7}  " f"{status:>8}")
                continue

            r1 = f"{row['r1']:.4f}" if row["r1"] is not None else "—"
            r3 = f"{row['r3']:.4f}" if row["r3"] is not None else "—"
            r5 = f"{row['r5']:.4f}" if row["r5"] is not None else "—"

            # Mark best in section
            is_best = label == best_labels.get(section)
            marker = " 🏆" if is_best else "   "

            print(f"  {label:<40} {r1:>7}  {r3:>7}  {r5:>7}{marker}")

    print("\n" + "=" * W)

    # ── Delta rows ──
    flat = gathered.get("Flat (OCR/Chunk Baseline)", {})
    gt = gathered.get("Graph GT (upper bound)", {})

    # Find overall best (excluding GT upper bound)
    overall_best_label = None
    overall_best_r1 = -1.0
    for label, row in gathered.items():
        if row["section"] != "upper_bound" and row["found"]:
            if row["r1"] is not None and row["r1"] > overall_best_r1:
                overall_best_r1 = row["r1"]
                overall_best_label = label

    if overall_best_label:
        best = gathered[overall_best_label]
        print(f"\n  🏆 Overall best method : {overall_best_label}")
        if flat["found"] and best["found"]:
            d1 = best["r1"] - flat["r1"]
            d3 = best["r3"] - flat["r3"]
            d5 = best["r5"] - flat["r5"]
            print(
                f"     Δ vs Flat Baseline : "
                f"R@1={d1:+.4f}  R@3={d3:+.4f}  R@5={d5:+.4f}"
            )
        if gt["found"] and best["found"]:
            g1 = gt["r1"] - best["r1"]
            g3 = gt["r3"] - best["r3"]
            g5 = gt["r5"] - best["r5"]
            print(
                f"     Δ vs GT upper bound: "
                f"R@1={g1:+.4f}  R@3={g3:+.4f}  R@5={g5:+.4f}"
            )

    print("=" * W + "\n")


# ─────────────────────────────────────────────
# SAVE TABLE AS CSV
# ─────────────────────────────────────────────


def save_csv(gathered: dict):
    """Saves the full results table as a CSV file."""
    csv_path = os.path.join(OUTPUT_DIR, "results_table_complete.csv")

    fields = [
        "method",
        "section",
        "model",
        "recall@1",
        "recall@3",
        "recall@5",
        "total_queries",
        "num_docs",
        "result_file",
        "found",
    ]

    rows = []
    for label, row in gathered.items():
        rows.append(
            {
                "method": label,
                "section": row["section"],
                "model": row["model"],
                "recall@1": row["r1"] if row["found"] else "",
                "recall@3": row["r3"] if row["found"] else "",
                "recall@5": row["r5"] if row["found"] else "",
                "total_queries": row.get("queries", ""),
                "num_docs": row.get("docs", ""),
                "result_file": row["file"],
                "found": row["found"],
            }
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"💾 CSV saved → {csv_path}")
    return csv_path


# ─────────────────────────────────────────────
# SAVE TABLE AS LATEX (ready for paper)
# ─────────────────────────────────────────────


def save_latex(gathered: dict):
    """
    Saves a LaTeX table ready to paste directly into the paper.
    """
    latex_path = os.path.join(OUTPUT_DIR, "results_table.tex")

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Evidence Recall@K on FUNSD test set "
        r"(50 documents, 1044 queries).}"
    )
    lines.append(r"\label{tab:results}")
    lines.append(r"\begin{tabular}{lrrr}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Method} & \textbf{R@1} & " r"\textbf{R@3} & \textbf{R@5} \\")
    lines.append(r"\midrule")

    for section, divider_label in SECTION_ORDER:
        if divider_label:
            clean = divider_label.strip("— ").strip()
            lines.append(r"\midrule")
            lines.append(f"\\multicolumn{{4}}{{l}}" f"{{\\textit{{{clean}}}}} \\\\")

        section_rows = [
            (label, row) for label, row in gathered.items() if row["section"] == section
        ]

        for label, row in section_rows:
            # Escape special LaTeX chars
            safe_label = (
                label.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            )
            if not row["found"]:
                lines.append(f"{safe_label} & — & — & — \\\\")
                continue

            r1 = f"{row['r1']:.4f}" if row["r1"] is not None else "—"
            r3 = f"{row['r3']:.4f}" if row["r3"] is not None else "—"
            r5 = f"{row['r5']:.4f}" if row["r5"] is not None else "—"
            lines.append(f"{safe_label} & {r1} & {r3} & {r5} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(latex_path, "w") as f:
        f.write("\n".join(lines))

    print(f"💾 LaTeX saved → {latex_path}")
    return latex_path


# ─────────────────────────────────────────────
# PRINT MISSING FILES REPORT
# ─────────────────────────────────────────────


def print_missing_report(gathered: dict):
    """Shows which evaluations still need to be run."""
    missing = [
        (label, row["file"]) for label, row in gathered.items() if not row["found"]
    ]
    if not missing:
        print("✅ All result files found — table is complete.\n")
        return

    print(f"\n⚠️  Missing results ({len(missing)} not yet run):")
    for label, fname in missing:
        print(f"   ✗  {label:<40} ({fname})")
    print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\nGathering all results...")
    gathered = gather_all_results()

    found = sum(1 for r in gathered.values() if r["found"])
    total = len(gathered)

    print(f"   Found  : {found}/{total} result files\n")

    print_missing_report(gathered)
    print_results_table(gathered)
    save_csv(gathered)
    save_latex(gathered)

    print(f"\n📁 All outputs saved to: {OUTPUT_DIR}/")
    print(f"   results_table_complete.csv  ← spreadsheet")
    print(f"   results_table.tex           ← paste into paper")
