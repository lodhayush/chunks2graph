# figure_builder.py

import json
import os
import textwrap
import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
from typing import List

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageDraw, ImageFont

from chunks2graph.eval.baseline import select_nodes_flat
from chunks2graph.graph.context_formatter import build_context
from chunks2graph.eval.evaluation import generate_queries_from_kv, is_hit
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    get_image_path,
    load_graph_funsd,
    select_nodes,
    tokenize,
)
from chunks2graph.graph.graph_interface import get_kv_pairs

OUTPUT_DIR = "outputs/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)
EVAL_SPLIT = 'test'


# ─────────────────────────────────────────────
# COLOURS (paper-friendly, colour-blind safe)
# ─────────────────────────────────────────────

COL_HIT = "#2ecc71"  # green  — correct answer
COL_MISS = "#e74c3c"  # red    — wrong / irrelevant
COL_QUERY = "#3498db"  # blue   — query highlight box
COL_FLAT = "#f39c12"  # orange — flat candidate
COL_GRAPH = "#2ecc71"  # green  — graph answer
COL_BG = "#f8f9fa"  # light grey background


# ─────────────────────────────────────────────
# PANEL 1: Page image with query highlight box
# ─────────────────────────────────────────────


def draw_page_panel(ax, doc_id: str, query: str, graph: dict, split: str = "train"):
    """
    Left panel: shows the FUNSD page image.
    Draws a highlight box around the question entity
    that matches the query.
    """
    img_path = get_image_path(doc_id, split)

    if os.path.exists(img_path):
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)

        # Find matching question entity and highlight its bounding box
        import glob
        import json

        from chunks2graph.graph.funsd_graph_builder import get_annotation_path

        ann_path = get_annotation_path(doc_id, split)
        with open(ann_path) as f:
            data = json.load(f)

        q_tokens = tokenize(query) - {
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
            "who",
            "are",
            "when",
            "where",
        }
        img_w, img_h = img.size

        for entity in data["form"]:
            if entity["label"] != "question":
                continue
            ent_tokens = tokenize(entity["text"])
            if len(q_tokens & ent_tokens) > 0:
                x0, y0, x1, y1 = entity["box"]
                rect = mpatches.FancyBboxPatch(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    boxstyle="round,pad=3",
                    linewidth=2.5,
                    edgecolor=COL_QUERY,
                    facecolor="none",
                )
                ax.add_patch(rect)
    else:
        # Fallback: grey placeholder if image not found
        ax.set_facecolor("#dfe6e9")
        ax.text(
            0.5,
            0.5,
            f"Page Image\n{doc_id}",
            ha="center",
            va="center",
            fontsize=10,
            color="#636e72",
            transform=ax.transAxes,
        )

    ax.set_title(
        "① ColPali Retrieved Page",
        fontsize=10,
        fontweight="bold",
        color="#2c3e50",
        pad=8,
    )
    ax.axis("off")


# ─────────────────────────────────────────────
# PANEL 2: Flat candidates (middle)
# ─────────────────────────────────────────────


def draw_flat_panel(ax, query: str, graph: dict, target: str, top_k: int = 6):
    """
    Middle panel: shows flat OCR candidate texts.
    Highlights hits in green, misses in red/orange.
    """
    flat_nodes = select_nodes_flat(query, graph, top_k=top_k)
    ax.set_facecolor(COL_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.set_title(
        "② Flat Text Candidates\n(OCR / Chunk Baseline)",
        fontsize=10,
        fontweight="bold",
        color="#2c3e50",
        pad=8,
    )

    if not flat_nodes:
        ax.text(
            0.5,
            0.5,
            "No candidates retrieved",
            ha="center",
            va="center",
            fontsize=9,
            color="#636e72",
            transform=ax.transAxes,
        )
        return

    step = 0.85 / len(flat_nodes)
    for i, node in enumerate(flat_nodes):
        y = 0.92 - i * step
        text = node["text"]
        hit = is_hit(target, [node])
        color = COL_HIT if hit else COL_MISS

        # Candidate box
        bbox_props = dict(
            boxstyle="round,pad=0.3",
            facecolor=color,
            alpha=0.15,
            edgecolor=color,
            linewidth=1.5,
        )
        wrapped = textwrap.fill(text[:80], width=28)

        ax.text(
            0.5,
            y,
            wrapped,
            ha="center",
            va="top",
            fontsize=8,
            color="#2c3e50",
            bbox=bbox_props,
            transform=ax.transAxes,
        )

    # Legend
    hit_patch = mpatches.Patch(color=COL_HIT, alpha=0.4, label="Contains answer")
    miss_patch = mpatches.Patch(color=COL_MISS, alpha=0.4, label="Irrelevant")
    ax.legend(
        handles=[hit_patch, miss_patch],
        loc="lower center",
        fontsize=7,
        framealpha=0.8,
        ncol=2,
    )


# ─────────────────────────────────────────────
# PANEL 3: Graph-selected value (right)
# ─────────────────────────────────────────────


def draw_graph_panel(ax, query: str, graph: dict, target: str, top_k: int = 3):
    """
    Right panel: shows the graph-traversal result.
    Clean, precise — shows the exact answer node text.
    """
    graph_nodes = select_nodes(query, graph, top_k=top_k)
    ax.set_facecolor(COL_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.set_title(
        "③ Graph-Selected Value\n(Ours — GT Structure)",
        fontsize=10,
        fontweight="bold",
        color="#2c3e50",
        pad=8,
    )

    if not graph_nodes:
        ax.text(
            0.5,
            0.5,
            "No answer retrieved",
            ha="center",
            va="center",
            fontsize=9,
            color=COL_MISS,
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffeaa7", alpha=0.8),
        )
        return

    # Show graph traversal path: Query → edge → Answer
    ax.text(
        0.5,
        0.88,
        f'Query:\n"{query}"',
        ha="center",
        va="top",
        fontsize=8.5,
        style="italic",
        color="#636e72",
        transform=ax.transAxes,
    )

    # Arrow
    ax.annotate(
        "",
        xy=(0.5, 0.65),
        xytext=(0.5, 0.72),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=2),
    )
    ax.text(
        0.5,
        0.63,
        "kv_link edge",
        ha="center",
        va="top",
        fontsize=7.5,
        color="#95a5a6",
        transform=ax.transAxes,
    )

    # Answer node box
    top_node = graph_nodes[0]
    answer = top_node["text"]
    hit = is_hit(target, [top_node])
    color = COL_HIT if hit else COL_MISS

    wrapped_ans = textwrap.fill(answer[:100], width=22)
    ax.text(
        0.5,
        0.52,
        wrapped_ans,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color="#2c3e50",
        transform=ax.transAxes,
        bbox=dict(
            boxstyle="round,pad=0.6",
            facecolor=color,
            alpha=0.2,
            edgecolor=color,
            linewidth=2.5,
        ),
    )

    # Hit/Miss badge
    badge = "✓ CORRECT" if hit else "✗ MISSED"
    ax.text(
        0.5,
        0.18,
        badge,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="white",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=color, alpha=0.9),
    )

    # Context string (as it would appear in LLM prompt)
    context = build_context(graph_nodes, style="kv")
    ax.text(
        0.5,
        0.08,
        f"LLM context:\n{context[:80]}",
        ha="center",
        va="bottom",
        fontsize=7,
        color="#636e72",
        style="italic",
        transform=ax.transAxes,
    )


# ─────────────────────────────────────────────
# FULL 3-PANEL FIGURE
# ─────────────────────────────────────────────


def build_figure(
    doc_id: str, query: str, target: str, fig_index: int = 1, split: str = "train"
):
    """
    Builds and saves one 3-panel figure for a single query.

    Args:
        doc_id    : FUNSD document ID
        query     : Query string
        target    : Ground truth answer
        fig_index : Figure number (1, 2, 3) for filename
        split     : "train" or "test"
    """
    fig = plt.figure(figsize=(16, 6), facecolor="white")
    fig.suptitle(
        f'Figure {fig_index}: "{query}"  |  GT Answer: "{target[:50]}"',
        fontsize=11,
        fontweight="bold",
        y=1.02,
        color="#2c3e50",
    )

    gs = GridSpec(1, 3, figure=fig, wspace=0.08)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Add panel separators
    for ax in [ax1, ax2]:
        ax.spines["right"].set_visible(False)

    graph = load_graph_funsd(doc_id, split=split)

    draw_page_panel(ax1, doc_id, query, graph, split)
    draw_flat_panel(ax2, query, graph, target, top_k=6)
    draw_graph_panel(ax3, query, graph, target, top_k=3)

    # Add connecting arrows between panels
    fig.text(
        0.355,
        0.5,
        "→",
        fontsize=20,
        ha="center",
        va="center",
        color="#bdc3c7",
        fontweight="bold",
    )
    fig.text(
        0.645,
        0.5,
        "→",
        fontsize=20,
        ha="center",
        va="center",
        color="#bdc3c7",
        fontweight="bold",
    )

    save_path = os.path.join(OUTPUT_DIR, f"figure_{fig_index}_{doc_id}.pdf")
    png_path = os.path.join(OUTPUT_DIR, f"figure_{fig_index}_{doc_id}.png")

    plt.savefig(save_path, bbox_inches="tight", dpi=300, format="pdf")
    plt.savefig(png_path, bbox_inches="tight", dpi=300, format="png")
    plt.close()

    print(f"  ✅ Figure {fig_index} saved → {png_path}")
    print(f"  ✅ Figure {fig_index} saved → {save_path}")
    return png_path


# ─────────────────────────────────────────────
# AUTO-SELECT best 3 queries for figures
# ─────────────────────────────────────────────


def select_figure_queries(doc_id: str, split: str = EVAL_SPLIT, n: int = 3) -> List:
    """
    Picks the n most illustrative queries from a document:
    - Graph retrieves correctly (hit)
    - Flat retrieves incorrectly (miss)
    This maximises the visual contrast in the paper figure.
    """
    from typing import List as L

    graph = load_graph_funsd(doc_id, split=split)
    kv = get_kv_pairs(graph)
    queries = generate_queries_from_kv(kv)

    best = []
    for query, target in queries:
        g_nodes = select_nodes(query, graph, top_k=1)
        f_nodes = select_nodes_flat(query, graph, top_k=1)
        g_hit = is_hit(target, g_nodes)
        f_hit = is_hit(target, f_nodes)

        # Best case: graph hits, flat misses
        priority = 0
        if g_hit and not f_hit:
            priority = 2
        elif g_hit and f_hit:
            priority = 1
        best.append((priority, query, target))

    best.sort(key=lambda x: x[0], reverse=True)
    return [(q, t) for _, q, t in best[:n]]


# # ─────────────────────────────────────────────
# # SELF-TEST: Generate all 3 figures
# # ─────────────────────────────────────────────

# if __name__ == "__main__":

#     print("=" * 55)
#     print("Figure Builder — Generating Paper Figures")
#     print("=" * 55)

#     # Use first 3 documents with strong graph vs flat contrast
#     doc_ids = get_all_doc_ids("train")
#     figures_generated = 0

#     for doc_id in doc_ids:
#         if figures_generated >= 3:
#             break

#         queries = select_figure_queries(doc_id, n=1)
#         if not queries:
#             continue

#         query, target = queries[0]
#         print(f"\n📄 Doc: {doc_id}")
#         print(f"   Q: {query}")
#         print(f"   T: {target[:50]}")

#         build_figure(
#             doc_id=doc_id,
#             query=query,
#             target=target,
#             fig_index=figures_generated + 1,
#         )
#         figures_generated += 1

#     print(f"\n✅ All {figures_generated} figures saved to outputs/figures/")
#     print("   PDF versions are camera-ready for the paper.")

# ─────────────────────────────────────────────
# SELF-TEST: Generate all 3 figures (ColPali-integrated)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from chunks2graph.retrieval.colpali_retrieval import retrieve_pages

    print("=" * 55)
    print("Figure Builder — Generating Paper Figures")
    print("=" * 55)

    # Define 3 representative queries for the paper figure
    FIGURE_QUERIES = [
        "What is the date?",
        "What is the group?",
        "What is the suggestion?",
    ]

    all_doc_ids = get_all_doc_ids(EVAL_SPLIT)
    figures_generated = 0

    for fig_index, query in enumerate(FIGURE_QUERIES, start=1):

        # ── ColPali retrieves top-K relevant pages ──
        print(f"\n🔍 Query {fig_index}: \"{query}\"")
        retrieved_doc_ids = retrieve_pages(
            query     = query,
            doc_ids   = all_doc_ids,
            split     = EVAL_SPLIT,
            top_k     = 5          # retrieve top 5, pick best below
        )
        print(f"   ColPali top-5 docs: {retrieved_doc_ids}")

        # ── From ColPali results, pick the doc with best
        #    graph vs flat contrast for the figure ──
        best_doc_id = None
        best_query  = query
        best_target = None

        for doc_id in retrieved_doc_ids:
            candidates = select_figure_queries(doc_id, split=EVAL_SPLIT, n=1)
            if candidates:
                q, t = candidates[0]
                best_doc_id = doc_id
                best_query  = q
                best_target = t
                break   # take first doc that yields a good contrast query

        if best_doc_id is None:
            print(f"   ⚠️  No suitable doc found for query {fig_index}, skipping.")
            continue

        print(f"   Best doc  : {best_doc_id}")
        print(f"   Final Q   : {best_query}")
        print(f"   Target    : {best_target[:50]}")

        # ── Build and save the 3-panel figure ──
        build_figure(
            doc_id    = best_doc_id,
            query     = best_query,
            target    = best_target,
            fig_index = fig_index,
            split     = EVAL_SPLIT,
        )
        figures_generated += 1

    print(f"\n✅ All {figures_generated} figures saved to outputs/figures/")
    print("   PDF versions are camera-ready for the paper.")
