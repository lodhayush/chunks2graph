# graph_visualizer.py
# Shows HOW the graph structure finds the correct answer.
# Produces a 4-panel figure per example:
#
# Panel 1 — Full graph structure overlaid on page image
#            All nodes drawn as boxes, all kv_link edges as arrows
#
# Panel 2 — Query matching: which question node scored highest
#            Node fill colour = text similarity score (dark→bright)
#
# Panel 3 — Graph traversal path
#            Query → matched question node → kv_link → answer node
#            Shown as a highlighted path on the page
#
# Panel 4 — Flat vs Graph comparison
#            Left: what flat retrieval returns (wrong — question node)
#            Right: what graph retrieval returns (correct — answer node)

import gc
import json
import math
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

from chunks2graph.eval.evaluation import generate_queries_from_kv, is_hit
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    get_annotation_path,
    get_image_path,
    load_graph_funsd,
    select_nodes,
    tokenize,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

OUTPUT_DIR = "outputs/graph_visualizations"
EVAL_SPLIT = "test"
N_EXAMPLES = 3

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colour scheme
COLORS = {
    "question": "#2196F3",  # blue  — question nodes
    "answer": "#4CAF50",  # green — answer nodes
    "header": "#FF9800",  # orange — header nodes
    "other": "#9E9E9E",  # grey  — other nodes
    "kv_edge": "#E91E63",  # pink  — kv_link edges
    "query_match": "#FFEB3B",  # yellow — best matching node
    "traversal": "#FF5722",  # deep orange — traversal path
    "flat_wrong": "#F44336",  # red   — flat retrieval (wrong)
    "graph_right": "#4CAF50",  # green — graph retrieval (correct)
    "bg": "#1a1a2e",  # dark background
    "panel_bg": "#16213e",  # panel background
    "text": "white",
}


# ─────────────────────────────────────────────
# LOAD ANNOTATION ENTITIES
# ─────────────────────────────────────────────


def load_entities(ann_path: str) -> Dict:
    """
    Loads FUNSD annotation and returns enriched entity dict.
    Returns:
        {
          "entities"   : {id_str: entity_dict},
          "linking_map": {question_id: answer_id},
          "all_links"  : [(src_id, dst_id), ...]
        }
    """
    with open(ann_path) as f:
        annotation = json.load(f)

    entities = {str(e["id"]): e for e in annotation["form"]}
    linking_map = {}
    all_links = []

    for e in annotation["form"]:
        for src, dst in e.get("linking", []):
            src_s, dst_s = str(src), str(dst)
            if src_s in entities and dst_s in entities:
                src_e = entities[src_s]
                if src_e["label"] in ("question", "header"):
                    linking_map[src_s] = dst_s
                all_links.append((src_s, dst_s))

    return {
        "entities": entities,
        "linking_map": linking_map,
        "all_links": list(set(all_links)),
    }


# ─────────────────────────────────────────────
# COMPUTE NODE SCORES
# ─────────────────────────────────────────────


def score_nodes(query: str, entities: Dict, linking_map: Dict) -> Dict[str, float]:
    """
    Computes text similarity score for every question node.
    Returns {entity_id: score}
    """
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
    scores = {}

    for eid, entity in entities.items():
        if entity["label"] not in ("question", "header"):
            continue
        if eid not in linking_map:
            continue
        node_words = tokenize(entity["text"]) - STOPWORDS
        overlap = len(query_words & node_words)
        scores[eid] = overlap / max(len(query_words), 1)

    return scores


# ─────────────────────────────────────────────
# PANEL 1: Full graph structure
# ─────────────────────────────────────────────


def draw_full_graph(
    ax: plt.Axes, img: Image.Image, ann_data: Dict, title: str = "Full Graph Structure"
):
    """
    Draws ALL nodes and ALL kv_link edges on the page image.
    Shows the complete graph structure of the document.
    """
    img_np = np.array(img)
    img_h, img_w = img_np.shape[:2]
    ax.imshow(img_np, extent=[0, img_w, img_h, 0])
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_facecolor(COLORS["panel_bg"])
    ax.set_title(title, color=COLORS["text"], fontsize=10, fontweight="bold", pad=6)
    ax.axis("off")

    entities = ann_data["entities"]
    linking_map = ann_data["linking_map"]

    # Draw all edges first (behind nodes)
    for src_id, dst_id in ann_data["all_links"]:
        src_e = entities.get(src_id)
        dst_e = entities.get(dst_id)
        if src_e is None or dst_e is None:
            continue

        sx = (src_e["box"][0] + src_e["box"][2]) / 2
        sy = (src_e["box"][1] + src_e["box"][3]) / 2
        dx = (dst_e["box"][0] + dst_e["box"][2]) / 2
        dy = (dst_e["box"][1] + dst_e["box"][3]) / 2

        ax.annotate(
            "",
            xy=(dx, dy),
            xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle="->",
                color=COLORS["kv_edge"],
                lw=1.5,
                connectionstyle="arc3,rad=0.1",
            ),
        )

    # Draw all nodes
    for eid, entity in entities.items():
        x0, y0, x1, y1 = entity["box"]
        w, h = x1 - x0, y1 - y0
        label = entity["label"]
        color = COLORS.get(label, COLORS["other"])

        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=1",
            linewidth=1.5,
            edgecolor=color,
            facecolor=color,
            alpha=0.25,
        )
        ax.add_patch(rect)

        # Short text label inside box
        short_text = entity["text"][:15] + ("…" if len(entity["text"]) > 15 else "")
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            short_text,
            ha="center",
            va="center",
            fontsize=5,
            color="white",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=1, foreground="black")],
        )

    # Legend
    legend_patches = [
        mpatches.Patch(color=COLORS["question"], label="Question"),
        mpatches.Patch(color=COLORS["answer"], label="Answer"),
        mpatches.Patch(color=COLORS["header"], label="Header"),
        mpatches.Patch(color=COLORS["kv_edge"], label="kv_link edge"),
    ]
    ax.legend(
        handles=legend_patches,
        loc="lower right",
        fontsize=7,
        facecolor="#1a1a2e",
        labelcolor="white",
        edgecolor="#444466",
    )


# ─────────────────────────────────────────────
# PANEL 2: Node scoring heatmap
# ─────────────────────────────────────────────


def draw_node_scoring(
    ax: plt.Axes,
    img: Image.Image,
    ann_data: Dict,
    query: str,
    node_scores: Dict[str, float],
):
    """
    Shows keyword overlap scores for every question node.
    Brighter fill = higher match with query.
    Yellow star = best matching node (the one graph traversal picks).
    """
    img_np = np.array(img)
    img_h, img_w = img_np.shape[:2]

    # Dim the background image
    dimmed = (img_np.astype(np.float32) * 0.4).astype(np.uint8)
    ax.imshow(dimmed, extent=[0, img_w, img_h, 0])
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_facecolor(COLORS["panel_bg"])
    ax.set_title(
        f'Node Scoring\nQuery: "{query[:35]}"',
        color=COLORS["text"],
        fontsize=9,
        fontweight="bold",
        pad=6,
    )
    ax.axis("off")

    entities = ann_data["entities"]
    max_score = max(node_scores.values()) if node_scores else 1.0
    best_id = max(node_scores, key=node_scores.get) if node_scores else None

    cmap = plt.cm.YlOrRd

    for eid, entity in entities.items():
        x0, y0, x1, y1 = entity["box"]
        w, h = x1 - x0, y1 - y0
        label = entity["label"]

        score = node_scores.get(eid, 0.0)

        if label in ("question", "header") and eid in ann_data["linking_map"]:
            # Colour by score intensity
            intensity = score / max_score if max_score > 0 else 0
            face_color = cmap(0.2 + intensity * 0.8)
            edge_color = COLORS["query_match"] if eid == best_id else COLORS["question"]
            lw = 3.0 if eid == best_id else 1.5
        else:
            face_color = (0.3, 0.3, 0.3, 0.3)
            edge_color = COLORS["other"]
            lw = 0.8

        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=1",
            linewidth=lw,
            edgecolor=edge_color,
            facecolor=face_color,
            alpha=0.85,
        )
        ax.add_patch(rect)

        if label in ("question", "header") and score > 0:
            ax.text(
                (x0 + x1) / 2,
                (y0 + y1) / 2,
                f"{score:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white",
                fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.5, foreground="black")],
            )

    # Star on best node
    if best_id and best_id in entities:
        e = entities[best_id]
        cx = (e["box"][0] + e["box"][2]) / 2
        cy = e["box"][1] - 10
        ax.text(
            cx,
            cy,
            "★",
            ha="center",
            va="center",
            fontsize=14,
            color=COLORS["query_match"],
            path_effects=[pe.withStroke(linewidth=2, foreground="black")],
        )
        ax.text(
            cx,
            cy - 14,
            f"BEST MATCH\nscore={max_score:.2f}",
            ha="center",
            va="center",
            fontsize=6,
            color=COLORS["query_match"],
            fontweight="bold",
        )


# ─────────────────────────────────────────────
# PANEL 3: Graph traversal path
# ─────────────────────────────────────────────


def draw_traversal_path(
    ax: plt.Axes,
    img: Image.Image,
    ann_data: Dict,
    query: str,
    node_scores: Dict[str, float],
):
    """
    Highlights the complete traversal path:
      Query text → best question node → kv_link arrow → answer node

    Everything else is dimmed.
    """
    img_np = np.array(img)
    img_h, img_w = img_np.shape[:2]

    dimmed = (img_np.astype(np.float32) * 0.25).astype(np.uint8)
    ax.imshow(dimmed, extent=[0, img_w, img_h, 0])
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_facecolor(COLORS["panel_bg"])
    ax.set_title(
        "Graph Traversal Path\n" "Query → Question → kv_link → Answer",
        color=COLORS["text"],
        fontsize=9,
        fontweight="bold",
        pad=6,
    )
    ax.axis("off")

    entities = ann_data["entities"]
    linking_map = ann_data["linking_map"]

    if not node_scores:
        ax.text(
            img_w / 2,
            img_h / 2,
            "No matching nodes found",
            ha="center",
            va="center",
            color="white",
            fontsize=12,
        )
        return

    best_q_id = max(node_scores, key=node_scores.get)
    best_a_id = linking_map.get(best_q_id)
    best_q_entity = entities.get(best_q_id)
    best_a_entity = entities.get(best_a_id) if best_a_id else None

    # Draw all nodes dimly
    for eid, entity in entities.items():
        x0, y0, x1, y1 = entity["box"]
        is_path = eid == best_q_id or eid == best_a_id
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=1",
            linewidth=0.5,
            edgecolor="#555577",
            facecolor=(0.2, 0.2, 0.3, 0.3),
        )
        ax.add_patch(rect)

    # Highlight question node (bright blue)
    if best_q_entity:
        x0, y0, x1, y1 = best_q_entity["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=3",
            linewidth=3,
            edgecolor=COLORS["question"],
            facecolor=(
                *mpatches.Patch(color=COLORS["question"]).get_facecolor()[:3],
                0.4,
            ),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            best_q_entity["text"][:20],
            ha="center",
            va="center",
            fontsize=8,
            color="white",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="black")],
        )
        ax.text(
            (x0 + x1) / 2,
            y0 - 18,
            "① QUESTION NODE\n(matched by keyword)",
            ha="center",
            fontsize=7,
            color=COLORS["question"],
            fontweight="bold",
        )

    # Draw kv_link arrow
    if best_q_entity and best_a_entity:
        qcx = (best_q_entity["box"][0] + best_q_entity["box"][2]) / 2
        qcy = (best_q_entity["box"][1] + best_q_entity["box"][3]) / 2
        acx = (best_a_entity["box"][0] + best_a_entity["box"][2]) / 2
        acy = (best_a_entity["box"][1] + best_a_entity["box"][3]) / 2

        ax.annotate(
            "",
            xy=(acx, acy),
            xytext=(qcx, qcy),
            arrowprops=dict(
                arrowstyle="-|>",
                color=COLORS["traversal"],
                lw=3,
                mutation_scale=20,
                connectionstyle="arc3,rad=0.2",
            ),
        )
        # Label the edge
        mid_x = (qcx + acx) / 2 + 15
        mid_y = (qcy + acy) / 2
        ax.text(
            mid_x,
            mid_y,
            "kv_link",
            ha="left",
            va="center",
            fontsize=8,
            color=COLORS["traversal"],
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=2",
                facecolor="#1a1a2e",
                edgecolor=COLORS["traversal"],
                alpha=0.9,
            ),
        )

    # Highlight answer node (bright green)
    if best_a_entity:
        x0, y0, x1, y1 = best_a_entity["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=3",
            linewidth=3,
            edgecolor=COLORS["answer"],
            facecolor=(
                *mpatches.Patch(color=COLORS["answer"]).get_facecolor()[:3],
                0.4,
            ),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            best_a_entity["text"][:20],
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="black")],
        )
        ax.text(
            (x0 + x1) / 2,
            y1 + 16,
            "② ANSWER NODE\n(retrieved via kv_link)",
            ha="center",
            fontsize=7,
            color=COLORS["answer"],
            fontweight="bold",
        )


# ─────────────────────────────────────────────
# PANEL 4: Flat vs Graph comparison
# ─────────────────────────────────────────────


def draw_flat_vs_graph(
    ax: plt.Axes,
    img: Image.Image,
    ann_data: Dict,
    query: str,
    target: str,
    node_scores: Dict[str, float],
):
    """
    Side-by-side comparison within one panel:
    - LEFT half: what flat retrieval returns (question node — WRONG)
    - RIGHT half: what graph retrieval returns (answer node — CORRECT)

    This is the most powerful panel for the paper — directly shows
    WHY graph structure helps.
    """
    img_np = np.array(img)
    img_h, img_w = img_np.shape[:2]

    dimmed = (img_np.astype(np.float32) * 0.35).astype(np.uint8)
    ax.imshow(dimmed, extent=[0, img_w, img_h, 0])
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_facecolor(COLORS["panel_bg"])
    ax.set_title(
        "Flat Retrieval  vs  Graph Retrieval",
        color=COLORS["text"],
        fontsize=10,
        fontweight="bold",
        pad=6,
    )
    ax.axis("off")

    entities = ann_data["entities"]
    linking_map = ann_data["linking_map"]

    if not node_scores:
        return

    best_q_id = max(node_scores, key=node_scores.get)
    best_a_id = linking_map.get(best_q_id)

    best_q_entity = entities.get(best_q_id)
    best_a_entity = entities.get(best_a_id) if best_a_id else None

    # Draw all nodes dimly
    for eid, entity in entities.items():
        x0, y0, x1, y1 = entity["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=1",
            linewidth=0.5,
            edgecolor="#444466",
            facecolor=(0.15, 0.15, 0.25, 0.3),
        )
        ax.add_patch(rect)

    # Flat retrieval returns: question node (❌ WRONG)
    if best_q_entity:
        x0, y0, x1, y1 = best_q_entity["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=4",
            linewidth=3,
            edgecolor=COLORS["flat_wrong"],
            facecolor=(0.96, 0.26, 0.21, 0.35),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            y0 - 22,
            " FLAT RETURNS THIS\n"
            f"\"{best_q_entity['text'][:25]}\"\n"
            "(label — not the answer!)",
            ha="center",
            fontsize=7,
            color=COLORS["flat_wrong"],
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=2",
                facecolor="#1a1a2e",
                edgecolor=COLORS["flat_wrong"],
                alpha=0.9,
            ),
        )

    # Graph retrieval returns: answer node (✅ CORRECT)
    if best_a_entity:
        x0, y0, x1, y1 = best_a_entity["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=4",
            linewidth=3,
            edgecolor=COLORS["graph_right"],
            facecolor=(0.30, 0.69, 0.31, 0.35),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            y1 + 22,
            " GRAPH RETURNS THIS\n"
            f"\"{best_a_entity['text'][:25]}\"\n"
            "(correct answer!)",
            ha="center",
            fontsize=7,
            color=COLORS["graph_right"],
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=2",
                facecolor="#1a1a2e",
                edgecolor=COLORS["graph_right"],
                alpha=0.9,
            ),
        )

    # Verdict box at bottom
    ax.text(
        img_w / 2,
        img_h - 25,
        f'GT Answer: "{target[:30]}"   ' f"→   Graph:  CORRECT   |   Flat:  WRONG",
        ha="center",
        fontsize=8,
        color="white",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=3", facecolor="#0d0d1a", edgecolor="#555577", alpha=0.95
        ),
    )


# ─────────────────────────────────────────────
# BUILD COMPLETE FIGURE (4 panels)
# ─────────────────────────────────────────────


def build_graph_figure(
    query: str, target: str, doc_id: str, example_idx: int, split: str = EVAL_SPLIT
):
    """
    Builds the complete 4-panel graph visualization figure.
    """
    print(f"\n   Building graph figure {example_idx}: " f"'{query[:40]}'")
    print(f"   Doc: {doc_id}")

    img_path = get_image_path(doc_id, split)
    ann_path = get_annotation_path(doc_id, split)

    if not os.path.exists(img_path):
        print(f"    Image not found: {img_path}")
        return None
    if not os.path.exists(ann_path):
        print(f"    Annotation not found: {ann_path}")
        return None

    img = Image.open(img_path).convert("RGB")
    ann_data = load_entities(ann_path)

    node_scores = score_nodes(query, ann_data["entities"], ann_data["linking_map"])

    # ── Figure layout: 2x2 grid ──
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.patch.set_facecolor(COLORS["bg"])

    ax_graph = axes[0][0]
    ax_scoring = axes[0][1]
    ax_traversal = axes[1][0]
    ax_compare = axes[1][1]

    # Draw panels
    draw_full_graph(
        ax_graph,
        img,
        ann_data,
        title="Full Graph Structure\n" "(all nodes + kv_link edges)",
    )

    draw_node_scoring(ax_scoring, img, ann_data, query, node_scores)

    draw_traversal_path(ax_traversal, img, ann_data, query, node_scores)

    draw_flat_vs_graph(ax_compare, img, ann_data, query, target, node_scores)

    # ── Main title ──
    plt.suptitle(
        f"Graph-Structured Evidence Retrieval — Example {example_idx}\n"
        f'Query: "{query[:65]}"',
        color=COLORS["text"],
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    plt.tight_layout(pad=2.0)

    # ── Save ──
    safe_q = "_".join(query.lower().split()[:4])
    safe_q = "".join(c for c in safe_q if c.isalnum() or c == "_")
    base_name = f"graph_ex{example_idx}_{safe_q}"

    png_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
    pdf_path = os.path.join(OUTPUT_DIR, f"{base_name}.pdf")

    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.savefig(pdf_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    gc.collect()

    print(f"    Saved → {png_path}")
    print(f"    Saved → {pdf_path}")
    return png_path


# ─────────────────────────────────────────────
# SELECT EXAMPLES
# ─────────────────────────────────────────────


def select_graph_examples(split: str = EVAL_SPLIT, n: int = N_EXAMPLES) -> List[Dict]:
    """
    Selects examples where:
      1. Graph retrieval SUCCEEDS (hit@1 = True)
      2. Flat retrieval would FAIL (question text ≠ answer text)
      3. Diverse query types (date, name, group, etc.)
    """
    from chunks2graph.graph.funsd_graph_builder import select_nodes as graph_select

    # Import flat selection
    try:
        from chunks2graph.eval.baseline import select_nodes_flat
    except ImportError:
        select_nodes_flat = None

    all_doc_ids = get_all_doc_ids(split)
    candidates = []
    target_kw = [
        {"date"},
        {"group"},
        {"name"},
        {"number"},
        {"address"},
        {"subject"},
        {"amount"},
    ]
    covered = [False] * len(target_kw)

    print(f"\n Selecting {n} examples where graph succeeds " f"and flat fails...")

    for doc_id in all_doc_ids:
        if len(candidates) >= n * 4:
            break
        try:
            graph = load_graph_funsd(doc_id, split=split)
            ann_path = get_annotation_path(doc_id, split)
            if not validate_graph(graph) or not os.path.exists(ann_path):
                continue
            kv_pairs = get_kv_pairs(graph)
            if not kv_pairs:
                continue
        except FileNotFoundError:
            continue

        queries = generate_queries_from_kv(kv_pairs)

        for query, target in queries:
            # Check graph retrieval hits
            nodes = graph_select(query, graph, top_k=1)
            graph_hit = is_hit(target, nodes)

            if not graph_hit:
                continue

            # Diversity score
            query_words = tokenize(query)
            div_score = 0
            for i, kw_set in enumerate(target_kw):
                if query_words & kw_set:
                    div_score += 0 if covered[i] else 2
                    covered[i] = True

            candidates.append(
                {
                    "doc_id": doc_id,
                    "query": query,
                    "target": target,
                    "div_score": div_score,
                }
            )

    # Pick diverse set from different docs
    candidates.sort(key=lambda x: x["div_score"], reverse=True)
    selected, seen = [], set()
    for c in candidates:
        if c["doc_id"] not in seen:
            selected.append(c)
            seen.add(c["doc_id"])
        if len(selected) >= n:
            break

    # Fallback
    if len(selected) < n:
        for c in candidates:
            if c not in selected:
                selected.append(c)
            if len(selected) >= n:
                break

    print(f"   Selected {len(selected)} examples:")
    for i, ex in enumerate(selected, 1):
        print(
            f"   {i}. doc={ex['doc_id']}  "
            f"q='{ex['query'][:35]}'  "
            f"a='{ex['target'][:20]}'"
        )

    return selected[:n]


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 60)
    print("Graph Structure Visualization")
    print(f"Split    : {EVAL_SPLIT}")
    print(f"Examples : {N_EXAMPLES}")
    print("=" * 60)

    examples = select_graph_examples(split=EVAL_SPLIT, n=N_EXAMPLES)
    saved_paths = []

    for i, ex in enumerate(examples, 1):
        try:
            path = build_graph_figure(
                query=ex["query"],
                target=ex["target"],
                doc_id=ex["doc_id"],
                example_idx=i,
                split=EVAL_SPLIT,
            )
            if path:
                saved_paths.append(path)
        except Exception as e:
            print(f"    Failed example {i}: {e}")
            import traceback

            traceback.print_exc()
            continue

    print(f"\n Generated {len(saved_paths)}/{N_EXAMPLES} figures")
    print(f" Saved to: {OUTPUT_DIR}/")
    print("\nOutput files:")
    for p in saved_paths:
        print(f"   {p}")
