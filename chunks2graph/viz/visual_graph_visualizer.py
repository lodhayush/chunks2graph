# visual_graph_visualizer.py
# Clean 3-panel merged visualization:
#
#   Panel A -- Input document with full graph structure overlay
#              All nodes typed and coloured, all kv_link edges drawn
#
#   Panel B -- ColPali attention heatmap on a CROPPED region
#              around the matched Q+A node pair only.
#              Shows exactly which patches the model attends to
#              and whether they overlap with the correct field.
#
#   Panel C -- Zoomed-in crop showing the Q node (blue), the
#              kv_link arrow, and the A node (green) side by side
#              on the clean original image -- no heatmap, no clutter.
#              Pure graph traversal result, easy to read.
#
# Below all panels: a single compact caption line with query, GT, result.

import gc
import json
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image

from chunks2graph.retrieval.colpali_retrieval import ACTIVE_MODEL, model, processor
from chunks2graph.eval.evaluation import generate_queries_from_kv, is_hit
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    get_annotation_path,
    get_image_path,
    load_graph_funsd,
    tokenize,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

OUTPUT_DIR = "outputs/visual_graph_viz"
SPLIT = "test"
N_EXAMPLES = 3
PATCH_SIZE = 32

# Padding around the Q+A bounding box crop (pixels)
CROP_PAD = 60

os.makedirs(OUTPUT_DIR, exist_ok=True)

COLPALI_CMAP = LinearSegmentedColormap.from_list(
    "colpali", ["#000080", "#0000FF", "#00FFFF", "#FFFF00", "#FF0000"], N=256
)

COLORS = {
    "question": "#2196F3",
    "answer": "#4CAF50",
    "header": "#FF9800",
    "other": "#9E9E9E",
    "kv_edge": "#E91E63",
    "traversal": "#FF5722",
    "flat_wrong": "#F44336",
    "bg": "#1a1a2e",
    "panel_bg": "#16213e",
    "text_color": "white",
}


# ──────────────────────────────────────────────────
# ATTENTION SCORES
# ──────────────────────────────────────────────────


def get_patch_attention_scores(
    query: str, doc_id: str, split: str = SPLIT
) -> Tuple[np.ndarray, int, int, Image.Image]:
    """
    MaxSim patch attention: for each patch, max cosine similarity
    over all query token embeddings.
    Returns (scores_2d [grid_h, grid_w], grid_h, grid_w, pil_image)
    """
    img_path = get_image_path(doc_id, split)
    img = Image.open(img_path).convert("RGB")
    img_w, img_h = img.size

    img_inputs = processor.process_images([img]).to(model.device)
    with torch.no_grad():
        img_out = model(**img_inputs)
    img_emb = img_out.embeddings if hasattr(img_out, "embeddings") else img_out
    img_emb = img_emb[0]
    del img_out, img_inputs
    torch.cuda.empty_cache()

    q_inputs = processor.process_queries([query]).to(model.device)
    with torch.no_grad():
        q_out = model(**q_inputs)
    q_emb = q_out.embeddings if hasattr(q_out, "embeddings") else q_out
    q_emb = q_emb[0]
    del q_out, q_inputs
    torch.cuda.empty_cache()

    img_norm = torch.nn.functional.normalize(img_emb, dim=-1)
    q_norm = torch.nn.functional.normalize(q_emb, dim=-1)
    sim = torch.matmul(img_norm, q_norm.T)
    scores = sim.max(dim=1).values.cpu().float().numpy()
    num_patches = len(scores)

    if ACTIVE_MODEL in ("colqwen2", "colqwen2.5"):
        aspect = img_w / img_h
        grid_h = max(1, int(round((num_patches / aspect) ** 0.5)))
        grid_w = max(1, int(round(num_patches / grid_h)))
        while grid_h * grid_w < num_patches:
            grid_w += 1
        while grid_h * grid_w > num_patches:
            grid_w -= 1
        if grid_h * grid_w != num_patches:
            grid_h, grid_w = 1, num_patches
    else:
        grid_h = grid_w = PATCH_SIZE

    scores_2d = scores[: grid_h * grid_w].reshape(grid_h, grid_w)
    return scores_2d, grid_h, grid_w, img


def build_heatmap_overlay(
    img: Image.Image, scores_2d: np.ndarray, alpha: float = 0.60
) -> np.ndarray:
    """Blends ColPali heatmap onto image. Returns [H, W, 3] float32."""
    img_w, img_h = img.size
    img_np = np.array(img).astype(np.float32) / 255.0
    s_min, s_max = scores_2d.min(), scores_2d.max()
    norm = (
        (scores_2d - s_min) / (s_max - s_min)
        if s_max > s_min
        else np.zeros_like(scores_2d)
    )
    heatmap = Image.fromarray((norm * 255).astype(np.uint8)).resize(
        (img_w, img_h), Image.BICUBIC
    )
    heatmap_np = np.array(heatmap).astype(np.float32) / 255.0
    colored = COLPALI_CMAP(heatmap_np)[:, :, :3]
    return np.clip((1 - alpha) * img_np + alpha * colored, 0, 1)


# ──────────────────────────────────────────────────
# ANNOTATION HELPERS
# ──────────────────────────────────────────────────


def load_entities(ann_path: str) -> Dict:
    with open(ann_path) as f:
        data = json.load(f)
    entities = {str(e["id"]): e for e in data["form"]}
    linking_map = {}
    all_links = []
    for e in data["form"]:
        for src, dst in e.get("linking", []):
            s, d = str(src), str(dst)
            if s in entities and d in entities:
                if entities[s]["label"] in ("question", "header"):
                    linking_map[s] = d
                all_links.append((s, d))
    return {
        "entities": entities,
        "linking_map": linking_map,
        "all_links": list(set(all_links)),
    }


def score_nodes(query: str, entities: Dict, linking_map: Dict) -> Dict[str, float]:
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
    qw = tokenize(query) - STOPWORDS
    scores = {}
    for eid, entity in entities.items():
        if entity["label"] not in ("question", "header"):
            continue
        if eid not in linking_map:
            continue
        nw = tokenize(entity["text"]) - STOPWORDS
        scores[eid] = len(qw & nw) / max(len(qw), 1)
    return scores


def get_qa_bbox(
    q_entity: Dict, a_entity: Dict, img_w: int, img_h: int, pad: int = CROP_PAD
) -> Tuple[int, int, int, int]:
    """
    Returns a padded bounding box that tightly contains
    both the Q node and A node.
    """
    all_boxes = [q_entity["box"]]
    if a_entity:
        all_boxes.append(a_entity["box"])
    x0 = max(0, min(b[0] for b in all_boxes) - pad)
    y0 = max(0, min(b[1] for b in all_boxes) - pad)
    x1 = min(img_w, max(b[2] for b in all_boxes) + pad)
    y1 = min(img_h, max(b[3] for b in all_boxes) + pad)
    return x0, y0, x1, y1


# ──────────────────────────────────────────────────
# PANEL A -- Full graph on document
# ──────────────────────────────────────────────────


def draw_panel_A(
    ax: plt.Axes,
    img: Image.Image,
    ann_data: Dict,
    best_q_id: Optional[str],
    best_a_id: Optional[str],
):
    """
    Full document page with:
    - All nodes drawn as thin typed boxes
    - All kv_link edges as thin arrows
    - Matched Q node and retrieved A node highlighted boldly
    - Everything else is semi-transparent so highlights stand out
    """
    img_np = np.array(img)
    img_h, img_w = img_np.shape[:2]
    entities = ann_data["entities"]

    ax.imshow(img_np, extent=[0, img_w, img_h, 0])
    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_facecolor(COLORS["panel_bg"])
    ax.set_title(
        "(a)  Graph Structure",
        color=COLORS["text_color"],
        fontsize=10,
        fontweight="bold",
        pad=5,
    )
    ax.axis("off")

    # Draw all kv_link edges as thin pink arrows
    for src_id, dst_id in ann_data["all_links"]:
        src_e = entities.get(src_id)
        dst_e = entities.get(dst_id)
        if src_e is None or dst_e is None:
            continue
        # Skip the traversal edge -- drawn later thicker
        if src_id == best_q_id and dst_id == best_a_id:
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
                lw=0.8,
                alpha=0.5,
                connectionstyle="arc3,rad=0.1",
            ),
        )

    # Draw all non-path nodes dimly
    for eid, entity in entities.items():
        if eid in (best_q_id, best_a_id):
            continue
        x0, y0, x1, y1 = entity["box"]
        color = COLORS.get(entity["label"], COLORS["other"])
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=1",
            linewidth=0.8,
            edgecolor=color,
            facecolor=color,
            alpha=0.15,
        )
        ax.add_patch(rect)

    # Draw matched Q node (bold blue)
    if best_q_id and best_q_id in entities:
        e = entities[best_q_id]
        x0, y0, x1, y1 = e["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=2",
            linewidth=2.5,
            edgecolor=COLORS["question"],
            facecolor=(0.13, 0.59, 0.95, 0.35),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            e["text"][:18],
            ha="center",
            va="center",
            fontsize=6.5,
            color="white",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=1.5, foreground="black")],
        )

    # Draw kv_link traversal arrow (thick orange)
    if best_q_id and best_a_id and best_q_id in entities and best_a_id in entities:
        qe = entities[best_q_id]
        ae = entities[best_a_id]
        qcx = (qe["box"][0] + qe["box"][2]) / 2
        qcy = (qe["box"][1] + qe["box"][3]) / 2
        acx = (ae["box"][0] + ae["box"][2]) / 2
        acy = (ae["box"][1] + ae["box"][3]) / 2
        ax.annotate(
            "",
            xy=(acx, acy),
            xytext=(qcx, qcy),
            arrowprops=dict(
                arrowstyle="-|>",
                color=COLORS["traversal"],
                lw=2.5,
                mutation_scale=18,
                connectionstyle="arc3,rad=0.25",
            ),
        )

    # Draw retrieved A node (bold green)
    if best_a_id and best_a_id in entities:
        e = entities[best_a_id]
        x0, y0, x1, y1 = e["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=2",
            linewidth=2.5,
            edgecolor=COLORS["answer"],
            facecolor=(0.18, 0.65, 0.25, 0.35),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            e["text"][:18],
            ha="center",
            va="center",
            fontsize=6.5,
            color="white",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=1.5, foreground="black")],
        )

    # Compact legend
    patches = [
        mpatches.Patch(color=COLORS["question"], label="Q node"),
        mpatches.Patch(color=COLORS["answer"], label="A node (retrieved)"),
        mpatches.Patch(color=COLORS["header"], label="Header"),
        mpatches.Patch(color=COLORS["kv_edge"], label="kv_link"),
        mpatches.Patch(color=COLORS["traversal"], label="Traversal"),
    ]
    ax.legend(
        handles=patches,
        loc="lower right",
        fontsize=6.5,
        facecolor="#0a0a1e",
        labelcolor="white",
        edgecolor="#333355",
        borderpad=0.5,
        handlelength=1.2,
    )


# ──────────────────────────────────────────────────
# PANEL B -- Attention heatmap cropped to Q+A region
# ──────────────────────────────────────────────────


def draw_panel_B(
    ax: plt.Axes,
    img: Image.Image,
    overlay: np.ndarray,
    ann_data: Dict,
    best_q_id: Optional[str],
    best_a_id: Optional[str],
    grid_h: int,
    grid_w: int,
) -> plt.Axes:
    """
    Shows the ColPali attention heatmap cropped to the Q+A region.
    Returns the colorbar axes so the caller can position it correctly
    outside the data coordinate space.
    """
    img_np = np.array(img)
    img_h, img_w = img_np.shape[:2]
    entities = ann_data["entities"]

    best_q = entities.get(best_q_id) if best_q_id else None
    best_a = entities.get(best_a_id) if best_a_id else None

    if best_q:
        cx0, cy0, cx1, cy1 = get_qa_bbox(best_q, best_a, img_w, img_h, pad=CROP_PAD)
    else:
        cx0, cy0, cx1, cy1 = 0, 0, img_w, img_h

    overlay_crop = overlay[cy0:cy1, cx0:cx1]

    im = ax.imshow(overlay_crop, extent=[cx0, cx1, cy1, cy0], aspect="auto")
    ax.set_xlim(cx0, cx1)
    ax.set_ylim(cy1, cy0)
    ax.set_facecolor(COLORS["panel_bg"])
    ax.set_title(
        f"(b)  Visual Attention  [{ACTIVE_MODEL}]\n"
        f"Cropped to matched field  ({grid_h}x{grid_w} patches)",
        color=COLORS["text_color"],
        fontsize=10,
        fontweight="bold",
        pad=5,
    )
    ax.axis("off")

    # Q node outline only -- no fill so heatmap shows through
    if best_q:
        x0, y0, x1, y1 = best_q["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=2",
            linewidth=2.5,
            edgecolor=COLORS["question"],
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x0,
            y0 - 6,
            "Q",
            ha="left",
            va="bottom",
            fontsize=9,
            color=COLORS["question"],
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="black")],
        )

    # A node outline only
    if best_a:
        x0, y0, x1, y1 = best_a["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=2",
            linewidth=2.5,
            edgecolor=COLORS["answer"],
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x0,
            y1 + 10,
            "A",
            ha="left",
            va="top",
            fontsize=9,
            color=COLORS["answer"],
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="black")],
        )

    # Attach a thin colorbar to the RIGHT of this axes
    # using make_axes_locatable -- this works in axes fraction
    # space, not data space, so it never overlaps the image
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.06)
    cax.set_facecolor(COLORS["bg"])

    sm = plt.cm.ScalarMappable(cmap=COLPALI_CMAP)
    sm.set_clim(0, 1)
    sm.set_array([])

    cbar = plt.colorbar(sm, cax=cax)
    cbar.set_label("Attention", color="white", fontsize=8, labelpad=6)
    cbar.ax.tick_params(colors="white", labelsize=7, length=3, width=0.8)
    cbar.outline.set_edgecolor("#555577")

    # Tick labels white
    for label in cbar.ax.yaxis.get_ticklabels():
        label.set_color("white")
        label.set_fontsize(7)

    return cax


# ──────────────────────────────────────────────────
# PANEL C -- Clean zoomed crop: Q -> kv_link -> A
# ──────────────────────────────────────────────────


def draw_panel_C(
    ax: plt.Axes,
    img: Image.Image,
    ann_data: Dict,
    best_q_id: Optional[str],
    best_a_id: Optional[str],
    target: str,
):
    """
    Clean zoomed crop on the original image (no heatmap).
    Shows only the Q node, the kv_link arrow, and the A node.
    Text labels inside each box. Verdict line below.
    Easiest panel to understand -- tells the story clearly.
    """
    img_np = np.array(img)
    img_h, img_w = img_np.shape[:2]
    entities = ann_data["entities"]

    best_q = entities.get(best_q_id) if best_q_id else None
    best_a = entities.get(best_a_id) if best_a_id else None

    # Crop region
    if best_q:
        cx0, cy0, cx1, cy1 = get_qa_bbox(best_q, best_a, img_w, img_h, pad=CROP_PAD)
    else:
        cx0, cy0, cx1, cy1 = 0, 0, img_w, img_h

    img_crop = img_np[cy0:cy1, cx0:cx1]

    ax.imshow(img_crop, extent=[cx0, cx1, cy1, cy0])
    ax.set_xlim(cx0, cx1)
    ax.set_ylim(cy1, cy0)
    ax.set_facecolor(COLORS["panel_bg"])
    ax.set_title(
        "(c)  Graph Traversal  [zoomed]\n"
        "Q node  ->  kv_link  ->  A node (retrieved answer)",
        color=COLORS["text_color"],
        fontsize=10,
        fontweight="bold",
        pad=5,
    )
    ax.axis("off")

    # Q node -- solid fill, bold outline
    if best_q:
        x0, y0, x1, y1 = best_q["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=3",
            linewidth=2.5,
            edgecolor=COLORS["question"],
            facecolor=(0.13, 0.59, 0.95, 0.45),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            best_q["text"][:22],
            ha="center",
            va="center",
            fontsize=8.5,
            color="white",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="black")],
        )
        # "Q node" label above
        ax.text(
            (x0 + x1) / 2,
            y0 - 8,
            "Question node",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=COLORS["question"],
            fontweight="bold",
        )

    # kv_link arrow
    if best_q and best_a:
        qcx = (best_q["box"][0] + best_q["box"][2]) / 2
        qcy = (best_q["box"][1] + best_q["box"][3]) / 2
        acx = (best_a["box"][0] + best_a["box"][2]) / 2
        acy = (best_a["box"][1] + best_a["box"][3]) / 2
        ax.annotate(
            "",
            xy=(acx, acy),
            xytext=(qcx, qcy),
            arrowprops=dict(
                arrowstyle="-|>",
                color=COLORS["traversal"],
                lw=3,
                mutation_scale=20,
                connectionstyle="arc3,rad=0.3",
            ),
        )
        mid_x = (qcx + acx) / 2 + 14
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
                boxstyle="round,pad=1.5",
                facecolor="#0a0a1e",
                edgecolor=COLORS["traversal"],
                alpha=0.9,
            ),
        )

    # A node -- solid fill, bold outline
    if best_a:
        x0, y0, x1, y1 = best_a["box"]
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=3",
            linewidth=2.5,
            edgecolor=COLORS["answer"],
            facecolor=(0.18, 0.65, 0.25, 0.45),
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            best_a["text"][:22],
            ha="center",
            va="center",
            fontsize=8.5,
            color="white",
            fontweight="bold",
            path_effects=[pe.withStroke(linewidth=2, foreground="black")],
        )
        ax.text(
            (x0 + x1) / 2,
            y1 + 8,
            "Answer node (retrieved)",
            ha="center",
            va="top",
            fontsize=7.5,
            color=COLORS["answer"],
            fontweight="bold",
        )

    # Verdict box -- bottom center
    a_text = best_a["text"].strip() if best_a else ""
    match = (
        target.strip().lower() in a_text.lower()
        or a_text.lower() in target.strip().lower()
    )
    verdict_color = COLORS["answer"] if match else COLORS["flat_wrong"]
    verdict_label = "CORRECT" if match else "MISMATCH"

    ax.text(
        (cx0 + cx1) / 2,
        cy1 - 10,
        f'Retrieved: "{a_text[:28]}"  |  GT: "{target[:28]}"  ' f"  [{verdict_label}]",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=verdict_color,
        fontweight="bold",
        transform=ax.transData,
        bbox=dict(
            boxstyle="round,pad=2",
            facecolor="#08081a",
            edgecolor=verdict_color,
            alpha=0.92,
        ),
    )


# ──────────────────────────────────────────────────
# BUILD FIGURE
# ──────────────────────────────────────────────────


def build_merged_figure(
    query: str, target: str, doc_id: str, example_idx: int, split: str = SPLIT
) -> Optional[str]:

    print(f"\n   Building figure {example_idx}:")
    print(f"   Query  : {query[:55]}")
    print(f"   Doc    : {doc_id}")

    ann_path = get_annotation_path(doc_id, split)
    if not os.path.exists(ann_path):
        print(f"   Annotation not found: {ann_path}")
        return None

    print("   Computing attention scores...")
    scores_2d, grid_h, grid_w, img = get_patch_attention_scores(query, doc_id, split)
    overlay = build_heatmap_overlay(img, scores_2d, alpha=0.60)
    ann_data = load_entities(ann_path)
    node_scores = score_nodes(query, ann_data["entities"], ann_data["linking_map"])

    best_q_id = max(node_scores, key=node_scores.get) if node_scores else None
    best_a_id = ann_data["linking_map"].get(best_q_id) if best_q_id else None

    # 3-panel layout
    # wspace is slightly larger on the middle panel to give room
    # for the colorbar that make_axes_locatable appends to it
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 7), gridspec_kw={"wspace": 0.10, "width_ratios": [1, 1, 1]}
    )
    fig.patch.set_facecolor(COLORS["bg"])

    for ax in axes:
        ax.set_facecolor(COLORS["panel_bg"])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a4a")
            spine.set_linewidth(0.8)

    draw_panel_A(axes[0], img, ann_data, best_q_id, best_a_id)

    # draw_panel_B appends its own colorbar axes via make_axes_locatable
    # so we do NOT call tight_layout after this -- it handles spacing itself
    draw_panel_B(axes[1], img, overlay, ann_data, best_q_id, best_a_id, grid_h, grid_w)

    draw_panel_C(axes[2], img, ann_data, best_q_id, best_a_id, target)

    q_short = query[:80] + ("..." if len(query) > 80 else "")
    fig.suptitle(
        f"{ACTIVE_MODEL.upper()}  |  Example {example_idx}  --  "
        f"Visual Attention + Graph Retrieval\n"
        f'Query: "{q_short}"',
        color=COLORS["text_color"],
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )

    # Use constrained_layout=False and manual rect to avoid
    # tight_layout fighting with make_axes_locatable's extra axes
    plt.subplots_adjust(left=0.02, right=0.97, top=0.88, bottom=0.04, wspace=0.12)

    safe_q = "_".join(query.lower().split()[:5])
    safe_q = "".join(c for c in safe_q if c.isalnum() or c == "_")
    base_name = f"merged_{ACTIVE_MODEL}_ex{example_idx}_{safe_q}"
    png_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
    pdf_path = os.path.join(OUTPUT_DIR, f"{base_name}.pdf")

    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.savefig(pdf_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    gc.collect()

    print(f"   Saved -> {png_path}")
    print(f"   Saved -> {pdf_path}")
    return png_path


# ──────────────────────────────────────────────────
# EXAMPLE SELECTION
# ──────────────────────────────────────────────────


def select_examples(split: str = SPLIT, n: int = N_EXAMPLES) -> List[Dict]:
    """
    Selects n diverse examples where graph retrieval hits at R@1.
    Prioritises examples where Q and A nodes are spatially separated
    (makes the traversal arrow visible and meaningful).
    """
    from chunks2graph.graph.funsd_graph_builder import select_nodes as graph_select

    all_doc_ids = get_all_doc_ids(split)
    candidates = []
    target_kw = [{"date"}, {"group"}, {"name"}, {"number"}, {"address"}, {"subject"}]
    covered = [False] * len(target_kw)

    print(f"\nSelecting {n} examples (graph hit + node separation)...")

    for doc_id in all_doc_ids:
        if len(candidates) >= n * 5:
            break
        try:
            graph = load_graph_funsd(doc_id, split=split)
            ann_path = get_annotation_path(doc_id, split)
            if not validate_graph(graph) or not os.path.exists(ann_path):
                continue
            kv_pairs = get_kv_pairs(graph)
            if not kv_pairs:
                continue
            ann_data = load_entities(ann_path)
        except FileNotFoundError:
            continue

        queries = generate_queries_from_kv(kv_pairs)
        for query, target in queries:
            nodes = graph_select(query, graph, top_k=1)
            if not is_hit(target, nodes):
                continue

            node_scores = score_nodes(
                query, ann_data["entities"], ann_data["linking_map"]
            )
            if not node_scores:
                continue

            best_q_id = max(node_scores, key=node_scores.get)
            best_a_id = ann_data["linking_map"].get(best_q_id)
            best_q = ann_data["entities"].get(best_q_id)
            best_a = ann_data["entities"].get(best_a_id) if best_a_id else None

            if not best_q or not best_a:
                continue

            # Prefer pairs where Q and A are spatially separated
            qcy = (best_q["box"][1] + best_q["box"][3]) / 2
            acy = (best_a["box"][1] + best_a["box"][3]) / 2
            spatial_sep = abs(qcy - acy)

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
                    "spatial_sep": spatial_sep,
                }
            )

    # Sort by diversity first, then spatial separation
    candidates.sort(key=lambda x: (x["div_score"], x["spatial_sep"]), reverse=True)
    selected, seen = [], set()
    for c in candidates:
        if c["doc_id"] not in seen:
            selected.append(c)
            seen.add(c["doc_id"])
        if len(selected) >= n:
            break

    if len(selected) < n:
        for c in candidates:
            if c not in selected:
                selected.append(c)
            if len(selected) >= n:
                break

    print(f"Selected {len(selected)} examples:")
    for i, ex in enumerate(selected, 1):
        print(
            f"  {i}. doc={ex['doc_id']}  sep={ex['spatial_sep']:.0f}px  "
            f"q='{ex['query'][:35]}'  a='{ex['target'][:20]}'"
        )
    return selected[:n]


# ──────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 62)
    print("Visual Attention + Graph Structure Visualization")
    print(f"Model    : {ACTIVE_MODEL}")
    print(f"Split    : {SPLIT}")
    print(f"Examples : {N_EXAMPLES}")
    print("=" * 62)

    examples = select_examples(split=SPLIT, n=N_EXAMPLES)
    saved_paths = []

    for i, ex in enumerate(examples, 1):
        try:
            path = build_merged_figure(
                query=ex["query"],
                target=ex["target"],
                doc_id=ex["doc_id"],
                example_idx=i,
                split=SPLIT,
            )
            if path:
                saved_paths.append(path)
        except Exception as e:
            print(f"   Failed example {i}: {e}")
            import traceback

            traceback.print_exc()

    print(f"\nGenerated {len(saved_paths)}/{N_EXAMPLES} figures")
    print(f"Saved to : {OUTPUT_DIR}/")
