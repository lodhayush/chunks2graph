# attention_visualizer.py
# Generates ColPali-style attention map overlays for all models.
# Shows which patches the model attends to when answering a query.
# Produces 3 examples per model saved as publication-ready figures.

import gc
import json
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from tqdm import tqdm

from chunks2graph.retrieval.colpali_retrieval import ACTIVE_MODEL, model, processor
from chunks2graph.eval.evaluation import generate_queries_from_kv
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    get_annotation_path,
    get_image_path,
    load_graph_funsd,
    select_nodes,
    tokenize,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

OUTPUT_DIR = "outputs/attention_maps"
EVAL_SPLIT = "test"
N_EXAMPLES = 3  # examples per model
TOP_K_PAGES = 1  # use top-1 retrieved page
PATCH_SIZE = 32  # ColPali fixed grid (overridden for ColQwen2)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, ACTIVE_MODEL), exist_ok=True)


# ─────────────────────────────────────────────
# CUSTOM COLORMAP — matches ColPali paper style
# ─────────────────────────────────────────────

# Dark blue → cyan → yellow → red (like ColPali paper heatmaps)
COLPALI_CMAP = LinearSegmentedColormap.from_list(
    "colpali", ["#000080", "#0000FF", "#00FFFF", "#FFFF00", "#FF0000"], N=256
)


# ─────────────────────────────────────────────
# STEP 1: Extract patch attention scores
# ─────────────────────────────────────────────


def get_patch_attention_scores(
    query: str, doc_id: str, split: str = EVAL_SPLIT
) -> Tuple[np.ndarray, int, int, Image.Image]:
    """
    Computes ColPali late-interaction attention scores per patch.

    For each image patch, the score = max similarity between
    that patch embedding and any query token embedding.
    This is the MaxSim operation from the ColPali paper.

    Returns:
        scores  : np.ndarray [grid_h, grid_w] — attention per patch
        grid_h  : number of patch rows
        grid_w  : number of patch cols
        img     : original PIL image
    """
    img_path = get_image_path(doc_id, split)
    img = Image.open(img_path).convert("RGB")
    img_w, img_h = img.size

    # ── Embed image → patch embeddings ──
    img_inputs = processor.process_images([img]).to(model.device)
    with torch.no_grad():
        img_out = model(**img_inputs)
    img_emb = img_out.embeddings if hasattr(img_out, "embeddings") else img_out
    # img_emb: [1, num_patches, embed_dim]
    img_emb = img_emb[0]  # [num_patches, embed_dim]

    del img_out, img_inputs
    torch.cuda.empty_cache()

    # ── Embed query → token embeddings ──
    q_inputs = processor.process_queries([query]).to(model.device)
    with torch.no_grad():
        q_out = model(**q_inputs)
    q_emb = q_out.embeddings if hasattr(q_out, "embeddings") else q_out
    # q_emb: [1, query_seq_len, embed_dim]
    q_emb = q_emb[0]  # [query_seq_len, embed_dim]

    del q_out, q_inputs
    torch.cuda.empty_cache()

    # ── MaxSim: for each patch, max similarity over all query tokens ──
    # img_emb: [num_patches, dim]
    # q_emb  : [query_len,   dim]
    # sim    : [num_patches, query_len]
    img_emb_norm = torch.nn.functional.normalize(img_emb, dim=-1)
    q_emb_norm = torch.nn.functional.normalize(q_emb, dim=-1)

    sim_matrix = torch.matmul(
        img_emb_norm, q_emb_norm.T  # [num_patches, dim]  # [dim, query_len]
    )  # → [num_patches, query_len]

    # MaxSim: for each patch take max over query tokens
    patch_scores = sim_matrix.max(dim=1).values  # [num_patches]
    patch_scores = patch_scores.cpu().float().numpy()

    num_patches = len(patch_scores)

    # ── Determine patch grid shape ──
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
        grid_h = grid_w = PATCH_SIZE  # 32x32 for ColPali/ColGemma

    scores_2d = patch_scores[: grid_h * grid_w].reshape(grid_h, grid_w)
    return scores_2d, grid_h, grid_w, img


# ─────────────────────────────────────────────
# STEP 2: Build attention overlay image
# ─────────────────────────────────────────────


def build_attention_overlay(
    img: Image.Image, scores_2d: np.ndarray, alpha: float = 0.55
) -> np.ndarray:
    """
    Resizes patch attention scores to full image resolution
    and creates a semi-transparent heatmap overlay.

    Args:
        img       : original PIL image
        scores_2d : [grid_h, grid_w] attention scores
        alpha     : heatmap opacity (0=invisible, 1=full)

    Returns:
        overlay : np.ndarray [H, W, 3] composite image
    """
    img_w, img_h = img.size
    img_np = np.array(img).astype(np.float32) / 255.0

    # Normalise scores to [0, 1]
    s_min = scores_2d.min()
    s_max = scores_2d.max()
    if s_max > s_min:
        scores_norm = (scores_2d - s_min) / (s_max - s_min)
    else:
        scores_norm = np.zeros_like(scores_2d)

    # Resize heatmap to full image resolution using bicubic
    from PIL import Image as PILImage

    heatmap_pil = PILImage.fromarray((scores_norm * 255).astype(np.uint8)).resize(
        (img_w, img_h), PILImage.BICUBIC
    )
    heatmap_np = np.array(heatmap_pil).astype(np.float32) / 255.0

    # Apply colormap
    colored = COLPALI_CMAP(heatmap_np)[:, :, :3]  # [H, W, 3] RGB

    # Blend with original image
    overlay = (1 - alpha) * img_np + alpha * colored
    overlay = np.clip(overlay, 0, 1)

    return overlay


# ─────────────────────────────────────────────
# STEP 3: Draw bounding boxes for GT nodes
# ─────────────────────────────────────────────


def draw_node_boxes(ax: plt.Axes, ann_path: str, query: str, img_w: int, img_h: int):
    """
    Draws bounding boxes on the image for:
      - Query-matching question node (blue box)
      - Retrieved answer node (green box)
    """
    with open(ann_path) as f:
        annotation = json.load(f)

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

    # Build entity lookup
    entities = {str(e["id"]): e for e in annotation["form"]}
    linking_map = {}  # question_id → answer_id
    for e in annotation["form"]:
        for src, dst in e.get("linking", []):
            if str(src) in entities and str(dst) in entities:
                src_e = entities[str(src)]
                if src_e["label"] in ("question", "header"):
                    linking_map[str(src)] = str(dst)

    best_q_id = None
    best_overlap = 0
    for eid, entity in entities.items():
        if entity["label"] not in ("question", "header"):
            continue
        if eid not in linking_map:
            continue
        node_words = tokenize(entity["text"]) - STOPWORDS
        overlap = len(query_words & node_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_q_id = eid

    if best_q_id is None:
        return

    # Draw question box (blue)
    q_entity = entities[best_q_id]
    x0, y0, x1, y1 = q_entity["box"]
    rect = mpatches.FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle="round,pad=2",
        linewidth=2.5,
        edgecolor="#2196F3",
        facecolor="none",
    )
    ax.add_patch(rect)
    ax.text(
        x0,
        y0 - 6,
        f"Q: {q_entity['text'][:25]}",
        fontsize=7,
        color="#2196F3",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=1", facecolor="white", alpha=0.7, edgecolor="#2196F3"
        ),
    )

    # Draw answer box (green)
    a_id = linking_map[best_q_id]
    a_entity = entities[a_id]
    x0, y0, x1, y1 = a_entity["box"]
    rect = mpatches.FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle="round,pad=2",
        linewidth=2.5,
        edgecolor="#4CAF50",
        facecolor="none",
    )
    ax.add_patch(rect)
    ax.text(
        x0,
        y1 + 12,
        f"A: {a_entity['text'][:25]}",
        fontsize=7,
        color="#4CAF50",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=1", facecolor="white", alpha=0.7, edgecolor="#4CAF50"
        ),
    )


# ─────────────────────────────────────────────
# STEP 4: Build one full figure (3-panel)
# ─────────────────────────────────────────────


def build_attention_figure(
    query: str, target: str, doc_id: str, example_idx: int, split: str = EVAL_SPLIT
):
    """
    Builds a 3-panel attention figure for one query+doc pair:

    Panel 1 — Original page image with GT bounding boxes
    Panel 2 — Attention heatmap overlay (MaxSim scores)
    Panel 3 — Side-by-side comparison with colorbar

    Saves as PNG and PDF.
    """
    print(f"\n   Building figure {example_idx}: '{query[:40]}'")
    print(f"   Doc: {doc_id}")

    # Get attention scores
    scores_2d, grid_h, grid_w, img = get_patch_attention_scores(query, doc_id, split)
    img_w, img_h = img.size
    img_np = np.array(img)

    # Build overlay
    overlay = build_attention_overlay(img, scores_2d, alpha=0.55)

    # Get annotation path for bounding boxes
    ann_path = get_annotation_path(doc_id, split)

    # ── Figure layout ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.patch.set_facecolor("#1a1a2e")

    panel_style = dict(facecolor="#16213e")
    for ax in axes:
        ax.set_facecolor("#16213e")
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444466")

    # ── Panel 1: Original image + GT boxes ──
    axes[0].imshow(img_np)
    axes[0].set_title(
        "Input Document Page", color="white", fontsize=11, fontweight="bold", pad=8
    )
    if os.path.exists(ann_path):
        draw_node_boxes(axes[0], ann_path, query, img_w, img_h)

    # Legend for panel 1
    q_patch = mpatches.Patch(color="#2196F3", label="Query node")
    a_patch = mpatches.Patch(color="#4CAF50", label="Answer node")
    axes[0].legend(
        handles=[q_patch, a_patch],
        loc="lower right",
        fontsize=8,
        facecolor="#1a1a2e",
        labelcolor="white",
        edgecolor="#444466",
    )

    # ── Panel 2: Attention heatmap overlay ──
    axes[1].imshow(overlay)
    axes[1].set_title(
        f"Attention Map ({ACTIVE_MODEL})\n"
        f"MaxSim scores over {grid_h}×{grid_w} patches",
        color="white",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )

    # ── Panel 3: Raw heatmap (shows patch grid) ──
    im = axes[2].imshow(
        scores_2d, cmap=COLPALI_CMAP, aspect="auto", interpolation="nearest"
    )
    axes[2].set_title(
        f"Patch Score Grid ({grid_h}×{grid_w})\n" f"Brighter = higher attention",
        color="white",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )

    # Grid lines to show patch boundaries
    axes[2].set_xticks(np.arange(-0.5, grid_w, 1), minor=True)
    axes[2].set_yticks(np.arange(-0.5, grid_h, 1), minor=True)
    axes[2].grid(which="minor", color="#333355", linewidth=0.3, alpha=0.5)

    # Colorbar
    cbar = plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label("Attention Score", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # ── Query + Answer text below figure ──
    query_short = query[:70] + ("..." if len(query) > 70 else "")
    target_short = target[:70] + ("..." if len(target) > 70 else "")
    fig.text(
        0.5,
        0.02,
        f'Query: "{query_short}"     |     ' f'Ground Truth Answer: "{target_short}"',
        ha="center",
        fontsize=9,
        color="#aaaacc",
        style="italic",
    )

    plt.suptitle(
        f"ColPali-style Attention Visualization — {ACTIVE_MODEL.upper()}",
        color="white",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    # ── Save ──
    safe_query = "_".join(query.lower().split()[:4])
    safe_query = "".join(c for c in safe_query if c.isalnum() or c == "_")
    base_name = f"attn_{ACTIVE_MODEL}_ex{example_idx}_{safe_query}"
    out_dir = os.path.join(OUTPUT_DIR, ACTIVE_MODEL)

    png_path = os.path.join(out_dir, f"{base_name}.png")
    pdf_path = os.path.join(out_dir, f"{base_name}.pdf")

    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.savefig(pdf_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    gc.collect()

    print(f"   ✅ Saved → {png_path}")
    print(f"   ✅ Saved → {pdf_path}")

    return png_path


# ─────────────────────────────────────────────
# STEP 5: Select diverse examples
# ─────────────────────────────────────────────


def select_examples(split: str = EVAL_SPLIT, n: int = N_EXAMPLES) -> List[Dict]:
    """
    Selects n diverse query+doc pairs for visualization.

    Criteria for good attention map examples:
      1. Query matches a question node (graph hit at R@1)
      2. Query covers different field types
         (date, name, group, number, address)
      3. One short answer, one medium, one long answer
         (visual diversity)
    """
    all_doc_ids = get_all_doc_ids(split)
    candidates = []

    # Target query types for diversity
    target_keywords = [
        {"date", "dated"},
        {"group", "department", "division"},
        {"name", "person", "from", "to"},
        {"number", "no", "ref"},
        {"address", "location", "city"},
        {"subject", "re", "regarding"},
        {"amount", "total", "cost"},
    ]
    covered = [False] * len(target_keywords)

    print(f"\n🔍 Selecting {n} diverse examples for attention maps...")

    for doc_id in all_doc_ids:
        if len(candidates) >= n * 3:  # collect 3x, pick best n
            break
        try:
            graph = load_graph_funsd(doc_id, split=split)
            if not validate_graph(graph):
                continue
            kv_pairs = get_kv_pairs(graph)
            if not kv_pairs:
                continue
        except FileNotFoundError:
            continue

        queries = generate_queries_from_kv(kv_pairs)
        for query, target in queries:
            query_words = tokenize(query)

            # Score diversity: prefer queries matching target types
            diversity_score = 0
            for i, kw_set in enumerate(target_keywords):
                if query_words & kw_set:
                    diversity_score += 0 if covered[i] else 2
                    covered[i] = True

            # Prefer medium-length answers (more visually interesting)
            answer_len_score = min(len(target) / 20, 1.0)

            candidates.append(
                {
                    "doc_id": doc_id,
                    "query": query,
                    "target": target,
                    "diversity_score": diversity_score,
                    "answer_len": len(target),
                }
            )

    # Sort by diversity score and pick top n
    candidates.sort(key=lambda x: (x["diversity_score"], x["answer_len"]), reverse=True)

    selected = []
    seen_docs = set()
    for c in candidates:
        # Ensure different documents for visual variety
        if c["doc_id"] not in seen_docs:
            selected.append(c)
            seen_docs.add(c["doc_id"])
        if len(selected) >= n:
            break

    # Fallback: fill with any candidates if not enough unique docs
    if len(selected) < n:
        for c in candidates:
            if len(selected) >= n:
                break
            if c not in selected:
                selected.append(c)

    print(f"   Selected {len(selected)} examples:")
    for i, ex in enumerate(selected, 1):
        print(
            f"   {i}. doc={ex['doc_id']}  "
            f"q='{ex['query'][:40]}'  "
            f"a='{ex['target'][:20]}'"
        )

    return selected[:n]


# ─────────────────────────────────────────────
# STEP 6: Multi-model comparison figure
# ─────────────────────────────────────────────


def build_multimodel_comparison(
    query: str,
    target: str,
    doc_id: str,
    all_model_scores: Dict[str, np.ndarray],
    example_idx: int,
):
    """
    Builds a figure comparing attention maps from ALL models
    side by side for the same query and document.

    Requires pre-computed scores from all models.
    Call after running all 3 model evaluations.
    """
    img_path = get_image_path(doc_id, EVAL_SPLIT)
    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img)

    n_models = len(all_model_scores)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(6 * (n_models + 1), 7))
    fig.patch.set_facecolor("#1a1a2e")

    # Panel 0: original image
    axes[0].imshow(img_np)
    axes[0].set_title("Input Document", color="white", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # One panel per model
    for i, (model_name, scores_2d) in enumerate(all_model_scores.items(), 1):
        overlay = build_attention_overlay(img, scores_2d, alpha=0.6)
        axes[i].imshow(overlay)
        axes[i].set_title(
            f"{model_name}", color="white", fontsize=10, fontweight="bold"
        )
        axes[i].axis("off")

    fig.text(
        0.5,
        0.02,
        f'Query: "{query[:60]}"   |   Answer: "{target[:40]}"',
        ha="center",
        fontsize=8,
        color="#aaaacc",
        style="italic",
    )

    plt.suptitle(
        "Cross-Model Attention Comparison",
        color="white",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    out_dir = os.path.join(OUTPUT_DIR, "comparison")
    os.makedirs(out_dir, exist_ok=True)
    safe_q = "_".join(query.lower().split()[:4])
    safe_q = "".join(c for c in safe_q if c.isalnum() or c == "_")
    png_path = os.path.join(out_dir, f"comparison_ex{example_idx}_{safe_q}.png")
    pdf_path = os.path.join(out_dir, f"comparison_ex{example_idx}_{safe_q}.pdf")

    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.savefig(pdf_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"   ✅ Comparison saved → {png_path}")
    return png_path


# ─────────────────────────────────────────────
# STEP 7: Save scores for cross-model comparison
# ─────────────────────────────────────────────


def save_attention_scores(
    scores_2d: np.ndarray, doc_id: str, query: str, example_idx: int
):
    """
    Saves raw attention scores as .npy for later cross-model comparison.
    Load with: np.load(path)
    """
    scores_dir = os.path.join(OUTPUT_DIR, "scores")
    os.makedirs(scores_dir, exist_ok=True)

    safe_q = "_".join(query.lower().split()[:4])
    safe_q = "".join(c for c in safe_q if c.isalnum() or c == "_")
    path = os.path.join(
        scores_dir, f"scores_{ACTIVE_MODEL}_ex{example_idx}_{doc_id}_{safe_q}.npy"
    )
    np.save(path, scores_2d)
    return path


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "generate"

    # ── Mode 1: generate — run for current ACTIVE_MODEL ──
    if mode == "generate":

        print("=" * 60)
        print(f"Attention Map Generation")
        print(f"Model  : {ACTIVE_MODEL}")
        print(f"Split  : {EVAL_SPLIT}")
        print(f"N      : {N_EXAMPLES} examples")
        print("=" * 60)

        # Select diverse examples
        examples = select_examples(split=EVAL_SPLIT, n=N_EXAMPLES)

        saved_paths = []
        for i, ex in enumerate(examples, 1):
            try:
                # Build and save figure
                png_path = build_attention_figure(
                    query=ex["query"],
                    target=ex["target"],
                    doc_id=ex["doc_id"],
                    example_idx=i,
                    split=EVAL_SPLIT,
                )
                saved_paths.append(png_path)

                # Save raw scores for cross-model comparison later
                scores_2d, _, _, _ = get_patch_attention_scores(
                    ex["query"], ex["doc_id"], EVAL_SPLIT
                )
                save_attention_scores(scores_2d, ex["doc_id"], ex["query"], i)

            except Exception as e:
                print(f"   ❌ Failed example {i}: {e}")
                import traceback

                traceback.print_exc()
                continue

        print(f"\n✅ Generated {len(saved_paths)}/{N_EXAMPLES} figures")
        print(f"📁 Saved to: outputs/attention_maps/{ACTIVE_MODEL}/")

    # ── Mode 2: compare — load saved scores and build comparison figure ──
    elif mode == "compare":
        """
        Run AFTER generating for all 3 models.
        Loads saved .npy scores and builds cross-model comparison figures.

        Usage: python3 attention_visualizer.py compare
        """
        import glob

        scores_dir = os.path.join(OUTPUT_DIR, "scores")
        score_files = glob.glob(os.path.join(scores_dir, "*.npy"))

        # Group by example index
        from collections import defaultdict

        by_example = defaultdict(dict)
        for f in score_files:
            base = os.path.basename(f)
            parts = base.split("_")
            # Format: scores_{model}_ex{N}_{doc_id}_{query}.npy
            model_name = parts[1]
            ex_idx = parts[2]  # "ex1", "ex2", "ex3"
            by_example[ex_idx][model_name] = f

        print(f"\nBuilding cross-model comparison figures...")
        print(f"Found {len(by_example)} example groups")

        for ex_idx, model_files in sorted(by_example.items()):
            if len(model_files) < 2:
                print(f"   ⚠️  {ex_idx}: only {len(model_files)} model(s) — skipping")
                continue

            # Load all scores for this example
            all_scores = {}
            doc_id = None
            query = None

            for m_name, fpath in model_files.items():
                scores = np.load(fpath)
                all_scores[m_name] = scores
                # Parse doc_id and query from filename
                base = os.path.basename(fpath).replace(".npy", "")
                parts = base.split("_")
                doc_id = parts[3]

            if doc_id is None:
                continue

            # Load a sample query for this doc
            try:
                graph = load_graph_funsd(doc_id, split=EVAL_SPLIT)
                kv_pairs = get_kv_pairs(graph)
                if kv_pairs:
                    queries = generate_queries_from_kv(kv_pairs)
                    query, target = queries[0]
                else:
                    query, target = "Query", "Answer"
            except Exception:
                query, target = "Query", "Answer"

            build_multimodel_comparison(
                query=query,
                target=target,
                doc_id=doc_id,
                all_model_scores=all_scores,
                example_idx=int(ex_idx.replace("ex", "")),
            )

        print(
            f"\n✅ Comparison figures saved to: " f"outputs/attention_maps/comparison/"
        )

    else:
        print(f"❌ Unknown mode: '{mode}'")
        print("   Usage: python3 attention_visualizer.py [generate|compare]")
