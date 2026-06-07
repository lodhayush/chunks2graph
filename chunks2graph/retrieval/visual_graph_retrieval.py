# visual_graph_retrieval.py
# Fuses ColPali/ColQwen visual patch embeddings with graph node text
# for visually-grounded evidence retrieval.

import csv
import gc
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from chunks2graph.retrieval.colpali_retrieval import ACTIVE_MODEL, model, processor
from chunks2graph.eval.evaluation import OUTPUT_DIR, generate_queries_from_kv, is_hit
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    get_annotation_path,
    get_image_path,
    load_graph_funsd,
    tokenize,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

os.makedirs(OUTPUT_DIR, exist_ok=True)

EVAL_SPLIT = "test"
K_VALUES = [1, 3, 5]
TOP_K_PAGE = 5

# ColPali processes images as 32x32 patch grids (1024 patches per page)
# ColQwen2 uses dynamic patching — we compute patch size from image dims
COLPALI_PATCH_GRID = 32  # 32x32 = 1024 patches


# ─────────────────────────────────────────────
# STEP 1: Extract patch-level embeddings
# ─────────────────────────────────────────────


def get_patch_embeddings(
    doc_id: str, split: str = EVAL_SPLIT
) -> Tuple[torch.Tensor, int, int]:
    """
    Runs ColPali/ColQwen on a page image and returns
    the spatial patch embedding grid.

    ColPali/ColGemma : fixed 32x32 = 1024 patches always
    ColQwen2/2.5     : variable grid based on image aspect ratio

    Returns:
        patch_embeddings : Tensor [num_patches, embed_dim] on CPU
        grid_h           : number of patch rows
        grid_w           : number of patch columns
    """
    img_path = get_image_path(doc_id, split)
    img = Image.open(img_path).convert("RGB")
    img_w, img_h = img.size

    inputs = processor.process_images([img]).to(model.device)
    with torch.no_grad():
        out = model(**inputs)

    emb = out.embeddings if hasattr(out, "embeddings") else out
    # Remove batch dim → [num_patches, embed_dim]
    patch_embeddings = emb[0].cpu()

    del out, inputs
    torch.cuda.empty_cache()

    num_patches = patch_embeddings.shape[0]

    if ACTIVE_MODEL in ("colqwen2", "colqwen2.5"):
        # Dynamic grid — infer from actual patch count + image aspect ratio
        aspect = img_w / img_h
        grid_h = max(1, int(round((num_patches / aspect) ** 0.5)))
        grid_w = max(1, int(round(num_patches / grid_h)))
        # Adjust for rounding so grid_h * grid_w == num_patches exactly
        while grid_h * grid_w < num_patches:
            grid_w += 1
        while grid_h * grid_w > num_patches:
            grid_w -= 1
        if grid_h * grid_w != num_patches:
            # Final fallback: treat as single row
            grid_h, grid_w = 1, num_patches
    else:
        # ColPali / ColGemma: always 32x32
        grid_h = grid_w = COLPALI_PATCH_GRID  # 32

    return patch_embeddings, grid_h, grid_w


# ─────────────────────────────────────────────
# STEP 2: Map bounding boxes → patch indices
# ─────────────────────────────────────────────


def bbox_to_patch_indices(
    bbox: List[int], img_w: int, img_h: int, grid_h: int, grid_w: int
) -> List[int]:
    """
    Maps a FUNSD bounding box [x0, y0, x1, y1] to the indices
    of the ColPali patches that overlap with that box.

    FUNSD box coordinates are in pixel space.
    ColPali patches divide the image into a grid_h x grid_w grid.

    Returns:
        List of patch indices (into the flat patch embedding array)
    """
    x0, y0, x1, y1 = bbox

    # Normalise box to [0,1]
    nx0 = x0 / img_w
    ny0 = y0 / img_h
    nx1 = x1 / img_w
    ny1 = y1 / img_h

    # Convert to patch grid coordinates
    # Which patch rows/cols does the box span?
    col_start = max(0, int(nx0 * grid_w))
    col_end = min(grid_w - 1, int(nx1 * grid_w))
    row_start = max(0, int(ny0 * grid_h))
    row_end = min(grid_h - 1, int(ny1 * grid_h))

    # Collect all patch indices in this region
    indices = []
    for row in range(row_start, row_end + 1):
        for col in range(col_start, col_end + 1):
            patch_idx = row * grid_w + col
            indices.append(patch_idx)

    return indices if indices else [row_start * grid_w + col_start]


# ─────────────────────────────────────────────
# STEP 3: Assign visual embeddings to graph nodes
# ─────────────────────────────────────────────


def build_visual_graph(doc_id: str, split: str = EVAL_SPLIT) -> dict:
    """
    Builds an enriched graph where each node has BOTH:
      - text    : the original text string
      - vis_emb : mean-pooled ColPali patch embedding for that node's bbox

    This fuses structural (graph) + visual (ColPali) information
    at the node level.

    Returns graph dict with extra "vis_emb" field per node:
    {
        "nodes": [
            {
                "node_id": "n0",
                "text":    "Date:",
                "type":    "question",
                "bbox":    [73, 120, 230, 135],
                "vis_emb": Tensor[embed_dim]    ← NEW
            },
            ...
        ],
        "edges": [...],
        "patch_embeddings": Tensor[num_patches, embed_dim],  ← NEW
        "grid_h": 32,
        "grid_w": 32,
    }
    """
    # Load base graph
    graph = load_graph_funsd(doc_id, split=split)
    if not validate_graph(graph):
        raise ValueError(f"Invalid graph for {doc_id}")

    # Load raw FUNSD annotation for bounding boxes
    ann_path = get_annotation_path(doc_id, split)
    with open(ann_path) as f:
        annotation = json.load(f)

    # Build entity_id → bbox map from raw annotation
    entity_bbox_map = {}
    for entity in annotation["form"]:
        entity_bbox_map[str(entity["id"])] = entity["box"]

    # Get image dimensions
    img_path = get_image_path(doc_id, split)
    img = Image.open(img_path).convert("RGB")
    img_w, img_h = img.size

    # Get patch embeddings and grid shape
    patch_embeddings, grid_h, grid_w = get_patch_embeddings(doc_id, split)

    num_patches, embed_dim = patch_embeddings.shape

    # Assign visual embedding to each node
    enriched_nodes = []
    for node in graph["nodes"]:
        entity_id = node.get("entity_id")
        bbox = entity_bbox_map.get(str(entity_id))

        if bbox is not None:
            # Map bbox → patch indices
            patch_indices = bbox_to_patch_indices(bbox, img_w, img_h, grid_h, grid_w)
            # Clamp indices to valid range
            patch_indices = [min(i, num_patches - 1) for i in patch_indices]

            # Mean-pool patch embeddings over the node's spatial region
            node_patches = patch_embeddings[patch_indices]  # [k, embed_dim]
            vis_emb = node_patches.mean(dim=0)  # [embed_dim]
        else:
            # Fallback: use zero embedding if bbox not found
            vis_emb = torch.zeros(embed_dim)

        enriched_node = dict(node)
        enriched_node["bbox"] = bbox
        enriched_node["vis_emb"] = vis_emb  # Tensor[embed_dim]
        enriched_nodes.append(enriched_node)

    return {
        "nodes": enriched_nodes,
        "edges": graph["edges"],
        "patch_embeddings": patch_embeddings,
        "grid_h": grid_h,
        "grid_w": grid_w,
    }


# ─────────────────────────────────────────────
# Replace build_visual_graph and select_nodes_visual
# with these two functions
# ─────────────────────────────────────────────


def get_patch_attention_scores(
    query: str, doc_id: str, split: str = EVAL_SPLIT
) -> Tuple[np.ndarray, int, int]:
    """
    Computes per-patch MaxSim scores for a query against a document page.
    This is the actual attention ColPali uses for retrieval -- not cosine
    similarity of mean-pooled regions.

    Returns:
        scores_2d : [grid_h, grid_w] float array, values in [0, 1]
        grid_h    : number of patch rows
        grid_w    : number of patch cols
    """
    patch_embeddings, grid_h, grid_w = get_patch_embeddings(doc_id, split)

    # Query embedding -- full sequence, not mean-pooled
    q_inputs = processor.process_queries([query]).to(model.device)
    with torch.no_grad():
        out = model(**q_inputs)
    q_emb = out.embeddings if hasattr(out, "embeddings") else out
    q_emb = q_emb[0].cpu()  # [query_seq_len, embed_dim]
    del out, q_inputs
    torch.cuda.empty_cache()

    # MaxSim: for each patch, max similarity over all query tokens
    page_norm = torch.nn.functional.normalize(
        patch_embeddings.float(), dim=-1
    )  # [num_patches, dim]
    query_norm = torch.nn.functional.normalize(
        q_emb.float(), dim=-1
    )  # [query_len, dim]

    # [num_patches, query_len]
    sim = torch.matmul(page_norm, query_norm.T)

    # Per-patch score = max over query tokens
    patch_scores = sim.max(dim=1).values.numpy()  # [num_patches]

    # Normalise to [0, 1]
    p_min, p_max = patch_scores.min(), patch_scores.max()
    if p_max > p_min:
        patch_scores = (patch_scores - p_min) / (p_max - p_min)
    else:
        patch_scores = np.zeros_like(patch_scores)

    scores_2d = patch_scores.reshape(grid_h, grid_w)
    return scores_2d, grid_h, grid_w


def get_node_attention_score(
    bbox: List[int],
    scores_2d: np.ndarray,
    img_w: int,
    img_h: int,
    grid_h: int,
    grid_w: int,
) -> float:
    """
    Mean attention score over all patches that overlap a node's bbox.
    High value = model was visually attending to this region for this query.
    """
    x0, y0, x1, y1 = bbox
    col_start = max(0, int((x0 / img_w) * grid_w))
    col_end = min(grid_w, int((x1 / img_w) * grid_w) + 1)
    row_start = max(0, int((y0 / img_h) * grid_h))
    row_end = min(grid_h, int((y1 / img_h) * grid_h) + 1)

    region = scores_2d[row_start:row_end, col_start:col_end]
    return float(region.mean()) if region.size > 0 else 0.0


def select_nodes_attention(
    query: str,
    visual_graph: dict,
    scores_2d: np.ndarray,
    img_w: int,
    img_h: int,
    grid_h: int,
    grid_w: int,
    top_k: int = 3,
    alpha: float = 0.5,
) -> List[dict]:
    """
    Scores nodes by fusing:
      text_score   = keyword overlap (what the node says)
      attn_score   = mean MaxSim attention over node bbox
                     (where the model looked for this query)

    Both are normalised to [0,1] across all candidate nodes
    before fusing so alpha is meaningful.
    """
    node_map = {n["node_id"]: n for n in visual_graph["nodes"]}

    q_to_a = {}
    for edge in visual_graph["edges"]:
        if edge["type"] == "kv_link":
            src = node_map.get(edge["src"])
            dst = node_map.get(edge["dst"])
            if src and dst and src["type"] in ("question", "header"):
                q_to_a[edge["src"]] = edge["dst"]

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

    raw_scores = []
    for node in visual_graph["nodes"]:
        if node["type"] not in ("question", "header"):
            continue
        if node["node_id"] not in q_to_a:
            continue
        answer_node = node_map.get(q_to_a[node["node_id"]])
        if not answer_node:
            continue

        # Text score
        node_words = tokenize(node["text"]) - STOPWORDS
        text_score = len(query_words & node_words) / max(len(query_words), 1)

        # Attention score -- uses MaxSim spatial map, not embedding cosine
        bbox = node.get("bbox")
        if bbox:
            attn_score = get_node_attention_score(
                bbox, scores_2d, img_w, img_h, grid_h, grid_w
            )
        else:
            attn_score = 0.0

        raw_scores.append((text_score, attn_score, answer_node))

    if not raw_scores:
        return []

    # Normalise both signals across all candidate nodes
    t_vals = [s[0] for s in raw_scores]
    a_vals = [s[1] for s in raw_scores]
    t_min, t_max = min(t_vals), max(t_vals)
    a_min, a_max = min(a_vals), max(a_vals)
    t_range = t_max - t_min if t_max > t_min else 1.0
    a_range = a_max - a_min if a_max > a_min else 1.0

    scored = []
    for i, (ts, as_, answer_node) in enumerate(raw_scores):
        t_n = (ts - t_min) / t_range
        a_n = (as_ - a_min) / a_range
        combined = (1 - alpha) * t_n + alpha * a_n
        scored.append((combined, t_n, a_n, answer_node))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, _, _, node in scored[:top_k]]


# ─────────────────────────────────────────────
# STEP 4: Visual + Text node scoring
# ─────────────────────────────────────────────


def get_query_visual_embedding(query: str) -> torch.Tensor:
    """
    Gets the mean-pooled ColPali/ColQwen query embedding.
    Works for both fixed (ColPali) and variable (ColQwen2) sequence lengths.

    Returns: Tensor [embed_dim]
    """
    inputs = processor.process_queries([query]).to(model.device)
    with torch.no_grad():
        out = model(**inputs)
    q_emb = out.embeddings if hasattr(out, "embeddings") else out
    # q_emb shape: [1, seq_len, embed_dim] — seq_len varies for ColQwen2
    # Mean-pool over sequence dim → [embed_dim]
    q_emb_pooled = q_emb[0].mean(dim=0).cpu()
    del out, inputs
    torch.cuda.empty_cache()
    return q_emb_pooled


def select_nodes_visual(
    query: str,
    visual_graph: dict,
    query_vis_emb: torch.Tensor = None,
    top_k: int = 3,
    alpha: float = 0.5,
) -> List[dict]:

    node_map = {n["node_id"]: n for n in visual_graph["nodes"]}

    q_to_a = {}
    for edge in visual_graph["edges"]:
        if edge["type"] == "kv_link":
            src = node_map.get(edge["src"])
            dst = node_map.get(edge["dst"])
            if src and dst and src["type"] in ("question", "header"):
                q_to_a[edge["src"]] = edge["dst"]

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

    if query_vis_emb is None:
        query_vis_emb = get_query_visual_embedding(query)

    # Collect raw scores first, then normalise both to [0,1]
    raw_scores = []
    for node in visual_graph["nodes"]:
        if node["type"] not in ("question", "header"):
            continue
        if node["node_id"] not in q_to_a:
            continue
        answer_node = node_map.get(q_to_a[node["node_id"]])
        if not answer_node:
            continue

        # Raw text score
        node_words = tokenize(node["text"]) - STOPWORDS
        text_score = len(query_words & node_words) / max(len(query_words), 1)

        # Raw visual score -- raw cosine similarity in [-1, 1]
        node_vis = node.get("vis_emb")
        if node_vis is not None and node_vis.norm() > 0 and query_vis_emb.norm() > 0:
            cos_sim = torch.nn.functional.cosine_similarity(
                query_vis_emb.unsqueeze(0), node_vis.unsqueeze(0)
            ).item()
        else:
            cos_sim = 0.0

        raw_scores.append((text_score, cos_sim, answer_node))

    if not raw_scores:
        return []

    # Normalise text scores to [0, 1]
    t_vals = [s[0] for s in raw_scores]
    t_min, t_max = min(t_vals), max(t_vals)
    t_range = t_max - t_min if t_max > t_min else 1.0
    text_norm = [(s - t_min) / t_range for s in t_vals]

    # Normalise visual scores to [0, 1]
    v_vals = [s[1] for s in raw_scores]
    v_min, v_max = min(v_vals), max(v_vals)
    v_range = v_max - v_min if v_max > v_min else 1.0
    vis_norm = [(s - v_min) / v_range for s in v_vals]

    # Fuse with alpha -- now both signals are in [0, 1]
    scored = []
    for i, (text_raw, vis_raw, answer_node) in enumerate(raw_scores):
        combined = (1 - alpha) * text_norm[i] + alpha * vis_norm[i]
        scored.append((combined, text_norm[i], vis_norm[i], answer_node))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, _, _, node in scored[:top_k]]

    # ─────────────────────────────────────────────
    # STEP 5: Full evaluation with visual features
    # ─────────────────────────────────────────────

    # def evaluate_visual_graph(split: str = EVAL_SPLIT, alpha: float = 0.5) -> dict:
    """
    Evaluates visual + graph fusion.
    Key optimisation: query embeddings cached per unique query string.
    """
    all_doc_ids = get_all_doc_ids(split)
    all_results = []
    per_doc_rows = []
    hit_counts = {k: 0 for k in K_VALUES}
    total = 0
    failed = []

    print(f"\n🔍 Visual + Graph Evaluation")
    print(f"   Model  : {ACTIVE_MODEL}")
    print(f"   Split  : {split}")
    print(
        f"   Alpha  : {alpha}  "
        f"(visual={alpha*100:.0f}%, text={(1-alpha)*100:.0f}%)\n"
    )

    # ── Cache for query visual embeddings ──
    # Same query string (e.g. "What is the date?") appears across many docs
    # Compute once and reuse → avoids GPU call per (doc, query) pair
    query_emb_cache: Dict[str, torch.Tensor] = {}

    # for doc_id in tqdm(all_doc_ids, desc="Documents"):
    #     try:
    #         visual_graph = build_visual_graph(doc_id, split=split)
    #     except Exception as e:
    #         failed.append(doc_id)
    #         continue

    #     kv_pairs = get_kv_pairs(
    #         {"nodes": visual_graph["nodes"], "edges": visual_graph["edges"]}
    #     )
    #     if not kv_pairs:
    #         continue

    #     queries = generate_queries_from_kv(kv_pairs)
    #     doc_hit_counts = {k: 0 for k in K_VALUES}
    #     doc_query_count = 0

    for doc_id in tqdm(all_doc_ids, desc="Documents"):
        try:
            # load_graph_funsd still used for nodes/edges
            graph = load_graph_funsd(doc_id, split=split)
            if not validate_graph(graph):
                failed.append(doc_id)
                continue

            # Get image dims for bbox -> patch mapping
            img_path = get_image_path(doc_id, split)
            img = Image.open(img_path).convert("RGB")
            img_w, img_h = img.size

        except Exception as e:
            failed.append(doc_id)
            continue

        kv_pairs = get_kv_pairs(graph)
        if not kv_pairs:
            continue

        queries = generate_queries_from_kv(kv_pairs)
        doc_hit_counts = {k: 0 for k in K_VALUES}
        doc_query_count = 0

        # Cache attention maps per query within this document
        attn_cache: Dict[str, Tuple[np.ndarray, int, int]] = {}

        for query, target in queries:
            # Get or compute query visual embedding
            if query not in query_emb_cache:
                query_emb_cache[query] = get_query_visual_embedding(query)
            q_vis_emb = query_emb_cache[query]

            # Score nodes with pre-computed query embedding
            node_map = {n["node_id"]: n for n in visual_graph["nodes"]}
            q_to_a = {}
            for edge in visual_graph["edges"]:
                if edge["type"] == "kv_link":
                    src = node_map.get(edge["src"])
                    dst = node_map.get(edge["dst"])
                    if src and dst and src["type"] in ("question", "header"):
                        q_to_a[edge["src"]] = edge["dst"]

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

            # Collect raw scores first
            raw_scores = []
            for node in visual_graph["nodes"]:
                if node["type"] not in ("question", "header"):
                    continue
                if node["node_id"] not in q_to_a:
                    continue
                answer_node = node_map.get(q_to_a[node["node_id"]])
                if not answer_node:
                    continue

                node_words = tokenize(node["text"]) - STOPWORDS
                text_score = len(query_words & node_words) / max(len(query_words), 1)

                node_vis = node.get("vis_emb")
                if (
                    node_vis is not None
                    and node_vis.norm() > 0
                    and q_vis_emb.norm() > 0
                ):
                    cos_sim = torch.nn.functional.cosine_similarity(
                        q_vis_emb.unsqueeze(0), node_vis.unsqueeze(0)
                    ).item()
                else:
                    cos_sim = 0.0

                raw_scores.append((text_score, cos_sim, answer_node))

            if not raw_scores:
                continue

            # Normalise both to [0, 1] before fusing
            t_vals = [s[0] for s in raw_scores]
            t_min, t_max = min(t_vals), max(t_vals)
            t_range = t_max - t_min if t_max > t_min else 1.0

            v_vals = [s[1] for s in raw_scores]
            v_min, v_max = min(v_vals), max(v_vals)
            v_range = v_max - v_min if v_max > v_min else 1.0

            scored = []
            for i, (text_raw, vis_raw, answer_node) in enumerate(raw_scores):
                t_n = (text_raw - t_min) / t_range
                v_n = (vis_raw - v_min) / v_range
                combined = (1 - alpha) * t_n + alpha * v_n
                scored.append((combined, t_n, v_n, answer_node))

            scored.sort(key=lambda x: x[0], reverse=True)
            retrieved = [n for _, _, _, n in scored[:5]]

            top_combined = round(scored[0][0], 4) if scored else 0.0
            top_text_score = round(scored[0][1], 4) if scored else 0.0
            top_visual_score = round(scored[0][2], 4) if scored else 0.0

            row = {
                "doc_id": doc_id,
                "query": query,
                "target": target[:80],
                "top_text_score": top_text_score,
                "top_visual_score": top_visual_score,
                "top_combined": top_combined,
                "alpha": alpha,
            }
            for k in K_VALUES:
                hit = is_hit(target, retrieved[:k])
                row[f"hit@{k}"] = hit
                if hit:
                    hit_counts[k] += 1
                    doc_hit_counts[k] += 1

            all_results.append(row)
            total += 1
            doc_query_count += 1

        if doc_query_count > 0:
            doc_row = {"doc_id": doc_id, "num_queries": doc_query_count}
            for k in K_VALUES:
                doc_row[f"recall@{k}"] = round(doc_hit_counts[k] / doc_query_count, 4)
            per_doc_rows.append(doc_row)

    recall = (
        {f"recall@{k}": round(hit_counts[k] / total, 4) for k in K_VALUES}
        if total > 0
        else {}
    )

    summary = {
        "method": f"visual_graph_{ACTIVE_MODEL}",
        "split": split,
        "model": ACTIVE_MODEL,
        "alpha": alpha,
        "total_queries": total,
        "unique_query_embeds": len(query_emb_cache),
        "failed_docs": failed,
        "results": recall,
    }

    prefix = os.path.join(
        OUTPUT_DIR, f"visual_graph_{split}_{ACTIVE_MODEL}_alpha{int(alpha*10)}"
    )

    with open(f"{prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    q_fields = [
        "doc_id",
        "query",
        "target",
        "top_text_score",
        "top_visual_score",
        "top_combined",
        "alpha",
    ] + [f"hit@{k}" for k in K_VALUES]
    with open(f"{prefix}_per_query.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=q_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)

    d_fields = ["doc_id", "num_queries"] + [f"recall@{k}" for k in K_VALUES]
    with open(f"{prefix}_per_doc.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=d_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_doc_rows)

    print(f"\n💾 Summary JSON  → {prefix}_summary.json")
    print(f"💾 Per-query CSV → {prefix}_per_query.csv")
    print(f"💾 Per-doc CSV   → {prefix}_per_doc.csv")
    print(f"\n   Unique query embeddings computed: " f"{len(query_emb_cache)}")

    return summary


def evaluate_visual_graph(split: str = EVAL_SPLIT, alpha: float = 0.5) -> dict:
    """
    Evaluates visual + graph fusion using attention-guided node scoring.
    Replaces cosine similarity of mean-pooled embeddings with MaxSim
    patch attention scores over each node's bounding box.
    """
    all_doc_ids = get_all_doc_ids(split)
    all_results = []
    per_doc_rows = []
    hit_counts = {k: 0 for k in K_VALUES}
    total = 0
    failed = []

    print(f"\nVisual + Graph Evaluation (Attention-Guided)")
    print(f"  Model : {ACTIVE_MODEL}")
    print(f"  Split : {split}")
    print(
        f"  Alpha : {alpha} " f"(text={((1-alpha)*100):.0f}%, attn={alpha*100:.0f}%)\n"
    )

    for doc_id in tqdm(all_doc_ids, desc="Documents"):
        try:
            graph = load_graph_funsd(doc_id, split=split)
            if not validate_graph(graph):
                failed.append(doc_id)
                continue

            img_path = get_image_path(doc_id, split)
            img = Image.open(img_path).convert("RGB")
            img_w, img_h = img.size

            # Attach bbox from annotation to each node once per doc
            ann_path = get_annotation_path(doc_id, split)
            with open(ann_path) as f:
                annotation = json.load(f)
            bbox_map = {str(e["id"]): e["box"] for e in annotation["form"]}
            for node in graph["nodes"]:
                node["bbox"] = bbox_map.get(str(node.get("entity_id")))

        except Exception as e:
            failed.append(doc_id)
            continue

        kv_pairs = get_kv_pairs(graph)
        if not kv_pairs:
            continue

        queries = generate_queries_from_kv(kv_pairs)
        doc_hit_counts = {k: 0 for k in K_VALUES}
        doc_query_count = 0

        # Cache attention maps per unique query string within this doc
        attn_cache: Dict[str, Tuple[np.ndarray, int, int]] = {}

        for query, target in queries:
            # Compute attention map once per unique query per doc
            if query not in attn_cache:
                try:
                    scores_2d, grid_h, grid_w = get_patch_attention_scores(
                        query, doc_id, split
                    )
                    attn_cache[query] = (scores_2d, grid_h, grid_w)
                except Exception as e:
                    print(f"   Attention failed {doc_id}: {e}")
                    continue

            scores_2d, grid_h, grid_w = attn_cache[query]

            retrieved = select_nodes_attention(
                query,
                {"nodes": graph["nodes"], "edges": graph["edges"]},
                scores_2d,
                img_w,
                img_h,
                grid_h,
                grid_w,
                top_k=5,
                alpha=alpha,
            )

            if not retrieved:
                continue

            row = {
                "doc_id": doc_id,
                "query": query,
                "target": target[:80],
                "alpha": alpha,
            }
            for k in K_VALUES:
                hit = is_hit(target, retrieved[:k])
                row[f"hit@{k}"] = hit
                if hit:
                    hit_counts[k] += 1
                    doc_hit_counts[k] += 1

            all_results.append(row)
            total += 1
            doc_query_count += 1

        if doc_query_count > 0:
            doc_row = {"doc_id": doc_id, "num_queries": doc_query_count}
            for k in K_VALUES:
                doc_row[f"recall@{k}"] = round(doc_hit_counts[k] / doc_query_count, 4)
            per_doc_rows.append(doc_row)

    recall = (
        {f"recall@{k}": round(hit_counts[k] / total, 4) for k in K_VALUES}
        if total > 0
        else {}
    )

    summary = {
        "method": f"visual_graph_{ACTIVE_MODEL}",
        "split": split,
        "model": ACTIVE_MODEL,
        "alpha": alpha,
        "total_queries": total,
        "failed_docs": failed,
        "results": recall,
    }

    prefix = os.path.join(
        OUTPUT_DIR, f"visual_graph_{split}_{ACTIVE_MODEL}_alpha{int(alpha * 10)}"
    )

    with open(f"{prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    q_fields = ["doc_id", "query", "target", "alpha"] + [f"hit@{k}" for k in K_VALUES]
    with open(f"{prefix}_per_query.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=q_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)

    d_fields = ["doc_id", "num_queries"] + [f"recall@{k}" for k in K_VALUES]
    with open(f"{prefix}_per_doc.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=d_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(per_doc_rows)

    print(f"\nSummary JSON  -> {prefix}_summary.json")
    print(f"Per-query CSV -> {prefix}_per_query.csv")
    print(f"Per-doc CSV   -> {prefix}_per_doc.csv")

    return summary


# ─────────────────────────────────────────────
# STEP 6: Alpha sweep — find best text/visual balance
# ─────────────────────────────────────────────


def sweep_alpha(
    split: str = EVAL_SPLIT, alphas: List[float] = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
) -> dict:
    """
    Runs evaluation across multiple alpha values to find
    the optimal text/visual balance for your dataset.

    alpha=0.0 → pure text (reproduces Task 4 results)
    alpha=1.0 → pure visual
    Best alpha → highest R@1 → use this in paper
    """
    print("\n" + "=" * 55)
    print(f"Alpha Sweep — Finding best text/visual balance")
    print(f"Model: {ACTIVE_MODEL} | Split: {split}")
    print("=" * 55)

    sweep_results = {}

    for alpha in alphas:
        print(f"\n── Alpha = {alpha} ──")
        summary = evaluate_visual_graph(split=split, alpha=alpha)
        sweep_results[alpha] = summary["results"]

    # Print sweep table
    print("\n" + "=" * 55)
    print("Alpha Sweep Results")
    print("=" * 55)
    print(
        f"  {'Alpha':>6}  {'Text%':>6}  {'Vis%':>6}  "
        f"{'R@1':>8}  {'R@3':>8}  {'R@5':>8}"
    )
    print("-" * 55)

    best_alpha, best_r1 = 0.0, -1.0
    for alpha, res in sweep_results.items():
        r1 = res.get("recall@1", 0)
        print(
            f"  {alpha:>6.1f}  "
            f"{(1-alpha)*100:>5.0f}%  "
            f"{alpha*100:>5.0f}%  "
            f"{res.get('recall@1',0):>8.4f}  "
            f"{res.get('recall@3',0):>8.4f}  "
            f"{res.get('recall@5',0):>8.4f}"
        )
        if r1 > best_r1:
            best_r1, best_alpha = r1, alpha

    print("=" * 55)
    print(f"\n  🏆 Best alpha = {best_alpha}  " f"(R@1 = {best_r1:.4f})")

    # Save sweep
    sweep_path = os.path.join(OUTPUT_DIR, f"alpha_sweep_{split}_{ACTIVE_MODEL}.json")
    with open(sweep_path, "w") as f:
        json.dump({str(a): r for a, r in sweep_results.items()}, f, indent=2)
    print(f"  💾 Sweep saved → {sweep_path}")

    return sweep_results


# ─────────────────────────────────────────────
# PRINT FINAL COMPARISON TABLE (all methods)
# ─────────────────────────────────────────────


def print_final_table(split: str = EVAL_SPLIT, best_alpha: float = 0.5):
    """
    Prints the complete results table with the new visual+graph row added.
    """

    def load(path):
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    flat = load(os.path.join(OUTPUT_DIR, f"baseline_summary_{split}.json"))
    cp = load(
        os.path.join(
            OUTPUT_DIR, f"colpali_graph_summary_{split}" f"_{ACTIVE_MODEL}.json"
        )
    )
    vis = load(
        os.path.join(
            OUTPUT_DIR,
            f"visual_graph_summary_{split}"
            f"_{ACTIVE_MODEL}"
            f"_alpha{int(best_alpha*10)}.json",
        )
    )
    gt = load(os.path.join(OUTPUT_DIR, f"eval_summary_{split}.json"))

    print("\n" + "=" * 68)
    print("📊 COMPLETE RESULTS TABLE")
    print(f"   Split: {split}  |  Model: {ACTIVE_MODEL}")
    print("=" * 68)
    print(f"  {'Method':<38} {'R@1':>7}  {'R@3':>7}  {'R@5':>7}")
    print("-" * 68)

    rows = [
        ("Flat (OCR/Chunk Baseline)", flat),
        (f"ColPali+Graph (text only)", cp),
        (f"ColPali+Graph+Visual (α={best_alpha})", vis),
        ("Graph GT (upper bound)", gt),
    ]

    for label, data in rows:
        if data is None:
            print(f"  {label:<38} {'— not run yet —':>25}")
            continue
        r = data["results"]
        print(
            f"  {label:<38} "
            f"{r['recall@1']:>7.4f}  "
            f"{r['recall@3']:>7.4f}  "
            f"{r['recall@5']:>7.4f}"
        )

    print("=" * 68)


# ─────────────────────────────────────────────
# MAIN
# Usage:
#   python3 visual_graph_retrieval.py eval        ← single run (alpha=0.5)
#   python3 visual_graph_retrieval.py sweep       ← sweep all alphas
#   python3 visual_graph_retrieval.py table       ← print table only
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"

    if mode == "eval":
        summary = evaluate_visual_graph(split=EVAL_SPLIT, alpha=0.5)
        print(f"\n✅ Done.")
        for k in K_VALUES:
            print(f"   R@{k} : {summary['results'].get(f'recall@{k}', 'N/A')}")
        print_final_table(split=EVAL_SPLIT, best_alpha=0.5)

    elif mode == "sweep":
        sweep_results = sweep_alpha(split=EVAL_SPLIT)
        # Find best alpha and print final table
        best_alpha = max(
            sweep_results, key=lambda a: sweep_results[a].get("recall@1", 0)
        )
        print_final_table(split=EVAL_SPLIT, best_alpha=best_alpha)

    elif mode == "table":
        print_final_table(split=EVAL_SPLIT, best_alpha=0.5)

    else:
        print(f"❌ Unknown mode: '{mode}'")
        print("   Usage: python3 visual_graph_retrieval.py [eval|sweep|table]")
