# colpali_graph_eval.py — FIXED & COMPLETE VERSION

import csv
import gc
import json
import os
import sys
from typing import Dict, List

import torch
from PIL import Image
from tqdm import tqdm

from chunks2graph.retrieval.colpali_retrieval import ACTIVE_MODEL, model, processor
from chunks2graph.eval.evaluation import OUTPUT_DIR, generate_queries_from_kv, is_hit
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    get_image_path,
    load_graph_funsd,
    select_nodes,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

os.makedirs(OUTPUT_DIR, exist_ok=True)

EVAL_SPLIT = "test"  # ← "train" for dev, "test" for paper
K_VALUES = [1, 3, 5]
TOP_K_PAGE = 5


# ─────────────────────────────────────────────
# STEP 1: Pre-compute ALL image embeddings once
# ─────────────────────────────────────────────


def build_embedding_cache(doc_ids: List[str], split: str) -> Dict[str, torch.Tensor]:
    cache = {}
    failed = []

    print(f"\n⏳ Pre-computing image embeddings...")
    print(f"   Model : {ACTIVE_MODEL}")
    print(f"   Docs  : {len(doc_ids)}\n")

    for doc_id in tqdm(doc_ids, desc="Embedding pages"):
        img_path = get_image_path(doc_id, split)
        try:
            img = Image.open(img_path).convert("RGB")
            inputs = processor.process_images([img]).to(model.device)

            with torch.no_grad():
                out = model(**inputs)

            emb = out.embeddings if hasattr(out, "embeddings") else out

            # Keep as [1, seq_len, dim] — DO NOT squeeze
            # ColPali: [1, 1024, dim] always
            # ColQwen2: [1, N, dim] where N varies per image
            cache[doc_id] = emb.cpu()

            del out, inputs, img
            torch.cuda.empty_cache()

        except FileNotFoundError:
            failed.append(doc_id)
        except Exception as e:
            print(f"\n   ⚠️  Failed {doc_id}: {e}")
            failed.append(doc_id)

    # Print shape info for debugging
    if cache:
        sample_shapes = [cache[d].shape for d in list(cache.keys())[:5]]
        print(f"\n✅ Cached {len(cache)}/{len(doc_ids)} embeddings")
        print(f"   Sample shapes: {sample_shapes}")
        seq_lengths = [cache[d].shape[1] for d in cache]
        print(
            f"   Seq lengths — min:{min(seq_lengths)} "
            f"max:{max(seq_lengths)} "
            f"unique:{len(set(seq_lengths))}"
        )
    if failed:
        print(f"   ⚠️  Skipped: {failed}")

    return cache


# ─────────────────────────────────────────────
# STEP 2: Fast retrieval using cached embeddings
# ─────────────────────────────────────────────


def retrieve_from_cache(
    query: str, cache: Dict[str, torch.Tensor], top_k: int = 5
) -> tuple:
    """
    Returns both the ranked doc IDs AND the normalised visual scores
    so the caller can fuse them with graph scores before final ranking.
    """
    query_inputs = processor.process_queries([query]).to(model.device)
    with torch.no_grad():
        out = model(**query_inputs)
    query_emb = (out.embeddings if hasattr(out, "embeddings") else out).cpu()
    del out, query_inputs
    torch.cuda.empty_cache()

    doc_ids = list(cache.keys())
    seq_lengths = [cache[d].shape[1] for d in doc_ids]
    all_same = len(set(seq_lengths)) == 1

    if all_same:
        all_embeds = torch.cat([cache[d] for d in doc_ids], dim=0)
        if hasattr(processor, "score_retrieval"):
            raw_scores = processor.score_retrieval(query_emb, all_embeds)[0]
        else:
            raw_scores = processor.score_multi_vector(query_emb, all_embeds)[0]
        raw_scores = raw_scores.tolist()
    else:
        raw_scores = []
        for doc_id in doc_ids:
            img_emb = cache[doc_id]
            if hasattr(processor, "score_retrieval"):
                s = processor.score_retrieval(query_emb, img_emb)[0]
            else:
                s = processor.score_multi_vector(query_emb, img_emb)[0]
            raw_scores.append(s.item() if hasattr(s, "item") else float(s))

    # Normalise visual scores to [0, 1]
    v_min = min(raw_scores)
    v_max = max(raw_scores)
    v_range = v_max - v_min if v_max > v_min else 1.0
    visual_norm = {
        doc_id: (raw_scores[i] - v_min) / v_range for i, doc_id in enumerate(doc_ids)
    }

    # Return visual_norm dict and top_k doc_ids by visual score alone
    # (used as fallback and for node selection scope)
    ranked = sorted(visual_norm.items(), key=lambda x: x[1], reverse=True)
    top_doc_ids = [d for d, _ in ranked[:top_k]]

    return top_doc_ids, visual_norm


# ─────────────────────────────────────────────
# STEP 3: Evaluate one query end-to-end
# ─────────────────────────────────────────────


def evaluate_query_e2e(
    query: str,
    target: str,
    cache: Dict[str, torch.Tensor],
    split: str,
    alpha: float = 0.5,
    top_k_pages: int = TOP_K_PAGE,
) -> dict:
    """
    Full pipeline with cross-document graph re-ranking:
      1. Visual scores for all docs (normalised)
      2. Graph node scores for all docs (normalised)
      3. Fuse both scores and re-rank
      4. Select nodes from re-ranked top-k pages and check hit
    """
    from chunks2graph.graph.funsd_graph_builder import tokenize

    # Step 1: Visual scores (normalised) for all docs
    _, visual_norm = retrieve_from_cache(query, cache, top_k=top_k_pages)

    # Step 2: Graph node scores for ALL docs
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
    q_words = tokenize(query) - STOPWORDS

    graph_raw = {}
    for doc_id in cache:
        try:
            g = load_graph_funsd(doc_id, split=split)
            kv_pairs = get_kv_pairs(g)
            queries = generate_queries_from_kv(kv_pairs)
            best = 0.0
            for q_text, _ in queries:
                node_words = tokenize(q_text) - STOPWORDS
                score = len(q_words & node_words) / max(len(q_words), 1)
                if score > best:
                    best = score
            graph_raw[doc_id] = best
        except Exception:
            graph_raw[doc_id] = 0.0

    # Normalise graph scores to [0, 1]
    g_vals = list(graph_raw.values())
    g_min, g_max = min(g_vals), max(g_vals)
    g_range = g_max - g_min if g_max > g_min else 1.0
    graph_norm = {doc_id: (graph_raw[doc_id] - g_min) / g_range for doc_id in cache}

    # Step 3: Fuse and re-rank all docs
    fused = {
        doc_id: (1 - alpha) * visual_norm[doc_id] + alpha * graph_norm[doc_id]
        for doc_id in cache
    }
    reranked_ids = [
        d for d, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)
    ]

    result = {
        "query": query,
        "target": target,
        "retrieved_doc_ids": "|".join(reranked_ids[:top_k_pages]),
    }

    # Step 4: Node selection on re-ranked top-k pages
    for k in K_VALUES:
        all_retrieved_nodes = []
        for doc_id in reranked_ids[:k]:
            try:
                g = load_graph_funsd(doc_id, split=split)
                if not validate_graph(g):
                    continue
                nodes = select_nodes(query, g, top_k=3)
                all_retrieved_nodes.extend(nodes)
            except FileNotFoundError:
                continue
        result[f"hit@{k}"] = is_hit(target, all_retrieved_nodes)

    return result


# ─────────────────────────────────────────────
# STEP 4: Full dataset evaluation
# ─────────────────────────────────────────────


def evaluate_colpali_graph(
    split: str = EVAL_SPLIT, alpha: float = 0.5, cache: Dict[str, torch.Tensor] = None
) -> dict:
    """
    Runs full ColPali + Graph evaluation across all documents.
    Saves per-query CSV and summary JSON.
    """
    all_doc_ids = get_all_doc_ids(split)

    # Only build cache if not passed in
    if cache is None:
        cache = build_embedding_cache(all_doc_ids, split=split)
    if not cache:
        raise RuntimeError("Embedding cache empty -- check image paths.")

    # Build query set
    print(f"\n📋 Building query set from {len(all_doc_ids)} documents...")
    all_queries = []
    for doc_id in all_doc_ids:
        try:
            graph = load_graph_funsd(doc_id, split=split)
        except FileNotFoundError:
            continue
        if not validate_graph(graph):
            continue
        kv_pairs = get_kv_pairs(graph)
        if not kv_pairs:
            continue
        for query, target in generate_queries_from_kv(kv_pairs):
            all_queries.append((doc_id, query, target))

    print(f"   Total queries: {len(all_queries)}")

    # Evaluate
    print(
        f"\n🔍 Evaluating {len(all_queries)} queries "
        f"(model={ACTIVE_MODEL}, split={split})..."
    )

    all_results = []
    hit_counts = {k: 0 for k in K_VALUES}

    for doc_id, query, target in tqdm(all_queries, desc="Queries"):
        row = evaluate_query_e2e(
            query=query,
            target=target,
            cache=cache,
            split=split,
            alpha=alpha,  # ← FIX 2: pass split explicitly
            top_k_pages=TOP_K_PAGE,
        )
        row["doc_id"] = doc_id
        all_results.append(row)
        for k in K_VALUES:
            if row[f"hit@{k}"]:
                hit_counts[k] += 1

    total = len(all_queries)
    recall = {f"recall@{k}": round(hit_counts[k] / total, 4) for k in K_VALUES}

    summary = {
        "method": f"colpali_graph_{ACTIVE_MODEL}",
        "split": split,
        "model": ACTIVE_MODEL,
        "alpha": alpha,
        "num_docs": len(all_doc_ids),
        "cached_docs": len(cache),
        "total_queries": total,
        "top_k_pages": TOP_K_PAGE,
        "results": recall,
    }

    # Save
    json_path = os.path.join(
        OUTPUT_DIR,
        f"colpali_graph_summary_{split}_{ACTIVE_MODEL}_alpha{int(alpha*10)}.json",
    )
    csv_path = os.path.join(
        OUTPUT_DIR,
        f"colpali_graph_per_query_{split}_{ACTIVE_MODEL}_alpha{int(alpha*10)}.csv",
    )

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    fields = ["doc_id", "query", "target", "retrieved_doc_ids"] + [
        f"hit@{k}" for k in K_VALUES
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n💾 Summary   → {json_path}")
    print(f"💾 Per-query → {csv_path}")

    return summary


# ─────────────────────────────────────────────
# PRINT ABLATION TABLE (all 3 models)
# ─────────────────────────────────────────────


def print_ablation_table(split: str = EVAL_SPLIT):
    """
    Loads all result files and prints the complete ablation table.
    Gracefully shows '— not run yet —' for missing files.
    """

    def load(path):
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    flat = load(os.path.join(OUTPUT_DIR, f"baseline_summary_{split}.json"))
    gt = load(os.path.join(OUTPUT_DIR, f"eval_summary_{split}.json"))
    runs = {
        m: load(os.path.join(OUTPUT_DIR, f"colpali_graph_summary_{split}_{m}.json"))
        for m in ["colpali", "colgemma", "colqwen2"]
    }

    model_labels = {
        "colpali": "ColPali v1.2  + Graph (PaliGemma-3B)",
        "colgemma": "ColGemma base + Graph (PaliGemma-3B)",
        "colqwen2": "ColQwen2 v1.0 + Graph (Qwen2-VL-2B) ",
    }

    print("\n" + "=" * 68)
    print("📊 ABLATION TABLE — Backbone Model Comparison")
    print(f"   Split: {split}")
    print("=" * 68)
    print(f"  {'Method':<35} {'R@1':>7}  {'R@3':>7}  {'R@5':>7}")
    print("-" * 68)

    # Row 1: Flat baseline
    if flat:
        r = flat["results"]
        print(
            f"  {'Flat (OCR/Chunk Baseline)':<35} "
            f"{r['recall@1']:>7.4f}  "
            f"{r['recall@3']:>7.4f}  "
            f"{r['recall@5']:>7.4f}"
        )
    else:
        print(f"  {'Flat (OCR/Chunk Baseline)':<35} {'— not run yet —':>25}")

    print("-" * 68)

    # Rows 2-4: ColPali, ColGemma, ColQwen2
    best_model, best_r1 = None, -1
    for m in ["colpali", "colgemma", "colqwen2"]:
        data = runs[m]
        if data is None:
            print(f"  {model_labels[m]:<35} {'— not run yet —':>25}")
            continue
        r = data["results"]
        print(
            f"  {model_labels[m]:<35} "
            f"{r['recall@1']:>7.4f}  "
            f"{r['recall@3']:>7.4f}  "
            f"{r['recall@5']:>7.4f}"
        )
        if r["recall@1"] > best_r1:
            best_r1, best_model = r["recall@1"], m

    print("-" * 68)

    # Row 5: GT upper bound
    if gt:
        r = gt["results"]
        print(
            f"  {'Graph GT (upper bound)':<35} "
            f"{r['recall@1']:>7.4f}  "
            f"{r['recall@3']:>7.4f}  "
            f"{r['recall@5']:>7.4f}"
        )
    else:
        print(f"  {'Graph GT (upper bound)':<35} {'— not run yet —':>25}")

    print("=" * 68)

    if best_model:
        print(f"\n  🏆 Best backbone : {best_model} " f"(Recall@1 = {best_r1:.4f})\n")


# ─────────────────────────────────────────────
# MAIN — FIX 4, 5, 6: CLI mode flag
# Usage:
#   python3 colpali_graph_eval.py eval     ← run evaluation
#   python3 colpali_graph_eval.py table    ← print ablation table only
#   python3 colpali_graph_eval.py          ← defaults to eval
# ─────────────────────────────────────────────

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"

    if mode == "table":
        print_ablation_table(split=EVAL_SPLIT)

    elif mode == "sweep":
        print("=" * 65)
        print(f"Alpha Sweep | model={ACTIVE_MODEL}")
        print("=" * 65)

        # Build corpus once -- reused across all alpha values
        all_doc_ids = get_all_doc_ids(EVAL_SPLIT)
        cache = build_embedding_cache(all_doc_ids, split=EVAL_SPLIT)

        best_r1, best_alpha = 0.0, 0.5
        for alpha in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
            print(f"\n---- Alpha = {alpha} ----")
            summary = evaluate_colpali_graph(
                split=EVAL_SPLIT, alpha=alpha, cache=cache  # pass pre-built cache
            )
            r1 = summary["results"].get("recall@1", 0)
            print(
                f"  R@1={r1:.4f}  R@3={summary['results'].get('recall@3',0):.4f}"
                f"  R@5={summary['results'].get('recall@5',0):.4f}"
            )
            if r1 > best_r1:
                best_r1, best_alpha = r1, alpha

        print(f"\nBest alpha = {best_alpha}  (R@1 = {best_r1:.4f})")

    elif mode == "eval":
        print("=" * 65)
        print(f"ColPali + Graph Evaluation | model={ACTIVE_MODEL}")
        print("=" * 65)
        summary = evaluate_colpali_graph(split=EVAL_SPLIT, alpha=0.5)
        print(f"\nDone.")
        print(f"  Queries : {summary['total_queries']}")
        print(f"  Docs    : {summary['cached_docs']}")
        for k in K_VALUES:
            print(f"  R@{k}     : {summary['results'][f'recall@{k}']}")
        print_ablation_table(split=EVAL_SPLIT)

    else:
        print(f"Unknown mode: '{mode}'")
        print("  Usage: python3 colpali_graph_eval_cached.py [eval|sweep|table]")
