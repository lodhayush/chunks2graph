# colpali_graph_eval.py
# Generates the 3rd row of the results table:
# ColPali (page retrieval) + Graph (evidence retrieval)

import csv
import json
import os
from typing import List

import torch
from tqdm import tqdm

from chunks2graph.retrieval.colpali_retrieval import model, processor, retrieve_pages
from chunks2graph.retrieval.colpali_pure_visual_eval import maxsim_score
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


# ─────────────────────────────────────────────
# CORE: evaluate one query end-to-end
# ─────────────────────────────────────────────


def evaluate_query_e2e(
    query: str,
    target: str,
    all_doc_ids: List[str],
    corpus: dict,  # NEW -- pre-built {doc_id: page_emb} passed in
    alpha: float = 0.5,  # NEW -- fusion weight
    top_k_pages: int = 5,
) -> dict:
    """
    Full pipeline for one query with cross-document graph re-ranking:
      1. Compute normalised visual score for every doc in corpus
      2. Compute normalised graph node score for every doc in corpus
      3. Fuse scores and re-rank all docs
      4. For top-k re-ranked pages, run select_nodes and check hit
    """
    # Step 1: Visual scores for ALL docs
    q_inputs = processor.process_queries([query]).to(model.device)
    with torch.no_grad():
        out = model(**q_inputs)
    q_emb = out.embeddings if hasattr(out, "embeddings") else out
    q_emb = q_emb[0].cpu()
    del out, q_inputs
    torch.cuda.empty_cache()

    visual_scores = {
        doc_id: maxsim_score(page_emb, q_emb) for doc_id, page_emb in corpus.items()
    }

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

    from chunks2graph.graph.funsd_graph_builder import tokenize

    q_words = tokenize(query) - STOPWORDS

    graph_scores = {}
    for doc_id in corpus:
        try:
            g = load_graph_funsd(doc_id, split=EVAL_SPLIT)
            kv_pairs = get_kv_pairs(g)
            queries = generate_queries_from_kv(kv_pairs)
            best = 0.0
            for q_text, _ in queries:
                node_words = tokenize(q_text) - STOPWORDS
                score = len(q_words & node_words) / max(len(q_words), 1)
                if score > best:
                    best = score
            graph_scores[doc_id] = best
        except Exception:
            graph_scores[doc_id] = 0.0

    # Step 3: Normalise both to [0, 1] then fuse
    v_vals = list(visual_scores.values())
    v_min, v_max = min(v_vals), max(v_vals)
    v_range = v_max - v_min if v_max > v_min else 1.0

    g_vals = list(graph_scores.values())
    g_min, g_max = min(g_vals), max(g_vals)
    g_range = g_max - g_min if g_max > g_min else 1.0

    fused_scores = {
        doc_id: (1 - alpha) * (visual_scores[doc_id] - v_min) / v_range
        + alpha * (graph_scores[doc_id] - g_min) / g_range
        for doc_id in corpus
    }

    # Re-ranked doc list by fused score
    reranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    retrieved_doc_ids = [doc_id for doc_id, _ in reranked]

    result = {
        "query": query,
        "target": target,
        "retrieved_doc_ids": retrieved_doc_ids[:top_k_pages],
    }

    # Step 4: Node selection on re-ranked top-k pages
    for k in K_VALUES:
        all_retrieved_nodes = []
        for doc_id in retrieved_doc_ids[:k]:
            try:
                g = load_graph_funsd(doc_id, split=EVAL_SPLIT)
                if not validate_graph(g):
                    continue
                nodes = select_nodes(query, g, top_k=3)
                all_retrieved_nodes.extend(nodes)
            except FileNotFoundError:
                continue
        result[f"hit@{k}"] = is_hit(target, all_retrieved_nodes)

    return result


# ─────────────────────────────────────────────
# FULL DATASET EVALUATION
# ─────────────────────────────────────────────


def evaluate_colpali_graph(split: str = EVAL_SPLIT, alpha: float = 0.5) -> dict:
    """
    Runs ColPali + Graph evaluation with cross-document re-ranking.
    Builds corpus once, passes it to every query -- no redundant embedding.
    """
    import torch

    from chunks2graph.retrieval.colpali_retrieval import model, processor

    all_doc_ids = get_all_doc_ids(split)
    all_results = []
    total_queries = 0
    hit_counts = {k: 0 for k in K_VALUES}

    print(f"\nColPali + Graph Evaluation (Cross-Doc Re-ranking)")
    print(f"  Split : {split}")
    print(f"  Docs  : {len(all_doc_ids)}")
    print(
        f"  Alpha : {alpha} "
        f"(visual={((1-alpha)*100):.0f}%, graph={alpha*100:.0f}%)\n"
    )

    # Build full corpus once -- reused for every query
    print("Building corpus embeddings...")
    corpus = {}
    for doc_id in tqdm(all_doc_ids, desc="Embedding pages"):
        cache_path = os.path.join(OUTPUT_DIR, "page_cache", f"{doc_id}.pt")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)

        if os.path.exists(cache_path):
            corpus[doc_id] = torch.load(cache_path, map_location="cpu")
            continue
        try:
            img_path = get_image_path(doc_id, split)
            from PIL import Image

            img = Image.open(img_path).convert("RGB")
            img_inputs = processor.process_images([img]).to(model.device)
            with torch.no_grad():
                out = model(**img_inputs)
            emb = out.embeddings if hasattr(out, "embeddings") else out
            emb = emb[0].cpu()
            torch.save(emb, cache_path)
            corpus[doc_id] = emb
            del out, img_inputs
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"   Failed to embed {doc_id}: {e}")

    print(f"Corpus: {len(corpus)} pages ready\n")

    # Evaluate
    for doc_id in tqdm(all_doc_ids, desc="Documents"):
        try:
            graph = load_graph_funsd(doc_id, split=split)
        except FileNotFoundError:
            continue
        if not validate_graph(graph):
            continue

        kv_pairs = get_kv_pairs(graph)
        if not kv_pairs:
            continue

        queries = generate_queries_from_kv(kv_pairs)

        for query, target in queries:
            row = evaluate_query_e2e(
                query=query,
                target=target,
                all_doc_ids=all_doc_ids,
                corpus=corpus,
                alpha=alpha,
                top_k_pages=5,
            )
            row["doc_id"] = doc_id
            all_results.append(row)
            total_queries += 1

            for k in K_VALUES:
                if row[f"hit@{k}"]:
                    hit_counts[k] += 1

    recall = (
        {f"recall@{k}": round(hit_counts[k] / total_queries, 4) for k in K_VALUES}
        if total_queries > 0
        else {}
    )

    summary = {
        "method": f"colpali_graph_rerank_{ACTIVE_MODEL}",
        "split": split,
        "alpha": alpha,
        "num_docs": len(all_doc_ids),
        "total_queries": total_queries,
        "results": recall,
    }

    from chunks2graph.retrieval.colpali_retrieval import ACTIVE_MODEL

    json_path = os.path.join(
        OUTPUT_DIR,
        f"colpali_graph_rerank_summary_{split}_{ACTIVE_MODEL}_alpha{int(alpha*10)}.json",
    )
    csv_path = os.path.join(
        OUTPUT_DIR,
        f"colpali_graph_rerank_per_query_{split}_{ACTIVE_MODEL}_alpha{int(alpha*10)}.csv",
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

    print(f"\nSummary JSON  -> {json_path}")
    print(f"Per-query CSV -> {csv_path}")
    print(f"\nResults:")
    for k in K_VALUES:
        print(f"  Recall@{k} : {recall.get(f'recall@{k}', 0):.4f}")

    return summary


# ─────────────────────────────────────────────
# PRINT FULL 3-ROW RESULTS TABLE
# ─────────────────────────────────────────────


def print_full_results_table(split: str = EVAL_SPLIT):
    """
    Loads all 3 result files and prints the complete
    paper results table side by side.
    """
    files = {
        "Flat Baseline": f"baseline_summary_{split}.json",
        "ColPali + Graph": f"colpali_graph_summary_{split}.json",
        "Graph GT (upper bd)": f"eval_summary_{split}.json",
    }

    print("\n" + "=" * 62)
    print("📊 FULL RESULTS TABLE — Evidence Recall@K")
    print(f"   Split: {split} | Queries: 1044")
    print("=" * 62)
    print(f"  {'Method':<28} {'R@1':>7}  {'R@3':>7}  {'R@5':>7}")
    print("-" * 62)

    for method, fname in files.items():
        fpath = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(fpath):
            print(f"  {method:<28} {'(not run yet)':>25}")
            continue
        with open(fpath) as f:
            data = json.load(f)
        r = data["results"]
        print(
            f"  {method:<28} "
            f"{r['recall@1']:>7.4f}  "
            f"{r['recall@3']:>7.4f}  "
            f"{r['recall@5']:>7.4f}"
        )

    print("=" * 62)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # Run ColPali + Graph evaluation
    for alpha in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        print(f"\n---- Alpha = {alpha} ----")
        evaluate_colpali_graph(split=EVAL_SPLIT, alpha=alpha)
    # Print all 3 rows together
    # print_full_results_table(split=EVAL_SPLIT)
