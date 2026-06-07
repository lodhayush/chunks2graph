# colpali_pure_visual_eval.py
# Pure visual-only retrieval baseline -- NO OCR, NO graph.
# Each query is embedded by the model and matched directly
# against all page embeddings using MaxSim (late interaction).
#
# Supported models: colpali_v1.2, colgemma, colqwen2, colqwen2.5

import csv
import json
import math
import os
import random
import statistics
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from colpali_engine.models import (
    ColPali,
    ColPaliProcessor,
    ColQwen2,
    ColQwen2_5,
    ColQwen2_5_Processor,
    ColQwen2Processor,
)
from PIL import Image
from tqdm import tqdm

from chunks2graph.eval.evaluation import generate_queries_from_kv
from chunks2graph.graph.funsd_graph_builder import get_all_doc_ids as _get_all_doc_ids
from chunks2graph.graph.funsd_graph_builder import load_graph_funsd
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

# ──────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────

ACTIVE_MODEL = os.environ.get("ACTIVE_MODEL", "colpali_v1.2")  # colpali_v1.2 | colgemma | colqwen2 | colqwen2.5

MODEL_REGISTRY = {
    "colpali_v1.2": {
        "hf_name": "vidore/colpali-v1.2",
        "cls": ColPali,
        "proc_cls": ColPaliProcessor,
    },
    "colgemma": {
        "hf_name": "vidore/colgemma-3b-pt-448-v0.1",
        "cls": ColPali,
        "proc_cls": ColPaliProcessor,
    },
    "colqwen2": {
        "hf_name": "vidore/colqwen2-v1.0",
        "cls": ColQwen2,
        "proc_cls": ColQwen2Processor,
    },
    "colqwen2.5": {
        "hf_name": "vidore/colqwen2.5-v0.1",
        "cls": ColQwen2_5,
        "proc_cls": ColQwen2_5_Processor,
    },
}

EVAL_SPLIT = "test"
TOP_K = [1, 3, 5]
BATCH_SIZE = 4

# Project root. Defaults to the current working directory (the repo root);
# override with the PROJECT_ROOT env var when running on Colab/Drive.
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", ".")
FUNSD_ROOT = os.path.join(PROJECT_ROOT, "data/funsd/dataset")
ANNOTATIONS_FOLDER = "testing_data/annotations"
IMAGES_FOLDER = "testing_data/images"
CACHE_DIR = os.path.join(PROJECT_ROOT, f"cache/pure_visual/{ACTIVE_MODEL}")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "outputs/results")

os.makedirs(RESULTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────────
# MODEL LOADING
# ──────────────────────────────────────────────────


def load_model():
    cfg = MODEL_REGISTRY[ACTIVE_MODEL]
    processor = cfg["proc_cls"].from_pretrained(cfg["hf_name"])
    model = (
        cfg["cls"]
        .from_pretrained(cfg["hf_name"], torch_dtype=torch.bfloat16, device_map="cuda")
        .eval()
    )
    print(f"Model loaded on {next(model.parameters()).device}")
    return model, processor


# ──────────────────────────────────────────────────
# FUNSD HELPERS
# ──────────────────────────────────────────────────


def get_all_doc_ids(split: str = EVAL_SPLIT) -> List[str]:
    raw_ids = _get_all_doc_ids(split)
    valid = []
    for doc_id in raw_ids:
        try:
            graph = load_graph_funsd(doc_id, split=split)
            if validate_graph(graph):
                valid.append(doc_id)
        except FileNotFoundError:
            continue
    return sorted(valid)


def get_image_path(doc_id: str, split: str = EVAL_SPLIT) -> str:
    png = os.path.join(FUNSD_ROOT, IMAGES_FOLDER, f"{doc_id}.png")
    jpg = os.path.join(FUNSD_ROOT, IMAGES_FOLDER, f"{doc_id}.jpg")
    return png if os.path.exists(png) else jpg


def get_annotation_path(doc_id: str, split: str = EVAL_SPLIT) -> str:
    return os.path.join(FUNSD_ROOT, ANNOTATIONS_FOLDER, f"{doc_id}.json")


def load_kv_pairs(doc_id: str, split: str = EVAL_SPLIT) -> List[Tuple[str, str]]:
    try:
        graph = load_graph_funsd(doc_id, split=split)
        kv_pairs = get_kv_pairs(graph)
        return generate_queries_from_kv(kv_pairs)
    except FileNotFoundError:
        return []


# ──────────────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────────────


def anls_score(h1: int) -> float:
    """Binary proxy ANLS -- consistent with compute_metrics.py."""
    return 1.0 if h1 == 1 else 0.0


def ndcg_at_k(hits: List[int], k: int) -> float:
    k_steps = [1, 3, 5]
    rank = None
    for i, step in enumerate(k_steps):
        if step <= k and hits[i] == 1:
            prev = k_steps[i - 1] if i > 0 else 0
            rank = (prev + step) / 2 + 0.5
            break
    if rank is None:
        return 0.0
    return (1.0 / math.log2(rank + 1)) / (1.0 / math.log2(2))


def reciprocal_rank(hits: List[int]) -> float:
    k_steps = [1, 3, 5]
    for i, step in enumerate(k_steps):
        if hits[i] == 1:
            prev = k_steps[i - 1] if i > 0 else 0
            return 1.0 / ((prev + step) / 2 + 0.5)
    return 0.0


# ──────────────────────────────────────────────────
# EMBEDDING CACHE
# ──────────────────────────────────────────────────


def get_cache_path(doc_id: str) -> str:
    return os.path.join(CACHE_DIR, f"{doc_id}.pt")


def embed_and_cache_document(
    doc_id: str, model, processor, split: str = EVAL_SPLIT
) -> Optional[torch.Tensor]:
    cache_path = get_cache_path(doc_id)
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu")

    img_path = get_image_path(doc_id, split)
    if not os.path.exists(img_path):
        print(f"   Image not found: {img_path}")
        return None

    try:
        img = Image.open(img_path).convert("RGB")
        img_inputs = processor.process_images([img]).to(model.device)
        with torch.no_grad():
            out = model(**img_inputs)
        emb = out.embeddings if hasattr(out, "embeddings") else out
        emb = emb[0].cpu()
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(emb, cache_path)
        del out, img_inputs
        torch.cuda.empty_cache()
        return emb
    except Exception as e:
        print(f"   Failed to embed {doc_id}: {e}")
        return None


def embed_queries_batch(queries: List[str], model, processor) -> torch.Tensor:
    q_inputs = processor.process_queries(queries).to(model.device)
    with torch.no_grad():
        out = model(**q_inputs)
    emb = out.embeddings if hasattr(out, "embeddings") else out
    del out, q_inputs
    torch.cuda.empty_cache()
    return emb.cpu()


# ──────────────────────────────────────────────────
# RETRIEVAL
# ──────────────────────────────────────────────────


def maxsim_score(page_emb: torch.Tensor, query_emb: torch.Tensor) -> float:
    page_norm = torch.nn.functional.normalize(page_emb.float(), dim=-1)
    query_norm = torch.nn.functional.normalize(query_emb.float(), dim=-1)
    sim = torch.matmul(page_norm, query_norm.T)
    return sim.max(dim=0).values.sum().item()


def retrieve_top_k(
    query_emb: torch.Tensor, corpus: Dict[str, torch.Tensor], k: int = 5
) -> List[Tuple[str, float]]:
    scores = {
        doc_id: maxsim_score(page_emb, query_emb) for doc_id, page_emb in corpus.items()
    }
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


# ──────────────────────────────────────────────────
# MAIN EVALUATION LOOP
# -- returns corpus and all_queries so __main__
#    can pass them directly to profile_timing
#    without rebuilding from scratch
# ──────────────────────────────────────────────────


def run_evaluation(model, processor, split: str = EVAL_SPLIT) -> Tuple[
    List,
    Dict,
    Dict,
    Dict[str, torch.Tensor],  # corpus
    List[Tuple[str, str, str]],  # all_queries
]:
    all_doc_ids = get_all_doc_ids(split)
    print(f"\nDataset : FUNSD {split}")
    print(f"Docs    : {len(all_doc_ids)}")
    print(f"Model   : {ACTIVE_MODEL}")

    # Step 1: Build corpus
    print(f"\nStep 1: Embedding all {len(all_doc_ids)} pages...")
    corpus = {}
    for doc_id in tqdm(all_doc_ids, desc="Embedding pages"):
        emb = embed_and_cache_document(doc_id, model, processor, split)
        if emb is not None:
            corpus[doc_id] = emb
    print(f"Corpus  : {len(corpus)} pages embedded")

    # Step 2: Collect queries
    print("\nStep 2: Collecting queries from annotations...")
    all_queries = []
    for doc_id in all_doc_ids:
        for query, target in load_kv_pairs(doc_id, split):
            all_queries.append((query, target, doc_id))
    print(f"Total queries : {len(all_queries)}")

    if len(all_queries) == 0:
        print("No queries found. Check ANNOTATIONS_FOLDER and JSON format.")
        return [], {}, {}, corpus, all_queries

    # Step 3: Retrieval
    print(f"\nStep 3: Running retrieval (batch_size={BATCH_SIZE})...")
    per_query_rows = []
    per_doc_acc = {}

    for i in tqdm(range(0, len(all_queries), BATCH_SIZE), desc="Evaluating"):
        batch = all_queries[i : i + BATCH_SIZE]
        queries_text = [q for q, _, _ in batch]
        try:
            q_embs = embed_queries_batch(queries_text, model, processor)
        except Exception as e:
            print(f"   Batch {i} embed failed: {e}")
            continue

        for j, (query, target, gt_doc_id) in enumerate(batch):
            q_emb = q_embs[j]
            top_results = retrieve_top_k(q_emb, corpus, k=5)
            top_ids = [doc_id for doc_id, _ in top_results]

            h1 = int(gt_doc_id in top_ids[:1])
            h3 = int(gt_doc_id in top_ids[:3])
            h5 = int(gt_doc_id in top_ids[:5])
            hits = [h1, h3, h5]

            anls = anls_score(h1)
            ndcg = ndcg_at_k(hits, k=5)
            mrr = reciprocal_rank(hits)

            per_query_rows.append(
                {
                    "doc_id": gt_doc_id,
                    "query": query,
                    "target": target,
                    "hit@1": h1,
                    "hit@3": h3,
                    "hit@5": h5,
                    "anls": round(anls, 4),
                    "ndcg@5": round(ndcg, 4),
                    "mrr": round(mrr, 4),
                    "top1_doc": top_ids[0] if top_ids else "",
                    "top1_score": round(top_results[0][1], 4) if top_results else 0.0,
                }
            )

            if gt_doc_id not in per_doc_acc:
                per_doc_acc[gt_doc_id] = {
                    "hits1": 0,
                    "hits3": 0,
                    "hits5": 0,
                    "total": 0,
                }
            per_doc_acc[gt_doc_id]["hits1"] += h1
            per_doc_acc[gt_doc_id]["hits3"] += h3
            per_doc_acc[gt_doc_id]["hits5"] += h5
            per_doc_acc[gt_doc_id]["total"] += 1

    # Step 4: Aggregate
    total = len(per_query_rows)
    recall = {k: 0 for k in TOP_K}
    anls_sum = ndcg_sum = mrr_sum = 0.0

    for row in per_query_rows:
        recall[1] += row["hit@1"]
        recall[3] += row["hit@3"]
        recall[5] += row["hit@5"]
        anls_sum += row["anls"]
        ndcg_sum += row["ndcg@5"]
        mrr_sum += row["mrr"]

    metrics = {
        "method": f"pure_visual_{ACTIVE_MODEL}",
        "total_queries": total,
        "recall@1": round(recall[1] / total, 4),
        "recall@3": round(recall[3] / total, 4),
        "recall@5": round(recall[5] / total, 4),
        "anls": round(anls_sum / total, 4),
        "ndcg@5": round(ndcg_sum / total, 4),
        "mrr": round(mrr_sum / total, 4),
    }

    # Return corpus and all_queries so __main__ reuses them
    return per_query_rows, per_doc_acc, metrics, corpus, all_queries


# ──────────────────────────────────────────────────
# TIMING PROFILER
# ──────────────────────────────────────────────────


def profile_timing(
    model,
    processor,
    corpus: Dict[str, torch.Tensor],
    all_queries: List[Tuple[str, str, str]],
    split: str = EVAL_SPLIT,
) -> Dict:
    """
    Profiles all timing components.
    Receives corpus and all_queries directly from run_evaluation
    so nothing is rebuilt from scratch.
    """
    print("\nProfiling timing...")

    # Page embedding times (re-embed ignoring cache for accurate timing)
    all_doc_ids = list(corpus.keys())
    page_embed_times = []

    print(f"   Timing page embeddings ({len(all_doc_ids)} pages)...")
    for doc_id in tqdm(all_doc_ids, desc="   Page embed timing"):
        img_path = get_image_path(doc_id, split)
        if not os.path.exists(img_path):
            continue
        try:
            img = Image.open(img_path).convert("RGB")
            img_inputs = processor.process_images([img]).to(model.device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model(**img_inputs)
            _ = out.embeddings if hasattr(out, "embeddings") else out
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            page_embed_times.append((t1 - t0) * 1000)
            del out, img_inputs
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"   Page timing failed for {doc_id}: {e}")

    # Query embedding + retrieval times -- use ALL queries
    query_embed_times = []
    retrieval_times = []
    end_to_end_times = []

    print(f"   Timing query embed + retrieval ({len(all_queries)} queries)...")
    for query, target, gt_doc_id in tqdm(all_queries, desc="   Query timing"):
        try:
            q_inputs = processor.process_queries([query]).to(model.device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model(**q_inputs)
            q_emb = out.embeddings if hasattr(out, "embeddings") else out
            q_emb = q_emb[0].cpu()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            query_embed_times.append((t1 - t0) * 1000)
            del out, q_inputs
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"   Query embed timing failed: {e}")
            continue

        t2 = time.perf_counter()
        retrieve_top_k(q_emb, corpus, k=5)
        t3 = time.perf_counter()
        retrieval_times.append((t3 - t2) * 1000)
        end_to_end_times.append(query_embed_times[-1] + retrieval_times[-1])

    def stats(times: List[float]) -> Dict:
        if not times:
            return {}
        s = sorted(times)
        return {
            "n": len(times),
            "mean_ms": round(statistics.mean(times), 2),
            "median_ms": round(statistics.median(times), 2),
            "std_ms": round(statistics.stdev(times) if len(times) > 1 else 0.0, 2),
            "min_ms": round(min(times), 2),
            "max_ms": round(max(times), 2),
            "p95_ms": round(s[int(len(s) * 0.95)], 2),
            "p99_ms": round(s[int(len(s) * 0.99)], 2),
        }

    page_stats = stats(page_embed_times)
    query_stats = stats(query_embed_times)
    ret_stats = stats(retrieval_times)
    e2e_stats = stats(end_to_end_times)

    if page_stats:
        page_stats["throughput_pages_per_sec"] = round(1000 / page_stats["mean_ms"], 2)
    if query_stats:
        query_stats["throughput_queries_per_sec"] = round(
            1000 / query_stats["mean_ms"], 2
        )
    if ret_stats:
        ret_stats["rps"] = round(1000 / ret_stats["mean_ms"], 2)
        ret_stats["num_pages_in_index"] = len(corpus)
    if e2e_stats:
        e2e_stats["rps"] = round(1000 / e2e_stats["mean_ms"], 2)
        e2e_stats["query_embed_mean_ms"] = round(statistics.mean(query_embed_times), 2)
        e2e_stats["retrieval_mean_ms"] = round(statistics.mean(retrieval_times), 2)
        e2e_stats["graph_traversal_mean_ms"] = 0.0
        e2e_stats["retrieval_pct"] = round(
            statistics.mean(retrieval_times) / e2e_stats["mean_ms"] * 100, 1
        )
        e2e_stats["graph_pct"] = 0.0

    return {
        "model": ACTIVE_MODEL,
        "split": split,
        "num_pages": len(all_doc_ids),
        "num_queries": len(all_queries),
        "cache_build_sec": round(sum(page_embed_times) / 1000, 2),
        "page_embedding": page_stats,
        "query_embedding": query_stats,
        "retrieval_cached": ret_stats,
        "end_to_end": e2e_stats,
    }


# ──────────────────────────────────────────────────
# SAVE OUTPUTS
# ──────────────────────────────────────────────────


def save_per_query_csv(rows: List[Dict]):
    path = os.path.join(
        RESULTS_DIR, f"pure_visual_per_query_{EVAL_SPLIT}_{ACTIVE_MODEL}.csv"
    )
    fields = [
        "doc_id",
        "query",
        "target",
        "hit@1",
        "hit@3",
        "hit@5",
        "anls",
        "ndcg@5",
        "mrr",
        "top1_doc",
        "top1_score",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Per-query CSV -> {path}")
    return path


def save_per_doc_csv(per_doc_acc: Dict):
    path = os.path.join(
        RESULTS_DIR, f"pure_visual_per_doc_{EVAL_SPLIT}_{ACTIVE_MODEL}.csv"
    )
    fields = ["doc_id", "total_queries", "recall@1", "recall@3", "recall@5"]
    rows = []
    for doc_id, acc in per_doc_acc.items():
        t = acc["total"]
        rows.append(
            {
                "doc_id": doc_id,
                "total_queries": t,
                "recall@1": round(acc["hits1"] / t, 4) if t else 0,
                "recall@3": round(acc["hits3"] / t, 4) if t else 0,
                "recall@5": round(acc["hits5"] / t, 4) if t else 0,
            }
        )
    rows.sort(key=lambda x: x["doc_id"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Per-doc CSV   -> {path}")
    return path


def save_metrics_json(metrics: Dict):
    path = os.path.join(
        RESULTS_DIR, f"pure_visual_metrics_{EVAL_SPLIT}_{ACTIVE_MODEL}.json"
    )
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics JSON  -> {path}")
    return path


def save_timing_json(timing: Dict):
    path = os.path.join(
        RESULTS_DIR, f"pure_visual_timing_{EVAL_SPLIT}_{ACTIVE_MODEL}.json"
    )
    with open(path, "w") as f:
        json.dump(timing, f, indent=2)
    print(f"Timing JSON   -> {path}")
    return path


def print_metrics_table(metrics: Dict):
    W = 60
    print("\n" + "=" * W)
    print(f"  PURE VISUAL RETRIEVAL -- {ACTIVE_MODEL.upper()}")
    print(f"  Split: {EVAL_SPLIT}   Queries: {metrics['total_queries']}")
    print("=" * W)
    print(f"  {'Recall@1':<14} {metrics['recall@1']:.4f}")
    print(f"  {'Recall@3':<14} {metrics['recall@3']:.4f}")
    print(f"  {'Recall@5':<14} {metrics['recall@5']:.4f}")
    print(f"  {'ANLS':<14} {metrics['anls']:.4f}")
    print(f"  {'NDCG@5':<14} {metrics['ndcg@5']:.4f}")
    print(f"  {'MRR':<14} {metrics['mrr']:.4f}")
    print("=" * W)


# ──────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 62)
    print("Pure Visual Retrieval Evaluation")
    print("No OCR  |  No Graph  |  MaxSim only")
    print("=" * 62)

    t_start = time.time()

    model, processor = load_model()

    # run_evaluation returns corpus and all_queries
    # so profile_timing reuses them directly -- no rebuild
    per_query_rows, per_doc_acc, metrics, corpus, all_queries = run_evaluation(
        model, processor, split=EVAL_SPLIT
    )

    if per_query_rows:
        print_metrics_table(metrics)
        save_per_query_csv(per_query_rows)
        save_per_doc_csv(per_doc_acc)
        save_metrics_json(metrics)

        timing = profile_timing(model, processor, corpus, all_queries, split=EVAL_SPLIT)
        save_timing_json(timing)

    elapsed = time.time() - t_start
    print(f"\nDone in {elapsed / 60:.1f} min")
    print(f"Results in : {RESULTS_DIR}/")
