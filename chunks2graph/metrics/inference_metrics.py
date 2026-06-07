# inference_metrics.py
# Measures inference performance metrics for all 3 models:
#   - Latency (ms per query): time from query input to answer nodes retrieved
#   - Throughput (RPS): queries processed per second
#   - Page embedding time: time to embed one document page
#   - Graph traversal time: isolated from retrieval time
#   - End-to-end pipeline time: full query → answer latency

import gc
import json
import os
import statistics
import sys
import time
from contextlib import contextmanager
from typing import Dict, List

import torch
from PIL import Image
from tqdm import tqdm

from chunks2graph.retrieval.colpali_retrieval import ACTIVE_MODEL, model, processor
from chunks2graph.eval.evaluation import generate_queries_from_kv
from chunks2graph.graph.funsd_graph_builder import (
    get_all_doc_ids,
    get_image_path,
    load_graph_funsd,
    select_nodes,
)
from chunks2graph.graph.graph_interface import get_kv_pairs, validate_graph

OUTPUT_DIR = "outputs/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EVAL_SPLIT = "test"
NUM_WARMUP = 3  # warmup queries before timing starts
NUM_QUERIES = 50  # number of queries to benchmark (subset for speed)


# ─────────────────────────────────────────────
# TIMER UTILITY
# ─────────────────────────────────────────────


@contextmanager
def timer():
    """Context manager that yields elapsed milliseconds."""
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start = time.perf_counter()
    yield lambda: (time.perf_counter() - start) * 1000  # ms
    torch.cuda.synchronize() if torch.cuda.is_available() else None


def gpu_memory_mb() -> float:
    """Returns current GPU memory usage in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0.0


# ─────────────────────────────────────────────
# BENCHMARK 1: Page Embedding Latency
# ─────────────────────────────────────────────


def benchmark_page_embedding(
    doc_ids: List[str], split: str = EVAL_SPLIT, n: int = 20
) -> dict:
    """
    Measures how long it takes to embed one page image.
    Runs n times and reports mean, median, p95, p99.
    """
    print(f"\n{'─'*55}")
    print(f"[1/4] Page Embedding Latency  (n={n} pages)")
    print(f"{'─'*55}")

    latencies = []
    sample_ids = doc_ids[:n]

    # Warmup
    for doc_id in sample_ids[:NUM_WARMUP]:
        img = Image.open(get_image_path(doc_id, split)).convert("RGB")
        inputs = processor.process_images([img]).to(model.device)
        with torch.no_grad():
            _ = model(**inputs)
        del inputs
        torch.cuda.empty_cache()

    # Timed runs
    for doc_id in tqdm(sample_ids, desc="Embedding pages"):
        img = Image.open(get_image_path(doc_id, split)).convert("RGB")
        inputs = processor.process_images([img]).to(model.device)

        with timer() as elapsed:
            with torch.no_grad():
                out = model(**inputs)
        latencies.append(elapsed())

        del out, inputs
        torch.cuda.empty_cache()

    result = _compute_stats(latencies, unit="ms")
    result["throughput_pages_per_sec"] = round(1000 / result["mean_ms"], 2)
    _print_stats("Page Embedding", result)
    return result


# ─────────────────────────────────────────────
# BENCHMARK 2: Query Embedding Latency
# ─────────────────────────────────────────────


def benchmark_query_embedding(queries: List[str], n: int = 50) -> dict:
    """
    Measures how long it takes to embed one text query.
    """
    print(f"\n{'─'*55}")
    print(f"[2/4] Query Embedding Latency  (n={n} queries)")
    print(f"{'─'*55}")

    latencies = []
    sample_queries = queries[:n]

    # Warmup
    for q in sample_queries[:NUM_WARMUP]:
        inputs = processor.process_queries([q]).to(model.device)
        with torch.no_grad():
            _ = model(**inputs)
        del inputs
        torch.cuda.empty_cache()

    # Timed runs
    for q in tqdm(sample_queries, desc="Embedding queries"):
        inputs = processor.process_queries([q]).to(model.device)

        with timer() as elapsed:
            with torch.no_grad():
                out = model(**inputs)
        latencies.append(elapsed())

        del out, inputs
        torch.cuda.empty_cache()

    result = _compute_stats(latencies, unit="ms")
    result["throughput_queries_per_sec"] = round(1000 / result["mean_ms"], 2)
    _print_stats("Query Embedding", result)
    return result


# ─────────────────────────────────────────────
# BENCHMARK 3: Retrieval Latency (cache-based)
# ─────────────────────────────────────────────


def benchmark_retrieval(cache: Dict[str, torch.Tensor],
                         queries: List[str],
                         n: int = NUM_QUERIES) -> dict:
    """
    Measures retrieval latency using pre-built cache.
    Handles both ColPali (fixed patches) and ColQwen2 (variable patches).
    """
    print(f"\n{'─'*55}")
    print(f"[3/4] Retrieval Latency (cache-based, n={n} queries)")
    print(f"{'─'*55}")

    latencies  = []
    doc_ids    = list(cache.keys())
    sample_queries = queries[:n]

    # ── Detect variable vs fixed patch counts ──
    seq_lengths = [cache[d].shape[1] for d in doc_ids]
    all_same    = len(set(seq_lengths)) == 1

    if all_same:
        # ColPali / ColGemma: pre-stack once, reuse for all queries
        all_embeds = torch.cat([cache[d] for d in doc_ids], dim=0)
        print(f"   Mode: batch scoring "
              f"(fixed {seq_lengths[0]} patches/page)")
    else:
        all_embeds = None
        print(f"   Mode: per-doc scoring "
              f"(variable patches: {min(seq_lengths)}–{max(seq_lengths)})")

    # Warmup
    for q in sample_queries[:NUM_WARMUP]:
        inputs = processor.process_queries([q]).to(model.device)
        with torch.no_grad():
            out = model(**inputs)
        q_emb = (out.embeddings if hasattr(out, "embeddings")
                 else out).cpu()
        if all_same:
            if hasattr(processor, "score_retrieval"):
                _ = processor.score_retrieval(q_emb, all_embeds)
            else:
                _ = processor.score_multi_vector(q_emb, all_embeds)
        else:
            for d in doc_ids:
                if hasattr(processor, "score_retrieval"):
                    _ = processor.score_retrieval(q_emb, cache[d])
                else:
                    _ = processor.score_multi_vector(q_emb, cache[d])
        del out, inputs, q_emb
        torch.cuda.empty_cache()

    # Timed runs
    for q in tqdm(sample_queries, desc="Retrieval queries"):
        inputs = processor.process_queries([q]).to(model.device)

        with timer() as elapsed:
            with torch.no_grad():
                out = model(**inputs)
            q_emb = (out.embeddings if hasattr(out, "embeddings")
                     else out).cpu()

            if all_same:
                # ColPali / ColGemma — single batched score call
                if hasattr(processor, "score_retrieval"):
                    scores = processor.score_retrieval(
                        q_emb, all_embeds)[0]
                else:
                    scores = processor.score_multi_vector(
                        q_emb, all_embeds)[0]
            else:
                # ColQwen2 — score each doc individually
                raw = []
                for d in doc_ids:
                    if hasattr(processor, "score_retrieval"):
                        s = processor.score_retrieval(q_emb, cache[d])
                    else:
                        s = processor.score_multi_vector(q_emb, cache[d])
                    raw.append(s.flatten()[0].item())
                scores = torch.tensor(raw)

            _ = scores.argsort(descending=True).tolist()[:5]

        latencies.append(elapsed())

        del out, inputs, q_emb
        torch.cuda.empty_cache()

    result = _compute_stats(latencies, unit="ms")
    result["rps"]                  = round(1000 / result["mean_ms"], 2)
    result["num_pages_in_index"]   = len(doc_ids)
    result["scoring_mode"]         = "batch" if all_same else "per_doc"
    _print_stats("Retrieval (cached)", result)
    return result



# ─────────────────────────────────────────────
# BENCHMARK 4: End-to-End Pipeline Latency
# ─────────────────────────────────────────────


def benchmark_end_to_end(cache: Dict[str, torch.Tensor],
                          queries_with_targets: List[tuple],
                          split: str = EVAL_SPLIT,
                          n: int = NUM_QUERIES) -> dict:
    """
    Measures full pipeline latency per query:
      Query → ColPali retrieval → Graph load → select_nodes → context

    Handles both ColPali (fixed patches) and ColQwen2 (variable patches).
    """
    print(f"\n{'─'*55}")
    print(f"[4/4] End-to-End Pipeline Latency  (n={n} queries)")
    print(f"{'─'*55}")

    doc_ids  = list(cache.keys())
    samples  = queries_with_targets[:n]

    latencies           = []
    retrieval_latencies = []
    graph_latencies     = []

    # ── Detect variable vs fixed patch counts once before the loop ──
    seq_lengths = [cache[d].shape[1] for d in doc_ids]
    all_same    = len(set(seq_lengths)) == 1
    all_embeds  = torch.cat([cache[d] for d in doc_ids], dim=0) \
                  if all_same else None

    print(f"   Mode: {'batch scoring' if all_same else 'per-doc scoring'} "
          f"({'fixed' if all_same else 'variable'} patch count)")

    for query, target in tqdm(samples, desc="E2E queries"):

        # ── Stage 1: Retrieval ──
        with timer() as ret_elapsed:
            inputs = processor.process_queries([query]).to(model.device)
            with torch.no_grad():
                out = model(**inputs)
            q_emb = (out.embeddings if hasattr(out, "embeddings")
                     else out).cpu()

            if all_same:
                # ColPali / ColGemma — single batched score call
                if hasattr(processor, "score_retrieval"):
                    scores = processor.score_retrieval(
                        q_emb, all_embeds)[0]
                else:
                    scores = processor.score_multi_vector(
                        q_emb, all_embeds)[0]
            else:
                # ColQwen2 — score each doc individually
                raw = []
                for d in doc_ids:
                    if hasattr(processor, "score_retrieval"):
                        s = processor.score_retrieval(q_emb, cache[d])
                    else:
                        s = processor.score_multi_vector(q_emb, cache[d])
                    raw.append(s.flatten()[0].item())
                scores = torch.tensor(raw)

            ranked = [doc_ids[i]
                      for i in scores.argsort(descending=True).tolist()[:5]]
            del out, inputs, q_emb
            torch.cuda.empty_cache()

        ret_ms = ret_elapsed()

        # ── Stage 2: Graph traversal ──
        with timer() as graph_elapsed:
            all_nodes = []
            for doc_id in ranked[:3]:
                try:
                    graph = load_graph_funsd(doc_id, split=split)
                    if validate_graph(graph):
                        nodes = select_nodes(query, graph, top_k=3)
                        all_nodes.extend(nodes)
                except FileNotFoundError:
                    continue

        graph_ms = graph_elapsed()

        total_ms = ret_ms + graph_ms
        latencies.append(total_ms)
        retrieval_latencies.append(ret_ms)
        graph_latencies.append(graph_ms)

    result = _compute_stats(latencies, unit="ms")
    result["rps"]                     = round(1000 / result["mean_ms"], 2)
    result["retrieval_mean_ms"]       = round(statistics.mean(retrieval_latencies), 2)
    result["graph_traversal_mean_ms"] = round(statistics.mean(graph_latencies), 2)
    result["retrieval_pct"]           = round(
        result["retrieval_mean_ms"] / result["mean_ms"] * 100, 1)
    result["graph_pct"]               = round(
        result["graph_traversal_mean_ms"] / result["mean_ms"] * 100, 1)
    result["scoring_mode"]            = "batch" if all_same else "per_doc"

    _print_stats("End-to-End Pipeline", result)
    print(f"\n   Breakdown:")
    print(f"   ColPali retrieval  : {result['retrieval_mean_ms']:>8.2f} ms  "
          f"({result['retrieval_pct']}%)")
    print(f"   Graph traversal    : {result['graph_traversal_mean_ms']:>8.2f} ms  "
          f"({result['graph_pct']}%)")

    return result



# ─────────────────────────────────────────────
# CACHE BUILD TIME
# ─────────────────────────────────────────────


def benchmark_cache_build(doc_ids: List[str], split: str = EVAL_SPLIT) -> tuple:
    """
    Times the one-time cache build and returns (cache, build_time_sec).
    """
    print(f"\n{'─'*55}")
    print(f"[0/4] Cache Build Time  ({len(doc_ids)} pages)")
    print(f"{'─'*55}")

    cache = {}
    start = time.perf_counter()

    for doc_id in tqdm(doc_ids, desc="Building cache"):
        img_path = get_image_path(doc_id, split)
        try:
            img = Image.open(img_path).convert("RGB")
            inputs = processor.process_images([img]).to(model.device)
            with torch.no_grad():
                out = model(**inputs)
            emb = out.embeddings if hasattr(out, "embeddings") else out
            cache[doc_id] = emb.cpu()
            del out, inputs, img
            torch.cuda.empty_cache()
        except FileNotFoundError:
            continue

    build_time = time.perf_counter() - start
    per_page = build_time / len(cache) if cache else 0

    print(f"\n   ✅ Cache built in {build_time:.2f}s")
    print(f"   Pages cached      : {len(cache)}")
    print(f"   Time per page     : {per_page*1000:.1f} ms")
    print(
        f"   Cache size (est.) : "
        f"{sum(t.element_size()*t.nelement() for t in cache.values())/1024**2:.1f} MB"
    )

    return cache, build_time


# ─────────────────────────────────────────────
# STATS HELPERS
# ─────────────────────────────────────────────


def _compute_stats(latencies: List[float], unit: str = "ms") -> dict:
    s = sorted(latencies)
    n = len(s)
    return {
        "n": n,
        "mean_ms": round(statistics.mean(s), 2),
        "median_ms": round(statistics.median(s), 2),
        "std_ms": round(statistics.stdev(s), 2) if n > 1 else 0,
        "min_ms": round(s[0], 2),
        "max_ms": round(s[-1], 2),
        "p95_ms": round(s[int(n * 0.95)], 2),
        "p99_ms": round(s[int(n * 0.99)], 2),
    }


def _print_stats(label: str, stats: dict):
    print(f"\n   📊 {label}")
    print(f"   {'Mean':<12}: {stats['mean_ms']:>8.2f} ms")
    print(f"   {'Median':<12}: {stats['median_ms']:>8.2f} ms")
    print(f"   {'Std Dev':<12}: {stats['std_ms']:>8.2f} ms")
    print(f"   {'Min':<12}: {stats['min_ms']:>8.2f} ms")
    print(f"   {'Max':<12}: {stats['max_ms']:>8.2f} ms")
    print(f"   {'P95':<12}: {stats['p95_ms']:>8.2f} ms")
    print(f"   {'P99':<12}: {stats['p99_ms']:>8.2f} ms")
    if "rps" in stats:
        print(f"   {'RPS':<12}: {stats['rps']:>8.2f} req/s")


# ─────────────────────────────────────────────
# SAVE FULL REPORT
# ─────────────────────────────────────────────


def save_report(results: dict, split: str = EVAL_SPLIT):
    path = os.path.join(OUTPUT_DIR, f"inference_metrics_{split}_{ACTIVE_MODEL}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Full report saved → {path}")


def print_summary_table(results: dict):
    """Prints a compact summary table for the paper appendix."""
    print("\n" + "=" * 62)
    print(f"📊 INFERENCE METRICS SUMMARY — model: {ACTIVE_MODEL}")
    print("=" * 62)
    print(f"  {'Stage':<30} {'Mean (ms)':>10}  {'P95 (ms)':>10}  {'RPS':>8}")
    print("-" * 62)

    stages = [
        ("Page Embedding (1 page)", "page_embedding", "throughput_pages_per_sec"),
        ("Query Embedding (1 query)", "query_embedding", "throughput_queries_per_sec"),
        ("Retrieval (cached index)", "retrieval_cached", "rps"),
        ("End-to-End Pipeline", "end_to_end", "rps"),
    ]

    for label, key, rps_key in stages:
        s = results.get(key)
        if s is None:
            continue
        rps = s.get(rps_key, s.get("rps", "—"))
        print(
            f"  {label:<30} {s['mean_ms']:>10.2f}  " f"{s['p95_ms']:>10.2f}  {rps:>8}"
        )

    print("=" * 62)
    print(
        f"\n  Cache build time : "
        f"{results.get('cache_build_sec', 0):.2f}s "
        f"({results.get('num_pages', 0)} pages)\n"
    )


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 62)
    print(f"Inference Metrics Benchmark")
    print(f"Model  : {ACTIVE_MODEL}")
    print(f"Split  : {EVAL_SPLIT}")
    print(f"Device : {next(model.parameters()).device}")
    print(f"GPU mem before: {gpu_memory_mb():.1f} MB")
    print("=" * 62)

    # Load data
    all_doc_ids = get_all_doc_ids(EVAL_SPLIT)

    # Build query list from all docs
    all_queries = []
    all_queries_targets = []
    for doc_id in all_doc_ids:
        try:
            graph = load_graph_funsd(doc_id, split=EVAL_SPLIT)
            if not validate_graph(graph):
                continue
            for q, t in generate_queries_from_kv(get_kv_pairs(graph)):
                all_queries.append(q)
                all_queries_targets.append((q, t))
        except FileNotFoundError:
            continue

    print(f"\n   Docs    : {len(all_doc_ids)}")
    print(f"   Queries : {len(all_queries)}")

    results = {
        "model": ACTIVE_MODEL,
        "split": EVAL_SPLIT,
        "num_pages": len(all_doc_ids),
        "num_queries": len(all_queries),
    }

    # [0] Cache build
    cache, build_time = benchmark_cache_build(all_doc_ids, EVAL_SPLIT)
    results["cache_build_sec"] = round(build_time, 2)

    # [1] Page embedding
    results["page_embedding"] = benchmark_page_embedding(
        all_doc_ids, EVAL_SPLIT, n=len(all_doc_ids)
    )

    # [2] Query embedding
    results["query_embedding"] = benchmark_query_embedding(
        all_queries, n=len(all_queries)
    )

    # [3] Retrieval (cached)
    results["retrieval_cached"] = benchmark_retrieval(
        cache, all_queries, n=len(all_queries)
    )

    # [4] End-to-end
    results["end_to_end"] = benchmark_end_to_end(
        cache,
        all_queries_targets,
        split=EVAL_SPLIT,
        n=len(all_queries_targets),
    )

    # Save and print
    save_report(results)
    print_summary_table(results)
