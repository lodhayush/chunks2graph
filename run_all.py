#!/usr/bin/env python3
"""End-to-end reproduction driver for the From Chunks to Graphs pipeline.

This replaces the exploratory Colab notebook: the entire paper pipeline is
reproducible from the .py scripts alone. Each step is launched as its own
subprocess so the (heavy) retrieval model is loaded fresh per model variant.

Examples
--------
    # Full run: all four models, assumes data + weights are already present
    python run_all.py

    # Fetch FUNSD + download model weights first, then run everything
    python run_all.py --setup

    # Reproduce a single model only
    python run_all.py --models colpali_v1.3

    # Skip the GPU experiments and just (re)build the aggregate tables
    python run_all.py --aggregate-only

Notes
-----
* The graph-only stages (evaluation.py, baseline.py) are CPU-only and run once.
* The retrieval stages require a CUDA GPU and run once per model. The active
  model is selected through the ACTIVE_MODEL environment variable, which
  colpali_retrieval.py reads.
* Outputs are written under outputs/results/ and outputs/tables/.
"""

import argparse
import os
import subprocess
import sys
import time

ALL_MODELS = ["colpali_v1.2", "colpali_v1.3", "colqwen2", "colqwen2.5"]

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable  # use the same interpreter that launched this script


def run(cmd, env=None, label=None):
    """Run a step as a subprocess, streaming its output. Aborts on failure."""
    shown = label or " ".join(cmd)
    print("\n" + "=" * 70)
    print(f"▶  {shown}")
    print("=" * 70, flush=True)
    start = time.time()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    elapsed = time.time() - start
    if proc.returncode != 0:
        print(f"\n✖  Step failed ({shown}) with exit code {proc.returncode}")
        sys.exit(proc.returncode)
    print(f"✓  Done in {elapsed:.1f}s")


def model_env(model_key):
    env = os.environ.copy()
    env["ACTIVE_MODEL"] = model_key
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="store_true",
                    help="Download the FUNSD dataset and model weights first.")
    ap.add_argument("--models", default=",".join(ALL_MODELS),
                    help="Comma-separated model keys to evaluate "
                         f"(default: all — {', '.join(ALL_MODELS)}).")
    ap.add_argument("--sweep", action="store_true",
                    help="Run the full alpha sweep instead of the single "
                         "alpha=0.5 evaluation.")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="Skip experiments; only rebuild the metric/results tables.")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in ALL_MODELS]
    if unknown:
        ap.error(f"unknown model(s): {unknown}. Choose from {ALL_MODELS}")

    mode = "sweep" if args.sweep else "eval"

    if not args.aggregate_only:
        if args.setup:
            run([PY, "scripts/download_funsd.py"], label="Download FUNSD dataset")
            run([PY, "scripts/download_models.py"], label="Download model weights")

        # ── Graph-only baselines (CPU, run once) ──────────────────────────
        run([PY, "-m", "chunks2graph.eval.evaluation"], label="Graph-GT evidence recall (upper bound)")
        run([PY, "-m", "chunks2graph.eval.baseline"], label="Flat (OCR/chunk) vs. Graph baseline")

        # ── Retrieval experiments (GPU, once per model) ───────────────────
        for model_key in models:
            env = model_env(model_key)
            run([PY, "-m", "chunks2graph.retrieval.colpali_graph_eval_cached", mode], env=env,
                label=f"[{model_key}] text+graph late interaction ({mode})")
            run([PY, "-m", "chunks2graph.retrieval.visual_graph_retrieval", mode], env=env,
                label=f"[{model_key}] visual+graph retrieval ({mode})")

    # ── Aggregate metrics & final tables ─────────────────────────────────
    run([PY, "-m", "chunks2graph.metrics.compute_metrics"], label="ANLS / NDCG@5 / MRR")
    run([PY, "-m", "chunks2graph.metrics.results_table"], label="Unified results table")

    print("\n" + "=" * 70)
    print("All steps completed. Results in outputs/results/ and outputs/tables/.")
    print("=" * 70)


if __name__ == "__main__":
    main()
