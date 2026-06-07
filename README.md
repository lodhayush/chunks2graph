# From Chunks to Graphs: Training-Free Multimodal Late Interaction for Document Understanding

[![Paper](https://img.shields.io/badge/Paper-ICDAR%202026-b31b1b.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

Official code for the paper **"From Chunks to Graphs: Training-Free Multimodal Late Interaction for Document Understanding"**, accepted at **ICDAR 2026**.

> Ayush Lodh¹, Souparni Mazumder², Sanket Biswas², Josep Lladós², Nisha Singh Chauhan¹
> ¹ National Institute of Technology Delhi, India · ² Computer Vision Center, Universitat Autònoma de Barcelona, Spain

---

## TL;DR

Multimodal late-interaction retrievers (ColPali, ColQwen) find the right *page* but not the right *field*. A page contains many visually similar candidates (dates, totals, reference numbers), so the generator is still forced to hunt through a noisy context.

We **shift retrieval from flat chunks to structure-aware subgraphs**. Using Doc2Graph-style key–value graphs, we build multi-vector embeddings for document subgraphs and run **late interaction** between query embeddings and graph-aligned units, optionally **fused with visual patch embeddings**. This localizes evidence at the field level, is **completely training-free**, and consistently beats flat retrieval — lifting evidence Recall@1 from **0.04 (flat)** to **0.55** on FUNSD.

---

## Method overview

```
                    ┌────────────────────────────────────────────┐
   Document image   │  ColPali / ColQwen   →  visual patch embeds │
        +           │  Doc2Graph (FUNSD)   →  K–V node text embeds │
   Query  "What is  └───────────────┬────────────────────────────┘
   the invoice no?"                 │  α·visual ⊕ (1−α)·text
                                    ▼
                       Late interaction (MaxSim) over
                       graph-aligned subgraph units
                                    ▼
                       Field-level evidence (the answer node)
```

- **Graph contract** — every document becomes `{nodes, edges}`; `kv_link` edges connect a *question/header* node to its *answer* node.
- **Retrieval** — queries are scored against graph units via MaxSim late interaction; the `α` knob blends visual vs. text similarity.
- **Training-free** — no fine-tuning; off-the-shelf vidore checkpoints are used as-is.

---

## Repository structure

```
.
├── run_all.py                       # End-to-end reproduction driver (the entry point)
├── pyproject.toml                   # Installable package + dependencies
│
├── chunks2graph/                    # The Python package
│   ├── graph/                       # Document graph data model
│   │   ├── graph_interface.py       #   Graph contract (nodes/edges, kv-pair helpers)
│   │   ├── funsd_graph_builder.py   #   Build GT key–value graphs from FUNSD
│   │   └── context_formatter.py     #   Format retrieved nodes into generator context
│   ├── retrieval/                   # Models + retrieval
│   │   ├── colpali_retrieval.py     #   Unified model loader (ACTIVE_MODEL env var)
│   │   ├── colpali_graph_eval.py    #   ColPali page retrieval + graph rerank
│   │   ├── colpali_graph_eval_cached.py  # Text+graph late interaction (+ sweep)  ★
│   │   ├── visual_graph_retrieval.py     # Visual patches ⊕ graph nodes (main)    ★
│   │   └── colpali_pure_visual_eval.py   # Pure visual-only baseline
│   ├── eval/                        # Baselines & upper bound
│   │   ├── evaluation.py            #   Graph-GT evidence Recall@K (upper bound)
│   │   └── baseline.py              #   Flat OCR/chunk retrieval vs. Graph
│   ├── metrics/                     # Scoring & aggregation
│   │   ├── compute_metrics.py       #   ANLS, NDCG@5, MRR from saved CSVs
│   │   ├── inference_metrics.py     #   Latency / throughput benchmarking
│   │   └── results_table.py         #   Aggregate everything into the paper table
│   └── viz/                         # Qualitative figures
│       ├── figure_builder.py        #   Retrieval comparison figures
│       ├── attention_visualizer.py  #   ColPali-style attention overlays
│       ├── graph_visualizer.py      #   Graph-structure-over-page panels
│       └── visual_graph_visualizer.py    # Merged visual-attention + graph panels
│
├── scripts/                         # Standalone setup utilities
│   ├── download_funsd.py            #   Fetch the FUNSD dataset (not bundled)
│   └── download_models.py           #   Pre-download all vidore checkpoints
│
└── outputs/results*, tables*        # Saved numeric results (the paper's numbers)
```

★ = the two modules behind the headline results.

---

## Installation

```bash
git clone https://github.com/lodhayush/chunks2graph.git
cd chunks2graph

python -m venv .venv && source .venv/bin/activate   # optional
pip install -e .                                     # installs the package + deps
# or, without installing: pip install -r requirements.txt
```

A CUDA GPU is required for the ColPali/ColQwen experiments. The graph-only modules (`chunks2graph.eval.evaluation`, `chunks2graph.eval.baseline`) run on CPU. Run everything **from the repo root** — all data/output paths default to the repo-relative layout, and the package resolves whether or not you `pip install -e .`.

---

## Quick start — reproduce everything

```bash
python run_all.py --setup          # download FUNSD + weights, then run the full pipeline
```

Or step through it manually (see below for finer control). `run_all.py` orchestrates the exact sequence of `.py` steps; useful flags:

| Flag | Effect |
|------|--------|
| `--setup` | Download the FUNSD dataset and model weights before running. |
| `--models colpali_v1.3` | Run a subset of models (comma-separated). Default: all four. |
| `--sweep` | Run the full `α` sweep instead of the single `α=0.5` evaluation. |
| `--aggregate-only` | Skip experiments; just rebuild the metric/results tables. |

---

## Manual / step-by-step

### 1. Get the data

FUNSD is third-party data and is **not** committed to this repo. Download it once:

```bash
python scripts/download_funsd.py
# → data/funsd/dataset/{training_data,testing_data}/{annotations,images}
```

Point at a dataset stored elsewhere with `FUNSD_ROOT`:

```bash
export FUNSD_ROOT=/path/to/funsd/dataset
```

### 2. Get the models

```bash
python scripts/download_models.py    # caches the 4 vidore checkpoints below
```

| Key (`ACTIVE_MODEL`) | Hugging Face ID          | Backbone        |
|----------------------|--------------------------|-----------------|
| `colpali_v1.2`       | `vidore/colpali-v1.2`    | PaliGemma-3B    |
| `colpali_v1.3`       | `vidore/colpali-v1.3`    | PaliGemma-3B    |
| `colqwen2`           | `vidore/colqwen2-v1.0`   | Qwen2-VL-2B     |
| `colqwen2.5`         | `vidore/colqwen2.5-v0.2` | Qwen2.5-VL-3B   |

> The Hugging Face libraries automatically pick up an `HF_TOKEN` environment variable if one is set, which raises download rate limits: `export HF_TOKEN=hf_xxx`.

### 3. Select a model

Every retrieval module reads the active checkpoint from the `ACTIVE_MODEL`
environment variable (default `colqwen2.5`):

```bash
ACTIVE_MODEL=colpali_v1.3 python -m chunks2graph.retrieval.visual_graph_retrieval eval
```

### 4. Run the experiments

Modules are run with `python -m` from the repo root:

```bash
# Upper bound & baselines (CPU-only, fast)
python -m chunks2graph.eval.evaluation                 # Graph-GT evidence Recall@K
python -m chunks2graph.eval.baseline                   # Flat (OCR/chunk) vs. Graph

# Main method (GPU) — repeat with each ACTIVE_MODEL
ACTIVE_MODEL=colpali_v1.3 python -m chunks2graph.retrieval.colpali_graph_eval_cached sweep
ACTIVE_MODEL=colpali_v1.3 python -m chunks2graph.retrieval.visual_graph_retrieval eval
ACTIVE_MODEL=colpali_v1.3 python -m chunks2graph.retrieval.visual_graph_retrieval sweep

# Aggregate metrics & final table
python -m chunks2graph.metrics.compute_metrics         # ANLS / NDCG@5 / MRR
python -m chunks2graph.metrics.results_table           # the unified paper table
python -m chunks2graph.metrics.inference_metrics       # latency / throughput
```

Results are written to `outputs/results/` (per-query CSVs + summary JSONs). The committed files under `outputs/results*` and `outputs/tables*` are the exact numbers used in the paper.

### 5. Qualitative figures (optional)

```bash
python -m chunks2graph.viz.visual_graph_visualizer     # merged attention + graph panels
python -m chunks2graph.viz.graph_visualizer            # graph structure over the page
python -m chunks2graph.viz.attention_visualizer generate   # attention-map overlays
python -m chunks2graph.viz.figure_builder              # retrieval comparison figures
```

---

## Results

Following the paper, every configuration is evaluated over **two graph sources**:

- **Ground-truth (GT) graphs** — built directly from FUNSD JSON annotations by `funsd_graph_builder.py`. **Reproducible from this repo** via `run_all.py`.
- **Doc2GraphFormer graphs** — produced by the prior-work [`doc2graphformer`](https://github.com/biswassanket/doc2graphformer) pipeline (see [Relation to prior work](#relation-to-prior-work)). Reproducing these requires graphs from that repository.

Evidence **Recall@K** on the FUNSD **test** split (48 valid docs, 1103 queries).

### Ground-truth graphs — reproducible here

| Method                                     |   R@1  |   R@3  |   R@5  |
|--------------------------------------------|:------:|:------:|:------:|
| Flat (OCR / chunk baseline)                | 0.0383 | 0.0699 | 0.0757 |
| ColPali v1.2 + Graph (text)                | 0.3247 | 0.4416 | 0.5364 |
| ColPali v1.3 + Graph (text)                | 0.3477 | 0.4665 | 0.5517 |
| ColQwen2 + Graph (text)                    | 0.3831 | 0.5383 | 0.5881 |
| ColQwen2.5 + Graph (text)                  | 0.3879 | 0.5029 | 0.5489 |
| ColPali v1.2 + Visual+Graph (α=0.5)        | 0.5527 | 0.6102 | 0.6207 |
| **ColPali v1.3 + Visual+Graph** (α=0.5)    | **0.5508** | **0.6149** | **0.6274** |
| ColQwen2 + Visual+Graph (α=0.5)            | 0.5326 | 0.5967 | 0.6178 |
| ColQwen2.5 + Visual+Graph (α=0.5)          | 0.5460 | 0.6044 | 0.6245 |
| _Graph traversal (structural upper bound)_ | _0.5594_ | _0.6092_ | _0.6178_ |

### Doc2GraphFormer graphs — requires the doc2graphformer repo

| Method                                     |   R@1  |   R@3  |   R@5  |
|--------------------------------------------|:------:|:------:|:------:|
| Flat (OCR / chunk baseline)                | 0.0399 | 0.0716 | 0.0771 |
| ColPali v1.2 + Graph (text)                | 0.3155 | 0.4325 | 0.5231 |
| ColPali v1.3 + Graph (text)                | 0.3345 | 0.4569 | 0.5367 |
| ColQwen2 + Graph (text)                    | 0.3672 | 0.5213 | 0.5721 |
| ColQwen2.5 + Graph (text)                  | 0.3844 | 0.4905 | 0.5349 |
| ColPali v1.2 + Visual+Graph (α=0.5)        | 0.5322 | 0.5848 | 0.5984 |
| ColPali v1.3 + Visual+Graph (α=0.5)        | 0.5313 | 0.5884 | 0.6038 |
| ColQwen2 + Visual+Graph (α=0.5)            | 0.5131 | 0.5739 | 0.5956 |
| ColQwen2.5 + Visual+Graph (α=0.5)          | 0.5249 | 0.5820 | 0.6002 |
| _Graph traversal (structural upper bound)_ | _0.5367_ | _0.5857_ | _0.5929_ |

Flat chunk retrieval almost never localizes the right field (R@1 ≈ 0.04). Adding graph structure lifts R@1 by roughly **+0.50**, and fusing visual patch similarity with the graph structure (α=0.5) gives the strongest results across every backbone — under **both** graph sources, without any training. Per-source aggregates live in `outputs/tables/metrics_complete.json` (Doc2GraphFormer) and `outputs/tables_gt/metrics_complete.json` (ground-truth), each with additional metrics (ANLS, NDCG@5, MRR).

---

## Relation to prior work

This project builds on the **Doc2Graph** line of document-graph representation and is the retrieval counterpart to the [`doc2graphformer`](https://github.com/biswassanket/doc2graphformer) codebase:

- **Doc2Graph** — a task-agnostic document-understanding framework based on graph neural networks.
- **Doc2GraphFormer** — graph reasoning integrated with transformer attention; it produces the document graphs that this pipeline uses as a structural index. Code: <https://github.com/biswassanket/doc2graphformer>

**How the two repositories divide the pipeline:** `doc2graphformer` generates the document graphs and node embeddings; **this** repository constructs the ground-truth FUNSD graphs and performs the training-free multimodal subgraph retrieval and visual fusion on top of either graph source. The ground-truth-graph results are reproducible here directly; the Doc2GraphFormer-graph results require graphs from the `doc2graphformer` repository.

```bibtex
@inproceedings{gemelli2022doc2graph,
  title     = {Doc2Graph: A Task Agnostic Document Understanding Framework
               Based on Graph Neural Networks},
  author    = {Gemelli, Andrea and Biswas, Sanket and Vivoli, Enrico
               and Llad{\'o}s, Josep and Marinai, Simone},
  booktitle = {European Conference on Computer Vision (ECCV) Workshops},
  year      = {2022}
}

@inproceedings{mazumder2025doc2graphformer,
  title={Doc2GraphFormer: Bridging Structured Graph Learning with Transformer Attention for Efficient Document Understanding},
  author={Mazumder, Souparni and Biswas, Sanket and Pal, Aniket and Das, Alloy and Pal, Umapada and Llad{\'o}s, Josep},
  booktitle={International Conference on Document Analysis and Recognition},
  pages={506--522},
  year={2025},
  organization={Springer}
}
```

## Citation

```bibtex
@inproceedings{lodh2026chunks,
  title     = {From Chunks to Graphs: Training-Free Multimodal Late Interaction
               for Document Understanding},
  author    = {Lodh, Ayush and Mazumder, Souparni and Biswas, Sanket
               and Llad{\'o}s, Josep and Chauhan, Nisha Singh},
  booktitle = {International Conference on Document Analysis and Recognition (ICDAR)},
  year      = {2026},
  publisher = {Springer},
}
```

## Acknowledgements

This work builds on the [ColPali / ColQwen](https://github.com/illuin-tech/colpali) late-interaction retrievers (`colpali-engine`) and the [FUNSD](https://guillaumejaume.github.io/FUNSD/) form-understanding dataset. We thank their authors for releasing these resources.

## License

Code released under the [MIT License](LICENSE). FUNSD and the model checkpoints retain their respective original licenses.
