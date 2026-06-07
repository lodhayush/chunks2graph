# colpali_retrieval.py — unified, supports all 3 models
# only retrieves documents
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from typing import List

import torch
from PIL import Image

from chunks2graph.graph.funsd_graph_builder import get_all_doc_ids, get_image_path

# ─────────────────────────────────────────────
# PICK YOUR MODEL HERE
# Override per-run without editing this file via the ACTIVE_MODEL env var, e.g.
#   ACTIVE_MODEL=colpali_v1.3 python visual_graph_retrieval.py eval
# Options: colpali_v1.2 | colpali_v1.3 | colqwen2 | colqwen2.5 | colgemma
# ─────────────────────────────────────────────
ACTIVE_MODEL = os.environ.get("ACTIVE_MODEL", "colqwen2.5")
EVAL_SPLIT = "test"

MODEL_REGISTRY = {
    "colpali_v1.2": {
        "model_id": "vidore/colpali-v1.2",
        "model_cls": "ColPali",
        "proc_cls": "ColPaliProcessor",
    },
    "colpali_v1.3": {
        "model_id": "vidore/colpali-v1.3",
        "model_cls": "ColPali",
        "proc_cls": "ColPaliProcessor",
    },
    "colqwen2": {
        "model_id": "vidore/colqwen2-v1.0",
        "model_cls": "ColQwen2",
        "proc_cls": "ColQwen2Processor",
    },
    "colqwen2.5": {
        "model_id": "vidore/colqwen2.5-v0.2",
        "model_cls": "ColQwen2_5",
        "proc_cls": "ColQwen2_5Processor",
    },
    "colgemma": {
        "model_id": "vidore/colpaligemma-3b-mix-448-base",
        "model_cls": "ColPali",  # same class as colpali
        "proc_cls": "ColPaliProcessor",
    },
    
}


def _load_model(model_key: str):
    """Loads the model and processor for the given key."""
    from colpali_engine.models import (
        ColPali,
        ColPaliProcessor,
        ColQwen2,
        ColQwen2Processor,
        ColQwen2_5,
        ColQwen2_5_Processor
    )

    cls_map = {
        "ColPali": ColPali,
        "ColPaliProcessor": ColPaliProcessor,
        "ColQwen2": ColQwen2,
        "ColQwen2Processor": ColQwen2Processor,
        "ColQwen2_5": ColQwen2_5,
        "ColQwen2_5Processor": ColQwen2_5_Processor
    }

    entry = MODEL_REGISTRY[model_key]
    ModelCls = cls_map[entry["model_cls"]]
    ProcCls = cls_map[entry["proc_cls"]]
    model_id = entry["model_id"]

    print(f"⏳ Loading {model_key} ({model_id})...")
    model = ModelCls.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    processor = ProcCls.from_pretrained(model_id)
    print(f"✅ {model_key} ready.")
    return model, processor, entry["model_cls"]


# Free any leftover GPU memory before loading model
import gc
import torch
gc.collect()
torch.cuda.empty_cache()
print(f"GPU free before load: "
      f"{torch.cuda.mem_get_info()[0]/1024**3:.2f} GB")

# Load once at import time
model, processor, _model_cls = _load_model(ACTIVE_MODEL)
BATCH_SIZE = 4 if ACTIVE_MODEL == "colqwen2" else 2


# ─────────────────────────────────────────────
# RETRIEVE PAGES — same signature for all 3 models
# ─────────────────────────────────────────────


def retrieve_pages(query: str, doc_ids: List[str],
                   split: str = EVAL_SPLIT,
                   top_k: int = 5) -> List[str]:
    """
    Returns top_k doc_ids ranked by relevance to query.
    Compatible with ColPali, ColGemma, and ColQwen2 — no if/else per model.
    """
    images, valid_doc_ids = [], []
    for doc_id in doc_ids:
        path = get_image_path(doc_id, split)
        try:
            img = Image.open(path).convert("RGB")
            images.append(img)
            valid_doc_ids.append(doc_id)
        except FileNotFoundError:
            print(f"   ⚠️  Image not found: {path}")
            continue

    print(f"   Loaded {len(valid_doc_ids)}/{len(doc_ids)} images")
    if not images:
        raise ValueError("No valid images found for given doc_ids.")

    # ── Embed images ──
    # process_images() works identically for ColPali, ColGemma, ColQwen2
    # ── Embed images ──
    all_image_embeddings = []
    for i in range(0, len(images), BATCH_SIZE):
        batch_inputs = processor.process_images(
            images[i : i + BATCH_SIZE]
        ).to(model.device)

        with torch.no_grad():
            out = model(**batch_inputs)

        emb = out.embeddings if hasattr(out, "embeddings") else out

        # Move to CPU immediately to free GPU memory
        all_image_embeddings.append(emb.cpu())

        # Clear GPU cache after every batch
        del out, batch_inputs
        torch.cuda.empty_cache()

    # ── Embed query ──
    query_inputs = processor.process_queries([query]).to(model.device)
    with torch.no_grad():
        out = model(**query_inputs)
    query_embeddings = (out.embeddings if hasattr(out, "embeddings") else out).cpu()
    del out
    torch.cuda.empty_cache()

    # ── Score on CPU ──
    all_embeddings = torch.cat(all_image_embeddings, dim=0)

    # Both tensors now on CPU — move to GPU only for scoring
    if hasattr(processor, "score_retrieval"):
        scores = processor.score_retrieval(
            query_embeddings, all_embeddings
        )[0]
    else:
        scores = processor.score_multi_vector(
            query_embeddings, all_embeddings
        )[0]

    ranked = scores.argsort(descending=True).tolist()
    return [valid_doc_ids[i] for i in ranked[:top_k]]



# ─────────────────────────────────────────────
# SELF-TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\n{'='*50}")
    print(f"Active model : {ACTIVE_MODEL}")
    print(f"{'='*50}")

    test_docs = get_all_doc_ids(EVAL_SPLIT)
    query = "What is the date?"

    print(f"\n🔍 Query  : {query}")
    print(f"   Docs   : {len(test_docs)}")

    results = retrieve_pages(query, test_docs, split=EVAL_SPLIT, top_k=5)
    print(f"\n📄 Top-5 retrieved docs:")
    for i, doc_id in enumerate(results, 1):
        print(f"   {i}. {doc_id}")
