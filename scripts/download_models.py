# download_models.py
# Downloads and caches all 3 model weights:
#   1. ColPali v1.2     (PaliGemma-3B backbone)
#   2. ColGemma base    (ColPali backbone only, for ablation)
#   3. ColQwen2 v1.0    (Qwen2-VL-2B backbone)

import time

import torch

MODELS = [
    {
        "name": "ColPali v1.2",
        "model_id": "vidore/colpali-v1.2",
        "model_cls": "ColPali",
        "proc_cls": "ColPaliProcessor",
    },
    {
        "name": "ColPali v1.3",
        "model_id": "vidore/colpali-v1.3",
        "model_cls": "ColPali",
        "proc_cls": "ColPaliProcessor",
    },
    {
        "name": "ColQwen2 v1.0",
        "model_id": "vidore/colqwen2-v1.0",
        "model_cls": "ColQwen2",
        "proc_cls": "ColQwen2Processor",
    },
    {
        "name": "ColQwen2.5 v0.2",
        "model_id": "vidore/colqwen2.5-v0.2",
        "model_cls": "ColQwen2.5",
        "proc_cls": "ColQwen2.5Processor",
    },
]
DEVICE = 'cpu'

def download_model(entry: dict):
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
        "ColQwen2.5": ColQwen2_5,
        "ColQwen2.5Processor": ColQwen2_5_Processor
    }

    ModelCls = cls_map[entry["model_cls"]]
    ProcCls = cls_map[entry["proc_cls"]]
    model_id = entry["model_id"]
    name = entry["name"]

    print(f"\n{'─'*55}")
    print(f"⏳  Downloading: {name}")
    print(f"    HF ID      : {model_id}")
    print(f"{'─'*55}")

    start = time.time()

    # Download processor (tokenizer + image processor)
    print("    → Downloading processor...")
    processor = ProcCls.from_pretrained(model_id)
    print("    ✅ Processor done.")

    # Download model weights (bfloat16 to save disk space)
    print("    → Downloading model weights (bfloat16)...")
    model = ModelCls.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=DEVICE,  # download to CPU — no GPU needed for caching
    )
    print("    ✅ Model weights done.")

    elapsed = round(time.time() - start, 1)
    param_count = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"\n    📦 Parameters : {param_count:.2f}B")
    print(f"    ⏱️  Time taken  : {elapsed}s")

    # Free memory before next download
    del model, processor
    torch.cuda.empty_cache()


def verify_cache():
    """Lists all downloaded vidore models in HuggingFace cache."""
    import os

    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    print(f"\n{'='*55}")
    print("📁 HuggingFace Cache — Downloaded Models")
    print(f"{'='*55}")

    if not os.path.exists(cache_dir):
        print("   Cache directory not found.")
        return

    models = [d for d in os.listdir(cache_dir) if "vidore" in d.lower()]
    if not models:
        print("   No vidore models found in cache.")
        return

    for m in sorted(models):
        # Get folder size
        model_path = os.path.join(cache_dir, m)
        total_size = sum(
            os.path.getsize(os.path.join(dirpath, f))
            for dirpath, _, files in os.walk(model_path)
            for f in files
        ) / (
            1024**3
        )  # bytes → GB
        print(f"   ✅  {m:<55} {total_size:.2f} GB")


if __name__ == "__main__":
    print("=" * 55)
    print("Model Weight Downloader — ICDAR 2026 Pipeline")
    print("=" * 55)
    print(f"Downloading {len(MODELS)} models...\n")

    failed = []
    for entry in MODELS:
        try:
            download_model(entry)
        except Exception as e:
            print(f"\n  ❌ Failed: {entry['name']}")
            print(f"     Error : {e}")
            failed.append(entry["name"])

    # Final summary
    print(f"\n{'='*55}")
    print("Download Summary")
    print(f"{'='*55}")
    success = len(MODELS) - len(failed)
    print(f"  ✅ Successful : {success}/{len(MODELS)}")
    if failed:
        print(f"  ❌ Failed     : {', '.join(failed)}")

    # Show cache
    verify_cache()
