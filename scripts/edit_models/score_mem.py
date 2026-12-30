"""Memorability scores for a round: the 60 photos and every edit, with the repo's two predictors.

Nothing here re-implements a predictor; both are called exactly as the repo does:
  ours    SigLIP (ViT-SO400M-14-SigLIP-384) + MLP via src.models.target_predictor.get_model,
          one image at a time, score clamped to [0, 1]   (src/analysis/steering_direction/edit_eval.py)
  resmem  ResMem 1.1.6 from ckpt/resmem with its own `transformer`, RGB, batches of 32
          (src/analysis/steering_direction/resmem_eval.py)

Output <round>/mem/scores.jsonl, one line per (predictor, name), resumable:
  name = photo/<id>  or  edit/<model>/<id>

Run from the repo root (one GPU, or CPU); ckpt/resmem must be there, see the main README:
    CUDA_VISIBLE_DEVICES=0 python scripts/edit_models/score_mem.py --round experiments/editor_selection
"""
import argparse
import json
import sys
from pathlib import Path

MODELS = {  # same folders as judge_edits.py; None = the original FLUX edits
    "flux1-kontext": None,
    "flux2-klein-9b": "flux2-klein-9b",
    "qwen-image-2.1": "qwen-image-2.1",
    "qwen-image-edit-2511": "qwen-image-edit-2511",
    "firered-image-edit-1.1": "firered-image-edit-1.1",
    "longcat-image-edit": "longcat-image-edit",
}


def items(root):
    jobs = [json.loads(l) for l in (root / "input/jobs.jsonl").read_text().splitlines() if l.strip()]
    out = {}
    for j in jobs:
        out[f"photo/{j['id']}"] = root / "input/photos" / j["image"]
        for m, d in MODELS.items():
            out[f"edit/{m}/{j['id']}"] = root / (d or "input/flux_original") / f"{j['key']}.png"
    missing = [str(p) for p in out.values() if not p.exists()]
    if missing:
        sys.exit(f"missing {len(missing)} images, e.g. {missing[:3]}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--only", choices=["ours", "resmem"])
    ap.add_argument("--items", type=Path, help="JSONL of {name, file} (relative to --round) instead of the round-1 layout")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo))
    import torch
    from PIL import Image

    if a.items:
        todo_all = {(r := json.loads(l))["name"]: a.round / r["file"] for l in open(a.items)}
    else:
        todo_all = items(a.round)
    path = a.round / "mem" / "scores.jsonl"
    path.parent.mkdir(exist_ok=True)
    done = set()
    if path.exists():
        done = {((r := json.loads(l))["predictor"], r["name"]) for l in open(path)}
    print("device:", "cuda" if torch.cuda.is_available() else "cpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", flush=True)

    with open(path, "a") as f:
        def write(pred, name, v):
            f.write(json.dumps({"predictor": pred, "name": name, "score": v, "file": str(todo_all[name].relative_to(a.round))}) + "\n")
            f.flush()

        if a.only in (None, "ours"):
            todo = [n for n in todo_all if ("ours", n) not in done]
            if todo:
                from src.models.target_predictor.model_factory import get_model
                predictor = get_model({"model": {"provider": "ours", "mlp_checkpoint_path":
                                                 "ckpt/target_predictor/memorability/ours/model_weights.pth"}})
                for i, n in enumerate(todo):
                    write("ours", n, min(max(float(predictor.predict(Image.open(todo_all[n])).item()), 0.0), 1.0))
                    if i % 50 == 0:
                        print(f"ours {i + 1}/{len(todo)}", flush=True)
                del predictor
                torch.cuda.empty_cache()

        if a.only in (None, "resmem"):
            todo = [n for n in todo_all if ("resmem", n) not in done]
            if todo:
                sys.path.insert(0, str(a.repo / "ckpt/resmem"))
                from resmem import ResMem, transformer
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                model = ResMem(pretrained=True).to(dev).eval()
                for s in range(0, len(todo), 32):
                    names = todo[s:s + 32]
                    ims = [transformer(Image.open(todo_all[n]).convert("RGB")) for n in names]
                    with torch.no_grad():
                        y = model(torch.stack(ims).to(dev)).squeeze(1).float().cpu().numpy()
                    for n, v in zip(names, y):
                        write("resmem", n, float(v))
                    print(f"resmem {s + len(names)}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
