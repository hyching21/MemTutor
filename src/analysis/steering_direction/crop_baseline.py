"""How much of the FLUX "memorability gain" comes from the square output alone? (no FLUX at all)

Finding (see report.txt): the predictor's preprocessing squashes the whole photo to a square
(squash scores the same as the original), so it sees the whole frame. A center crop zooms in on
the subject, and that alone raises the score about as much as FLUX with an empty instruction.

Each original photo is scored in several versions:
  original     as stored (should match source_score in dataset.jsonl)
  center_crop  middle square (what a square output keeps of a 3:2 / 2:3 photo)
  squash       whole photo resized to 1024x1024 (distorted)
  pad_black    whole photo letterboxed into a black square
  pad_blur     whole photo letterboxed into a blurred, enlarged copy of itself

IR / RM against the stored source_score (as in edit_report.py), with bootstrap 95% CIs,
next to the FLUX groups (square output) for comparison.

Output: experiments/steering_eval/crop_baseline/{scores.jsonl, report.txt}

    CUDA_VISIBLE_DEVICES=1 bash scripts/schedule_python.sh src/analysis/steering_direction/crop_baseline.py
"""

import json
import os

import numpy as np
from PIL import Image, ImageFilter

import src.analysis.steering_direction.hf_cache  # noqa: E402,F401

_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
from src.analysis.steering_direction.edit_report import BASE, ci, read_scores  # noqa: E402  (it hides the GPUs)
if _cuda is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda
from src.analysis.steering_direction.edit_eval import GROUPS, job_key, text_of
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path


def square_versions(im):
    w, h = im.size
    s = min(w, h)
    L = max(w, h)
    crop = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    black = Image.new("RGB", (L, L))
    black.paste(im, ((L - w) // 2, (L - h) // 2))
    blur = im.resize((L, L)).filter(ImageFilter.GaussianBlur(40))
    blur.paste(im, ((L - w) // 2, (L - h) // 2))
    return {"original": im, "center_crop": crop, "squash": im.resize((1024, 1024), Image.BICUBIC),
            "pad_black": black, "pad_blur": blur}


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    out = root / "crop_baseline"
    out.mkdir(exist_ok=True)
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")}
            for g in GROUPS.split(",")}
    photos = list(rows[BASE])
    src = np.array([rows[BASE][p]["source_score"] for p in photos])

    path = out / "scores.jsonl"
    done = {}
    if path.exists():
        for l in open(path):
            r = json.loads(l)
            done[(r["photo"], r["version"])] = r["score"]
    if len(done) < len(photos) * 5:
        from src.models.target_predictor.model_factory import get_model

        import torch

        print("device:", "cuda" if torch.cuda.is_available() else "cpu", flush=True)
        predictor = get_model({"model": {"provider": "ours", "mlp_checkpoint_path":
                                         "ckpt/target_predictor/memorability/ours/model_weights.pth"}})
        with open(path, "a") as f:
            for i, p in enumerate(photos, 1):
                versions = square_versions(Image.open(resolve_dataset_image_path("ppr10k", p)).convert("RGB"))
                for v, im in versions.items():
                    if (p, v) in done:
                        continue
                    s = min(max(float(predictor.predict(im).item()), 0.0), 1.0)
                    done[(p, v)] = s
                    f.write(json.dumps({"photo": p, "version": v, "score": s}) + "\n")
                    f.flush()
                if i % 50 == 0:  # noqa
                    print(f"{i}/{len(photos)}", flush=True)

    versions = ["original", "center_crop", "squash", "pad_black", "pad_blur"]
    S = {v: np.array([done[(p, v)] for p in photos]) for v in versions}
    lines = [f"{len(photos)} photos; scores of the ORIGINAL photo in square versions, no FLUX",
             f"max |original - stored source_score| = {np.abs(S['original'] - src).max():.2e}",
             f"max |center_crop - original|        = {np.abs(S['center_crop'] - S['original']).max():.2e}",
             "",
             f"{'version':22s} {'IR':>6s} {'RM':>8s}   RM 95% CI"]
    for v in versions[1:]:
        rm = 100 * (S[v] - src) / src
        lo, hi = ci(rm)
        lines.append(f"{v:22s} {100 * (S[v] > src).mean():5.1f}% {rm.mean():+7.2f}%   [{lo:+.2f}, {hi:+.2f}]")

    # FLUX groups on the same photos, for comparison
    scores = read_scores(root / "edits")
    lines += ["", "FLUX edits (1024x1024 output), same photos:"]
    for g in GROUPS.split(","):
        k = [scores.get(job_key(p, text_of(rows[g][p]["actions"]))) for p in photos]
        if None in k:
            continue
        k = np.array(k)
        rm = 100 * (k - src) / src
        lo, hi = ci(rm)
        lines.append(f"{g:22s} {100 * (k > src).mean():5.1f}% {rm.mean():+7.2f}%   [{lo:+.2f}, {hi:+.2f}]")

    # teacher target = a real photo of the same scene (the dataset's better shot)
    tgt = np.array([rows[BASE][p]["target_score"] for p in photos])
    rm = 100 * (tgt - src) / src
    lines += ["", f"{'teacher target photo':22s} {100 * (tgt > src).mean():5.1f}% {rm.mean():+7.2f}%   (real photo, upper bound)"]

    # portrait vs landscape: the predictor's crop cuts different parts
    orient = np.array([Image.open(resolve_dataset_image_path("ppr10k", p)).size[1] >
                       Image.open(resolve_dataset_image_path("ppr10k", p)).size[0] for p in photos])
    lines += ["", "by orientation (RM of pad_blur / squash / paper_beta0):"]
    b0 = np.array([scores[job_key(p, text_of(rows[BASE][p]["actions"]))] for p in photos])
    for name, m in (("portrait", orient), ("landscape", ~orient)):
        r = [100 * ((x[m] - src[m]) / src[m]).mean() for x in (S["pad_blur"], S["squash"], b0)]
        lines.append(f"  {name:10s} n={m.sum():3d}   {r[0]:+6.2f}%  {r[1]:+6.2f}%  {r[2]:+6.2f}%")

    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
