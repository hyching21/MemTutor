"""Second memorability predictor: does ResMem agree with the paper's predictor?

ResMem (Needell & Bainbridge; pip package resmem 1.1.6, weights included), unpacked into
ckpt/resmem/resmem (imported from there, the project environment is not changed).
Its preprocessing squashes the photo to 256x256 and center-crops 227, so like the paper's
predictor it sees (almost) the whole frame.

Everything is scored again with ResMem: originals, their center squares (the crop baseline),
the teacher's re-shoot, all FLUX edits and the same-aspect edits.

Sections
  [1] agreement with the paper's predictor: correlation on originals and on score changes
  [2] by group: IR / RM vs original, paired diff to paper_beta0 and to flux_empty
  [3] crop baseline (center square, no FLUX) and teacher re-shoot
  [4] same-aspect run (100 photos)

Output: experiments/steering_eval/resmem/{scores.jsonl, report.txt}

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 bash scripts/schedule_python.sh src/analysis/steering_direction/resmem_eval.py
"""

import json
import os
import sys

import numpy as np

_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
from src.analysis.steering_direction.edit_report import BASE, ci, read_scores  # noqa: E402  (it hides the GPUs)

if _cuda is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda

from src.analysis.steering_direction.edit_eval import GROUPS, job_key, text_of  # noqa: E402
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path  # noqa: E402


def center_square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def score_all(items, path):
    """items: {name: (file, crop?)} -> {name: ResMem score}; resumable jsonl."""
    done = {}
    if path.exists():
        done = {(r := json.loads(l))["name"]: r["score"] for l in open(path)}
    todo = [n for n in items if n not in done]
    if todo:
        import torch
        from PIL import Image

        sys.path.insert(0, str(resolve_project_relative_path("ckpt/resmem")))
        from resmem import ResMem, transformer

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", dev, "to score:", len(todo), flush=True)
        model = ResMem(pretrained=True).to(dev).eval()
        with open(path, "a") as f:
            for s in range(0, len(todo), 32):
                names = todo[s:s + 32]
                ims = []
                for n in names:
                    file, crop = items[n]
                    im = Image.open(file).convert("RGB")
                    ims.append(transformer(center_square(im) if crop else im))
                with torch.no_grad():
                    y = model(torch.stack(ims).to(dev)).squeeze(1).float().cpu().numpy()
                for n, v in zip(names, y):
                    done[n] = float(v)
                    f.write(json.dumps({"name": n, "score": float(v)}) + "\n")
                f.flush()
                if (s // 32) % 10 == 0:
                    print(f"{s + len(names)}/{len(todo)}", flush=True)
    return done


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    out = root / "resmem"
    out.mkdir(exist_ok=True)
    groups = GROUPS.split(",")
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")} for g in groups}
    photos = list(rows[BASE])
    key = {g: {p: job_key(p, text_of(rows[g][p]["actions"])) for p in photos} for g in groups}
    aspect = set(json.load(open(root / "edits_aspect" / "photos.json")))
    ag = ["paper_beta0", "orig_per_image", "flux_empty"]

    items = {}
    for p in photos:
        f = resolve_dataset_image_path("ppr10k", p)
        items[f"orig/{p}"] = (f, False)
        items[f"crop/{p}"] = (f, True)
        items[f"tgt/{p}"] = (resolve_dataset_image_path("ppr10k", rows[BASE][p]["target_image_path"]), False)
        for g in groups:
            items[f"edit/{key[g][p]}"] = (root / "edits" / f"{key[g][p]}.png", False)
        if p in aspect:
            for g in ag:
                items[f"aspect/{key[g][p]}"] = (root / "edits_aspect" / f"{key[g][p]}.png", False)
    R = score_all(items, out / "scores.jsonl")

    src_r = np.array([R[f"orig/{p}"] for p in photos])
    src_p = np.array([rows[BASE][p]["source_score"] for p in photos])
    paper = read_scores(root / "edits")
    Rg = {g: np.array([R[f"edit/{key[g][p]}"] for p in photos]) for g in groups}
    Pg = {g: np.array([paper[key[g][p]] for p in photos]) for g in groups}

    L = [f"{len(photos)} photos. ResMem memorability (0-1). Original mean {src_r.mean():.3f} "
         f"(paper predictor {src_p.mean():.3f})", "",
         "[1] agreement with the paper's predictor"]
    L.append(f"  originals: Pearson {np.corrcoef(src_r, src_p)[0, 1]:+.2f}")
    dr = np.concatenate([(Rg[g] - src_r) / src_r for g in groups])
    dp = np.concatenate([(Pg[g] - src_p) / src_p for g in groups])
    L.append(f"  relative change of every edit (all groups): Pearson {np.corrcoef(dr, dp)[0, 1]:+.2f}")
    same = np.mean(np.sign(dr) == np.sign(dp))
    L.append(f"  same direction (both up or both down): {same:.0%}")

    L += ["", "[2] by group (ResMem)      IR      RM            RM diff to paper_beta0    RM diff to flux_empty   "
          "| paper predictor IR / RM"]
    rm = {g: 100 * (Rg[g] - src_r) / src_r for g in groups}
    for g in groups:
        s = f"  {g:22s} {100 * np.mean(Rg[g] > src_r):5.1f}%  {rm[g].mean():+6.2f}%"
        for b in (BASE, "flux_empty"):
            if g == b:
                s += " " * 26
            else:
                x = rm[g] - rm[b]
                lo, hi = ci(x)
                s += f"   {x.mean():+5.2f} [{lo:+5.2f}, {hi:+5.2f}]"
        pr = 100 * (Pg[g] - src_p) / src_p
        s += f"   | {100 * np.mean(Pg[g] > src_p):5.1f}% / {pr.mean():+5.2f}%"
        L.append(s)

    L += ["", "[3] no FLUX"]
    for name, pre in (("center square of original", "crop"), ("teacher re-shoot", "tgt")):
        x = np.array([R[f"{pre}/{p}"] for p in photos])
        r = 100 * (x - src_r) / src_r
        lo, hi = ci(r)
        L.append(f"  {name:28s} IR {100 * np.mean(x > src_r):5.1f}%   RM {r.mean():+6.2f}% [{lo:+.2f}, {hi:+.2f}]")

    ap = [i for i, p in enumerate(photos) if p in aspect]
    L += ["", f"[4] same-aspect run ({len(ap)} photos): ResMem IR / RM, square output on the same photos in brackets"]
    for g in ag:
        a = np.array([R[f"aspect/{key[g][photos[i]]}"] for i in ap])
        s0 = src_r[ap]
        b = Rg[g][ap]
        L.append(f"  {g:22s} {100 * np.mean(a > s0):5.1f}% / {100 * np.mean((a - s0) / s0):+6.2f}%   "
                 f"[{100 * np.mean(b > s0):5.1f}% / {100 * np.mean((b - s0) / s0):+6.2f}%]")

    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
