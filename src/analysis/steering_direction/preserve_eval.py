"""Preservation: how much of the original photo survives the FLUX edit?

Image-to-image cosine similarity between each edit and its original photo, with
  DINOv2-base  (CLS token): structure, layout, identity
  CLIP L/14    (image embedding): overall content / meaning
Both processors take the central square of the original (resize short side + center crop),
which is what a 1024x1024 output can keep of a 3:2 / 2:3 photo; the square edit is seen whole.

Reference points (same similarity, no editing):
  teacher shot   the dataset's other, more memorable photo of the SAME scene (a real re-shoot)
  other scene    a photo from a different scene (floor)
"unrecognisable" = edit less similar to the original than the teacher's re-shoot of the same scene.

Sections
  [1] by group: mean DINO / CLIP similarity, share unrecognisable, paired diff to paper_beta0
  [2] same-aspect run (edits_aspect, 100 photos)
  [3] preservation vs memorability: within-photo slope of score change on DINO similarity;
      RM of the most / least preserved third of edits
  [4] by follow-judge status (followed / partial / failed)

Output: experiments/steering_eval/preserve/{emb.npz, report.txt, per_edit.csv}

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 bash scripts/schedule_python.sh src/analysis/steering_direction/preserve_eval.py
"""

import collections
import csv
import json
import os
from pathlib import Path

import numpy as np

_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
from src.analysis.steering_direction.edit_report import BASE, read_scores  # noqa: E402  (it hides the GPUs)

if _cuda is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cuda

from src.analysis.steering_direction.edit_eval import GROUPS, job_key, text_of  # noqa: E402
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path  # noqa: E402

CATS = ("posing", "semantics")


def embed(paths, cache):
    """paths: {name: file}; returns {name: (dino, clip)} unit vectors, cached in an npz."""
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["names"], zip(z["dino"], z["clip"])))
    todo = [n for n in paths if n not in have]
    if todo:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", dev, "to embed:", len(todo), flush=True)
        dp = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        dm = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()
        cp = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        cm = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
        for s in range(0, len(todo), 32):
            names = todo[s:s + 32]
            ims = [Image.open(paths[n]).convert("RGB") for n in names]
            with torch.no_grad():
                d = dm(**dp(images=ims, return_tensors="pt").to(dev)).last_hidden_state[:, 0]
                c = cm.get_image_features(**cp(images=ims, return_tensors="pt").to(dev))
            d = torch.nn.functional.normalize(d.float(), dim=-1).cpu().numpy()
            c = torch.nn.functional.normalize(c.float(), dim=-1).cpu().numpy()
            for n, a, b in zip(names, d, c):
                have[n] = (a, b)
            if (s // 32) % 10 == 0:
                print(f"{s + len(names)}/{len(todo)}", flush=True)
        names = list(have)
        np.savez(cache, names=np.array(names, dtype=object), dino=np.stack([have[n][0] for n in names]),
                 clip=np.stack([have[n][1] for n in names]))
    return have


def boot_mean(x, n=5000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    return x.mean(), *np.percentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    out = root / "preserve"
    out.mkdir(exist_ok=True)
    groups = GROUPS.split(",")
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")} for g in groups}
    photos = list(rows[BASE])
    key = {g: {p: job_key(p, text_of(rows[g][p]["actions"])) for p in photos} for g in groups}
    aspect = set(json.load(open(root / "edits_aspect" / "photos.json")))
    aspect_groups = ["paper_beta0", "orig_per_image", "flux_empty"]

    paths = {}
    for p in photos:
        paths[f"orig/{p}"] = resolve_dataset_image_path("ppr10k", p)
        paths[f"tgt/{p}"] = resolve_dataset_image_path("ppr10k", rows[BASE][p]["target_image_path"])
        for g in groups:
            paths[f"edit/{key[g][p]}"] = root / "edits" / f"{key[g][p]}.png"
        if p in aspect:
            for g in aspect_groups:
                paths[f"aspect/{key[g][p]}"] = root / "edits_aspect" / f"{key[g][p]}.png"
    E = embed(paths, out / "emb.npz")

    def sim(a, b):
        return float(E[a][0] @ E[b][0]), float(E[a][1] @ E[b][1])

    scenes = [p.split("/")[0] for p in photos]
    rng = np.random.default_rng(0)
    other = {}
    for p, sc in zip(photos, scenes):
        while True:
            q = photos[rng.integers(len(photos))]
            if q.split("/")[0] != sc:
                other[p] = q
                break
    ref_t = {p: sim(f"orig/{p}", f"tgt/{p}") for p in photos}
    ref_o = {p: sim(f"orig/{p}", f"orig/{other[p]}") for p in photos}
    S = {g: {p: sim(f"orig/{p}", f"edit/{key[g][p]}") for p in photos} for g in groups}

    L = [f"{len(photos)} photos. cosine similarity to the original (higher = more preserved)", "",
         "[1] by group                DINO    CLIP   unrecognisable*   DINO diff to paper_beta0"]
    for name, d in (("(teacher re-shoot)", ref_t), ("(other scene)", ref_o)):
        L.append(f"  {name:22s} {np.mean([d[p][0] for p in photos]):.3f}   {np.mean([d[p][1] for p in photos]):.3f}")
    for g in groups:
        dn = np.array([S[g][p][0] for p in photos]); cl = np.array([S[g][p][1] for p in photos])
        unrec = np.mean([S[g][p][0] < ref_t[p][0] for p in photos])
        s = f"  {g:22s} {dn.mean():.3f}   {cl.mean():.3f}   {unrec:6.0%}"
        if g != BASE:
            m, lo, hi = boot_mean(dn - np.array([S[BASE][p][0] for p in photos]))
            s += f"            {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        L.append(s)
    L.append("  * DINO similarity lower than the teacher's re-shoot of the same scene")

    ap = [p for p in photos if p in aspect]
    L += ["", f"[2] same-aspect run ({len(ap)} photos): DINO / CLIP, square output on the same photos in brackets"]
    for g in aspect_groups:
        a = [sim(f"orig/{p}", f"aspect/{key[g][p]}") for p in ap]
        b = [S[g][p] for p in ap]
        L.append(f"  {g:22s} {np.mean([x[0] for x in a]):.3f} / {np.mean([x[1] for x in a]):.3f}   "
                 f"[{np.mean([x[0] for x in b]):.3f} / {np.mean([x[1] for x in b]):.3f}]")

    # memorability
    scores = read_scores(root / "edits")
    src = {p: rows[BASE][p]["source_score"] for p in photos}
    edits = {}
    for g in groups:
        for p in photos:
            k = key[g][p]
            edits.setdefault(k, {"photo": p, "groups": [], "dino": S[g][p][0], "clip": S[g][p][1],
                                 "rm": 100 * (scores[k] - src[p]) / src[p]})["groups"].append(g)
    byp = collections.defaultdict(list)
    for e in edits.values():
        byp[e["photo"]].append(e)

    def slope(ps):
        x, y = [], []
        for p in ps:
            fx = np.array([e["dino"] for e in byp[p]]); fy = np.array([e["rm"] for e in byp[p]])
            x += list(fx - fx.mean()); y += list(fy - fy.mean())
        x, y = np.array(x), np.array(y)
        return (x * y).sum() / (x * x).sum() * 0.1  # per +0.1 DINO similarity

    ps = list(byp)
    b = [slope(list(rng.choice(ps, len(ps)))) for _ in range(2000)]
    L += ["", "[3] preservation vs memorability (unique edits, all groups incl. empty)",
          f"  within the same photo: RM change per +0.1 DINO similarity {slope(ps):+.2f}% "
          f"[{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"]
    allv = sorted(edits.values(), key=lambda e: e["dino"])
    t = len(allv) // 3
    for name, s in (("least preserved third", allv[:t]), ("middle third", allv[t:2 * t]), ("most preserved third", allv[2 * t:])):
        L.append(f"  {name:22s} DINO {np.mean([e['dino'] for e in s]):.3f}   RM {np.mean([e['rm'] for e in s]):+.2f}%   "
                 f"IR {np.mean([e['rm'] > 0 for e in s]):.0%}")

    # follow judge
    judged = [json.loads(l) for l in open(root / "follow" / "judged.jsonl")]
    cl = collections.defaultdict(list)
    for r in judged:
        if not r["control"] and r["category"] in CATS:
            cl[Path(r["edit"]).stem].append(r["answer"] == "yes")
    L += ["", "[4] by follow-judge status (posing/semantics clauses)"]
    for st in ("followed", "partial", "failed"):
        es = [e for k, e in edits.items() if k in cl and
              {"followed": all(cl[k]), "failed": not any(cl[k]), "partial": any(cl[k]) and not all(cl[k])}[st]]
        L.append(f"  {st:9s} n={len(es):4d}   DINO {np.mean([e['dino'] for e in es]):.3f}   "
                 f"CLIP {np.mean([e['clip'] for e in es]):.3f}   RM {np.mean([e['rm'] for e in es]):+.2f}%")

    with open(out / "per_edit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edit", "photo", "groups", "dino", "clip", "rm", "teacher_dino"])
        for k, e in edits.items():
            w.writerow([k, e["photo"], "|".join(e["groups"]), f"{e['dino']:.4f}", f"{e['clip']:.4f}", f"{e['rm']:.3f}",
                        f"{ref_t[e['photo']][0]:.4f}"])
    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
