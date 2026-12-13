"""How templated (over-normalized) are each group's suggestions? Text + original photos only.

For every group (and the teacher, as reference) on the same photos:

  cross-photo sim   mean cosine between this photo's suggestion and the suggestions the same
                    method gave to the OTHER photos (CLIP text embeddings, clause-averaged).
                    High = the method says the same thing whatever the photo.
  repeated clauses  share of clauses whose normalized text appears for >= 5 different photos
  own-photo rank    CLIP image-text retrieval: where the suggestion's own photo ranks among all
                    photos (percentile, 1 = top, chance 0.5). High = the suggestion mentions
                    things that are in this photo.
  top-10 hit        own photo among the 10 best matching photos (chance 10/N)

Diffs to paper_beta0 are paired over photos with a 95% bootstrap interval.
CLIP reads at most 77 tokens, so each clause is embedded on its own and averaged.

Output: experiments/steering_eval/template/report.txt and per_photo.csv

Usage (from project root; CPU is enough):
    bash scripts/schedule_python.sh src/analysis/steering_direction/template_eval.py
"""

import json
import os
import re
from collections import Counter

import src.analysis.steering_direction.hf_cache  # noqa: E402,F401

import numpy as np
import torch

from src.analysis.steering_direction.edit_eval import text_of
from src.analysis.steering_direction.llm_label import split_clauses
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

GROUPS = "paper_beta0,orig_fixed_m0p5,dorth_fixed_m0p3,orig_per_image,dorth_per_image,orig_per_image_cont"
BASE = "paper_beta0"
CLIP = "openai/clip-vit-large-patch14"


def norm(c):
    return re.sub(r"[^a-z ]", "", c.lower()).strip()


def load(root, groups):
    """{group: {photo: [clauses]}} on the photos every group and the teacher have."""
    C = {}
    for g in groups:
        C[g] = {(r := json.loads(l))["source_image_path"]: split_clauses([text_of(r["actions"])])
                for l in open(root / g / "dataset.jsonl")}
    L = json.load(open(resolve_project_relative_path("experiments/steering_direction/llm_eval/llm_labels.json")))
    C["teacher"] = {p: d["actions"] for p, d in L["teacher"].items()}
    photos = [p for p in C[BASE] if all(C[g].get(p) for g in C)]
    return {g: {p: C[g][p] for p in photos} for g in C}, photos


def main(root: str = "experiments/steering_eval", groups: str = GROUPS, device: str = "cpu"):
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    root = resolve_project_relative_path(root)
    out = root / "template"
    out.mkdir(exist_ok=True)
    C, photos = load(root, groups.split(","))
    n = len(photos)
    torch.set_num_threads(16)
    model = CLIPModel.from_pretrained(CLIP).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP)

    @torch.no_grad()
    def embed_text(texts):
        E = []
        for i in range(0, len(texts), 256):
            b = proc(text=texts[i:i + 256], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            E.append(torch.nn.functional.normalize(model.get_text_features(**b), dim=-1).cpu())
        return torch.cat(E).numpy()

    with torch.no_grad():
        I = []
        for i in range(0, n, 32):
            ims = [Image.open(resolve_dataset_image_path("ppr10k", p)).convert("RGB") for p in photos[i:i + 32]]
            I.append(torch.nn.functional.normalize(model.get_image_features(**proc(images=ims, return_tensors="pt").to(device)), dim=-1).cpu())
        I = torch.cat(I).numpy()

    per = {}
    for g, d in C.items():
        clauses = [c for p in photos for c in d[p]]
        E = embed_text(clauses)
        T, k = [], 0
        for p in photos:
            m = len(d[p])
            v = E[k:k + m].mean(0)
            T.append(v / np.linalg.norm(v))
            k += m
        T = np.array(T)
        sim = T @ T.T
        cross = (sim.sum(1) - 1) / (n - 1)
        S = T @ I.T  # suggestion x photo
        own = np.diag(S)
        rank_pct = 1 - (S > own[:, None]).sum(1) / (n - 1)
        top10 = ((S > own[:, None]).sum(1) < 10).astype(float)
        photos_of = Counter()
        for p in photos:
            photos_of.update({norm(c) for c in d[p]})
        rep = np.array([np.mean([photos_of[norm(c)] >= 5 for c in d[p]]) for p in photos])
        per[g] = {"cross": cross, "rep": rep, "rank": rank_pct, "top10": top10}
        per[g]["top_clauses"] = photos_of.most_common(3)

    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, (5000, n))
    names = {"cross": "cross-photo sim", "rep": "repeated clauses", "rank": "own-photo rank", "top10": "top-10 hit"}
    lines = [f"{n} photos. cross-photo sim / repeated clauses: lower = less templated. "
             f"own-photo rank / top-10 hit: higher = more about this photo (chance 0.50 / {10 / n:.3f})", ""]
    lines.append(f"{'group':20s}" + "".join(f"{names[m]:>34s}" for m in names))
    for g in per:
        s = f"{g:20s}"
        for m in names:
            x = per[g][m]
            cell = f"{x.mean():.3f}"
            if g != BASE:
                dd = x - per[BASE][m]
                lo, hi = np.percentile(dd[idx].mean(1), [2.5, 97.5])
                cell += f" ({dd.mean():+.3f} [{lo:+.3f},{hi:+.3f}])"
            s += f"{cell:>34s}"
        lines.append(s)
    lines += ["", "most repeated clauses (number of photos):"]
    lines += [f"  {g:20s} " + " | ".join(f"{c[:50]} ({k})" for c, k in per[g]["top_clauses"]) for g in per]
    print("\n".join(lines))
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    with open(out / "per_photo.csv", "w") as f:
        f.write("photo,group," + ",".join(names) + "\n")
        for g in per:
            for i, p in enumerate(photos):
                f.write(f"{p},{g}," + ",".join(f"{per[g][m][i]:.4f}" for m in names) + "\n")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
