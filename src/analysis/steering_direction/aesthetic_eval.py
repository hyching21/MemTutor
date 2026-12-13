"""Aesthetics: does the FLUX edit make the photo look better?

LAION improved aesthetic predictor (sac+logos+ava1-l14-linearMSE, an MLP on normalized
CLIP ViT-L/14 image embeddings, score about 1-10). The CLIP embeddings are the ones
preserve_eval.py cached in experiments/steering_eval/preserve/emb.npz (run that first), so
this needs no GPU. Like there, the original is seen as its central square.

Weights: ckpt/aesthetic/sac+logos+ava1-l14-linearMSE.pth from
https://github.com/christophschuhmann/improved-aesthetic-predictor

Sections
  [1] by group: mean aesthetic of the edits, change vs the original, share improved,
      paired diff to paper_beta0; teacher re-shoot for reference
  [2] same-aspect run (100 photos)
  [3] aesthetics vs memorability and preservation (unique edits, within-photo slopes)

Output: experiments/steering_eval/aesthetic/report.txt
"""

import collections
import json

import numpy as np
import torch

from src.analysis.steering_direction.edit_eval import GROUPS, job_key, text_of
from src.analysis.steering_direction.edit_report import BASE, read_scores
from src.utils._runtime_paths import resolve_project_relative_path


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(768, 1024), torch.nn.Dropout(0.2), torch.nn.Linear(1024, 128), torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64), torch.nn.Dropout(0.1), torch.nn.Linear(64, 16), torch.nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x)


def boot_mean(x, n=5000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    return x.mean(), *np.percentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def within_slope(byp, fx, fy, rng, scale=1.0):
    def slope(ps):
        x, y = [], []
        for p in ps:
            a = np.array([e[fx] for e in byp[p]]); b = np.array([e[fy] for e in byp[p]])
            x += list(a - a.mean()); y += list(b - b.mean())
        x, y = np.array(x), np.array(y)
        return (x * y).sum() / (x * x).sum() * scale
    ps = list(byp)
    b = [slope(list(rng.choice(ps, len(ps)))) for _ in range(2000)]
    return slope(ps), *np.percentile(b, [2.5, 97.5])


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    out = root / "aesthetic"
    out.mkdir(exist_ok=True)
    z = np.load(root / "preserve" / "emb.npz", allow_pickle=True)
    mlp = MLP()
    mlp.load_state_dict(torch.load(resolve_project_relative_path("ckpt/aesthetic/sac+logos+ava1-l14-linearMSE.pth"),
                                   map_location="cpu"))
    mlp.eval()
    with torch.no_grad():
        a = mlp(torch.tensor(z["clip"], dtype=torch.float32)).squeeze(1).numpy()
    A = dict(zip(z["names"], a))
    D = dict(zip(z["names"], z["dino"]))

    groups = GROUPS.split(",")
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")} for g in groups}
    photos = list(rows[BASE])
    key = {g: {p: job_key(p, text_of(rows[g][p]["actions"])) for p in photos} for g in groups}
    o = np.array([A[f"orig/{p}"] for p in photos])
    t = np.array([A[f"tgt/{p}"] for p in photos])

    L = [f"{len(photos)} photos. LAION aesthetic score (about 1-10, higher = better looking)",
         f"original photos: mean {o.mean():.2f}", "",
         "[1] by group                 mean   change vs orig        improved   change diff to paper_beta0"]
    m, lo, hi = boot_mean(t - o)
    L.append(f"  {'(teacher re-shoot)':22s} {t.mean():.2f}   {m:+.3f} [{lo:+.3f}, {hi:+.3f}]   {np.mean(t > o):5.0%}")
    E = {g: np.array([A[f"edit/{key[g][p]}"] for p in photos]) for g in groups}
    for g in groups:
        m, lo, hi = boot_mean(E[g] - o)
        s = f"  {g:22s} {E[g].mean():.2f}   {m:+.3f} [{lo:+.3f}, {hi:+.3f}]   {np.mean(E[g] > o):5.0%}"
        if g != BASE:
            m, lo, hi = boot_mean(E[g] - E[BASE])
            s += f"     {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        L.append(s)

    aspect = set(json.load(open(root / "edits_aspect" / "photos.json")))
    ap = [p for p in photos if p in aspect]
    L += ["", f"[2] same-aspect run ({len(ap)} photos): change vs original, square output on the same photos in brackets"]
    for g in ("paper_beta0", "orig_per_image", "flux_empty"):
        x = np.mean([A[f"aspect/{key[g][p]}"] - A[f"orig/{p}"] for p in ap])
        y = np.mean([A[f"edit/{key[g][p]}"] - A[f"orig/{p}"] for p in ap])
        L.append(f"  {g:22s} {x:+.3f}   [{y:+.3f}]")

    scores = read_scores(root / "edits")
    src = {p: rows[BASE][p]["source_score"] for p in photos}
    edits = {}
    for g in groups:
        for p in photos:
            k = key[g][p]
            edits.setdefault(k, {"photo": p, "aes": A[f"edit/{k}"] - A[f"orig/{p}"],
                                 "dino": float(D[f"orig/{p}"] @ D[f"edit/{k}"]),
                                 "rm": 100 * (scores[k] - src[p]) / src[p]})
    byp = collections.defaultdict(list)
    for e in edits.values():
        byp[e["photo"]].append(e)
    rng = np.random.default_rng(0)
    L += ["", "[3] relations (unique edits, within the same photo)"]
    m, lo, hi = within_slope(byp, "aes", "rm", rng)
    L.append(f"  RM change per +1 aesthetic point          {m:+.2f}% [{lo:+.2f}, {hi:+.2f}]")
    m, lo, hi = within_slope(byp, "dino", "aes", rng, 0.1)
    L.append(f"  aesthetic change per +0.1 DINO similarity {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    allv = list(edits.values())
    L.append(f"  across all edits: corr(aesthetic change, RM) {np.corrcoef([e['aes'] for e in allv], [e['rm'] for e in allv])[0, 1]:+.2f}")
    L.append(f"  corr(original aesthetic, original memorability) "
             f"{np.corrcoef(o, [src[p] for p in photos])[0, 1]:+.2f}")

    (out / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
