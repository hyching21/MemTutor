"""Text and image metrics of dorth_fallback against the paper (paper_beta0) and dorth_fixed_m0p3.

Same definitions as template_eval.py (repeated clauses, own-photo rank, cross-photo similarity),
preserve_eval.py (DINO / CLIP similarity to the original) and aesthetic_eval.py. Embeddings of
photos and edits come from preserve/emb.npz; only edits missing there are embedded (CPU is enough).

Output: experiments/steering_eval/dorth_fallback/metrics.txt (and emb.npz for the new edits)

    bash scripts/schedule_python.sh src/analysis/steering_direction/fallback_metrics.py
"""

import json
from collections import Counter

import src.analysis.steering_direction.hf_cache  # noqa: F401

import numpy as np
import torch

from src.analysis.steering_direction.aesthetic_eval import MLP
from src.analysis.steering_direction.edit_eval import job_key, text_of
from src.analysis.steering_direction.llm_label import split_clauses
from src.analysis.steering_direction.preserve_eval import embed
from src.analysis.steering_direction.template_eval import CLIP, norm
from src.utils._runtime_paths import resolve_project_relative_path

GROUPS = ["paper_beta0", "dorth_fixed_m0p3", "dorth_fallback"]


def main(root: str = "experiments/steering_eval"):
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(16)
    root = resolve_project_relative_path(root)
    out = root / "dorth_fallback"
    text = {g: {(r := json.loads(l))["source_image_path"]: text_of(r["actions"]) for l in open(root / g / "dataset.jsonl")} for g in GROUPS}
    photos = list(text[GROUPS[0]])
    key = {g: [f"edit/{job_key(p, text[g][p])}" for p in photos] for g in GROUPS}
    z = np.load(root / "preserve" / "emb.npz", allow_pickle=True)
    E = dict(zip(z["names"], zip(z["dino"], z["clip"])))
    new = {k: root / "edits" / f"{k[5:]}.png" for g in GROUPS for k in key[g] if k not in E}
    print(len(new), "new edits to embed", flush=True)
    E.update(embed(new, out / "emb.npz"))
    mlp = MLP()
    mlp.load_state_dict(torch.load(resolve_project_relative_path("ckpt/aesthetic/sac+logos+ava1-l14-linearMSE.pth"), map_location="cpu"))
    mlp.eval()

    def aes(names):
        with torch.no_grad():
            return mlp(torch.tensor(np.stack([E[n][1] for n in names]), dtype=torch.float32)).squeeze(1).numpy()

    model, proc = CLIPModel.from_pretrained(CLIP).eval(), CLIPProcessor.from_pretrained(CLIP)
    orig = [f"orig/{p}" for p in photos]
    I, D = np.stack([E[o][1] for o in orig]), np.stack([E[o][0] for o in orig])
    n, M = len(photos), {}
    for g in GROUPS:
        C = [split_clauses([text[g][p]]) for p in photos]
        flat = [c for x in C for c in x]
        with torch.no_grad():
            T = torch.cat([torch.nn.functional.normalize(model.get_text_features(**proc(
                text=flat[i:i + 256], return_tensors="pt", padding=True, truncation=True, max_length=77)), dim=-1)
                for i in range(0, len(flat), 256)]).numpy()
        own = np.repeat(np.arange(n), [len(x) for x in C])
        V = np.stack([T[own == i].mean(0) for i in range(n)])
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        S = V @ I.T
        cnt = Counter(c for x in C for c in {norm(c) for c in x})
        M[g] = {"repeated clauses (low)": np.array([np.mean([cnt[norm(c)] >= 5 for c in x]) for x in C]),
                "cross-photo similarity (low)": ((V @ V.T).sum(1) - 1) / (n - 1),
                "own-photo rank (high)": 1 - (S > np.diag(S)[:, None]).sum(1) / (n - 1),
                "own photo in top 10 (high)": ((S > np.diag(S)[:, None]).sum(1) < 10).astype(float),
                "DINO similarity (high)": (D * np.stack([E[k][0] for k in key[g]])).sum(1),
                "CLIP similarity (high)": (I * np.stack([E[k][1] for k in key[g]])).sum(1),
                "aesthetic change (high)": aes(key[g]) - aes(orig),
                "words per suggestion": np.array([len(text[g][p].split()) for p in photos], float)}
        print(g, "most repeated:", cnt.most_common(3), "distinct clauses", len(cnt), "of", len(flat))
    idx = np.random.default_rng(0).integers(0, n, (10000, n))
    L = [f"{n} photos. Mean, and difference to paper_beta0 with 95% interval"]
    L.append(f"{'':30s}" + "".join(f"{g:>34s}" for g in GROUPS))
    for m in M[GROUPS[0]]:
        s = f"{m:30s}"
        for g in GROUPS:
            c = f"{M[g][m].mean():.3f}"
            if g != GROUPS[0]:
                d = M[g][m] - M[GROUPS[0]][m]
                lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                c += f" ({d.mean():+.3f} [{lo:+.3f},{hi:+.3f}])"
            s += f"{c:>34s}"
        L.append(s)
    print("\n".join(L))
    (out / "metrics.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
