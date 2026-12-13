"""Write the dataset.jsonl of every comparison group for the image-editing evaluation.

Nothing is generated: each group copies rows of finished runs. Groups with a
per-image beta predict from the image alone whether the teacher would mostly
suggest posing (ridge on image_only activations, train split, same as pred_bin in
per_image_beta.py) and take the row of the "posing" run or of the "other" run.

All groups cover the same images (those with image features), so IR/RM are
comparable. Output: experiments/steering_eval/<group>/dataset.jsonl

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/assemble_groups.py
"""

import json
from collections import Counter

import numpy as np
import torch

from src.analysis.steering_direction.analyze_directions import FeatureSpace, label_samples, ridge_predict
from src.analysis.steering_direction.analyze_slider import load_run
from src.analysis.steering_direction.per_image_beta import frac4_llm
from src.utils._runtime_paths import resolve_project_relative_path

# group -> (run if the image is predicted to need posing advice, run otherwise)
GROUPS = {
    "paper_beta0": ("beta_0", "beta_0"),
    "orig_fixed_m0p5": ("beta_m0p5", "beta_m0p5"),
    "dorth_fixed_m0p3": ("dorth_m0p3", "dorth_m0p3"),
    "orig_per_image": ("beta_p0p5", "beta_m0p5"),
    "dorth_per_image": ("dorth_p0p5", "dorth_m0p3"),
}
# group -> runs to choose from: take the run whose average posing share (over our own
# outputs, Gemma labels) is closest to the posing share predicted for the image
# (pred_cont in per_image_beta.py)
CONT_GROUPS = {"orig_per_image_cont": ["beta_m0p5", "beta_0", "beta_p0p5"]}


def predict_posing(acts_path, feat_key, seed):
    """{image: (needs posing?, predicted posing share)} for test images; threshold,
    lambda and quantile mapping come from train images only."""
    data = torch.load(resolve_project_relative_path(acts_path), weights_only=False)
    meta = data["meta"]
    tr = np.array([m["split"] == "train" for m in meta])
    y = label_samples(meta, None, "paper4")[1][tr, 0]
    X = data["acts"]["image_only"][feat_key].float().numpy()
    fs = FeatureSpace(X[tr])
    Ftr, Fte = fs(X[tr]), fs(X[~tr])
    folds = np.array_split(np.random.default_rng(seed).permutation(len(Ftr)), 5)

    def oof(lam):
        out = np.zeros(len(Ftr))
        for f in range(5):
            trf = np.concatenate([folds[j] for j in range(5) if j != f])
            out[folds[f]] = ridge_predict(Ftr[trf], y[trf], Ftr[folds[f]], lam)
        return out

    lam = min((1e1, 1e2, 1e3, 1e4, 1e5), key=lambda l: ((oof(l) - y) ** 2).mean())
    p, ref = ridge_predict(Ftr, y, Fte, lam), np.sort(oof(lam))
    target = np.quantile(y, np.clip(np.searchsorted(ref, p) / len(ref), 0, 1))
    test = [m["source_image_path"] for m, t in zip(meta, tr) if not t]
    return {img: (bool(f), float(t)) for img, f, t in zip(test, p > np.median(ref), target)}


def main(
    acts_path: str = "experiments/steering_direction/paired_acts_lowest_L8-12-16-20.pt",
    feat_key: str = "mean_prompt/12",
    out_dir: str = "experiments/steering_eval",
    llm_labels: str = "experiments/steering_direction/llm_eval/llm_labels.json",
    seed: int = 0,
):
    pred = predict_posing(acts_path, feat_key, seed)
    needs = {p: f for p, (f, _) in pred.items()}
    labels = json.load(open(resolve_project_relative_path(llm_labels)))
    runs = {r: load_run(f"steering_slider/{r}") for pair in GROUPS.values() for r in pair}
    images = [p for p in runs["beta_0"] if p in needs and all(p in r for r in runs.values())]
    print(f"{len(images)} images, predicted to need posing advice: {np.mean([needs[p] for p in images]):.2f}")
    for group, (pos, other) in GROUPS.items():
        d = resolve_project_relative_path(out_dir) / group
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "dataset.jsonl", "w") as f:
            for p in images:
                f.write(json.dumps(runs[pos if needs[p] else other][p]) + "\n")
        print(f"  {group:17s} -> {d / 'dataset.jsonl'}")
    for group, names in CONT_GROUPS.items():
        share = np.array([np.nanmean([frac4_llm(labels[r][p]["category"])[0] for p in images]) for r in names])
        pick = {p: names[int(np.argmin(np.abs(share - pred[p][1])))] for p in images}
        d = resolve_project_relative_path(out_dir) / group
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "dataset.jsonl", "w") as f:
            for p in images:
                f.write(json.dumps(runs[pick[p]][p]) + "\n")
        got = np.nanmean([frac4_llm(labels[pick[p]][p]["category"])[0] for p in images])
        print(f"  {group:17s} -> {d / 'dataset.jsonl'}  runs {dict(Counter(pick.values()))}, posing share {got:.2f}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
