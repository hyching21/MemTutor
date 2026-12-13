"""IR / RM of every comparison group from the edits finished so far.

Safe to run while edit_eval.py is still running: it scores on the CPU. Only photos whose
edits are finished for ALL groups are counted, so the groups stay comparable.

  IR    share of photos whose memorability score went up after the edit
  RM    mean relative change of the score
  diff  paired difference to paper_beta0 (same photos), 95% bootstrap interval

When every edit is finished it also writes experiments/steering_eval/metrics_input/, which
the authors' src/analysis/editing_metrics.py can read.

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/edit_report.py

Aspect-ratio check: the same groups and photos, square (authors' setting) vs photo aspect ratio:
    ... edit_report.py --edits=edits_aspect --groups=paper_beta0,orig_per_image,flux_empty
    ... edit_report.py --edits=edits --photos_from=edits_aspect --groups=paper_beta0,orig_per_image,flux_empty
"""

import glob
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the GPUs are busy editing
import src.analysis.steering_direction.hf_cache  # noqa: E402,F401

import numpy as np
import torch

from src.analysis.steering_direction.edit_eval import GROUPS, job_key, text_of
from src.utils._runtime_paths import resolve_project_relative_path

BASE = "paper_beta0"


def read_scores(edits):
    """GPU scores of finished shards win over the CPU scores made here."""
    s = {}
    for f in [edits / "partial_scores.jsonl", *sorted(glob.glob(str(edits / "scores_*.jsonl")))]:
        if os.path.exists(f):
            s.update({(r := json.loads(l))["key"]: r["score"] for l in open(f)})
    return s


def score_missing(keys, edits, scores):
    from PIL import Image

    from src.models.target_predictor.model_factory import get_model

    torch.set_num_threads(8)
    predictor = get_model({"model": {"provider": "ours", "mlp_checkpoint_path":
                                     "ckpt/target_predictor/memorability/ours/model_weights.pth"}})
    with open(edits / "partial_scores.jsonl", "a") as f:
        for i, k in enumerate(keys, 1):
            scores[k] = min(max(float(predictor.predict(Image.open(edits / f"{k}.png")).item()), 0.0), 1.0)
            f.write(json.dumps({"key": k, "score": scores[k]}) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"scored {i}/{len(keys)}", flush=True)


def ci(x, n=5000):
    r = np.random.default_rng(0)
    return np.percentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def main(root: str = "experiments/steering_eval", edits: str = "edits", groups: str = GROUPS,
         photos_from: str | None = None):
    """edits: folder of edited images; photos_from: only the photos listed in <photos_from>/photos.json."""
    root = resolve_project_relative_path(root)
    main_run = edits == "edits" and groups == GROUPS and photos_from is None
    edits, groups = root / edits, (groups.split(",") if isinstance(groups, str) else list(groups))
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")} for g in groups}
    key = {g: {p: job_key(p, text_of(r["actions"])) for p, r in rows[g].items()} for g in groups}
    photos = list(rows[BASE])
    subset_file = root / photos_from / "photos.json" if photos_from else edits / "photos.json"
    if subset_file.exists():
        subset = set(json.load(open(subset_file)))
        photos = [p for p in photos if p in subset]
    have = {os.path.basename(f)[:-4] for f in glob.glob(str(edits / "*.png"))}
    groups = [g for g in groups if have & set(key[g].values())]  # leave out groups that have not started
    done = [p for p in photos if all(key[g][p] in have for g in groups)]
    print(f"edits finished: {len(have)}/{len({k for g in groups for k in key[g].values()})};  "
          f"photos finished for all {len(groups)} groups: {len(done)}/{len(photos)}", flush=True)
    if not done:
        print("no photo is finished for all groups yet, try again later")
        return
    scores = read_scores(edits)
    if todo := sorted({key[g][p] for g in groups for p in done} - set(scores)):
        score_missing(todo, edits, scores)

    src = np.array([rows[BASE][p]["source_score"] for p in done])
    S = {g: np.array([scores[key[g][p]] for p in done]) for g in groups}
    up = {g: (S[g] > src).astype(float) for g in groups}
    rm = {g: (S[g] - src) / src for g in groups}
    lines = [f"{len(done)} photos" + ("" if len(done) == len(photos) else "  (PARTIAL, will still change)"),
             f"{'group':20s} {'IR':>6s} {'RM':>7s}   {'IR diff to ' + BASE:>28s}   {'RM diff to ' + BASE:>28s}"]
    for g in groups:
        s = f"{g:20s} {100 * up[g].mean():5.1f}% {100 * rm[g].mean():+6.2f}%"
        if g != BASE:
            for x in (up[g] - up[BASE], rm[g] - rm[BASE]):
                lo, hi = ci(100 * x)
                s += f"   {100 * x.mean():+7.2f} [{lo:+7.2f}, {hi:+7.2f}]".rjust(31)
        lines.append(s)
    print("\n".join(lines))
    if len(done) == len(photos) and not main_run:
        name = f"report_{photos_from}_photos.txt" if photos_from else "report.txt"
        (edits / name).write_text("\n".join(lines) + "\n")
    if len(done) == len(photos) and main_run:  # a partial report never replaces a complete one
        (root / "report.txt").write_text("\n".join(lines) + "\n")
        for g in groups:
            d = root / "metrics_input" / g / "final"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "dataset.jsonl", "w") as f:
                for p in photos:
                    f.write(json.dumps({"entry_input": rows[g][p], "generated_image_path": f"{key[g][p]}.png",
                                        "target_score": scores[key[g][p]]}) + "\n")
        print(f"wrote {root / 'metrics_input'} for src/analysis/editing_metrics.py")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
