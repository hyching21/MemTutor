"""Summarise llm_labels.json (from llm_label.py) per run and draw the blind
sample for human annotation.

Shares are means over images of the per-image clause fractions, "none" clauses
(nothing changes) excluded. corr = Spearman between the posing share of the
output and of the teacher for the same image.

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/llm_report.py
    ... --sample=True    also writes human_actions.csv / human_outputs.csv (+ human_key.json)
"""

import csv
import json

import numpy as np

from src.analysis.steering_direction.analyze_slider import PAPER4_CATS, rank_corr
from src.analysis.steering_direction.per_image_beta import frac4_llm
from src.utils._runtime_paths import resolve_project_relative_path


def boot(x, n=2000):
    r = np.random.default_rng(0)
    return np.percentile([r.choice(x, len(x)).mean() for _ in range(n)], [2.5, 97.5])


def report(L):
    paths = list(L["teacher"])
    F = {s: np.array([frac4_llm(L[s][p]["category"]) for p in paths]) for s in L}
    lines = [f"{'source':11s} {'posing [95% CI]':>19s} " + " ".join(f"{c:>9s}" for c in PAPER4_CATS[1:])
             + f" {'corr':>6s} {'specific':>8s} {'partial':>7s} {'vague':>6s} {'no-change':>9s}"
             f" {'describe':>8s} {'refusal':>7s} {'rm_person':>9s} {'fail':>5s}"]
    for s, per in L.items():
        f = F[s]
        x = f[~np.isnan(f[:, 0]), 0]
        lo, hi = boot(x)
        ok = ~np.isnan(f[:, 0]) & ~np.isnan(F["teacher"][:, 0])
        corr = rank_corr(f[ok, 0], F["teacher"][ok, 0])
        spec = [v for p in paths for v in per[p]["specificity"]]
        cat = [v for p in paths for v in per[p]["category"]]
        val = [per[p]["validity"] for p in paths]
        sh = lambda v, k: v.count(k) / len(v)
        lines.append(
            f"{s:11s} {x.mean():5.2f} [{lo:.2f}, {hi:.2f}] " + " ".join(f"{np.nanmean(f[:, k]):9.2f}" for k in (1, 2, 3))
            + f" {corr:+6.2f} {sh(spec, 'specific'):8.2f} {sh(spec, 'partial'):7.2f} {sh(spec, 'vague'):6.2f} {sh(cat, 'none'):9.2f}"
            f" {sh(val, 'describe'):8.2f} {sh(val, 'refusal'):7.2f} {sh(val, 'remove_subject'):9.2f} {1 - sh(val, 'valid'):5.2f}")
    return "\n".join(lines)


def draw_sample(L, out, n_actions, n_outputs, seed):
    """Balanced over source x LLM label; the CSVs show neither."""
    rng = np.random.default_rng(seed)

    def balanced(rows, n):  # rows: (stratum, record); round-robin over strata
        pools = {}
        for i in rng.permutation(len(rows)):
            pools.setdefault(rows[i][0], []).append(rows[i][1])
        order, picked, seen = sorted(pools), [], set()
        while len(picked) < n and any(pools.values()):
            for k in order:
                while pools[k]:
                    r = pools[k].pop()
                    if r["text"] not in seen:
                        seen.add(r["text"])
                        picked.append(r)
                        break
                if len(picked) == n:
                    break
        return [picked[i] for i in rng.permutation(len(picked))]

    acts = [((s, c), {"source": s, "image": p, "text": a, "category": c, "specificity": sp})
            for s, per in L.items() for p, d in per.items()
            for a, c, sp in zip(d["actions"], d["category"], d["specificity"])]
    raw = json.load(open(out / "items.json"))
    outs = [((s, d["validity"]), {"source": s, "image": p, "text": " ".join(raw[s][p]["raw"].split()), "validity": d["validity"]})
            for s, per in L.items() if s != "teacher" for p, d in per.items()]
    A, O = balanced(acts, n_actions), balanced(outs, n_outputs)
    for name, rows, cols in (("human_actions", A, ["category", "specificity"]), ("human_outputs", O, ["validity"])):
        if (out / f"{name}.csv").exists():
            raise FileExistsError(f"{out / name}.csv exists (may hold annotations); move it first")
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "text"] + cols)
            w.writerows([i, r["text"]] + [""] * len(cols) for i, r in enumerate(rows, 1))
    json.dump({"actions": A, "outputs": O}, open(out / "human_key.json", "w"), indent=1, ensure_ascii=False)


def main(out_dir: str = "experiments/steering_direction/llm_eval", sample: bool = False,
         n_actions: int = 150, n_outputs: int = 40, seed: int = 0):
    out = resolve_project_relative_path(out_dir)
    L = json.load(open(out / "llm_labels.json"))
    text = report(L)
    print(text)
    (out / "llm_report.txt").write_text(text + "\n")
    if sample:
        draw_sample(L, out, n_actions, n_outputs, seed)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
