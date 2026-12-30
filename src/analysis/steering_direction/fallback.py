"""Check and fall back: per photo, the strongest dorth beta whose suggestion breaks no rule.

Start at beta = -0.3; if the suggestion breaks a rule of unusable_advice.py, try -0.2, then -0.1, then
0 (the paper). Nothing is generated again: the suggestions of the finished runs are reused.

  --build    writes experiments/steering_eval/dorth_fallback/dataset.jsonl (extra field "run")
  (default)  IR / RM of the group against paper_beta0 and dorth_fixed_m0p3, on all photos and on the
             photos whose suggestion was replaced; output dorth_fallback/report.txt

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/fallback.py --build
    EXTRA_ARGS="--groups=dorth_fallback" LOG_DIR=experiments/steering_eval/logs_fallback \
      bash src/analysis/steering_direction/run_edit_eval.sh "4 5 6 7"
    bash scripts/schedule_python.sh src/analysis/steering_direction/fallback.py
"""

import json
from collections import Counter

import numpy as np

from src.analysis.steering_direction.analyze_slider import load_run
from src.analysis.steering_direction.edit_eval import job_key, text_of
from src.analysis.steering_direction.unusable_advice import broken_rules
from src.utils._runtime_paths import resolve_project_relative_path

LADDER = ["dorth_m0p3", "dorth_m0p2", "dorth_m0p1", "beta_0"]
NAME = "dorth_fallback"


def main(root: str = "experiments/steering_eval", build: bool = False):
    root = resolve_project_relative_path(root)
    read = lambda g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")}
    if build:
        runs = {n: load_run(f"steering_slider/{n}") for n in LADDER}
        (root / NAME).mkdir(exist_ok=True)
        pick = {p: next((n for n in LADDER if not broken_rules(text_of(runs[n][p]["actions"]))), LADDER[-1])
                for p in read("paper_beta0")}
        with open(root / NAME / "dataset.jsonl", "w") as f:
            for p, n in pick.items():
                f.write(json.dumps({**runs[n][p], "run": n}) + "\n")
        print(len(pick), Counter(pick.values()))
        return

    from src.analysis.steering_direction.edit_report import ci, read_scores  # hides the GPUs

    from src.analysis.steering_direction.resmem_eval import score_all

    rows = {g: read(g) for g in ("paper_beta0", "dorth_fixed_m0p3", NAME)}
    photos = list(rows["paper_beta0"])
    key = {g: [job_key(p, text_of(r[p]["actions"])) for p in photos] for g, r in rows.items()}
    paper = read_scores(root / "edits")
    items = {f"edit/{k}": (root / "edits" / f"{k}.png", False) for ks in key.values() for k in ks}
    resmem = score_all(items, root / "resmem" / "scores.jsonl")
    lines = []
    for judge, src, S in (
        ("the paper's predictor", [rows["paper_beta0"][p]["source_score"] for p in photos],
         {g: np.array([paper[k] for k in ks]) for g, ks in key.items()}),
        ("ResMem", [resmem[f"orig/{p}"] for p in photos],
         {g: np.array([resmem[f"edit/{k}"] for k in ks]) for g, ks in key.items()})):
        lines += [f"=== scored by {judge} ==="] + compare(np.array(src), S, rows, photos, ci) + [""]
    (root / NAME / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def compare(src, S, rows, photos, ci):
    run = np.array([rows[NAME][p]["run"] for p in photos])
    lines = []
    for title, m in (("all photos", run != ""), ("replaced suggestions only", run != LADDER[0]),
                     ("  replaced by beta -0.2", run == LADDER[1]), ("  replaced by beta -0.1 or 0", (run == LADDER[2]) | (run == LADDER[3]))):
        lines.append(f"[{title}]  {m.sum()} photos")
        ir = {g: 100 * (S[g] > src)[m] for g in S}
        rm = {g: 100 * ((S[g] - src) / src)[m] for g in S}
        for g in S:
            lines.append(f"  {g:18s} IR {ir[g].mean():5.1f}%  RM {rm[g].mean():+6.2f}%")
        for g in ("paper_beta0", "dorth_fixed_m0p3"):
            s = f"  fallback - {g:18s}"
            for n, x in (("IR", ir), ("RM", rm)):
                d = x[NAME] - x[g] * 1.0
                lo, hi = ci(d)
                s += f"  {n} {d.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}]"
            lines.append(s)
    return lines


if __name__ == "__main__":
    import fire

    fire.Fire(main)
