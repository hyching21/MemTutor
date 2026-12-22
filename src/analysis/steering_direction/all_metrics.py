"""One table with every metric for the paper, dorth -0.3, dorth_fallback and (where it exists) the teacher.

Run after fallback.py, fallback_metrics.py, teacher_ppl.py and fallback_labels.py (label and judge).
Teacher columns: advice metrics use the teacher's text; image metrics use the real, more memorable
photo of the same scene ("target"); IR / RM are also given for FLUX edits made from the teacher's
advice (published by the authors).

Output: experiments/steering_eval/all_metrics.{txt,csv}

    CUDA_VISIBLE_DEVICES= bash scripts/schedule_python.sh src/analysis/steering_direction/all_metrics.py
"""

import csv
import glob
import json

import numpy as np

from src.analysis.steering_direction.analyze_slider import rank_corr
from src.analysis.steering_direction.edit_eval import job_key, text_of
from src.analysis.steering_direction.edit_report import read_scores
from src.analysis.steering_direction.per_image_beta import frac4_llm
from src.analysis.steering_direction.unusable_advice import broken_rules
from src.utils._runtime_paths import resolve_project_relative_path

G = ["paper_beta0", "dorth_fixed_m0p3", "dorth_fallback"]
LAB = {"paper_beta0": "beta_0", "dorth_fixed_m0p3": "dorth_m0p3"}


def jl(p):
    return [json.loads(x) for x in open(p)]


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    R = {g: {r["source_image_path"]: r for r in jl(root / g / "dataset.jsonl")} for g in G}
    photos = list(R[G[0]])
    n = len(photos)
    key = {g: [job_key(p, text_of(R[g][p]["actions"])) for p in photos] for g in G}
    L = json.load(open(resolve_project_relative_path("experiments/steering_direction/llm_eval/llm_labels.json")))
    lab = {g: L[s] for g, s in LAB.items()} | {"dorth_fallback": json.load(open(root / "dorth_fallback" / "labels.json")), "teacher": L["teacher"]}
    raw = json.load(open(resolve_project_relative_path("experiments/steering_direction/llm_eval/items.json")))["teacher"]

    M = {}  # metric -> group -> one value per photo (nan = none)
    put = lambda m, g, x: M.setdefault(m, {}).__setitem__(g, np.array(x, float))

    # images: both predictors
    S, rs = read_scores(root / "edits"), {r["name"]: r["score"] for r in jl(root / "resmem" / "scores.jsonl")}
    src = np.array([R[G[0]][p]["source_score"] for p in photos])
    tgt = np.array([R[G[0]][p]["target_score"] for p in photos])
    rsrc, rtgt = (np.array([rs[f"{k}/{p}"] for p in photos]) for k in ("orig", "tgt"))
    for g in G:
        a, b = np.array([S[k] for k in key[g]]), np.array([rs[f"edit/{k}"] for k in key[g]])
        put("IR %", g, 100 * (a > src)), put("RM %", g, 100 * (a - src) / src)
        put("IR % (ResMem)", g, 100 * (b > rsrc)), put("RM % (ResMem)", g, 100 * (b - rsrc) / rsrc)
    put("IR %", "teacher", 100 * (tgt > src)), put("RM %", "teacher", 100 * (tgt - src) / src)
    put("IR % (ResMem)", "teacher", 100 * (rtgt > rsrc)), put("RM % (ResMem)", "teacher", 100 * (rtgt - rsrc) / rsrc)
    pub = {r["entry_input"]["source_image_path"]: r["target_score"] for r in jl(root / "paper_artifact" / "teacher_oracle.jsonl")}
    e = np.array([pub.get(p, np.nan) for p in photos])
    ok = ~np.isnan(e)

    # perplexity of the teacher's advice
    P = {(r["run"], r["photo"]): r["ppl"] for r in jl(root / "teacher_ppl" / "scores.jsonl")}
    put("perplexity", G[0], [P["beta_0", p] for p in photos])
    put("perplexity", G[1], [P["dorth_m0p3", p] for p in photos])
    put("perplexity", G[2], [P[R[G[2]][p]["run"], p] for p in photos])

    # kind of advice
    F = {g: np.array([frac4_llm(lab[g][p]["category"]) for p in photos]) for g in lab}
    for i, c in enumerate(("posing", "content", "framing", "lighting")):
        for g in lab:
            put(f"{c} share %", g, 100 * F[g][:, i])
    for g in G:
        put("unusable advice %", g, [100 * bool(broken_rules(text_of(R[g][p]["actions"]))) for p in photos])
    put("unusable advice %", "teacher", [100 * bool(broken_rules(raw[p]["raw"])) for p in photos])

    # did FLUX do it: per clause, share "yes"
    J = {r["key"]: r["answer"] for r in jl(root / "follow" / "judged.jsonl") if not r["control"]}
    for f in glob.glob(str(root / "dorth_fallback" / "follow_[0-9].jsonl")):
        J.update({r["key"]: r["answer"] for r in jl(f)})
    clause = {}
    for g in G:
        per = []
        for p, k in zip(photos, key[g]):
            idx = [i for i, c in enumerate(lab[g][p]["category"]) if c != "none"]
            miss = [i for i in idx if f"{k}_{i}" not in J]
            assert not miss, (g, p, miss)
            per.append([J[f"{k}_{i}"] == "yes" for i in idx])
        clause[g] = per
        put("followed by FLUX %", g, [100 * np.mean(x) if x else np.nan for x in per])

    idx = np.random.default_rng(0).integers(0, n, (10000, n))
    rows = []

    def ci(d):
        lo, hi = np.nanpercentile(np.nanmean(d[idx], 1), [2.5, 97.5])
        return f"{np.nanmean(d):+.2f} [{lo:+.2f}, {hi:+.2f}]"

    for m, d in M.items():
        rows.append([m] + [f"{np.nanmean(d[g]):.2f}" if g in d else "-" for g in G + ["teacher"]] + [ci(d[g] - d[G[0]]) for g in G[1:]])

    # correlation of the posing share with the teacher's, over photos
    t = F["teacher"][:, 0]
    c = lambda g, i: (lambda x, y: rank_corr(x[~np.isnan(x + y)], y[~np.isnan(x + y)]))(F[g][i, 0], t[i])
    B = {g: np.array([c(g, i) for i in idx[:2000]]) for g in G}
    all_ = np.arange(n)
    dif = lambda g: f"{c(g, all_) - c(G[0], all_):+.2f} [{np.percentile(B[g] - B[G[0]], 2.5):+.2f}, {np.percentile(B[g] - B[G[0]], 97.5):+.2f}]"
    rows.append(["posing share, corr with teacher"] + [f"{c(g, all_):+.2f}" for g in G] + ["1"] + [dif(g) for g in G[1:]])

    # already computed elsewhere (teacher values: template / preserve / aesthetic report.txt)
    T = {"repeated clauses (low)": ".003", "own-photo rank (high)": ".873", "own photo in top 10 (high)": ".494",
         "DINO similarity (high)": ".569", "aesthetic change (high)": "+.026", "cross-photo similarity (low)": ".848"}
    import re
    for line in open(root / "dorth_fallback" / "metrics.txt"):
        k = line[:30].strip()
        v = re.findall(r"([+-]?\d+\.\d{3})(?: ?\((.*?\])\))?", line[30:])
        if len(v) == 3 and k:
            rows.append([k, v[0][0], v[1][0], v[2][0], T.get(k, "-"), v[1][1], v[2][1]])

    head = ["metric", "paper", "dorth -0.3", "fall-back", "teacher", "dorth -0.3 minus paper", "fall-back minus paper"]
    out = [f"{n} photos. Means over photos; differences are paired, with 95% bootstrap intervals.",
           "Teacher: advice metrics = the teacher's text; image metrics = the real target photo of the scene.",
           f"FLUX edits from the teacher's advice (published by the authors, {ok.sum()} of these photos): IR {100 * np.mean(e[ok] > src[ok]):.1f}%, RM {100 * np.mean((e - src)[ok] / src[ok]):+.2f}%",
           "followed by FLUX, pooled over clauses: " + ", ".join(f"{g} {100 * np.mean([y for x in clause[g] for y in x]):.0f}%" for g in G), ""]
    out += ["".join(f"{x:>{w}}" if i else f"{x:{w}}" for i, (x, w) in enumerate(zip(r, (33, 9, 12, 11, 9, 28, 28)))) for r in [head] + rows]
    print("\n".join(out))
    (root / "all_metrics.txt").write_text("\n".join(out) + "\n")
    csv.writer(open(root / "all_metrics.csv", "w", newline="")).writerows([head] + rows)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
