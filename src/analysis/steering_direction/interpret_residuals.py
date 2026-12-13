"""What is the structure in the residuals r_i = d_i - d_bar?

For the top principal components of r_i (train split), report:
  * how much of the residual variance comes from the teacher side vs the
    student side (d_i = t_i - s_i, so Var(r) = Var(t) + Var(s) - 2 Cov(t, s));
  * Spearman correlation of each PC score with simple covariates
    (response lengths, number of actions, source score, category fractions);
  * the words whose presence in the teacher / student actions correlates most
    with the PC score (positive and negative end);
  * the most extreme examples at both ends, with their actions.

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/interpret_residuals.py \\
        --acts_path experiments/steering_direction/paired_acts_lowest_L8-12-16-20.pt \\
        --key mean_response/12 --n_pcs 5
"""

import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.analysis.steering_direction.analyze_directions import CATEGORIES, label_samples
from src.utils._runtime_paths import resolve_project_relative_path

STOPWORDS = set(
    """a an the and or of to in on at for with by from into onto as is are be be
    this that these those it its their them they his her he she him more less
    so such than then very slightly while ensure make adjust create""".split()
)


def rank_corr(x, y):
    xr, yr = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if xr.std() == 0 or yr.std() == 0:
        return 0.0
    return float(np.corrcoef(xr, yr)[0, 1])


def word_matrix(texts: list[str], min_df: int):
    docs = [set(w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOPWORDS and len(w) > 2) for t in texts]
    df = Counter(w for d in docs for w in d)
    vocab = sorted(w for w, c in df.items() if c >= min_df)
    X = np.zeros((len(docs), len(vocab)), dtype=np.float32)
    idx = {w: j for j, w in enumerate(vocab)}
    for i, d in enumerate(docs):
        for w in d:
            if w in idx:
                X[i, idx[w]] = 1
    return X, vocab


def top_words(score, X, vocab, k):
    sr = pd.Series(score).rank().to_numpy()
    sr = (sr - sr.mean()) / sr.std()
    Xc = X - X.mean(0)
    sd = X.std(0) + 1e-9
    corr = (Xc * sr[:, None]).mean(0) / sd
    order = np.argsort(corr)
    neg = [(vocab[j], round(float(corr[j]), 3)) for j in order[:k]]
    pos = [(vocab[j], round(float(corr[j]), 3)) for j in order[::-1][:k]]
    return pos, neg


def short(actions, n=3, width=90):
    return [a[:width] for a in actions[:n]]


def main(
    acts_path: str,
    key: str = "mean_response/12",
    n_pcs: int = 5,
    n_words: int = 12,
    n_examples: int = 4,
    min_df: int = 20,
    out_dir: str | None = None,
):
    path = resolve_project_relative_path(acts_path)
    data = torch.load(path, weights_only=False)
    meta = data["meta"]
    tr = np.array([m["split"] == "train" for m in meta])
    meta = [m for m, t in zip(meta, tr) if t]
    T = data["acts"]["teacher"][key].double().numpy()[tr]
    S = data["acts"]["student"][key].double().numpy()[tr]
    D = T - S
    R = D - D.mean(0)

    # --- teacher vs student share of residual variance -------------------
    Tc, Sc = T - T.mean(0), S - S.mean(0)
    var_t, var_s = (Tc**2).sum(), (Sc**2).sum()
    cov_ts = (Tc * Sc).sum()
    var_r = (R**2).sum()
    decomposition = {
        "var_teacher / var_residual": float(var_t / var_r),
        "var_student / var_residual": float(var_s / var_r),
        "-2cov / var_residual": float(-2 * cov_ts / var_r),
    }

    # --- PCA ---------------------------------------------------------------
    U, Sv, Vt = np.linalg.svd(R, full_matrices=False)
    ev = Sv**2 / (Sv**2).sum()
    scores = R @ Vt[:n_pcs].T  # (N, n_pcs)
    # how much each PC is driven by the teacher vs the student side
    t_proj = Tc @ Vt[:n_pcs].T
    s_proj = Sc @ Vt[:n_pcs].T

    # --- covariates ----------------------------------------------------------
    nt = data["n_tokens"]
    prefix = nt["prefix"].numpy()[tr]
    cov = pd.DataFrame(
        {
            "teacher_resp_tokens": nt["teacher"].numpy()[tr] - prefix,
            "student_resp_tokens": nt["student"].numpy()[tr] - prefix,
            "n_teacher_actions": [len(m["teacher_actions"]) for m in meta],
            "n_student_actions": [len(m["student_actions"]) for m in meta],
            "source_score": [m["source_score"] for m in meta],
        }
    )
    _, frac = label_samples(meta, None)
    for j, c in enumerate(CATEGORIES):
        if frac[:, j].mean() > 0.01:
            cov[f"frac_{c}"] = frac[:, j]

    Xt, vt = word_matrix([" ".join(m["teacher_actions"]) for m in meta], min_df)
    Xs, vs = word_matrix([" ".join(m["student_actions"]) for m in meta], min_df)

    report, js = [], {"key": key, "n_train": len(meta), "decomposition": decomposition, "pcs": []}
    report.append(f"=== {key}  (train {len(meta)}) ===")
    report.append(
        "residual variance = teacher {:.2f} + student {:.2f} + cross-term {:+.2f}".format(
            *decomposition.values()
        )
    )
    for p in range(n_pcs):
        sc = scores[:, p]
        share_t = float(np.var(t_proj[:, p]) / (np.var(t_proj[:, p]) + np.var(s_proj[:, p])))
        cors = {c: rank_corr(sc, cov[c].to_numpy()) for c in cov.columns}
        cors = dict(sorted(cors.items(), key=lambda kv: -abs(kv[1])))
        tpos, tneg = top_words(sc, Xt, vt, n_words)
        spos, sneg = top_words(sc, Xs, vs, n_words)
        order = np.argsort(sc)
        ex_pos = [order[::-1][i] for i in range(n_examples)]
        ex_neg = [order[i] for i in range(n_examples)]

        report += [
            f"\n--- PC{p + 1}: {ev[p]:.1%} of residual variance; "
            f"teacher-side share of its spread {share_t:.0%} ---",
            "  covariates (Spearman): "
            + ", ".join(f"{c} {v:+.2f}" for c, v in list(cors.items())[:6]),
            f"  (+) teacher words: {[w for w, _ in tpos]}",
            f"  (-) teacher words: {[w for w, _ in tneg]}",
            f"  (+) student words: {[w for w, _ in spos]}",
            f"  (-) student words: {[w for w, _ in sneg]}",
        ]
        for name, ex in (("+", ex_pos), ("-", ex_neg)):
            for i in ex:
                m = meta[i]
                report += [
                    f"  [{name}] {m['source_image_path']} score={sc[i]:+.1f}",
                    f"       T: {short(m['teacher_actions'])}",
                    f"       S: {short(m['student_actions'])}",
                ]
        js["pcs"].append(
            {
                "pc": p + 1,
                "explained_residual_var": float(ev[p]),
                "teacher_share": share_t,
                "covariate_spearman": cors,
                "teacher_words": {"pos": tpos, "neg": tneg},
                "student_words": {"pos": spos, "neg": sneg},
                "examples_pos": [meta[i]["source_image_path"] for i in ex_pos],
                "examples_neg": [meta[i]["source_image_path"] for i in ex_neg],
            }
        )

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(path), "analysis_" + path.stem, key.replace("/", "_L"))
    out = resolve_project_relative_path(out_dir)
    os.makedirs(out, exist_ok=True)
    text = "\n".join(report)
    print(text)
    (out / "interpret_report.txt").write_text(text + "\n")
    (out / "interpret.json").write_text(json.dumps(js, indent=2))
    pd.DataFrame(
        {"source_image_path": [m["source_image_path"] for m in meta], **{f"pc{p + 1}": scores[:, p] for p in range(n_pcs)}}
    ).to_csv(out / "pc_scores.csv", index=False)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
