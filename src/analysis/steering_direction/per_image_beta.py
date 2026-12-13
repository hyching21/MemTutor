"""Can choosing beta per image (instead of one global beta) make the steered
feedback match each image's own needs?

Offline test, no new generation: for every test image we already have the
steered output at beta in {-1,-0.5,0,+0.5,+1}. A "policy" picks one beta per
image and we read the output of that run. Reference = the teacher (MemBench)
actions of the same image, labelled with the same paper4 keyword labeller.

Policies
  fixed_<b>        one beta for all images (b=0 is the paper)
  oracle_bin       teacher dominant category posing -> +0.5, else -0.5
  oracle_cont      beta whose mean posing share (calibration curve) is closest
                   to the teacher's posing share of THIS image
  pred_bin/cont    same as oracle_*, but the teacher posing share is predicted
                   from the image only (ridge on image_only activations,
                   trained on the train split) -> usable at inference time
Each per-image policy has a shuffled control: same multiset of betas assigned to
random images (keeps the global mix, removes the per-image information). A
policy helps only if it beats its shuffled control.

Metrics (vs the teacher, per image)
  corr  Spearman(per-image posing share of output, teacher posing share)
  agree dominant paper4 category of output == teacher's
  mae   mean |output posing share - teacher posing share|

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/per_image_beta.py
"""

import json
import re

import numpy as np
import torch

from src.analysis.steering_direction.analyze_directions import (
    FeatureSpace,
    label_action,
    label_samples,
    ridge_predict,
)
from src.analysis.steering_direction.analyze_slider import (
    FAILURES,
    PAPER4_CATS,
    PAPER4_MAP,
    load_run,
    rank_corr,
    split_actions,
)
from src.utils._runtime_paths import resolve_project_relative_path

# beta -> generated run, per slider axis ("orig" = original axis, "dorth" = axis
# orthogonal to the paper vector)
RUN_SETS = {
    "orig": {-1.0: "beta_m1", -0.5: "beta_m0p5", 0.0: "beta_0", 0.5: "beta_p0p5", 1.0: "beta_p1"},
    "dorth": {-1.0: "dorth_m1", -0.5: "dorth_m0p5", -0.3: "dorth_m0p3", -0.2: "dorth_m0p2",
              -0.1: "dorth_m0p1", 0.0: "beta_0", 0.5: "dorth_p0p5"},
}


def frac4(actions):
    labs = [PAPER4_MAP[label_action(a)] for a in actions]
    if not labs:
        return np.full(4, np.nan)
    return np.array([labs.count(c) / len(labs) for c in PAPER4_CATS])


def frac4_llm(labels):
    """Same as frac4 from llm_label.py categories; "none" (nothing changes) is ignored."""
    labs = [c for c in labels if c != "none"]
    if not labs:
        return np.full(4, np.nan)
    return np.array([labs.count(c) / len(labs) for c in PAPER4_CATS])


def metrics(F, T):
    ok = ~np.isnan(F[:, 0])
    dom_f = np.nanargmax(np.where(np.isnan(F), -1, F), 1)
    dom_t = np.argmax(T, 1)
    return {
        "posing": float(np.nanmean(F[:, 0])),
        "corr": rank_corr(F[ok, 0], T[ok, 0]),
        "agree": float((dom_f[ok] == dom_t[ok]).mean()),
        "mae": float(np.abs(F[ok, 0] - T[ok, 0]).mean()),
    }


def main(
    acts_path: str = "experiments/steering_direction/paired_acts_lowest_L8-12-16-20.pt",
    feat_key: str = "mean_prompt/12",
    n_shuffle: int = 200,
    n_repeats: int = 5,
    run_set: str = "orig",
    allowed: str | tuple | None = None,  # betas per-image policies may pick (e.g. drop -1: broken outputs)
    seed: int = 0,
    out: str | None = None,
    llm_labels: str | None = None,  # llm_labels.json: judge outputs and test teacher with the LLM labels
):
    data = torch.load(resolve_project_relative_path(acts_path), weights_only=False)
    meta = data["meta"]
    tr = np.array([m["split"] == "train" for m in meta])
    te = ~tr
    _, Tall = label_samples(meta, None, "paper4")  # teacher fractions (N, 4)
    paths = [m["source_image_path"] for m in meta]

    # outputs of every beta run, as per-image paper4 fractions on test images
    RUN_OF = RUN_SETS[run_set]
    L = json.load(open(resolve_project_relative_path(llm_labels))) if llm_labels else None
    if L:  # only the labelled runs; the predictor below still trains on keyword labels (train split)
        RUN_OF = {b: r for b, r in RUN_OF.items() if r in L}
    BETAS = sorted(RUN_OF)
    runs = {b: load_run(f"steering_slider/{RUN_OF[b]}") for b in BETAS}
    te_idx = [i for i in np.where(te)[0] if all(paths[i] in runs[b] for b in BETAS)]
    T = Tall[te_idx]
    O = np.stack(
        [np.array([frac4(split_actions(runs[b][paths[i]].get("actions"))) for i in te_idx]) for b in BETAS]
    )  # (n_beta, n_img, 4)
    FAIL = np.array(
        [[any(re.search(pt, str(runs[b][paths[i]].get("actions") or "").lower()) for pt in FAILURES.values())
          for i in te_idx] for b in BETAS]
    )  # (n_beta, n_img) non-actionable output
    if L:
        te_idx = [i for i in te_idx if paths[i] in L["teacher"] and not np.isnan(frac4_llm(L["teacher"][paths[i]]["category"])[0])]
        T = np.array([frac4_llm(L["teacher"][paths[i]]["category"]) for i in te_idx])
        O = np.stack([np.array([frac4_llm(L[RUN_OF[b]][paths[i]]["category"]) for i in te_idx]) for b in BETAS])
        FAIL = np.array([[L[RUN_OF[b]][paths[i]]["validity"] != "valid" for i in te_idx] for b in BETAS])
    n = len(te_idx)

    # ---- image-only predictor of the teacher posing share (fit on train only)
    X = data["acts"]["image_only"][feat_key].float().numpy()
    fs = FeatureSpace(X[tr])
    Ftr, Fte = fs(X[tr]), fs(X[np.array(te_idx)])
    ytr = Tall[tr, 0]
    lams = [1e1, 1e2, 1e3, 1e4, 1e5]
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(Ftr)), 5)

    def oof(lam):  # out-of-fold predictions on train
        out = np.zeros(len(Ftr))
        for f in range(5):
            va = folds[f]
            trf = np.concatenate([folds[j] for j in range(5) if j != f])
            out[va] = ridge_predict(Ftr[trf], ytr[trf], Ftr[va], lam)
        return out

    cv = [((oof(l) - ytr) ** 2).mean() for l in lams]
    lam = lams[int(np.argmin(cv))]
    p_oof = oof(lam)  # reference distribution: how predictions look on unseen images
    p_hat = ridge_predict(Ftr, ytr, Fte, lam)
    r2 = 1 - ((p_hat - T[:, 0]) ** 2).sum() / ((T[:, 0] - ytr.mean()) ** 2).sum()
    print(f"image-only prediction of teacher posing share: lambda={lam:g}, test R2={r2:+.3f}, "
          f"Spearman={rank_corr(p_hat, T[:, 0]):+.3f}")
    # per-image, test-batch-free mappings (only train statistics are used)
    pred_is_posing = p_hat > np.median(p_oof)
    q = np.searchsorted(np.sort(p_oof), p_hat) / len(p_oof)  # quantile among train OOF predictions
    pred_target = np.quantile(ytr, np.clip(q, 0, 1))
    teacher_is_posing = np.argmax(T, 1) == 0
    if allowed is None:
        allowed = BETAS
    ok_b = [float(b) for b in (allowed if isinstance(allowed, (tuple, list)) else str(allowed).split(","))]
    pairs = [(bp, bn) for bp in ok_b for bn in ok_b if bp > bn]
    cand = [BETAS.index(b) for b in ok_b]

    def run_policies(val, ev):
        """All choices (calibration curve, fixed beta, binary beta pair) use `val`
        images only; metrics are computed on `ev` images only."""
        calib = np.nanmean(O[:, val, 0], 1)
        cont = lambda p: np.array([BETAS[cand[int(np.argmin(np.abs(calib[cand] - x)))]] for x in p])
        binb = lambda flag, pr: np.where(flag, pr[0], pr[1])

        def pick(betas, idx):
            k = np.array([BETAS.index(b) for b in betas])
            return O[k, idx]

        def best_pair(flag):  # binary beta pair with the best corr on val
            sc = [metrics(pick(binb(flag[val], pr), val), T[val])["corr"] for pr in pairs]
            return pairs[int(np.argmax(sc))]

        b_fix = BETAS[cand[int(np.argmin(np.abs(calib[cand] - (T[val, 0].mean() if L else ytr.mean()))))]]  # mean share closest to teacher
        pol = {f"fixed_{b:+.1f}": np.full(n, b) for b in BETAS}
        pol["fixed_chosen"] = np.full(n, b_fix)
        pr_o, pr_p = best_pair(teacher_is_posing), best_pair(pred_is_posing)
        pol["oracle_bin"] = binb(teacher_is_posing, pr_o)
        pol["oracle_cont"] = cont(T[:, 0])
        pol["pred_bin"] = binb(pred_is_posing, pr_p)
        pol["pred_cont"] = cont(pred_target)
        res = {}
        for name, bs in pol.items():
            m = metrics(pick(bs[ev], ev), T[ev])
            m["fail"] = float(FAIL[[BETAS.index(b) for b in bs[ev]], ev].mean())
            if not name.startswith("fixed_") or name == "fixed_chosen":
                sh = [metrics(pick(rng.permutation(bs[ev]), ev), T[ev]) for _ in range(n_shuffle)]
                m["shuf_corr"] = float(np.mean([x["corr"] for x in sh]))
                m["shuf_agree"] = float(np.mean([x["agree"] for x in sh]))
                m["p_corr"] = float(np.mean([x["corr"] >= m["corr"] for x in sh]))
            res[name] = m
        return res, {"fixed_chosen": b_fix, "oracle_bin": pr_o, "pred_bin": pr_p}

    # cross-fitting: split test images in two halves, choose on one, evaluate on
    # the other, swap; repeat over several random splits and average
    all_res, choices = [], []
    for rep in range(n_repeats):
        perm = np.random.default_rng(seed + 100 + rep).permutation(n)
        h = [perm[: n // 2], perm[n // 2 :]]
        for val, ev in ((h[0], h[1]), (h[1], h[0])):
            r, c = run_policies(val, ev)
            all_res.append(r)
            choices.append(c)

    names = list(all_res[0])
    agg = {k: {m: float(np.mean([r[k][m] for r in all_res])) for m in all_res[0][k]} for k in names}
    sd = {k: float(np.std([r[k]["corr"] for r in all_res])) for k in names}
    from collections import Counter

    lines = [
        f"teacher posing share (test) {T[:, 0].mean():.3f};  image-only predictor test R2 {r2:+.3f}",
        f"run set: {run_set} {RUN_OF}",
        f"betas allowed for per-image policies: {ok_b}",
        f"cross-fitted: {n_repeats} random half-splits x 2 (choose on one half, evaluate on the other)",
        "chosen on val halves: fixed beta " + str(dict(Counter(c["fixed_chosen"] for c in choices)))
        + "; oracle_bin (pos,neg) " + str(dict(Counter(c["oracle_bin"] for c in choices)))
        + "; pred_bin (pos,neg) " + str(dict(Counter(c["pred_bin"] for c in choices))),
        "",
        f"{'policy':13s} {'posing':>6s} {'corr':>13s} {'agree':>6s} {'mae':>6s} {'fail':>5s}   "
        f"{'shuffled corr':>13s} {'shuffled agree':>14s} {'p(corr)':>7s}",
    ]
    for k in names:
        a = agg[k]
        row = (f"{k:13s} {a['posing']:6.3f} {a['corr']:+6.3f}±{sd[k]:.3f} {a['agree']:6.3f} {a['mae']:6.3f} {a['fail']:5.2f}")
        if "shuf_corr" in a:
            row += f"   {a['shuf_corr']:+13.3f} {a['shuf_agree']:14.3f} {a['p_corr']:7.3f}"
        lines.append(row)
    lines += [
        "",
        "corr ± = sd over the evaluation halves. A per-image policy carries real per-image",
        "information only if it beats its shuffled control (same betas, random images).",
        "fixed_chosen / *_bin pairs / calibration curve are picked on the other half only;",
        "pred_* use only train statistics for thresholds and quantile mapping.",
    ]
    report = "\n".join(lines)
    print(report)
    tag = ("_llm" if L else "") + ("" if run_set == "orig" else f"_{run_set}") + (
        "" if len(ok_b) == len(BETAS) else "_no" + "_".join(f"{b:+g}" for b in BETAS if b not in ok_b))
    out_p = resolve_project_relative_path(out or f"experiments/steering_direction/slider/per_image_beta{tag}.json")
    json.dump({"agg": agg, "corr_sd": sd, "pred_r2": float(r2), "lambda": lam,
               "choices": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()} for c in choices]},
              open(out_p, "w"), indent=2)
    out_p.with_suffix(".txt").write_text(report + "\n")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
