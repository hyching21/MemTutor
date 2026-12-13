"""Offline, per-layer comparison of the posing <-> non-posing axis (CPU only).

For each layer L (from the paired activation file), with labels = paper2
(posing / non_posing, keyword labeller on the teacher actions):

  consistency    mean cos(d_i, d_bar) on test           (shared direction strength)
  cos(dbar,vP)   cos(d_bar_L, paper vector[L])           (does the paper vector match our d_bar)
  cos(u,vP)      cos(u_L, paper vector[L])               (overlap axis <-> paper direction;
                                                          high = moving along u also changes
                                                          steering strength)
  sep d / sep t  test AUC of the projection on u_L for posing vs non_posing images,
                 u from d = t - s (d) or from teacher only (t)   (how cleanly the axis
                                                          separates the two kinds of advice)
  var share      share of the test residual variance (d - d_bar) along u_L
  pred R2/rho    image-only ridge prediction of the teacher posing share (train -> test),
                 features = image_only mean_prompt/L      (can a router read it from the image)

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/layer_check.py
"""

import json

import numpy as np
import torch

from src.analysis.steering_direction.analyze_directions import FeatureSpace, label_samples, ridge_predict
from src.analysis.steering_direction.analyze_slider import rank_corr
from src.utils._runtime_paths import resolve_project_relative_path


def auc(score, pos):
    """P(score of a random positive > score of a random negative)."""
    r = np.argsort(np.argsort(score)) + 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def unit(x):
    return x / np.linalg.norm(x)


def main(
    acts_path: str = "experiments/steering_direction/paired_acts_lowest_L8-12-16-20.pt",
    base_vector: str = "ckpt/memcoach/memcoach_internvl_paper.pt",
    out: str = "experiments/steering_direction/layer_check.json",
    seed: int = 0,
):
    data = torch.load(resolve_project_relative_path(acts_path), weights_only=False)
    vP = torch.load(resolve_project_relative_path(base_vector), weights_only=True).float().numpy()
    meta = data["meta"]
    tr = np.array([m["split"] == "train" for m in meta])
    te = ~tr
    dom, frac4 = label_samples(meta, None, "paper2")
    pos = dom == "posing"
    _, F4 = label_samples(meta, None, "paper4")
    y = F4[:, 0]  # teacher posing share

    rows = []
    for L in data["layers"]:
        key = f"mean_response/{L}"
        T = data["acts"]["teacher"][key].double().numpy()
        S = data["acts"]["student"][key].double().numpy()
        D = T - S
        dbar = D[tr].mean(0)
        cons = float(np.mean((D[te] @ unit(dbar)) / np.linalg.norm(D[te], axis=1)))
        u_d = unit(D[tr][pos[tr]].mean(0) - D[tr][~pos[tr]].mean(0))
        u_t = unit(T[tr][pos[tr]].mean(0) - T[tr][~pos[tr]].mean(0))
        R = D[te] - dbar
        var_share = float(((R @ u_d) ** 2).sum() / (R**2).sum())
        sep_d = auc(R @ u_d, pos[te])
        sep_t = auc((T[te] - T[tr].mean(0)) @ u_t, pos[te])

        X = data["acts"]["image_only"][f"mean_prompt/{L}"].float().numpy()
        fs = FeatureSpace(X[tr])
        Ftr, Fte = fs(X[tr]), fs(X[te])
        rng = np.random.default_rng(seed)
        folds = np.array_split(rng.permutation(len(Ftr)), 5)
        best = None
        for lam in (1e1, 1e2, 1e3, 1e4, 1e5):
            err = 0.0
            for f in range(5):
                va = folds[f]
                trf = np.concatenate([folds[j] for j in range(5) if j != f])
                err += ((ridge_predict(Ftr[trf], y[tr][trf], Ftr[va], lam) - y[tr][va]) ** 2).mean()
            if best is None or err < best[0]:
                best = (err, lam)
        p = ridge_predict(Ftr, y[tr], Fte, best[1])
        r2 = float(1 - ((p - y[te]) ** 2).sum() / ((y[te] - y[tr].mean()) ** 2).sum())

        rows.append(
            {
                "layer": int(L),
                "consistency": cons,
                "cos(dbar,vP)": float(unit(dbar) @ unit(vP[L])),
                "cos(u,vP)": float(u_d @ unit(vP[L])),
                "cos(u_t,vP)": float(u_t @ unit(vP[L])),
                "cos(u,u_t)": float(u_d @ u_t),
                "sep_d_auc": sep_d,
                "sep_t_auc": sep_t,
                "var_share_u": var_share,
                "pred_r2": r2,
                "pred_rho": rank_corr(p, y[te]),
                "lambda": best[1],
                "norm_vP": float(np.linalg.norm(vP[L])),
            }
        )

    cols = list(rows[0])
    lines = [" ".join(f"{c:>12s}" for c in cols)]
    for r in rows:
        lines.append(" ".join(f"{r[c]:12.3f}" if isinstance(r[c], float) else f"{r[c]:12d}" for c in cols))
    print("\n".join(lines))
    out_p = resolve_project_relative_path(out)
    json.dump(rows, open(out_p, "w"), indent=2)
    out_p.with_suffix(".txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
