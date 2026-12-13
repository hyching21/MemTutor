"""Is the teacher-student activation difference one direction, or several?

Input: the .pt written by extract_paired_activations.py. For a chosen
aggregation key (e.g. "mean_response/12"):

    d_i = h(x_i, teacher_i) - h(x_i, student_i)          (N, 4096)

Four analyses, all on the train split unless stated:

  1. consistency   cos(d_i, d_bar) distribution, ||mean d|| / mean ||d|| vs a
                   random-sign null, energy share of the d_bar direction,
                   PCA of the residuals r_i = d_i - d_bar, split-half stability.
  2. structure     spherical k-means on r_i (silhouette, K = 2..8); keyword
                   categories of the teacher actions; NMI(cluster, category);
                   cosine between per-category mean d.
  3. routing       train -> test. How well can each strategy predict d_i?
                     global       d_bar (the paper)
                     cat_oracle   train mean d of the sample's true category
                     cat_mix      category means mixed by action fractions
                     clu_oracle   K-means centroid picked with the true d_i
                     clu_knn      centroid picked by kNN on image-only features
                     knn / ridge  regress d_i from image-only features
                   Metrics: mean cos(pred, d_i) and residual R^2
                   1 - ||d - pred||^2 / ||d - d_bar||^2 (0 = no better than d_bar).
                   *_oracle rows use information unavailable at inference:
                   they are upper bounds for category / cluster routing.
  4. adaptive a    Spearman of ||d_i|| and <d_i, u> (u = d_bar/||d_bar||) with
                   source_score and target-source gap.

Only numpy/pandas are required. Figures are written when matplotlib is
importable (`uv pip install matplotlib`).

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/analyze_directions.py \\
        --acts_path experiments/steering_direction/paired_acts_lowest_L8-12-16-20.pt \\
        --keys mean_response/12,mean_prompt/12
"""

import json
import logging
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.utils._logging_utils import setup_logging
from src.utils._runtime_paths import resolve_project_relative_path

setup_logging()
logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------
# action categories (keyword heuristic; override with --labels_path)
# ----------------------------------------------------------------------------
# 1) sentence-initial verb decides remove / add-replace
VERB_RULES = [
    ("remove_object", r"^(remove|eliminate|declutter|clear|erase|delete|get rid|take (out|away|off))\b"),
    ("add_replace_object", r"^(add|introduce|include|insert|incorporate|replace|swap|place|put)\b"),
]
# 2) otherwise, the category whose keyword appears EARLIEST in the sentence
KEYWORD_RULES = {
    "interaction": r"\b(each other|one another|together|embrac\w*|hug\w*|kiss\w*|hold(ing)? hands|interact\w*|couple|both (people|individuals|persons|subjects)|(toward|towards|facing|closer to) (him|her|them|the other|each))",
    "pose_expression": r"\b(pose\w*|posture|arms?|hands?|legs?|knees?|head|face|facing|gaze|look\w*|smil\w*|expression\w*|eyes?|stand\w*|sit\w*|lean\w*|tilt\w*|body|shoulders?|hips?|feet|foot|hair\w*|chin|turn\w*|rotat\w*|kneel\w*|weight|bend\w*|wrists?|fingers?|elbows?|lips?|mouth)\b",
    "camera_composition": r"\b(crop\w*|fram\w*|angle|zoom\w*|composition|perspective|cent(er|re)\w*|straighten\w*|close-up|shot|camera|focus\w*|blur\w*|horizon\w*|view)\b",
    "lighting_color": r"\b(light\w*|bright\w*|shadows?|dim\w*|exposure|contrast|colou?r\w*|saturat\w*|tones?|warm\w*|glow\w*|sun\w*|vibran\w*|hue)\b",
    "attire": r"\b(attire|outfits?|dress\w*|cloth\w*|wear\w*|suits?|shirts?|jackets?|skirts?|accessor\w*|necklace|hat|veil|shoes?)\b",
    "background_scene": r"\b(background|scene|setting|backdrop|environment|location|sky|walls?|landscape)\b",
    "add_replace_object": r"\b(bouquet|flowers?|floral|balloons?|umbrella|props?|objects?|items?|table|chair|bench|sign|letters)\b",
}
CATEGORIES = [
    "pose_expression",
    "interaction",
    "camera_composition",
    "lighting_color",
    "attire",
    "background_scene",
    "add_replace_object",
    "remove_object",
    "other",
]


def label_action(action: str) -> str:
    s = action.lower().strip()
    for name, pat in VERB_RULES:
        if re.search(pat, s):
            return name
    best = None
    for name, pat in KEYWORD_RULES.items():
        m = re.search(pat, s)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else "other"


# Coarser schemes that merge the keyword categories, following the paper's
# Fig. 3(d) taxonomy (Aesthetics / Intent have no keyword counterpart).
_PAPER4 = {
    "pose_expression": "posing",
    "interaction": "posing",
    "camera_composition": "framing",
    "lighting_color": "lighting",
    "attire": "semantics",
    "background_scene": "semantics",
    "add_replace_object": "semantics",
    "remove_object": "semantics",
    "other": "semantics",
}
SCHEMES = {
    "keyword9": (CATEGORIES, None),
    "paper4": (["posing", "semantics", "framing", "lighting"], _PAPER4),
    # posing vs everything else (semantics + framing + lighting)
    "paper2": (
        ["posing", "non_posing"],
        {k: ("posing" if v == "posing" else "non_posing") for k, v in _PAPER4.items()},
    ),
}


def label_samples(meta: list[dict], labels_path: str | None, scheme: str = "keyword9"):
    """Returns (dominant category per sample, (N, C) action-fraction matrix)."""
    external = None
    if labels_path:
        with open(resolve_project_relative_path(labels_path)) as f:
            external = json.load(f)  # {source_image_path: [category per action]}
    cat_list, mapping = SCHEMES[scheme]
    dom, frac = [], np.zeros((len(meta), len(cat_list)))
    for i, m in enumerate(meta):
        if external is not None:
            labs = external[m["source_image_path"]]
        else:
            labs = [label_action(a) for a in m["teacher_actions"]]
        if mapping is not None:
            labs = [mapping[l] for l in labs]
        cnt = Counter(labs)
        for c, n in cnt.items():
            frac[i, cat_list.index(c)] = n / len(labs)
        # majority; ties broken by category order
        dom.append(max(cnt, key=lambda c: (cnt[c], -cat_list.index(c))))
    return np.array(dom), frac


# ----------------------------------------------------------------------------
# numpy helpers
# ----------------------------------------------------------------------------
def unit(x, axis=-1):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def rowcos(a, b):
    return (unit(a) * unit(b)).sum(-1)


def spherical_kmeans(X, k, n_init=10, iters=100, seed=0):
    # Work in the Gram matrix G = Xn Xn^T (N x N) so each iteration costs
    # O(N^2 k) instead of O(N D k) with D = 4096. A centroid is the normalized
    # sum of its members, so cos(x_i, c_j) = (G @ onehot)_ij / ||sum_j||.
    Xn = unit(X).astype(np.float64)
    G = Xn @ Xn.T
    N = len(Xn)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        idx = [int(rng.integers(N))]
        for _ in range(1, k):  # k-means++ on cosine distance
            dist = np.clip(1 - G[:, idx].max(1), 0, None)
            p = dist / dist.sum() if dist.sum() > 0 else None
            idx.append(int(rng.choice(N, p=p)))
        lab = G[:, idx].argmax(1)
        for _ in range(iters):
            onehot = np.eye(k)[lab]  # (N, k)
            S = G @ onehot  # x_i . sum_j
            norms = np.sqrt(np.clip((onehot * S).sum(0), 1e-12, None))  # ||sum_j||
            sims = S / norms
            sims[:, onehot.sum(0) == 0] = -np.inf
            new = sims.argmax(1)
            if np.array_equal(new, lab):
                break
            lab = new
        onehot = np.eye(k)[lab]
        obj = ((G @ onehot) * onehot).sum(0)
        obj = float(np.sqrt(np.clip(obj, 0, None)).sum())  # sum_j ||sum of members||
        if best is None or obj > best[0]:
            best = (obj, lab)
    lab = best[1]
    C = unit(np.stack([Xn[lab == j].sum(0) if (lab == j).any() else np.zeros(Xn.shape[1]) for j in range(k)]))
    return lab, C


def silhouette_cosine(X, lab):
    Xn = unit(X)
    Dm = 1 - Xn @ Xn.T
    ks = np.unique(lab)
    if len(ks) < 2:
        return float("nan")
    M = np.stack([Dm[:, lab == k].mean(1) for k in ks], 1)  # (N, K)
    sizes = np.array([(lab == k).sum() for k in ks])
    own = np.searchsorted(ks, lab)
    n_own = sizes[own]
    a = M[np.arange(len(X)), own] * n_own / np.clip(n_own - 1, 1, None)
    M[np.arange(len(X)), own] = np.inf
    b = M.min(1)
    s = (b - a) / np.maximum(a, b)
    s[n_own == 1] = 0
    return float(s.mean())


def nmi(a, b):
    ct = pd.crosstab(pd.Series(a), pd.Series(b)).to_numpy().astype(float)
    p = ct / ct.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return float(mi / ((ha + hb) / 2)) if ha + hb > 0 else 0.0


def spearman(x, y, n_perm=2000, seed=0):
    x, y = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    r = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)])
    return {"rho": r, "p_perm": float((np.abs(null) >= abs(r)).mean())}


class FeatureSpace:
    """Standardize + PCA (fit on train) for image-only features."""

    def __init__(self, Xtr, dim=256):
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Z = (Xtr - self.mu) / self.sd
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        self.V = Vt[: min(dim, Vt.shape[0])].T

    def __call__(self, X):
        return ((X - self.mu) / self.sd) @ self.V


def knn_predict(Ftr, Ytr, Fte, k):
    sim = unit(Fte) @ unit(Ftr).T
    nn = np.argsort(-sim, 1)[:, :k]
    return Ytr[nn].mean(1), nn


def ridge_predict(Ftr, Ytr, Fte, lam):
    ym = Ytr.mean(0)
    K = Ftr @ Ftr.T
    A = np.linalg.solve(K + lam * np.eye(len(K)), Ytr - ym)
    return Fte @ (Ftr.T @ A) + ym


def residual_r2(pred, D, dbar):
    return float(1 - ((D - pred) ** 2).sum() / ((D - dbar) ** 2).sum())


def cv_select(fn, grid, Ftr, Ytr, folds=5, seed=0):
    """Pick the hyper-parameter with the best mean residual R^2 on train folds."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Ftr))
    parts = np.array_split(perm, folds)
    scores = []
    for g in grid:
        s = []
        for f in range(folds):
            va = parts[f]
            tr = np.concatenate([parts[j] for j in range(folds) if j != f])
            pred = fn(Ftr[tr], Ytr[tr], Ftr[va], g)
            s.append(residual_r2(pred, Ytr[va], Ytr[tr].mean(0)))
        scores.append(np.mean(s))
    return grid[int(np.argmax(scores))], dict(zip(map(str, grid), map(float, scores)))


# ----------------------------------------------------------------------------
# analyses
# ----------------------------------------------------------------------------
def analyze_consistency(D, seed=0):
    rng = np.random.default_rng(seed)
    dbar = D.mean(0)
    u = unit(dbar)
    cos_to_mean = rowcos(D, dbar[None])
    norms = np.linalg.norm(D, axis=1)
    ratio = float(np.linalg.norm(dbar) / norms.mean())
    null = [
        np.linalg.norm((D * rng.choice([-1, 1], size=(len(D), 1))).mean(0)) / norms.mean()
        for _ in range(200)
    ]
    energy_share = float(((D @ u) ** 2).sum() / (norms**2).sum())

    R = D - dbar
    _, S, Vt = np.linalg.svd(R, full_matrices=False)
    ev = S**2 / (S**2).sum()
    participation = float((S**2).sum() ** 2 / (S**4).sum())

    halves = []
    for _ in range(50):
        p = rng.permutation(len(D))
        a, b = p[: len(D) // 2], p[len(D) // 2 :]
        halves.append(float(rowcos(D[a].mean(0)[None], D[b].mean(0)[None])[0]))

    Dn = unit(D)
    pc = Dn @ Dn.T
    off = pc[~np.eye(len(D), dtype=bool)]
    q = np.quantile(cos_to_mean, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "n": len(D),
        "cos_to_mean": {
            "mean": float(cos_to_mean.mean()),
            "q05_q25_q50_q75_q95": [float(x) for x in q],
            "frac_negative": float((cos_to_mean < 0).mean()),
        },
        "pairwise_cos_mean": float(off.mean()),
        "consistency_ratio": ratio,
        "consistency_ratio_null_mean": float(np.mean(null)),
        "energy_share_of_mean_direction": energy_share,
        "residual_pca_ev_top10": [float(x) for x in ev[:10]],
        "residual_pca_cum_ev": {str(k): float(ev[:k].sum()) for k in (1, 5, 10, 20, 50)},
        "residual_participation_ratio": participation,
        "split_half_cos_of_means": float(np.mean(halves)),
    }, {"cos_to_mean": cos_to_mean, "norms": norms, "ev": ev, "Vt": Vt[:2]}


def analyze_structure(D, cats, frac, ks=(2, 3, 4, 5, 6, 8), seed=0, categories=CATEGORIES):
    dbar = D.mean(0)
    R = D - dbar
    clusters = {}
    for k in ks:
        lab, _ = spherical_kmeans(R, k, seed=seed)
        clusters[k] = {
            "silhouette": silhouette_cosine(R, lab),
            "nmi_with_category": nmi(lab, cats),
            "sizes": np.bincount(lab, minlength=k).tolist(),
            "labels": lab,
        }
    # random-label baseline for silhouette
    rng = np.random.default_rng(seed)
    sil_null = silhouette_cosine(R, rng.integers(0, 4, len(R)))

    present = [c for c in categories if (cats == c).sum() >= 5]
    cat_means = np.stack([D[cats == c].mean(0) for c in present])
    cat_res = cat_means - dbar
    cos_means = unit(cat_means) @ unit(cat_means).T
    cos_res = unit(cat_res) @ unit(cat_res).T
    # within- vs between-category residual cosine
    Rn = unit(R)
    within = np.mean([(Rn[cats == c] @ Rn[cats == c].T)[~np.eye((cats == c).sum(), dtype=bool)].mean() for c in present])
    summary = {
        "category_counts": {c: int((cats == c).sum()) for c in categories},
        "action_fraction_mean": {c: float(frac[:, i].mean()) for i, c in enumerate(categories)},
        "categories_used": present,
        "cos_between_category_mean_d": cos_means.round(4).tolist(),
        "cos_between_category_mean_residual": cos_res.round(4).tolist(),
        "residual_cos_within_category_mean": float(within),
        "residual_cos_overall_mean": float(
            (Rn @ Rn.T)[~np.eye(len(Rn), dtype=bool)].mean()
        ),
        "kmeans": {
            str(k): {kk: v for kk, v in c.items() if kk != "labels"}
            for k, c in clusters.items()
        },
        "silhouette_random_labels": sil_null,
    }
    return summary, clusters, present, cos_res


def analyze_routing(
    Dtr, Dte, Ftr_raw, Fte_raw, cats_tr, cats_te, frac_tr, frac_te, ks=(2, 4, 8), seed=0, categories=CATEGORIES
):
    dbar = Dtr.mean(0)
    out = {}

    def rec(name, pred, note=""):
        out[name] = {
            "cos": float(rowcos(pred, Dte).mean()),
            "residual_r2": residual_r2(pred, Dte, dbar),
            "note": note,
        }

    rec("global", np.repeat(dbar[None], len(Dte), 0), "d_bar (paper)")

    # category routing (oracle: uses teacher actions of the test image)
    cat_mean = {c: Dtr[cats_tr == c].mean(0) for c in categories if (cats_tr == c).sum() >= 5}
    rec(
        "cat_oracle",
        np.stack([cat_mean.get(c, dbar) for c in cats_te]),
        "upper bound: true dominant category",
    )
    M = np.stack([cat_mean.get(c, dbar) for c in categories])
    w = frac_te / np.clip(frac_te.sum(1, keepdims=True), 1e-12, None)
    rec("cat_mix_oracle", w @ M, "upper bound: true category mixture")

    fs = FeatureSpace(Ftr_raw)
    Ftr, Fte = fs(Ftr_raw), fs(Fte_raw)

    # category routing without oracle: guess the category from image features
    ci_tr = np.array([categories.index(c) for c in cats_tr])
    ci_te = np.array([categories.index(c) for c in cats_te])
    _, nn = knn_predict(Ftr, ci_tr.astype(float), Fte, 20)
    votes = np.stack([np.bincount(row, minlength=len(categories)) for row in ci_tr[nn]])
    hard = votes.argmax(1)
    rec(
        "cat_knn",
        np.stack([cat_mean.get(categories[j], dbar) for j in hard]),
        "category guessed by kNN(20) vote on image features",
    )
    out["cat_knn"]["category_acc"] = float((hard == ci_te).mean())
    out["cat_knn"]["majority_class_acc"] = float(np.bincount(ci_te).max() / len(ci_te))
    rec(
        "cat_soft_knn",
        (votes / votes.sum(1, keepdims=True)) @ M,
        "category vectors mixed by kNN(20) neighbour proportions",
    )

    # cluster routing
    Rtr = Dtr - dbar
    for k in ks:
        lab, C = spherical_kmeans(Rtr, k, seed=seed)
        cent = np.stack([Dtr[lab == j].mean(0) if (lab == j).any() else dbar for j in range(k)])
        true_lab = (unit(Dte - dbar) @ C.T).argmax(1)
        rec(f"clu{k}_oracle", cent[true_lab], "upper bound: cluster chosen with true d")
        _, nn = knn_predict(Ftr, lab, Fte, 20)
        vote = np.array([np.bincount(row, minlength=k).argmax() for row in lab[nn]])
        rec(f"clu{k}_knn", cent[vote], "cluster chosen by kNN(20) on image features")
        out[f"clu{k}_knn"]["cluster_acc"] = float((vote == true_lab).mean())

    k_best, k_cv = cv_select(lambda a, b, c, g: knn_predict(a, b, c, g)[0], [5, 10, 20, 50, 100], Ftr, Dtr)
    rec("knn", knn_predict(Ftr, Dtr, Fte, k_best)[0], f"kNN k={k_best}")
    out["knn"]["cv"] = k_cv
    lam_grid = [float(x) * np.trace(Ftr @ Ftr.T) / len(Ftr) for x in (0.1, 1, 10, 100, 1000)]
    lam, lam_cv = cv_select(ridge_predict, lam_grid, Ftr, Dtr)
    rec("ridge", ridge_predict(Ftr, Dtr, Fte, lam), f"kernel ridge lam={lam:.3g}")
    out["ridge"]["cv"] = lam_cv
    return out


def analyze_alpha(D, meta):
    u = unit(D.mean(0))
    src = np.array([m["source_score"] for m in meta])
    gap = np.array([m["target_score"] - m["source_score"] for m in meta])
    norms, proj = np.linalg.norm(D, axis=1), D @ u
    return {
        "norm_vs_source_score": spearman(norms, src),
        "proj_vs_source_score": spearman(proj, src),
        "norm_vs_score_gap": spearman(norms, gap),
        "proj_vs_score_gap": spearman(proj, gap),
    }, {"src": src, "proj": proj}


# ----------------------------------------------------------------------------
# figures (optional)
# ----------------------------------------------------------------------------
def make_figures(out_dir, key, cons_raw, struct, present, cos_res, D, cats, routing, alpha_raw):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed -> skipping figures")
        return
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    a = ax[0, 0]
    a.hist(cons_raw["cos_to_mean"], bins=50, color="#4C72B0")
    a.axvline(0, color="k", lw=0.8)
    a.set(title="cos(d_i, d_bar)", xlabel="cosine", ylabel="count")

    a = ax[0, 1]
    ev = cons_raw["ev"][:30]
    a.bar(range(1, len(ev) + 1), ev, color="#4C72B0")
    a.plot(range(1, len(ev) + 1), np.cumsum(ev), "o-", color="#DD8452", ms=3)
    a.set(title="PCA of residuals d_i - d_bar", xlabel="component", ylabel="explained var")

    a = ax[0, 2]
    P = (D - D.mean(0)) @ cons_raw["Vt"].T
    for c in present:
        m = cats == c
        a.scatter(P[m, 0], P[m, 1], s=6, alpha=0.6, label=c)
    a.legend(fontsize=7, markerscale=2)
    a.set(title="residuals on PC1/PC2 by category", xlabel="PC1", ylabel="PC2")

    a = ax[1, 0]
    im = a.imshow(cos_res, vmin=-1, vmax=1, cmap="RdBu_r")
    a.set_xticks(range(len(present)), present, rotation=60, ha="right", fontsize=7)
    a.set_yticks(range(len(present)), present, fontsize=7)
    a.set_title("cos between category mean residuals")
    plt.colorbar(im, ax=a, fraction=0.046)

    a = ax[1, 1]
    names = list(routing)
    vals = [routing[n]["residual_r2"] for n in names]
    colors = ["#999999" if "oracle" in n else "#4C72B0" for n in names]
    a.barh(names, vals, color=colors)
    a.axvline(0, color="k", lw=0.8)
    a.set(title="test residual R^2 vs d_bar (grey = oracle)", xlabel="residual R^2")

    a = ax[1, 2]
    a.scatter(alpha_raw["src"], alpha_raw["proj"], s=6, alpha=0.5)
    a.set(title="<d_i, u> vs source score", xlabel="source memorability", ylabel="projection on d_bar")

    fig.suptitle(key)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "overview.png"), dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def run_key(data, key, out_dir, labels_path, seed, scheme="keyword9"):
    meta = data["meta"]
    T = data["acts"]["teacher"][key].double().numpy()
    S = data["acts"]["student"][key].double().numpy()
    D = T - S
    layer = key.split("/")[-1]
    feats = data["acts"]["image_only"][f"mean_prompt/{layer}"].double().numpy()

    cats, frac = label_samples(meta, labels_path, scheme)
    categories = SCHEMES[scheme][0]
    split = np.array([m["split"] for m in meta])
    tr, te = split == "train", split == "test"
    if te.sum() < 20 or tr.sum() < 20:
        logger.warning("Too few train/test rows -> random 80/20 split by row")
        rng = np.random.default_rng(seed)
        te = rng.random(len(meta)) < 0.2
        tr = ~te

    cons, cons_raw = analyze_consistency(D[tr], seed)
    struct, clusters, present, cos_res = analyze_structure(
        D[tr], cats[tr], frac[tr], seed=seed, categories=categories
    )
    routing = analyze_routing(
        D[tr], D[te], feats[tr], feats[te], cats[tr], cats[te], frac[tr], frac[te],
        seed=seed, categories=categories,
    )
    alpha, alpha_raw = analyze_alpha(D[tr], [m for m, t in zip(meta, tr) if t])

    summary = {
        "key": key,
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "consistency": cons,
        "structure": struct,
        "routing_test": routing,
        "adaptive_alpha": alpha,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    dbar = D[tr].mean(0)
    per = pd.DataFrame(
        {
            "split": split,
            "scene_id": [m["scene_id"] for m in meta],
            "source_image_path": [m["source_image_path"] for m in meta],
            "source_score": [m["source_score"] for m in meta],
            "category": cats,
            "cos_to_train_mean": rowcos(D, dbar[None]),
            "norm_d": np.linalg.norm(D, axis=1),
            "proj_on_mean_dir": D @ unit(dbar),
        }
    )
    k_rep = 4 if 4 in clusters else min(clusters)
    per.loc[tr, f"cluster_k{k_rep}"] = clusters[k_rep]["labels"]
    per.to_csv(os.path.join(out_dir, "per_sample.csv"), index=False)

    make_figures(out_dir, key, cons_raw, struct, present, cos_res, D[tr], cats[tr], routing, alpha_raw)
    return summary


def print_report(summaries):
    lines = []
    for s in summaries:
        c, st, r, a = s["consistency"], s["structure"], s["routing_test"], s["adaptive_alpha"]
        lines += [
            f"\n=== {s['key']}  (train {s['n_train']}, test {s['n_test']}) ===",
            "[1] consistency",
            f"  cos(d_i, d_bar): mean {c['cos_to_mean']['mean']:.3f}, "
            f"quantiles(5/25/50/75/95) {[round(x, 3) for x in c['cos_to_mean']['q05_q25_q50_q75_q95']]}, "
            f"negative {c['cos_to_mean']['frac_negative']:.1%}",
            f"  ||mean d|| / mean ||d||: {c['consistency_ratio']:.3f}  (random-sign null {c['consistency_ratio_null_mean']:.3f})",
            f"  energy share along d_bar: {c['energy_share_of_mean_direction']:.1%}",
            f"  residual PCA cum. EV (1/5/10/20/50): {[round(v, 3) for v in c['residual_pca_cum_ev'].values()]}, "
            f"participation ratio {c['residual_participation_ratio']:.1f}",
            f"  split-half cos of d_bar: {c['split_half_cos_of_means']:.3f}",
            "[2] structure (residuals)",
            "  kmeans K: silhouette / NMI(category): "
            + ", ".join(f"K={k}: {v['silhouette']:.3f}/{v['nmi_with_category']:.3f}" for k, v in st["kmeans"].items())
            + f"  (random labels silhouette {st['silhouette_random_labels']:.3f})",
            f"  residual cos within category {st['residual_cos_within_category_mean']:.3f} vs overall {st['residual_cos_overall_mean']:.3f}",
            f"  dominant categories: { {k: v for k, v in st['category_counts'].items() if v} }",
            "[3] routing on test (cos / residual R^2)",
        ]
        lines += [f"  {n:16s} {v['cos']:.3f} / {v['residual_r2']:+.3f}   {v['note']}" for n, v in r.items()]
        lines += [
            "[4] adaptive alpha (Spearman rho, perm p)",
            *[f"  {n:24s} {v['rho']:+.3f} (p={v['p_perm']:.3f})" for n, v in a.items()],
        ]
    return "\n".join(lines)


def main(
    acts_path: str,
    keys: str | tuple = "mean_response/12,mean_prompt/12",
    out_dir: str | None = None,
    labels_path: str | None = None,
    seed: int = 0,
    category_scheme: str = "keyword9",
):
    """category_scheme: keyword9 (default) | paper4 (posing/semantics/framing/lighting)
    | paper2 (posing / non_posing). Non-default schemes write to *_<scheme> folders."""
    if category_scheme not in SCHEMES:
        raise ValueError(f"category_scheme must be one of {list(SCHEMES)}")
    suffix = "" if category_scheme == "keyword9" else f"_{category_scheme}"
    path = resolve_project_relative_path(acts_path)
    data = torch.load(path, weights_only=False)
    key_list = list(keys) if isinstance(keys, (tuple, list)) else str(keys).split(",")
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(path), "analysis_" + path.stem)
    out_root = resolve_project_relative_path(out_dir)

    summaries = []
    for key in key_list:
        logger.info(f"Analyzing {key}")
        summaries.append(
            run_key(
                data, key, str(out_root / (key.replace("/", "_L") + suffix)),
                labels_path, seed, category_scheme,
            )
        )

    report = print_report(summaries)
    print(report)
    with open(out_root / f"report{suffix}.txt", "w") as f:
        f.write(report + "\n")
    logger.info(f"Wrote results to {out_root}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
