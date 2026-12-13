"""Did moving along the posing <-> non-posing axis change what the model suggests?

Reads the steered generations of every run in the slider manifest and, per run:
  * splits each generation into actions and labels them (paper4 scheme:
    posing / semantics / framing / lighting, keyword heuristic);
  * posing share = mean over images of (#posing actions / #actions), with a
    bootstrap 95% CI, and the paired change vs the beta=0 run (the paper);
  * sanity: empty outputs, actions per image, words per action;
  * specificity (keyword proxy): share of actions with a vague word
    (enhance, vibrant, dynamic, ...) and with a concrete word (left/right, a
    body part, a named object, a direction);
  * pairwise Jaccard of content words between images. NOTE: vague outputs
    also score low here, so it is NOT a measure of image-specificity.
Several manifests can be passed (comma separated); every run kind starting
with "axis" is treated as one slider (trend + line in the figure).
A Spearman trend test of beta vs per-image posing share is run over the axis
runs. Random-direction runs are the control: they should not move the share.

Writes slider_report.txt, slider_summary.csv, slider_examples.txt and
slider.png (if matplotlib is installed) next to the manifest.

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/analyze_slider.py
"""

import glob
import json
import os
import re

import numpy as np
import pandas as pd

from src.analysis.steering_direction.analyze_directions import SCHEMES, label_action
from src.utils._runtime_paths import (
    resolve_project_experiments_root,
    resolve_project_relative_path,
)

PAPER4_CATS, PAPER4_MAP = SCHEMES["paper4"]
STOP = set(
    """a an the and or of to in on at for with by from into as is are be this that
    their them they his her it its more less so such than very slightly while
    ensure make adjust create add use image""".split()
)


VAGUE = (r"\b(enhanc\w*|vibran\w*|dynamic|engag\w*|atmospher\w*|overall|more (interesting|visually|appealing|"
         r"memorable|striking)|visual interest|unique|creative|captivating|eye-catching|mood|depth|ambiance|"
         r"appeal\w*|striking|elements?)\b")
CONCRETE = (r"\b(left|right|hand|arm|head|chin|eyes|leg|knee|shoulder|hat|glass|bottle|bouquet|rose|flower|fan|"
            r"umbrella|table|chair|rock|boat|tree|veil|dress|toward|towards|upward|downward|behind|in front of|closer)\b")


# outputs that are not actionable feedback (regex proxies, on the raw generation)
FAILURES = {
    "describe": r"^\W*(the image (shows|depicts|features|provided)|this image|in the image|# )",
    "remove_subject": r"remove (the|all) (person|people|child|woman|man|individuals?|couple|subject|bride|groom)\b(?! from the background)",
    "refusal": r"(no actions can|i'?m sorry|cannot|if you have another request)",
}


def share_matching(acts, pattern):
    flat = [a for x in acts for a in x]
    return float(np.mean([bool(re.search(pattern, a.lower())) for a in flat])) if flat else float("nan")


def split_actions(text) -> list[str]:
    """Generations are free text 'action, action, ...'; also handle lists/lines."""
    if isinstance(text, list):
        return [str(t).strip() for t in text if str(t).strip()]
    if isinstance(text, dict):
        return split_actions(text.get("actions", []))
    text = str(text or "").strip()
    parts = []
    for line in re.split(r"\n+", text):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line:
            continue
        # a new action starts after ", " / "; " / ". " followed by a capital letter
        parts += [p.strip(" .;,") for p in re.split(r"(?:,|;|\.)\s+(?=[A-Z])", line)]
    return [p for p in parts if len(p.split()) >= 2]


def load_run(task_name: str, model_dir="InternVL3_5-8B-HF", prompt="inference_prompt"):
    root = resolve_project_experiments_root() / task_name / "ppr10k" / model_dir / prompt
    files = sorted(glob.glob(str(root / "dataset*.jsonl")))
    rows = [json.loads(l) for f in files for l in open(f)]
    return {r["source_image_path"]: r for r in rows}


def content_words(actions):
    return {w for a in actions for w in re.findall(r"[a-z]+", a.lower()) if w not in STOP and len(w) > 2}


def mean_pairwise_jaccard(sets, max_pairs=60000, seed=0):
    n = len(sets)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, max_pairs)
    j = rng.integers(0, n, max_pairs)
    keep = i != j
    vals = [len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b])) for a, b in zip(i[keep], j[keep])]
    return float(np.mean(vals))


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def rank_corr(x, y):
    xr, yr = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(xr, yr)[0, 1])


def main(
    manifest: str | tuple = "experiments/steering_direction/slider/manifest.json",
    n_example_images: int = 4,
    out_dir: str | None = None,
):
    mlist = list(manifest) if isinstance(manifest, (tuple, list)) else str(manifest).split(",")
    infos = []
    for k, m in enumerate(mlist):
        inf = json.load(open(resolve_project_relative_path(m)))
        if k > 0:  # tag the axis runs of extra manifests by their prefix (e.g. axis_dorth)
            for r in inf["runs"]:
                if r["kind"] == "axis" and r["name"] != "beta_0":
                    r["kind"] = "axis_" + r["name"].rsplit("_", 1)[0]
        infos.append(inf)
    info = infos[0]
    out_dir = resolve_project_relative_path(out_dir) if out_dir else resolve_project_relative_path(mlist[0]).parent
    os.makedirs(out_dir, exist_ok=True)

    runs, per_image, raw = {}, {}, {}
    seen = set()
    all_runs = []
    for inf in infos:
        for r in inf["runs"]:
            if r["name"] not in seen:
                seen.add(r["name"])
                all_runs.append(r)
    for r in all_runs:
        data = load_run(r["task_name"])
        if not data:
            print(f"[skip] no outputs for {r['name']} ({r['task_name']})")
            continue
        runs[r["name"]] = r
        per_image[r["name"]] = {p: split_actions(row.get("actions")) for p, row in data.items()}
        raw[r["name"]] = {p: str(row.get("actions") or "").lower() for p, row in data.items()}
    if "beta_0" not in per_image:
        raise RuntimeError("beta_0 (paper baseline) run is missing")

    common = sorted(set.intersection(*[set(v) for v in per_image.values()]))
    print(f"{len(runs)} runs, {len(common)} images present in all of them")

    def labels(actions):
        return [PAPER4_MAP[label_action(a)] for a in actions]

    frac = {}  # name -> (N, 4) per-image category fractions
    rows = []
    for name, r in runs.items():
        acts = [per_image[name][p] for p in common]
        F = np.array(
            [[l.count(c) / len(l) for c in PAPER4_CATS] if (l := labels(a)) else [np.nan] * 4 for a in acts]
        )
        frac[name] = F
        valid = ~np.isnan(F[:, 0])
        posing = F[valid, 0]
        lo, hi = boot_ci(posing)
        row = {
            "name": name,
            "kind": r["kind"],
            "beta": r["beta"],
            "n_images": len(acts),
            "frac_empty": float((~valid).mean()),
            "actions_per_image": float(np.mean([len(a) for a in acts])),
            "words_per_action": float(np.mean([len(x.split()) for a in acts for x in a])) if any(acts) else 0.0,
            "posing_share": float(posing.mean()),
            "posing_ci_lo": lo,
            "posing_ci_hi": hi,
        }
        for k, c in enumerate(PAPER4_CATS[1:], start=1):
            row[f"{c}_share"] = float(np.nanmean(F[:, k]))
        row["pairwise_jaccard"] = mean_pairwise_jaccard([content_words(a) for a in acts])
        hits = np.array([[bool(re.search(pt, raw[name][p])) for pt in FAILURES.values()] for p in common])
        for k, c in enumerate(FAILURES):
            row[f"fail_{c}"] = float(hits[:, k].mean())
        row["fail_any"] = float(hits.any(1).mean())
        row["vague_share"] = share_matching(acts, VAGUE)
        row["concrete_share"] = share_matching(acts, CONCRETE)
        rows.append(row)

    base = frac["beta_0"][:, 0]
    for row in rows:
        diff = frac[row["name"]][:, 0] - base
        diff = diff[~np.isnan(diff)]
        row["posing_change_vs_paper"] = float(diff.mean())
        row["change_ci_lo"], row["change_ci_hi"] = boot_ci(diff)

    df = pd.DataFrame(rows).sort_values(["kind", "beta"])
    df.to_csv(out_dir / "slider_summary.csv", index=False)

    axis_kinds = sorted(k for k in df.kind.unique() if k.startswith("axis"))
    base_row = df[df.name == "beta_0"]
    axes, trends = {}, {}
    for k in axis_kinds:
        a = pd.concat([df[df.kind == k], base_row]).drop_duplicates("name").sort_values("beta")
        axes[k] = a
        xs, ys = [], []
        for _, row in a.iterrows():
            f = frac[row["name"]][:, 0]
            ok = ~np.isnan(f)
            xs += [row["beta"]] * int(ok.sum())
            ys += list(f[ok])
        trends[k] = rank_corr(xs, ys) if len(set(xs)) > 1 else float("nan")
    axis = axes.get("axis", next(iter(axes.values())))

    lines = [
        f"axis: {info['key']} layer {info['layer']}, cos(u, paper vector) = {info['cos(u, base vector)']:+.3f}",
        f"images: {len(common)}   Spearman(beta, per-image posing share): "
        + ", ".join(f"{k}={v:+.3f}" for k, v in trends.items()),
        "",
        f"{'run':11s} {'kind':11s} {'beta':>5s}  {'posing share [95% CI]':>24s}  {'change vs paper [95% CI]':>27s}  "
        f"{'sem':>5s} {'frm':>5s} {'lig':>5s}  {'acts':>4s} {'words':>5s} {'empty':>5s} {'vague':>5s} {'concr':>5s} {'fail':>5s}",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['name']:11s} {r['kind']:11s} {r['beta']:+5.1f}  {r['posing_share']:.3f} [{r['posing_ci_lo']:.3f},{r['posing_ci_hi']:.3f}]   "
            f"{r['posing_change_vs_paper']:+.3f} [{r['change_ci_lo']:+.3f},{r['change_ci_hi']:+.3f}]   "
            f"{r['semantics_share']:.2f} {r['framing_share']:.2f} {r['lighting_share']:.2f}  "
            f"{r['actions_per_image']:4.1f} {r['words_per_action']:5.1f} {r['frac_empty']:5.2f} "
            f"{r['vague_share']:5.2f} {r['concrete_share']:5.2f} {r['fail_any']:5.2f}"
        )
    lines += [
        "",
        "Read: an axis works as a slider if posing share rises with beta (Spearman > 0, CIs of",
        "change vs paper exclude 0 at |beta| > 0) while rand_* runs stay near 0. Check acts/words/",
        "empty for broken generations and vague/concr for generic advice (keyword proxies;",
        "teacher ~0.12/0.47, zero-shot student ~0.40/0.12). fail = share of images whose output describes",
        "the image, removes the main subject or refuses (regex proxy; per-type rates in the csv).",
    ]
    report = "\n".join(lines)
    print(report)
    (out_dir / "slider_report.txt").write_text(report + "\n")

    # qualitative examples: same image across the axis runs
    rng = np.random.default_rng(0)
    ex_lines = []
    for p in rng.choice(common, size=min(n_example_images, len(common)), replace=False):
        ex_lines.append(f"=== {p}")
        for _, r in df.iterrows():
            ex_lines.append(f"  [{r['name']}] " + " | ".join(per_image[r["name"]][p]))
    (out_dir / "slider_examples.txt").write_text("\n".join(ex_lines) + "\n")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> no figure")
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    rnd = df[df.kind == "random"]
    colors = ["#4C72B0", "#55A868", "#8172B2", "#CCB974"]
    for a, col, title in (
        (ax[0], "posing_share", "posing share of generated actions"),
        (ax[1], "vague_share", "actions with a vague word (keyword proxy)"),
        (ax[2], "fail_any", "non-actionable outputs (describe / remove subject / refusal)"),
    ):
        for c, (k, ak) in zip(colors, axes.items()):
            a.plot(ak.beta, ak[col], "o-", color=c, label=k)
            if col == "posing_share":
                a.fill_between(ak.beta, ak.posing_ci_lo, ak.posing_ci_hi, color=c, alpha=0.15)
        a.scatter(rnd.beta, rnd[col], marker="x", s=70, color="#C44E52", label="random direction", zorder=3)
        a.axvline(0, color="k", lw=0.6, ls=":")
        a.set(title=title, xlabel="beta (0 = paper)")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "slider.png", dpi=130)
    print(f"wrote {out_dir / 'slider.png'}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
