"""Does memorability go up because FLUX carried out the suggestion, or regardless of it?

Joins the follow judge (follow/judged.jsonl, posing + semantics clauses only, the two
categories the 60-item human audit supports) with the memorability scores of the FLUX edits.

Per edit (photo x suggestion):
  follow     share of its posing/semantics clauses the judge says FLUX carried out ("yes")
  status     followed = all yes, partial = some yes, failed = none yes
  RM_src     relative change vs the original photo (the paper's RM)
  d_empty    score(edit) - score(empty-instruction edit of the same photo), in score points x100;
             cancels the square output and FLUX's generic changes, which both edits share

Sections
  [1] by status, over unique edits: RM_src, d_empty, win rate vs empty
  [2] within the same photo: edits with a higher follow share vs lower (photo fixed effect)
  [3] by group: failure rate; RM_src and d_empty for followed vs failed edits
  [4] by category of the clause: does a carried-out posing / semantics clause add score?
Bootstrap CIs resample photos.

Output: experiments/steering_eval/follow/follow_vs_mem.txt
"""

import collections
import json
from pathlib import Path

import numpy as np

from src.analysis.steering_direction.edit_eval import GROUPS, job_key, text_of
from src.analysis.steering_direction.edit_report import BASE, read_scores
from src.utils._runtime_paths import resolve_project_relative_path

CATS = ("posing", "semantics")


def boot_by_photo(photos, values, n=5000, seed=0):
    """mean of values with a CI from resampling photos (values: list of (photo, x))."""
    by = collections.defaultdict(list)
    for p, x in zip(photos, values):
        by[p].append(x)
    keys = list(by)
    sums = np.array([sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(keys), (n, len(keys)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return sums.sum() / cnts.sum(), *np.percentile(m, [2.5, 97.5])


def fmt(t, pct=False):
    m, lo, hi = t
    s = "%" if pct else ""
    return f"{m:+6.2f}{s} [{lo:+6.2f}, {hi:+6.2f}]"


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    groups = GROUPS.split(",")
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")} for g in groups}
    key = {g: {p: job_key(p, text_of(r["actions"])) for p, r in rows[g].items()} for g in groups}
    scores = read_scores(root / "edits")
    src = {p: r["source_score"] for p, r in rows[BASE].items()}
    empty = {p: scores[key["flux_empty"][p]] for p in src}

    judged = [json.loads(l) for l in open(root / "follow" / "judged.jsonl")]
    clauses = collections.defaultdict(list)  # edit key -> [(category, yes)]
    for r in judged:
        if r["control"] or r["category"] not in CATS:
            continue
        clauses[Path(r["edit"]).stem].append((r["category"], r["answer"] == "yes"))

    edits = {}  # unique edit key -> info
    for g in groups[:-1]:
        for p in src:
            k = key[g][p]
            if k not in clauses:
                continue  # no posing/semantics clause in this suggestion
            c = clauses[k]
            f = np.mean([y for _, y in c])
            e = edits.setdefault(k, {"photo": p, "groups": [], "follow": f, "clauses": c,
                                     "status": "followed" if f == 1 else "failed" if f == 0 else "partial",
                                     "rm": 100 * (scores[k] - src[p]) / src[p],
                                     "d": 100 * (scores[k] - empty[p])})
            e["groups"].append(g)

    L = [f"{len(edits)} unique edits with >=1 posing/semantics clause (judge 'yes' = carried out)",
         "RM_src: % change vs original photo.  d_empty: score(edit) - score(empty-instruction edit), x100.",
         "win: share of edits scoring above the empty-instruction edit of the same photo.",
         f"empty-instruction edit itself: RM_src {np.mean([100 * (empty[p] - src[p]) / src[p] for p in src]):+.2f}%", ""]

    L.append("[1] by status (unique edits)")
    L.append(f"  {'status':9s} {'n':>5s}   {'RM_src':>24s}   {'d_empty':>24s}   win")
    for st in ("followed", "partial", "failed"):
        es = [e for e in edits.values() if e["status"] == st]
        ph = [e["photo"] for e in es]
        L.append(f"  {st:9s} {len(es):5d}   {fmt(boot_by_photo(ph, [e['rm'] for e in es]), True)}   "
                 f"{fmt(boot_by_photo(ph, [e['d'] for e in es]))}   {np.mean([e['d'] > 0 for e in es]):.0%}")

    # [2] within photo: demean follow share and score by photo, slope with photo bootstrap
    L += ["", "[2] within the same photo (photo fixed effect): score change per +1.0 follow share"]
    byp = collections.defaultdict(list)
    for e in edits.values():
        byp[e["photo"]].append(e)
    multi = [p for p, es in byp.items() if len({e["follow"] for e in es}) > 1]

    def slope(ps, field):
        x, y = [], []
        for p in ps:
            es = byp[p]
            fx = np.array([e["follow"] for e in es]); fy = np.array([e[field] for e in es])
            x += list(fx - fx.mean()); y += list(fy - fy.mean())
        x, y = np.array(x), np.array(y)
        return (x * y).sum() / (x * x).sum()

    r = np.random.default_rng(0)
    for field, name in (("rm", "RM_src (%)"), ("d", "score x100")):
        b = [slope(list(r.choice(multi, len(multi))), field) for _ in range(2000)]
        lo, hi = np.percentile(b, [2.5, 97.5])
        L.append(f"  {name:12s} {slope(multi, field):+6.2f} [{lo:+6.2f}, {hi:+6.2f}]   ({len(multi)} photos with differing follow shares)")

    L += ["", "[3] by group (per photo, each group's own edit)"]
    L.append(f"  {'group':20s} {'fail':>5s} {'follow':>6s}   {'RM_src followed+partial':>26s} {'RM_src failed':>26s}   "
             f"{'d_empty followed+partial':>26s} {'d_empty failed':>26s}")
    for g in groups[:-1]:
        es = [edits[key[g][p]] for p in src if key[g][p] in edits]
        ok = [e for e in es if e["status"] != "failed"]; bad = [e for e in es if e["status"] == "failed"]
        cells = []
        for field, pct in (("rm", True), ("d", False)):
            for s in (ok, bad):
                cells.append(fmt(boot_by_photo([e["photo"] for e in s], [e[field] for e in s]), pct) if len(s) > 5 else "n/a".rjust(26))
        L.append(f"  {g:20s} {len(bad) / len(es):5.0%} {np.mean([e['follow'] for e in es]):6.0%}   "
                 f"{cells[0]:>26s} {cells[1]:>26s}   {cells[2]:>26s} {cells[3]:>26s}")
    L.append("  (followed vs failed compares different photos and suggestions: descriptive, not causal)")

    L += ["", "[4] by clause category: mean d_empty of edits by whether a clause of that category was carried out"]
    for c in CATS:
        yes = [e for e in edits.values() if any(cc == c and y for cc, y in e["clauses"])]
        no = [e for e in edits.values() if any(cc == c for cc, _ in e["clauses"]) and not any(cc == c and y for cc, y in e["clauses"])]
        a = boot_by_photo([e["photo"] for e in yes], [e["d"] for e in yes])
        b = boot_by_photo([e["photo"] for e in no], [e["d"] for e in no])
        L.append(f"  {c:10s} carried out n={len(yes):4d} {fmt(a)}   not carried out n={len(no):4d} {fmt(b)}")

    out = root / "follow" / "follow_vs_mem.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
