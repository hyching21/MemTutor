"""Does memorability go up because FLUX carried out the suggestion, or regardless of it?

Joins the follow judge (follow/judged.jsonl, posing + semantics clauses only, the two
categories the 60-item human audit supports) with the memorability scores of the FLUX edits.

Per edit (photo x suggestion):
  follow     share of its posing/semantics clauses the judge says FLUX carried out ("yes")
  status     followed = all yes, partial = some yes, failed = none yes
  IR_src     share of edits scoring above the original photo (the paper's IR)
  RM_src     relative change vs the original photo (the paper's RM)
  d_empty    score(edit) - score(empty-instruction edit of the same photo), in score points x100;
             cancels the square output and FLUX's generic changes, which both edits share

Sections
  [1] by status, over unique edits: IR_src, RM_src, d_empty, win rate vs empty
  [2] within the same photo: edits with a higher follow share vs lower (photo fixed effect)
  [3] by group: failure rate; IR_src, RM_src and d_empty for followed vs failed edits
  [4] by category of the clause: does a carried-out posing / semantics clause add score?
  [5] each group vs paper_beta0 on the same photos: only photos where FLUX carried out at
      least part of BOTH suggestions, so the two sides no longer differ in which photos they keep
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


def fmt_share(t):
    m, lo, hi = t
    return f"{m:.1f}% [{lo:.1f}, {hi:.1f}]"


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
                                     "ir": 100.0 * (scores[k] > src[p]),
                                     "rm": 100 * (scores[k] - src[p]) / src[p],
                                     "d": 100 * (scores[k] - empty[p])})
            e["groups"].append(g)

    L = [f"{len(edits)} unique edits with >=1 posing/semantics clause (judge 'yes' = carried out)",
         "IR_src: % of edits scoring above the original photo.",
         "RM_src: % change vs original photo.  d_empty: score(edit) - score(empty-instruction edit), x100.",
         "win: share of edits scoring above the empty-instruction edit of the same photo.",
         f"empty-instruction edit itself: IR_src {np.mean([100 * (empty[p] > src[p]) for p in src]):.1f}%, RM_src {np.mean([100 * (empty[p] - src[p]) / src[p] for p in src]):+.2f}%", ""]

    L.append("[1] by status (unique edits)")
    L.append(f"  {'status':9s} {'n':>5s}   {'IR_src':>24s}   {'RM_src':>24s}   {'d_empty':>24s}   win")
    for st in ("followed", "partial", "failed"):
        es = [e for e in edits.values() if e["status"] == st]
        ph = [e["photo"] for e in es]
        L.append(f"  {st:9s} {len(es):5d}   {fmt_share(boot_by_photo(ph, [e['ir'] for e in es])):>24s}   {fmt(boot_by_photo(ph, [e['rm'] for e in es]), True)}   "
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
    r_ir = np.random.default_rng(0)  # own generator, so adding IR leaves the RM / score intervals as they were
    for field, name, r in (("ir", "IR_src (pt)", r_ir), ("rm", "RM_src (%)", r), ("d", "score x100", r)):
        b = [slope(list(r.choice(multi, len(multi))), field) for _ in range(2000)]
        lo, hi = np.percentile(b, [2.5, 97.5])
        L.append(f"  {name:12s} {slope(multi, field):+6.2f} [{lo:+6.2f}, {hi:+6.2f}]   ({len(multi)} photos with differing follow shares)")

    L += ["", "[3] by group (per photo, each group's own edit)"]
    L.append(f"  {'group':20s} {'fail':>5s} {'follow':>6s}   {'IR_src followed+partial':>26s} {'IR_src failed':>26s}   {'RM_src followed+partial':>26s} {'RM_src failed':>26s}   "
             f"{'d_empty followed+partial':>26s} {'d_empty failed':>26s}")
    for g in groups[:-1]:
        es = [edits[key[g][p]] for p in src if key[g][p] in edits]
        ok = [e for e in es if e["status"] != "failed"]; bad = [e for e in es if e["status"] == "failed"]
        cells = []
        for field, pct in (("ir", True), ("rm", True), ("d", False)):
            for s in (ok, bad):
                if len(s) <= 5:
                    cells.append("n/a")
                    continue
                t = boot_by_photo([e["photo"] for e in s], [e[field] for e in s])
                cells.append(fmt_share(t) if field == "ir" else fmt(t, pct))
        L.append(f"  {g:20s} {len(bad) / len(es):5.0%} {np.mean([e['follow'] for e in es]):6.0%}   "
                 f"{cells[0]:>26s} {cells[1]:>26s}   {cells[2]:>26s} {cells[3]:>26s}   "
                 f"{cells[4]:>26s} {cells[5]:>26s}")
    L.append("  (followed vs failed compares different photos and suggestions: descriptive, not causal)")

    L += ["", "[4] by clause category: mean d_empty of edits by whether a clause of that category was carried out"]
    for c in CATS:
        yes = [e for e in edits.values() if any(cc == c and y for cc, y in e["clauses"])]
        no = [e for e in edits.values() if any(cc == c for cc, _ in e["clauses"]) and not any(cc == c and y for cc, y in e["clauses"])]
        a = boot_by_photo([e["photo"] for e in yes], [e["d"] for e in yes])
        b = boot_by_photo([e["photo"] for e in no], [e["d"] for e in no])
        L.append(f"  {c:10s} carried out n={len(yes):4d} {fmt(a)}   not carried out n={len(no):4d} {fmt(b)}")

    L += ["", f"[5] group vs {BASE} on the same photos, both suggestions at least partly carried out",
          "  (same: photos where both groups gave the identical suggestion, difference 0.  diff: group - paper, paired by photo)"]
    L.append(f"  {'group':20s} {'n':>4s} {'same':>4s}   {'IR paper':>8s} {'IR group':>8s} {'IR diff (pt)':>24s}   "
             f"{'RM paper':>8s} {'RM group':>8s} {'RM diff (pt)':>24s}")
    for g in groups[:-1]:
        if g == BASE:
            continue
        ps = [p for p in src if all(key[x][p] in edits and edits[key[x][p]]["status"] != "failed" for x in (g, BASE))]
        ours = [edits[key[g][p]] for p in ps]; paper = [edits[key[BASE][p]] for p in ps]
        ir, rm = (fmt(boot_by_photo(ps, [a[k] - b[k] for a, b in zip(ours, paper)])) for k in ("ir", "rm"))
        m = lambda es, k: np.mean([e[k] for e in es])
        L.append(f"  {g:20s} {len(ps):4d} {sum(key[g][p] == key[BASE][p] for p in ps):4d}   "
                 f"{m(paper, 'ir'):7.1f}% {m(ours, 'ir'):7.1f}% {ir:>24s}   {m(paper, 'rm'):+7.2f}% {m(ours, 'rm'):+7.2f}% {rm:>24s}")
    L.append("  (covers only photos where both suggestions could be carried out, not all 310)")

    out = root / "follow" / "follow_vs_mem.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
