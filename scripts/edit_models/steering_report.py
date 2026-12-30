"""Tables for the steering groups under FLUX.1-Kontext and FireRed-Image-Edit-1.1.

    python steering_report.py            # writes experiments/steering_firered/report/{summary.md, per_case.csv}

Photos: only those whose edits are finished for every group under both editors, so groups and editors
stay paired (all 310 once the run is complete; the summary says how many).

Scores
  ours    FLUX: experiments/steering_eval/edits/scores_*.jsonl; source = source_score in dataset.jsonl
          FireRed: experiments/steering_firered/mem/scores.jsonl (score_mem.py, same predictor call)
  resmem  FLUX and source: experiments/steering_eval/resmem/scores.jsonl; FireRed: ours, same call
  IR = share of photos whose score went up; RM = mean relative change (%).
  CIs: 95% paired bootstrap over photos, 10,000 resamples, seed 0.
FireRed is scored as produced (its own aspect ratio, about 1 MP) and as the central square of it; FLUX
output is always 1024x1024. Crop baseline = the central square of the original photo, no editing.
"""

import csv
import glob
import json
from pathlib import Path

import numpy as np

from steering_eval import GROUPS, ROOT, SE, clause_table, groups

NAMES = {"paper_beta0": "Original MemCoach (paper_beta0)", "orig_fixed_m0p5": "orig_fixed_m0p5",
         "dorth_fixed_m0p3": "dorth_fixed_m0p3", "orig_per_image": "orig_per_image",
         "dorth_per_image": "dorth_per_image", "orig_per_image_cont": "orig_per_image_cont",
         "dorth_fallback": "dorth_fallback", "flux_empty": "empty instruction (flux_empty)"}
STEER = [g for g in GROUPS if g not in ("paper_beta0", "flux_empty")]
BASE = "paper_beta0"
N_BOOT = 10_000


def boot(x, seed=0):
    x = np.asarray(x, float)
    i = np.random.default_rng(seed).integers(0, len(x), (N_BOOT, len(x)))
    return x.mean(), *np.percentile(x[i].mean(1), [2.5, 97.5])


def fmt(m, lo, hi, d=2, pct=False):
    s = "%" if pct else ""
    return f"{m:+.{d}f}{s} [{lo:+.{d}f}, {hi:+.{d}f}]"


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def load():
    G = groups()
    photos = sorted(G[BASE])
    flux_ours = {}
    for f in [SE / "edits/partial_scores.jsonl", *sorted(glob.glob(str(SE / "edits/scores_*.jsonl")))]:
        if Path(f).exists():
            flux_ours.update({(r := json.loads(l))["key"]: r["score"] for l in open(f)})
    rm = {(r := json.loads(l))["name"]: r["score"] for l in open(SE / "resmem/scores.jsonl")}
    crop = {(r["photo"]): r["score"] for l in open(SE / "crop_baseline/scores.jsonl")
            if (r := json.loads(l))["version"] == "center_crop"}
    mine = {}
    if (ROOT / "mem/scores.jsonl").exists():
        mine = {((r := json.loads(l))["predictor"], r["name"]): r["score"] for l in open(ROOT / "mem/scores.jsonl")}
    S = {}  # (predictor, editor) -> {group: {photo: score}}
    for g in GROUPS:
        for p in photos:
            k = G[g][p]["key"]
            S.setdefault(("ours", "flux"), {}).setdefault(g, {})[p] = flux_ours.get(k)
            S.setdefault(("resmem", "flux"), {}).setdefault(g, {})[p] = rm.get(f"edit/{k}")
            for pred in ("ours", "resmem"):
                S.setdefault((pred, "firered"), {}).setdefault(g, {})[p] = mine.get((pred, f"edit/firered/{k}"))
                S.setdefault((pred, "firered_sq"), {}).setdefault(g, {})[p] = mine.get((pred, f"square/firered/{k}"))
    src = {"ours": {p: G[BASE][p]["source_score"] for p in photos}, "resmem": {p: rm[f"orig/{p}"] for p in photos}}
    crops = {"ours": crop, "resmem": {p: rm.get(f"crop/{p}") for p in photos}}
    return G, photos, S, src, crops, mine


def judge_rows():
    rows = {}
    for f in [ROOT / "judge/reused.jsonl", *glob.glob(str(ROOT / "judge/judged_*.jsonl"))]:
        if Path(f).exists():
            for l in open(f):
                r = json.loads(l)
                rows[r["task"]] = r
    return rows


def main():
    G, photos, S, src, crops, mine = load()
    J = judge_rows()
    table, mismatch, unlabelled = clause_table(G)
    keep = {(k, i): cat for k, cs in table.items() for i, _, cat in cs}  # clauses labelled "none" are not in it
    n_all = sum(r["kind"] == "clause" for r in J.values())
    J = {t: r for t, r in J.items() if r["kind"] != "clause" or (r["key"], r["clause"]) in keep}
    n_kept = sum(r["kind"] == "clause" for r in J.values())
    emb = None
    if (ROOT / "preserve/similarity.csv").exists():
        emb = {r["name"]: (float(r["dino"]), float(r["clip"])) for r in csv.DictReader(open(ROOT / "preserve/similarity.csv"))}
    EDS = ["flux", "firered", "firered_sq"]
    ED_NAME = {"flux": "FLUX.1-Kontext", "firered": "FireRed (native)", "firered_sq": "FireRed (square crop)"}

    # photos complete for every group, both editors, both predictors
    ok = [p for p in photos if all(S[(pr, e)][g][p] is not None for pr in ("ours", "resmem") for e in EDS for g in GROUPS)]
    P = ok
    lines = [f"# Steering groups under FLUX.1-Kontext vs FireRed-Image-Edit-1.1", "",
             f"{len(P)} of {len(photos)} photos complete for all {len(GROUPS)} groups under both editors "
             f"(FireRed edits scored: {sum(('ours', f'edit/firered/{k}') in mine for k in {r['key'] for g in G.values() for r in g.values()})}"
             f" of 1594).", "",
             f"Clause labels: llm_labels.json, and dorth_fallback/labels.json for the "
             f"suggestions it does not cover ({mismatch} splits differ, {len(unlabelled)} suggestions unlabelled). "
             f"{n_kept} clause judgements used, {n_all - n_kept} left out (labelled 'none').", ""]
    if not P:
        print("\n".join(lines))
        return

    def rel(pred, e, g):
        s, x = np.array([src[pred][p] for p in P]), np.array([S[(pred, e)][g][p] for p in P])
        return (x - s) / s * 100, (x > s).astype(float)

    # ---- [1] IR / RM per editor and predictor
    res = {}
    for pred, pname in (("ours", "SigLIP+MLP (paper's predictor)"), ("resmem", "ResMem")):
        lines += [f"## [1] {pname}: IR / RM, difference to Original MemCoach (paired 95% CI)", ""]
        for e in EDS:
            lines += [f"**{ED_NAME[e]}**", "", "| group | IR | RM | IR − MemCoach | RM − MemCoach |", "|---|---|---|---|---|"]
            b_rm, b_ir = rel(pred, e, BASE)
            for g in GROUPS:
                r_m, r_i = rel(pred, e, g)
                res[(pred, e, g)] = (r_i.mean() * 100, r_m.mean())
                d = "" if g == BASE else f"| {fmt(*(boot((r_i - b_ir) * 100)), d=1)} | {fmt(*boot(r_m - b_rm))} "
                lines.append(f"| {NAMES[g]} | {r_i.mean():.1%} | {r_m.mean():+.2f}% " + (d or "| | ") + "|")
            c = np.array([crops[pred][p] for p in P])
            s = np.array([src[pred][p] for p in P])
            cr = (c - s) / s * 100
            lines.append(f"| crop baseline (center square, no edit) | {(c > s).mean():.1%} | {cr.mean():+.2f}% "
                         f"| {fmt(*(boot(((c > s) - b_ir) * 100)), d=1)} | {fmt(*boot(cr - b_rm))} |")
            lines.append("")
            lines.append(f"Edit − crop baseline, RM: " + "; ".join(
                f"{g} {fmt(*boot(rel(pred, e, g)[0] - cr))}" for g in (BASE, "dorth_fallback", "flux_empty")))
            lines.append("")

    # ---- [2] does the change of editor change the steering effect?
    lines += ["## [2] Steering effect (group − Original MemCoach), FireRed vs FLUX", "",
              "Difference of differences: (group − MemCoach) under FireRed minus the same under FLUX, RM, paired CI.", "",
              "| group | pred | FLUX: RM − MemCoach | FireRed: RM − MemCoach | FireRed − FLUX |", "|---|---|---|---|---|"]
    for g in STEER + ["flux_empty"]:
        for pred in ("ours", "resmem"):
            df = rel(pred, "flux", g)[0] - rel(pred, "flux", BASE)[0]
            dr = rel(pred, "firered", g)[0] - rel(pred, "firered", BASE)[0]
            lines.append(f"| {g} | {pred} | {fmt(*boot(df))} | {fmt(*boot(dr))} | {fmt(*boot(dr - df))} |")
    lines.append("")

    # ---- [3] ranking
    lines += ["## [3] Ranking of the methods by RM (1 = highest), MemCoach and the 6 steering variants", ""]
    meth = [BASE] + STEER
    hdr = "| method | " + " | ".join(f"{ED_NAME[e]} {pr}" for pr in ("ours", "resmem") for e in EDS) + " |"
    lines += [hdr, "|---" * (1 + 2 * len(EDS)) + "|"]
    rank = {}
    for pr in ("ours", "resmem"):
        for e in EDS:
            v = [res[(pr, e, g)][1] for g in meth]
            order = np.argsort(np.argsort(-np.array(v))) + 1
            rank[(pr, e)] = dict(zip(meth, order))
    for g in meth:
        lines.append(f"| {g} | " + " | ".join(f"{rank[(pr, e)][g]} ({res[(pr, e, g)][1]:+.2f})" for pr in ("ours", "resmem") for e in EDS) + " |")
    lines.append("")
    for pr in ("ours", "resmem"):
        a = [res[(pr, "flux", g)][1] for g in meth]
        for e in ("firered", "firered_sq"):
            b = [res[(pr, e, g)][1] for g in meth]
            lines.append(f"- {pr}: FLUX vs {ED_NAME[e]}: Spearman {spearman(a, b):+.2f}, Kendall {kendall(a, b):+.2f} (7 methods)")
    lines.append("")

    # ---- [4] native vs square
    lines += ["## [4] FireRed native output vs its central square (RM, paired CI)", "",
              "| group | pred | native | square | square − native |", "|---|---|---|---|---|"]
    for g in GROUPS:
        for pred in ("ours", "resmem"):
            a, b = rel(pred, "firered", g)[0], rel(pred, "firered_sq", g)[0]
            lines.append(f"| {g} | {pred} | {a.mean():+.2f}% | {b.mean():+.2f}% | {fmt(*boot(b - a))} |")
    lines.append("")

    # ---- [5] instruction following and preservation
    by_edit = {}
    for r in J.values():
        if r["kind"] == "clause":
            by_edit.setdefault((r["editor"], r["key"]), []).append(r["answer"])
    single = {(r["editor"], r["kind"], r["key"] if r["editor"] != "photo" else r["photo"]): r for r in J.values() if r["kind"] != "clause"}
    cnt = lambda r: "ABCDE".index(r["answer"])
    lines += ["## [5] Instruction following and content preservation (InternVL3.5-8B judge)", "",
              "Clause yes = share of clauses judged A (yes), pooled; complete = every clause of the suggestion yes. "
              "People lost = fewer people counted in the edit than in the photo; identity = 'someone missing, replaced "
              "or added'; background = 'a different place' (partly different in brackets). "
              "DINO / CLIP: cosine similarity to the original; unrecog. = DINO below the teacher's re-shoot of the same scene.", "",
              "| group | editor | clause yes | partly | complete | people lost | identity | background | DINO | CLIP | unrecog. |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    follow = {}
    for g in GROUPS:
        for e in ("flux", "firered"):
            ans, comp, lost, ident, bg, bgp, dn, cl, un = [], [], [], [], [], [], [], [], []
            for p in P:
                k = G[g][p]["key"]
                a = by_edit.get((e, k))
                if a is not None and g != "flux_empty":
                    ans += a
                    comp.append(all(x == "yes" for x in a))
                c0, c1 = single.get(("photo", "count", p)), single.get((e, "count", k))
                if c0 and c1:
                    lost.append(cnt(c1) < cnt(c0))
                s = single.get((e, "same", k))
                if s:
                    ident.append(s["answer"] == "B")
                b = single.get((e, "bg", k))
                if b:
                    bg.append(b["answer"] == "C")
                    bgp.append(b["answer"] == "B")
                if emb:
                    name = f"edit/{k}" if e == "flux" else f"firered/{k}"
                    if name in emb:
                        dn.append(emb[name][0])
                        cl.append(emb[name][1])
                        un.append(emb[name][0] < emb[f"tgt/{p}"][0])
            m = lambda x: f"{np.mean(x):.0%}" if x else "–"
            f2 = lambda x: f"{np.mean(x):.3f}" if x else "–"
            follow[(e, g)] = (np.mean([x == "yes" for x in ans]) if ans else np.nan, np.mean(comp) if comp else np.nan)
            lines.append(f"| {g} | {e} | {m([x == 'yes' for x in ans]) if ans else '–'} | {m([x == 'partly' for x in ans]) if ans else '–'} "
                         f"| {m(comp)} | {m(lost)} | {m(ident)} | {m(bg)} ({m(bgp)}) | {f2(dn)} | {f2(cl)} | {m(un)} |")
    lines.append("")
    ctrl = [json.loads(l) for l in open(SE / "follow/judged.jsonl")]
    ctrl = [r for r in ctrl if r["control"]]
    lines.append(f"Judge control (photo shown as its own edit, {len(ctrl)} clauses, editor-independent, from steering_eval/follow): "
                 f"yes {np.mean([r['answer'] == 'yes' for r in ctrl]):.1%}.")
    lines.append("")

    # ---- [6] does better following give more memorability?
    lines += ["## [6] Instruction following vs memorability", ""]
    for pred in ("ours", "resmem"):
        xs, ys = [], []
        for g in meth:
            fy = follow[("firered", g)][0] - follow[("flux", g)][0]
            dy = res[(pred, "firered", g)][1] - res[(pred, "flux", g)][1]
            xs.append(fy * 100)
            ys.append(dy)
        lines.append(f"- {pred}: per method, change of clause-yes rate (FireRed − FLUX, points) vs change of RM: "
                     + "; ".join(f"{g} {x:+.0f} pt / {y:+.2f}" for g, x, y in zip(meth, xs, ys)))
    # within edit: same (photo, suggestion), FireRed vs FLUX
    for pred in ("ours", "resmem"):
        dF, dR, who = [], [], []
        for g in meth:
            for j, p in enumerate(P):
                k = G[g][p]["key"]
                a, b = by_edit.get(("flux", k)), by_edit.get(("firered", k))
                if not a or not b:
                    continue
                s = src[pred][p]
                dF.append(np.mean([x == "yes" for x in b]) - np.mean([x == "yes" for x in a]))
                dR.append((S[(pred, "firered")][g][p] - S[(pred, "flux")][g][p]) / s * 100)
                who.append(j)
        dF, dR, who = np.array(dF), np.array(dR), np.array(who)
        if len(dF) < 10:
            lines.append(f"- {pred}: too few edits judged under both editors ({len(dF)})")
            continue
        slope = np.polyfit(dF, dR, 1)[0] if len(dF) > 2 else np.nan
        r = np.random.default_rng(0)
        rows = [np.flatnonzero(who == j) for j in range(len(P))]  # a photo appears once per method: resample photos
        bs = [np.polyfit(dF[i], dR[i], 1)[0]
              for i in (np.concatenate([rows[j] for j in r.integers(0, len(P), len(P))]) for _ in range(2000))]
        lines.append(f"- {pred}: same suggestion, FireRed minus FLUX (n={len(dF)} edits, 7 methods): RM change per +100 pt "
                     f"clause-yes rate {slope:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] "
                     f"(bootstrap over photos, 2,000); corr {np.corrcoef(dF, dR)[0, 1]:+.2f}")
    for pred in ("ours", "resmem"):
        for e in ("flux", "firered"):
            full, part = [], []
            for g in meth:
                for p in P:
                    k = G[g][p]["key"]
                    a = by_edit.get((e, k))
                    if not a:
                        continue
                    s = src[pred][p]
                    v = (S[(pred, e)][g][p] - s) / s * 100
                    (full if all(x == "yes" for x in a) else part).append(v)
            if not full or not part:
                continue
            lines.append(f"- {pred}, {e}: RM of completely followed edits {np.mean(full):+.2f}% (n={len(full)}) vs the rest "
                         f"{np.mean(part):+.2f}% (n={len(part)})")
    lines.append("")
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report/summary.md").write_text("\n".join(lines) + "\n")

    # ---- per-case CSV
    with open(ROOT / "report/per_case.csv", "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["photo", "group", "key", "suggestion", "src_ours", "src_resmem", "crop_ours", "crop_resmem"]
        for e in EDS:
            hdr += [f"{e}_ours", f"{e}_resmem"]
        for e in ("flux", "firered"):
            hdr += [f"{e}_clauses", f"{e}_clause_yes", f"{e}_complete", f"{e}_people_photo", f"{e}_people_edit",
                    f"{e}_identity_changed", f"{e}_background", f"{e}_dino", f"{e}_clip"]
        w.writerow(hdr)
        for p in photos:
            for g in GROUPS:
                r = G[g][p]
                k = r["key"]
                row = [p, g, k, " ".join(r["actions"]) if isinstance(r["actions"], list) else r["actions"],
                       src["ours"][p], src["resmem"][p], crops["ours"].get(p), crops["resmem"].get(p)]
                for e in EDS:
                    row += [S[("ours", e)][g][p], S[("resmem", e)][g][p]]
                for e in ("flux", "firered"):
                    a = by_edit.get((e, k)) if g != "flux_empty" else None
                    c0, c1 = single.get(("photo", "count", p)), single.get((e, "count", k))
                    s_, b_ = single.get((e, "same", k)), single.get((e, "bg", k))
                    name = f"edit/{k}" if e == "flux" else f"firered/{k}"
                    dn = cl = None
                    if emb and name in emb:
                        dn, cl = emb[name]
                    row += [len(a) if a else "", np.mean([x == "yes" for x in a]) if a else "",
                            (all(x == "yes" for x in a)) if a else "", cnt(c0) if c0 else "", cnt(c1) if c1 else "",
                            (s_["answer"] == "B") if s_ else "",
                            {"A": "same", "B": "partly", "C": "different"}[b_["answer"]] if b_ else "", dn, cl]
                w.writerow(row)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
