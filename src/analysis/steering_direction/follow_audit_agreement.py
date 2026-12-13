"""Agreement between the human blind audit (audit/audit.csv) and the follow judge (audit/answers.csv).
Writes audit/agreement.txt."""
import csv, json, collections
import numpy as np
root = "experiments/steering_eval/follow"
H = {int(r[0]): r[3].strip().lower() for r in list(csv.reader(open(f"{root}/audit/audit.csv")))[1:]}
A = {int(r[0]): r for r in list(csv.reader(open(f"{root}/audit/answers.csv")))[1:]}
J = {(r := json.loads(l))["key"]: r for l in open(f"{root}/judged.jsonl")}
NOT_INSTR = {37, 39, 55}
items = []
for i in sorted(H):
    r = J[A[i][3]]
    items.append(dict(id=i, h=H[i], j=r["answer"], cat=r["category"], run=r["run"], p_yes=r["p"][0], key=r["key"]))
def kappa(a, b):
    labs = sorted(set(a) | set(b)); n = len(a)
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labs)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
def boot(items, f, n=5000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        s = [items[k] for k in rng.integers(0, len(items), len(items))]
        try: v.append(f(s))
        except ZeroDivisionError: pass
    return np.nanpercentile(v, [2.5, 97.5])
out = []
def block(name, its):
    if not its: return
    h4 = [x["h"] for x in its]; j4 = [x["j"] for x in its]
    hb = [x["h"] == "yes" for x in its]; jb = [x["j"] == "yes" for x in its]
    hy = [x["h"] in ("yes", "partly") for x in its]
    acc4 = lambda s: np.mean([x["h"] == x["j"] for x in s])
    accb = lambda s: np.mean([(x["h"] == "yes") == (x["j"] == "yes") for x in s])
    lo, hi = boot(its, accb)
    jy = [x for x in its if x["j"] == "yes"]; jn = [x for x in its if x["j"] != "yes"]
    out.append(f"\n[{name}]  n={len(its)}")
    out.append(f"  4-way exact agreement        {acc4(its):.0%}   kappa {kappa(h4, j4):+.2f}")
    out.append(f"  yes vs not-yes agreement     {accb(its):.0%} [{lo:.0%}, {hi:.0%}]   kappa {kappa(hb, jb):+.2f}")
    if jy: out.append(f"  judge yes  -> human yes {np.mean([x['h']=='yes' for x in jy]):.0%}, yes+partly {np.mean([x['h'] in ('yes','partly') for x in jy]):.0%}  (n={len(jy)})")
    if jn: out.append(f"  judge not-yes -> human yes {np.mean([x['h']=='yes' for x in jn]):.0%}, yes+partly {np.mean([x['h'] in ('yes','partly') for x in jn]):.0%}  (n={len(jn)})")
out.append("Human blind audit vs follow judge. Sample: 30 posing + 30 semantics, each half judge-yes / half judge-not-yes.")
block("all 60", items)
real = [x for x in items if x["id"] not in NOT_INSTR]
block("excluding 3 non-instruction clauses (#37 #39 #55)", real)
for c in ("posing", "semantics"): block(c + " (excl. non-instructions)", [x for x in real if x["cat"] == c])
out.append("\nconfusion (rows human, cols judge), excl. non-instructions")
L = ["yes", "partly", "no", "already"]; cm = collections.Counter((x["h"], x["j"]) for x in real)
out.append("           " + "".join(f"{l:>9}" for l in L))
for a in L: out.append(f"  {a:8} " + "".join(f"{cm[(a, b)]:>9}" for b in L))
# reweight to the real judge-yes share per category to estimate the true done-rate
rows = [r for r in J.values() if not r["control"]]
out.append("\nestimated true 'done' rate, reweighting the audit to the judge's real yes share (excl. non-instructions)")
for c in ("posing", "semantics"):
    share = np.mean([r["answer"] == "yes" for r in rows if r["category"] == c])
    s = [x for x in real if x["cat"] == c]
    py = np.mean([x["h"] == "yes" for x in s if x["j"] == "yes"]); pn = np.mean([x["h"] == "yes" for x in s if x["j"] != "yes"])
    py2 = np.mean([x["h"] in ("yes", "partly") for x in s if x["j"] == "yes"]); pn2 = np.mean([x["h"] in ("yes", "partly") for x in s if x["j"] != "yes"])
    out.append(f"  {c:10} judge yes {share:.0%} -> human-yes estimate {share*py+(1-share)*pn:.0%}, yes+partly {share*py2+(1-share)*pn2:.0%}")
out.append("\nby steering version (yes vs not-yes agreement, excl. non-instructions)")
for run in sorted({x["run"] for x in real}):
    s = [x for x in real if x["run"] == run]
    out.append(f"  {run:12} n={len(s):2}  {np.mean([(x['h']=='yes')==(x['j']=='yes') for x in s]):.0%}")
out.append("\ndisagreements (id, category, version, human -> judge, p_yes)")
for x in real:
    if (x["h"] == "yes") != (x["j"] == "yes"): out.append(f"  #{x['id']:02d} {x['cat']:9} {x['run']:11} {x['h']:7} -> {x['j']:7} {x['p_yes']:.2f}")
open(f"{root}/audit/agreement.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
