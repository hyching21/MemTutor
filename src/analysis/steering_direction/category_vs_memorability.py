"""Which kind of suggestion goes with a larger memorability gain (exploratory)?

RM by the main category of the suggestion, for the teacher (edits published by the authors:
experiments/steering_eval/paper_artifact/teacher_oracle.jsonl) and three of our groups, and
within-photo slopes. Prints only.

Usage: bash scripts/schedule_python.sh src/analysis/steering_direction/category_vs_memorability.py
"""

import json,re,numpy as np
L=json.load(open("experiments/steering_direction/llm_eval/llm_labels.json"))
C=["posing","semantics","framing","lighting"]
fwd=re.compile(r"(fac(e|ing)|look(ing)?|gaz(e|ing)|turn\w*)\b.{0,30}\b(forward|camera|viewer|front|straight ahead)",re.I)
def load(f):
    d={}
    for l in open(f):
        r=json.loads(l);e=r["entry_input"];d[e["source_image_path"]]=(float(r["target_score"])-e["source_score"])/e["source_score"]*100
    return d
R={"teacher":load("experiments/steering_eval/paper_artifact/teacher_oracle.jsonl")}
for run,g in (("beta_0","paper_beta0"),("beta_m0p5","orig_fixed_m0p5"),("dorth_m0p3","dorth_fixed_m0p3")):
    R[run]=load(f"experiments/steering_eval/metrics_input/{g}/final/dataset.jsonl")
def feat(run,p):
    r=L[run][p]; c=[x for x in r["category"] if x!="none"]
    if not c: return None
    return [c.count(k)/len(c) for k in C]+[float(any(fwd.search(a) for a in r["actions"]))]
g=np.random.default_rng(0)
def rank(x): return np.argsort(np.argsort(x,kind="stable"))
def ci(f,n,B=3000):
    v=[f(g.integers(0,n,n)) for _ in range(B)]; return np.nanpercentile(v,[2.5,97.5])
D={}
for run in R:
    ps=[p for p in R[run] if p in L[run] and feat(run,p)]
    D[run]={p:(feat(run,p),R[run][p]) for p in ps}
    F=np.array([D[run][p][0] for p in ps]); y=np.array([D[run][p][1] for p in ps])
    print(f"\n== {run} n={len(ps)}  mean RM {y.mean():.2f}  share posing {F[:,0].mean():.2f}  any 'face forward/camera' {F[:,4].mean():.2f}")
    dom=F[:,:4].argmax(1)
    for k in range(4):
        m=dom==k
        if m.sum()>=8: print(f"  mainly {C[k]:10s} n={m.sum():3d} RM {y[m].mean():6.2f}  ci {ci(lambda i:y[m][i].mean(),m.sum()).round(1)}  IR {100*(y[m]>0).mean():.0f}")
    for lab,m in (("with forward",F[:,4]==1),("without forward",F[:,4]==0)):
        print(f"  {lab:16s} n={m.sum():3d} RM {y[m].mean():6.2f} IR {100*(y[m]>0).mean():.0f}")
    print("  corr(posing share, RM)=%.2f"%np.corrcoef(F[:,0],y)[0,1], ci(lambda i:np.corrcoef(F[i,0],y[i])[0,1],len(y)).round(2))
# same photo, different suggestion: within-photo slopes over the three generated runs
runs=["beta_0","beta_m0p5","dorth_m0p3"]
ps=[p for p in D["beta_0"] if all(p in D[r] for r in runs)]
X=np.array([[D[r][p][0] for r in runs] for p in ps]); Y=np.array([[D[r][p][1] for r in runs] for p in ps])
X=X-X.mean(1,keepdims=True); Y=Y-Y.mean(1,keepdims=True)
print(f"\n== within photo, n={len(ps)} photos: RM change (points) when going from 0 to 1")
for k,n in enumerate(C+["face forward"]):
    f=lambda i:(X[i,:,k]*Y[i]).sum()/(X[i,:,k]**2).sum()
    print(f"  {n:12s} {f(np.arange(len(ps))):+.2f} ci {ci(f,len(ps)).round(2)}")
# how far apart are scores of different suggestions on the same photo, and best-of-3
Z=np.array([[D[r][p][1] for r in runs] for p in ps])
print("same-photo corr between runs", np.corrcoef(Z.T).round(2).tolist(), "best of 3 RM %.2f"%Z.max(1).mean(), "mean %.2f"%Z.mean(), "teacher same photos %.2f"%np.mean([R["teacher"][p] for p in ps if p in R["teacher"]]))
