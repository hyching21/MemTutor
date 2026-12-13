"""Agreement between the human annotation (human_*.csv), Gemma and the keyword rules.

The sample is balanced over source x Gemma label, so rare labels are over-represented.
"weighted" re-weights each item to the frequency of its (source, Gemma label) stratum,
i.e. it estimates the accuracy over all labelled clauses / outputs.

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/llm_agreement.py
"""

import csv
import json
from collections import Counter

import numpy as np

from src.analysis.steering_direction.analyze_directions import label_action
from src.analysis.steering_direction.analyze_slider import PAPER4_MAP
from src.analysis.steering_direction.llm_label import QUESTIONS, keyword_fail
from src.utils._runtime_paths import resolve_project_relative_path

TYPO = {"semantic": "semantics"}


def kappa(a, b):
    a, b = np.array(a), np.array(b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def line(name, a, b, w=None):
    a, b = np.array(a), np.array(b)
    rng = np.random.default_rng(0)
    ks = [kappa(a[i], b[i]) for i in rng.integers(0, len(a), (2000, len(a)))]
    lo, hi = np.nanpercentile(ks, [2.5, 97.5])
    s = f"  {name:18s} agree {(a == b).mean():.2f}   kappa {kappa(a, b):.2f} [{lo:.2f}, {hi:.2f}]"
    return s + (f"   weighted agree {np.average(a == b, weights=w):.2f}" if w is not None else "")


def confusion(human, gemma, labels):
    c = Counter(zip(human, gemma))
    rows = [f"  {'human / Gemma':15s}" + "".join(f"{x[:10]:>11s}" for x in labels)]
    return rows + [f"  {h:15s}" + "".join(f"{c[h, g]:11d}" for g in labels) for h in labels if any(c[h, g] for g in labels)]


def main(out_dir: str = "experiments/steering_direction/llm_eval"):
    out = resolve_project_relative_path(out_dir)
    key = json.load(open(out / "human_key.json"))
    L = json.load(open(out / "llm_labels.json"))
    lines = []

    def read(name, n):  # by column position: the header may have been edited
        rows = list(csv.reader(open(out / f"{name}.csv", encoding="utf-8-sig", newline="")))[1:]
        rows = {int(r[0]): [TYPO.get(x.strip().lower(), x.strip().lower()) for x in r[2 : 2 + n]] for r in rows if r}
        return [rows[i] for i in sorted(rows)]

    def weights(rec, field):
        pop = Counter((s, v) for s, per in L.items() for d in per.values()
                      for v in (d[field] if isinstance(d[field], list) else [d[field]]))
        smp = Counter((r["source"], r[field]) for r in rec)
        return [pop[r["source"], r[field]] / smp[r["source"], r[field]] for r in rec]

    def block(title, rec, human, field, labels, keyword=None):
        ok = [i for i, h in enumerate(human) if h in labels]
        lines.append(f"{title} (n={len(ok)}, blank/unknown {len(human) - len(ok)})")
        h, g = [human[i] for i in ok], [rec[i][field] for i in ok]
        w = [weights(rec, field)[i] for i in ok]
        lines.append(line("human vs Gemma", h, g, w))
        if keyword:
            k = [keyword(rec[i]["text"]) for i in ok]
            lines.append(line("human vs keyword", h, k, w))
            lines.append(line("Gemma vs keyword", g, k))
        lines.extend(confusion(h, g, labels))
        for i in ok:
            if human[i] != rec[i][field]:
                lines.append(f"    #{i + 1} human={human[i]} gemma={rec[i][field]} [{rec[i]['source']}] {rec[i]['text'][:150]}")
        lines.append("")

    A, O = read("human_actions", 2), read("human_outputs", 1)
    ra, ro = key["actions"], key["outputs"]
    block("CATEGORY", ra, [x[0] for x in A], "category", QUESTIONS["category"][0], lambda t: PAPER4_MAP[label_action(t)])
    block("SPECIFICITY", ra, [x[1] if len(x) > 1 else "" for x in A], "specificity", QUESTIONS["specificity"][0])
    block("VALIDITY", ro, [x[0] for x in O], "validity", ["valid", "describe", "refusal", "remove_subject"], keyword_fail)
    text = "\n".join(lines)
    print(text)
    (out / "agreement.txt").write_text(text + "\n")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
