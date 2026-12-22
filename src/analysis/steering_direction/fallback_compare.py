"""Comparison sheets for check-and-fall-back: original | paper (beta = 0) | dorth -0.3 | fall-back,
each with its suggestion, the score of the paper's predictor and ResMem, and the change vs the original.

Output: experiments/steering_eval/dorth_fallback/compare/
  replaced/<photo>.jpg   the dorth -0.3 suggestion broke a rule, so fall-back uses a weaker beta
  same/<photo>.jpg       no rule broken: fall-back is identical to dorth -0.3
  index.csv              one row per photo: suggestions, scores, broken rules, beta used

Usage (from project root, CPU; after fallback.py):
    bash scripts/schedule_python.sh src/analysis/steering_direction/fallback_compare.py
"""

import csv
import json
import textwrap
from concurrent.futures import ProcessPoolExecutor

from src.analysis.steering_direction.edit_report import read_scores  # also hides the GPUs; keep first
from src.analysis.steering_direction.edit_eval import job_key, text_of
from src.analysis.steering_direction.unusable_advice import broken_rules
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

GROUPS = {"paper_beta0": "PAPER (beta 0)", "dorth_fixed_m0p3": "DORTH (beta -0.3)", "dorth_fallback": "FALL-BACK"}
BETA = {"dorth_m0p3": "-0.3", "dorth_m0p2": "-0.2", "dorth_m0p1": "-0.1", "beta_0": "0"}
W, H, TEXT = 500, 520, 270


def draw(job):
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    out, panels = job
    ttf = f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans"
    bold, normal = ImageFont.truetype(f"{ttf}-Bold.ttf", 17), ImageFont.truetype(f"{ttf}.ttf", 14)
    sheet = Image.new("RGB", (len(panels) * W, H + TEXT), "white")
    d = ImageDraw.Draw(sheet)
    for i, (file, title, scores, body, note) in enumerate(panels):
        im = Image.open(file).convert("RGB")
        im.thumbnail((W - 12, H - 12))
        sheet.paste(im, (i * W + (W - im.width) // 2, (H - im.height) // 2))
        x = i * W + 10
        d.text((x, H), title, fill="black", font=bold)
        d.text((x, H + 25), scores, fill=(20, 60, 150), font=normal)
        d.text((x, H + 66), note, fill=(190, 30, 30), font=normal)
        d.text((x, H + 88), "\n".join(textwrap.wrap(body, 58)[:10]), fill=(60, 60, 60), font=normal)
    sheet.save(out, quality=88)


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    out = root / "dorth_fallback" / "compare"
    for d in ("replaced", "same"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")} for g in GROUPS}
    paper = read_scores(root / "edits")
    resmem = {(r := json.loads(l))["name"]: r["score"] for l in open(root / "resmem" / "scores.jsonl")}
    jobs, table = [], []
    for p, base in rows["paper_beta0"].items():
        s0, m0, run = base["source_score"], resmem[f"orig/{p}"], rows["dorth_fallback"][p]["run"]
        panels = [(resolve_dataset_image_path("ppr10k", p), f"ORIGINAL  {p}", f"memorability {s0:.3f}\nResMem {m0:.3f}", "", "")]
        rec = {"photo": p, "fallback_beta": BETA[run], "broken_rules_dorth_m0p3": " ".join(broken_rules(text_of(rows["dorth_fixed_m0p3"][p]["actions"]))),
               "score_original": round(s0, 4), "resmem_original": round(m0, 4)}
        for g, title in GROUPS.items():
            text = text_of(rows[g][p]["actions"])
            k = job_key(p, text)
            s, m = paper[k], resmem[f"edit/{k}"]
            note = ""
            if g == "dorth_fixed_m0p3" and rec["broken_rules_dorth_m0p3"]:
                note = "rule broken: " + rec["broken_rules_dorth_m0p3"]
            if g == "dorth_fallback":
                title += f" (beta {BETA[run]})"
                note = "same as dorth -0.3" if run == "dorth_m0p3" else "suggestion replaced"
            panels.append((root / "edits" / f"{k}.png", title, f"memorability {s:.3f} ({(s - s0) / s0:+.1%})\nResMem {m:.3f} ({(m - m0) / m0:+.1%})", text, note))
            rec |= {f"suggestion_{g}": text, f"score_{g}": round(s, 4), f"resmem_{g}": round(m, 4), f"edited_{g}": f"experiments/steering_eval/edits/{k}.png"}
        jobs.append((out / ("same" if run == "dorth_m0p3" else "replaced") / p.split("/")[-1], panels))
        table.append(rec)
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(draw, jobs))
    with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, table[0])
        w.writeheader()
        w.writerows(sorted(table, key=lambda r: r["fallback_beta"] == "-0.3"))
    print(len(jobs), "sheets,", sum("replaced" in str(j[0].parent) for j in jobs), "replaced")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
