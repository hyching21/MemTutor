"""Tell which edited image belongs to which photo, method and suggestion.

Safe to run while edit_eval.py is running (CPU only). Writes to experiments/steering_eval/:
  index.csv             one row per photo x group: beta, prompt, original file, edited file, scores
  compare/<photo>.jpg   the original next to the edited versions, with beta, prompt and score
                        (only photos finished for all groups)

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/edit_index.py
"""

import csv
import json
import textwrap

from src.analysis.steering_direction.edit_report import read_scores  # also hides the GPUs; keep first
from src.analysis.steering_direction.analyze_slider import load_run
from src.analysis.steering_direction.assemble_groups import CONT_GROUPS, GROUPS
from src.analysis.steering_direction.edit_eval import job_key, text_of
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

BETA = {"beta_0": 0, "beta_m0p5": -0.5, "beta_p0p5": 0.5, "dorth_m0p3": -0.3, "dorth_p0p5": 0.5}
W, H, TEXT = 420, 520, 190  # one panel: image area and caption height


def panel(sheet, col, row, image, title, body, fonts):
    from PIL import ImageDraw

    x, y = col * W, row * (H + TEXT)
    image = image.convert("RGB")
    image.thumbnail((W - 12, H - 12))
    sheet.paste(image, (x + (W - image.width) // 2, y + (H - image.height) // 2))
    d = ImageDraw.Draw(sheet)
    d.text((x + 8, y + H), title, fill="black", font=fonts[0])
    d.text((x + 8, y + H + 24), "\n".join(textwrap.wrap(body, 56)[:10]), fill=(70, 70, 70), font=fonts[1])


def main(root: str = "experiments/steering_eval"):
    import matplotlib
    from PIL import Image, ImageFont

    ttf = f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans"
    fonts = ImageFont.truetype(f"{ttf}-Bold.ttf", 15), ImageFont.truetype(f"{ttf}.ttf", 12)
    root = resolve_project_relative_path(root)
    (root / "compare").mkdir(exist_ok=True)
    runs = {r: load_run(f"steering_slider/{r}") for r in BETA}
    groups = {**{g: list(dict.fromkeys(p)) for g, p in GROUPS.items()}, **CONT_GROUPS, "flux_empty": []}
    rows = {g: {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")} for g in groups}
    scores = read_scores(root / "edits")
    n_sheets, table = 0, []
    for photo in rows["paper_beta0"]:
        cells = []
        for g, names in groups.items():
            r = rows[g][photo]
            text = text_of(r["actions"])
            beta = next((BETA[n] for n in names if runs[n][photo]["actions"] == r["actions"]), "")
            k = job_key(photo, text)
            cells.append((g, beta, text, root / "edits" / f"{k}.png", r["source_score"], scores.get(k)))
        cells = [c for c in cells if c[0] != "flux_empty" or c[3].exists()]
        table += [c for c in ([photo, g, b, t, f"dataset/ppr10k/{photo}", f"experiments/steering_eval/edits/{f.name}",
                               round(s0, 4), "" if s is None else round(s, 4)]
                              for g, b, t, f, s0, s in cells if f.exists())]
        if not all(c[3].exists() for c in cells):
            continue
        sheet = Image.new("RGB", (4 * W, 2 * (H + TEXT)), "white")
        original = Image.open(resolve_dataset_image_path("ppr10k", photo))
        panel(sheet, 0, 0, original, f"ORIGINAL  score {cells[0][4]:.3f}", photo, fonts)
        for i, (g, b, t, f, _, s) in enumerate(cells, 1):
            score = "not scored yet" if s is None else f"score {s:.3f}"
            panel(sheet, i % 4, i // 4, Image.open(f), f"{g}  {f'β={b:+g}' if b else 'β=0' if b == 0 else '(no suggestion)'}  {score}", t, fonts)
        sheet.save(root / "compare" / (photo.split("/")[-1]), quality=88)
        n_sheets += 1
    with open(root / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["photo", "group", "beta", "prompt", "original", "edited", "score_before", "score_after"])
        w.writerows(table)
    print(f"index.csv: {len(table)} rows;  compare/: {n_sheets} photos finished for all groups")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
