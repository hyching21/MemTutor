"""60-clause blind audit of the follow judge: 30 posing + 30 semantics, half judged yes, half not.
Writes audit/sheet_XX.jpg (before | after + clause, no judge answer), audit/audit.csv to fill in,
audit/answers.csv (judge answers, do not open until done)."""
import json, random, csv, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
root = Path("experiments/steering_eval/follow"); out = root / "audit"
rows = [json.loads(l) for l in open(root / "judged.jsonl")]
rows = [r for r in rows if not r["control"] and r["category"] in ("posing", "semantics")]
rng = random.Random(0); pick = []
for cat in ("posing", "semantics"):
    for yes in (True, False):
        pool = [r for r in rows if r["category"] == cat and (r["answer"] == "yes") == yes]
        pick += rng.sample(pool, 15)
rng.shuffle(pick)
import matplotlib
from src.utils._runtime_paths import resolve_dataset_image_path
find_photo = lambda p: resolve_dataset_image_path("ppr10k", p)
font = ImageFont.truetype(f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans.ttf", 22)
def tile(r, i):
    a = Image.open(find_photo(r["photo"])).convert("RGB"); b = Image.open(r["after"]).convert("RGB")
    H = 420; a = a.resize((int(a.width * H / a.height), H)); b = b.resize((int(b.width * H / b.height), H))
    W = max(a.width + b.width + 10, 900); t = Image.new("RGB", (W, H + 90), "white")
    t.paste(a, (0, 0)); t.paste(b, (a.width + 10, 0)); d = ImageDraw.Draw(t)
    d.text((5, H + 5), f"#{i:02d}  before | after", fill="black", font=font)
    d.text((5, H + 35), "\n".join(textwrap.wrap(r["clause"], 80))[:200], fill="darkblue", font=font)
    return t
with open(out / "audit.csv", "w", newline="") as f, open(out / "answers.csv", "w", newline="") as g:
    w = csv.writer(f); v = csv.writer(g)
    w.writerow(["id", "category", "clause", "human (yes/partly/no/already)"]); v.writerow(["id", "judge", "p_yes", "key", "edit"])
    for i, r in enumerate(pick, 1):
        w.writerow([i, r["category"], r["clause"], ""]); v.writerow([i, r["answer"], round(r["p"][0], 3), r["key"], r["edit"]])
tiles = [tile(r, i) for i, r in enumerate(pick, 1)]
for s in range(0, 60, 6):
    group = tiles[s:s + 6]; W = max(t.width for t in group); sheet = Image.new("RGB", (W, sum(t.height + 10 for t in group)), "white")
    y = 0
    for t in group: sheet.paste(t, (0, y)); y += t.height + 10
    sheet.save(out / f"sheet_{s // 6 + 1:02d}.jpg", quality=85)
print("ok", len(pick))
