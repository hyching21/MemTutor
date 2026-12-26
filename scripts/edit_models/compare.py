"""Put the source photo and every model's edit side by side.

    python scripts/edit_models/compare.py --jobs jobs.jsonl --image-root photos/ --out outputs/round1 \
        --extra "FLUX.1 Kontext=path/to/experiments/steering_eval/edits"

Writes <out>/compare/<id or key>.jpg (suggestion on top, then all pictures in two rows) and <out>/compare/index.html.
--extra NAME=DIR adds a column from any folder of <key>.png files, such as the original FLUX edits.
"""

import argparse
import html
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from run_edit import MODELS, job_key, read_jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True, nargs="+")
    ap.add_argument("--image-root", default=".", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--cell", type=int, default=640, help="each picture gets about CELL x CELL pixels")
    a = ap.parse_args()

    columns = [(n, Path(d)) for n, d in (e.split("=", 1) for e in a.extra)]
    columns += [(m, a.out / m) for m in MODELS if (a.out / m / "run.json").exists()]
    seconds = {}
    for name, d in columns:
        for f in d.glob("records_*.jsonl"):
            for r in map(json.loads, open(f, encoding="utf-8")):
                seconds[name, r["key"]] = r["seconds"]
    details = {}  # optional extra fields of the job file, e.g. id and remarks
    for f in a.jobs:
        for r in map(json.loads, filter(str.strip, open(f, encoding="utf-8"))):
            if "image" in r and "prompt" in r:
                details[job_key(r["image"], r["prompt"])] = {
                    k: v for k, v in r.items() if k not in ("image", "prompt", "key") and v}
    dst = a.out / "compare"
    dst.mkdir(parents=True, exist_ok=True)
    font, bar, gap, rows = ImageFont.load_default(24), 36, 12, []
    for key, (image, prompt) in sorted(read_jobs(a.jobs), key=lambda j: str(details.get(j[0], {}).get("id", ""))):
        found = [(n, d / f"{key}.png") for n, d in columns]
        if not any(p.exists() for _, p in found):
            continue
        info = dict(details.get(key, {}))
        case = str(info.pop("id", key))
        source = ImageOps.exif_transpose(Image.open(a.image_root / image)).convert("RGB")
        scale = (a.cell**2 / (source.width * source.height)) ** 0.5  # same area for portrait and landscape
        w, h = round(source.width * scale), round(source.height * scale)
        tiles = [("source", source)]
        for name, path in found:
            sec = seconds.get((name, key))
            if path.exists():
                tiles.append((f"{name}  {sec:.0f} s" if sec else name, Image.open(path).convert("RGB")))
            else:
                tiles.append((name + " (missing)", Image.new("RGB", (w, h), "#dddddd")))
        ncol = (len(tiles) + 1) // 2
        width = ncol * (w + gap) - gap
        chars = int(width / font.getlength("n"))
        lines = textwrap.wrap(f"[{case}] {prompt}", chars)
        top = len(lines) * 32 + gap
        sheet = Image.new("RGB", (width, top + 2 * (bar + h + gap)), "white")
        draw = ImageDraw.Draw(sheet)
        draw.multiline_text((2, 2), "\n".join(lines), fill="black", font=font)
        for i, (name, im) in enumerate(tiles):
            x, y = i % ncol * (w + gap), top + i // ncol * (bar + h + gap)
            draw.text((x + 2, y + 4), name, fill="black", font=font)
            im = ImageOps.contain(im, (w, h), Image.LANCZOS)
            sheet.paste(im, (x + (w - im.width) // 2, y + bar))
        sheet.save(dst / f"{case}.jpg", quality=90)
        remarks = "".join(f"<br><small>{html.escape(k)}: {html.escape(str(v))}</small>" for k, v in info.items())
        rows.append(f"<h3>{html.escape(case)} · {html.escape(image)}</h3><p>{html.escape(prompt)}{remarks}</p>"
                    f"<a href='{case}.jpg'><img loading='lazy' src='{case}.jpg'></a>")
    (dst / "index.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Edit comparison</title>"
        "<style>body{font:15px sans-serif;margin:24px}img{max-width:100%}p{max-width:80ch}</style>" + "\n".join(rows),
        encoding="utf-8")
    print(f"{len(rows)} comparisons in {dst}")


if __name__ == "__main__":
    main()
