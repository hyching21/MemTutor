"""Pilot: rewrite suggestions the way a photographer would say them on location.

The steered suggestions are longer than the paper's and read like photo-editing commands
("Rotate the person to face forward, remove ..."). InternVL3.5-8B sees the photo and one
suggestion and rewrites it: spoken to the subject, at most 3 actions, dropping what cannot
be done at the shoot. Both groups get the same rewrite, so the comparison stays fair.
No image is edited; the existing IR/RM do NOT apply to the rewritten text.

Output: experiments/steering_eval/rewrite/rewrites.csv and report.txt

Usage (from project root, one GPU):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
      bash scripts/schedule_python.sh src/analysis/steering_direction/rewrite_photographer.py
"""

import csv
import json
import random
import re

import numpy as np

from src.analysis.steering_direction.edit_eval import text_of
from src.analysis.steering_direction.follow_eval import Judge
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

PROMPT = """You are a photographer talking to the people in this photo during the shoot. An assistant wrote this note about how the next shot should differ:

"{text}"

Say it to them in your own voice.
Rules:
- Talk directly to the person ("turn to me", "your left hand"). Never say "the person", "the subject", "the woman" or "the man". If there are several people, say who you mean ("you on the left").
- Keep at most 3 actions, the most important ones. One or two short sentences, at most 30 words.
- Use only actions from the note. Do not invent new ones and do not change left/right or the direction.
- Leave out what cannot be done on the spot: changing clothes or hairstyle, changing the background or scenery, adding objects nobody has, photo editing.
- Leave out vague wishes that do not say what to do, such as "more dynamic" or "more distinctive".
- If nothing is left, answer exactly: NONE

Answer with the spoken words only."""


def main(root: str = "experiments/steering_eval", groups: str = "paper_beta0,dorth_fixed_m0p3", n_photos: int = 30, seed: int = 0):
    import torch
    from PIL import Image

    root = resolve_project_relative_path(root)
    groups = groups.split(",") if isinstance(groups, str) else list(groups)
    text = {g: {(r := json.loads(l))["source_image_path"]: text_of(r["actions"]) for l in open(root / g / "dataset.jsonl")} for g in groups}
    photos = random.Random(seed).sample(sorted(text[groups[0]]), n_photos)
    m = Judge()
    rows = []
    for p in photos:
        for g in groups:
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": Image.open(resolve_dataset_image_path("ppr10k", p)).convert("RGB")},
                {"type": "text", "text": PROMPT.format(text=text[g][p])}]}]
            b = m.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", images_kwargs={"max_patches": m.max_patches})
            b = {k: v.to(m.model.device) for k, v in b.items()}
            b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
            with torch.no_grad():
                o = m.model.generate(**b, max_new_tokens=100, do_sample=False)
            new = m.proc.tokenizer.decode(o[0, b["input_ids"].shape[1]:], skip_special_tokens=True).strip().strip('"')
            rows.append({"photo": p, "group": g, "original": text[g][p], "rewritten": new})
            print(f"[{len(rows)}] {p} {g}\n  - {text[g][p]}\n  + {new}", flush=True)
    out = root / "rewrite"
    out.mkdir(exist_ok=True)
    with open(out / "rewrites.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    third = re.compile(r"\b(the (wo)?man|the person|the subject|the individuals?|her|his)\b", re.I)
    L = [f"{n_photos} photos, the same for every group", "  group                  words before -> after   third person before -> after   NONE"]
    for g in groups:
        x = [r for r in rows if r["group"] == g]
        none = [r["rewritten"].strip(". ").upper() == "NONE" for r in x]
        kept = [r for r, n in zip(x, none) if not n]
        L.append(f"  {g:20s} {np.mean([len(r['original'].split()) for r in x]):8.1f} -> {np.mean([len(r['rewritten'].split()) for r in kept]):5.1f}"
                 f"   {np.mean([bool(third.search(r['original'])) for r in x]):14.0%} -> {np.mean([bool(third.search(r['rewritten'])) for r in kept]):4.0%}   {sum(none):10d}")
    print("\n".join(L))
    (out / "report.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
