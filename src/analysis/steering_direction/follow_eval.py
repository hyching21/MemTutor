"""Did FLUX carry out each suggestion? InternVL3.5-8B compares the original photo with the
edited one, one suggestion clause at a time, and answers A (yes) / B (partly) / C (no) / D (already so
before, nothing to change);
we read the probabilities of the three option letters (no free text).

Clauses and their category (posing / semantics / framing / lighting) come from the Gemma
labels (llm_eval/llm_labels.json), so the result can be split by suggestion type.
Clauses labelled "none" (keep something as it is) are skipped.

Control: for a random 10% of the clauses the judge also sees the ORIGINAL photo as the
"after" image. Nothing changed there, so every "yes" is a false positive of the judge.

Output: experiments/steering_eval/follow/judged.jsonl (resumable), report.txt,
pilot/*.jpg (before | after with the clause and the answer, for checking by eye)

Usage (from project root, one GPU; it uses CPU memory for what does not fit):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
      bash scripts/schedule_python.sh src/analysis/steering_direction/follow_eval.py --pilot=20
    ... follow_eval.py               all clauses
    ... follow_eval.py --report_only
"""

import json
import os
import random
import textwrap

import numpy as np

from src.analysis.steering_direction.analyze_slider import load_run
from src.analysis.steering_direction.edit_eval import GROUPS, job_key, text_of
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

RUNS = ["beta_0", "beta_m0p5", "beta_p0p5", "dorth_m0p3", "dorth_p0p5"]
OPTIONS = ["yes", "partly", "no", "already"]
QUESTION = """The first image is a photo BEFORE editing. The second image is the same photo AFTER an editor tried to follow this instruction:

"{clause}"

Look only at what is DIFFERENT between the two images. Did the editing change the photo in the way the instruction asks?
A. Yes: the second image clearly changed in this way
B. Partly: it changed in this way only a little, or only part of the instruction
C. No: nothing changed in this respect, or it changed in a different way
D. Not needed: the first image already looked like this, and it stayed the same

Answer with the letter only."""


def project_relative(path):
    """Stored paths start at the project folder, so the results can be used on another machine."""
    return os.path.relpath(path, resolve_project_relative_path("."))


def collect(root):
    """[(key, photo, clause, category, groups, edit png)] for every clause of every edit."""
    groups = [g for g in GROUPS.split(",") if g != "flux_empty"]
    L = json.load(open(resolve_project_relative_path("experiments/steering_direction/llm_eval/llm_labels.json")))
    runs = {r: load_run(f"steering_slider/{r}") for r in RUNS}
    jobs = {}
    for g in groups:
        for line in open(root / g / "dataset.jsonl"):
            r = json.loads(line)
            p, text = r["source_image_path"], text_of(r["actions"])
            run = next(n for n in RUNS if p in runs[n] and runs[n][p]["actions"] == r["actions"])
            lab = L[run][p]
            for i, (c, cat) in enumerate(zip(lab["actions"], lab["category"])):
                if cat == "none":
                    continue
                k = f"{job_key(p, text)}_{i}"
                jobs.setdefault(k, {"key": k, "photo": p, "clause": c, "category": cat, "run": run, "groups": [],
                                    "edit": project_relative(root / "edits" / f"{job_key(p, text)}.png")})
                jobs[k]["groups"].append(g)
    return list(jobs.values())


class Judge:
    def __init__(self, max_patches=4):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        name = "OpenGVLab/InternVL3_5-8B-HF"
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.bfloat16, device_map="auto",
            max_memory={0: f"{max(free - 2.5, 1):.0f}GiB", "cpu": "60GiB"}).eval()
        self.proc = AutoProcessor.from_pretrained(name)
        self.max_patches = max_patches
        tok = self.proc.tokenizer
        self.ids = [tok.convert_tokens_to_ids(x) for x in "ABCD"]
        self.torch = torch

    def __call__(self, before, after, clause):
        from PIL import Image

        msgs = [{"role": "user", "content": [
            {"type": "image", "image": Image.open(before).convert("RGB")},
            {"type": "image", "image": Image.open(after).convert("RGB")},
            {"type": "text", "text": QUESTION.format(clause=clause)}]}]
        b = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt", images_kwargs={"max_patches": self.max_patches})
        b = {k: v.to(self.model.device) for k, v in b.items()}
        b["pixel_values"] = b["pixel_values"].to(self.torch.bfloat16)
        with self.torch.no_grad():
            logits = self.model(**b).logits[0, -1, self.ids].float()
        return self.torch.softmax(logits, -1).tolist()


def pilot_sheets(rows, out):
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    ttf = f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans.ttf"
    font = ImageFont.truetype(ttf, 15)
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        sheet = Image.new("RGB", (1000, 640), "white")
        for j, path in enumerate([resolve_dataset_image_path("ppr10k", r["photo"]), r["after"]]):
            im = Image.open(path).convert("RGB")
            im.thumbnail((490, 480))
            sheet.paste(im, (5 + j * 500 + (490 - im.width) // 2, 5 + (480 - im.height) // 2))
        d = ImageDraw.Draw(sheet)
        tag = " [CONTROL: after = original]" if r["control"] else ""
        d.text((10, 495), f"{r['category']}  judge: {r['answer'].upper()}  (" + " / ".join(f"{o} {q:.2f}" for o, q in zip(OPTIONS, r['p'])) + f"){tag}", fill="black", font=font)
        d.text((10, 520), "\n".join(textwrap.wrap(r["clause"], 110)), fill=(60, 60, 60), font=font)
        sheet.save(out / f"{i:02d}_{r['photo'].replace('/', '_')}", quality=88)


def report(rows, out):
    real = [r for r in rows if not r["control"]]
    ctrl = [r for r in rows if r["control"]]
    groups = [g for g in GROUPS.split(",") if g != "flux_empty"]
    lines = [f"{len(real)} clauses judged ({len(ctrl)} control clauses with an unchanged photo)",
             "control (judge sees no change): " + " / ".join(f"{o} {np.mean([r['answer'] == o for r in ctrl]):.0%}" for o in OPTIONS)
             if ctrl else "", "",
             "share of clauses FLUX carried out (yes / partly / no / already), by suggestion type, over all edits:"]
    for cat in ["posing", "semantics", "framing", "lighting"]:
        x = [r for r in real if r["category"] == cat]
        if x:
            lines.append(f"  {cat:10s} n={len(x):5d}  " + " / ".join(f"{np.mean([r['answer'] == o for r in x]):.0%}" for o in OPTIONS))
    lines += ["", "by group (share 'yes'; per photo: mean over its clauses):"]
    for g in groups:
        x = [r for r in real if g in r["groups"]]
        cats = "  ".join(f"{c} {np.mean([r['answer'] == 'yes' for r in x if r['category'] == c]):.0%}"
                         for c in ["posing", "semantics", "framing", "lighting"] if any(r["category"] == c for r in x))
        lines.append(f"  {g:20s} n={len(x):5d}  yes {np.mean([r['answer'] == 'yes' for r in x]):.0%}   {cats}")
    print("\n".join(lines))
    (out / "report.txt").write_text("\n".join(lines) + "\n")


def main(root: str = "experiments/steering_eval", pilot: int = 0, report_only: bool = False,
         control_share: float = 0.1, seed: int = 0, max_patches: int = 4):
    root = resolve_project_relative_path(root)
    out = root / "follow"
    out.mkdir(exist_ok=True)
    jobs = collect(root)
    rnd = random.Random(seed)
    rnd.shuffle(jobs)  # so a partial or pilot run is a random sample
    todo = [dict(j, control=False, after=j["edit"]) for j in jobs]
    todo += [dict(j, key=j["key"] + "_ctrl", control=True, after=project_relative(resolve_dataset_image_path("ppr10k", j["photo"])))
             for j in jobs[: int(len(jobs) * control_share)]]
    if pilot:
        todo = [t for t in todo if not t["control"]][: pilot - pilot // 4] + [t for t in todo if t["control"]][: pilot // 4]
    path = out / ("pilot.jsonl" if pilot else "judged.jsonl")
    done = {(r := json.loads(l))["key"]: r for l in open(path)} if path.exists() else {}
    left = [t for t in todo if t["key"] not in done]
    print(f"{len(jobs)} clauses in all groups; this run {len(todo)}, {len(left)} to do", flush=True)
    if left and not report_only:
        import time

        judge = Judge(max_patches)
        t0 = time.time()
        with open(path, "a") as f:
            for i, t in enumerate(left, 1):
                p = judge(resolve_dataset_image_path("ppr10k", t["photo"]), t["after"], t["clause"])
                r = dict(t, p=p, answer=OPTIONS[int(np.argmax(p))])
                done[r["key"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
                if i % 50 == 0 or i == len(left):
                    print(f"{i}/{len(left)}  {(time.time() - t0) / i:.2f} s each", flush=True)
    rows = [done[t["key"]] for t in todo if t["key"] in done]
    if pilot:
        pilot_sheets(rows, out / "pilot")
        for r in rows:
            print(f"{r['answer']:7s} {'CTRL ' if r['control'] else ''}{r['category']:9s} {r['clause'][:90]}")
    else:
        report(rows, out)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
