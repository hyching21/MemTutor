"""Judge every edit with InternVL3.5-8B, to choose an image-editing backend.

    python scripts/edit_models/judge_edits.py --gpu 0 --data experiments/editor_selection/input \
        --edits experiments/editor_selection --out experiments/editor_selection/judge

Questions (letter probabilities, no free text; the judge is never told which model made an edit):
  clause  the repo's own per-clause question, follow_eval.QUESTION with follow_eval.Judge, unchanged.
  count   how many people are visible, asked of the photo and of every edit separately.
  same    are the people of the photo still there, as the same individuals?
  bg      is the background the same place?
count/same/bg were checked on 5 cases: right on every person removed or replaced, and an unchanged
photo shown twice was always answered "same". Anatomical defects are NOT judged: the model missed
even an upside-down face. Results: <out>/judged.jsonl (resumable). judge_report.py makes the tables.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

MODELS = {  # name -> folder of <key>.png under --edits; None = the original FLUX edits in <data>/flux_original
    "flux1-kontext": None,
    "flux2-klein-9b": "flux2-klein-9b",
    "qwen-image-2.1": "qwen-image-2.1",
    "qwen-image-edit-2511": "qwen-image-edit-2511",
    "firered-image-edit-1.1": "firered-image-edit-1.1",
    "longcat-image-edit": "longcat-image-edit",
}
COUNT = ("How many people are clearly visible in this image?\n"
         "A. 0\nB. 1\nC. 2\nD. 3\nE. 4 or more\nAnswer with the letter only.")
SAME = ("Image 1 and Image 2 should show the same scene. Compare the PEOPLE only.\n"
        "A. Every person in Image 1 is still in Image 2 and looks like the same individual (same face, hair, build)\n"
        "B. Someone from Image 1 is missing, replaced by a different-looking person, or an extra person was added\n"
        "Answer with the letter only.")
BG = ("Compare the BACKGROUND and setting of Image 1 and Image 2 (ignore the people and the framing).\n"
      "A. Same place and background\nB. Partly different (some background objects added or removed)\n"
      "C. A different place or background\nAnswer with the letter only.")
QUESTIONS = {"count": (COUNT, "ABCDE"), "same": (SAME, "AB"), "bg": (BG, "ABC")}


def load_cases(data):
    """[{id, key, image, prompt, ..., clauses: [(text, flux answer in index.csv)]}] in id order."""
    jobs = {j["key"]: j for j in map(json.loads, open(data / "jobs.jsonl", encoding="utf-8"))}
    cases = []
    for r in csv.DictReader(open(data / "index.csv", encoding="utf-8-sig")):
        j = dict(jobs[r["edit_key"]])
        clauses = [(c, ans) for col, ans in (("judge_done", "yes"), ("judge_partly", "partly"), ("judge_not_done", "no"))
                   for c in r[col].split(" | ") if c]
        low = j["prompt"].lower()  # back into the order of the suggestion
        j["clauses"] = sorted(clauses, key=lambda c: low.find(c[0].lower()))
        cases.append(j)
    return cases


def edit_path(args, model, key):
    folder = args.data / "flux_original" if MODELS[model] is None else args.edits / MODELS[model]
    return folder / f"{key}.png"


def tasks_for(args, cases):
    out = []
    for c in cases:
        photo = args.data / "photos" / c["image"]
        out.append((f"count/{c['id']}/photo", "count", c, "photo", [photo], None))
        for m in MODELS:
            e = edit_path(args, m, c["key"])
            out.append((f"count/{c['id']}/{m}", "count", c, m, [e], None))
            out.append((f"same/{c['id']}/{m}", "same", c, m, [photo, e], None))
            out.append((f"bg/{c['id']}/{m}", "bg", c, m, [photo, e], None))
            out += [(f"clause/{c['id']}/{m}/{i}", "clause", c, m, [photo, e], i) for i in range(len(c["clauses"]))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--edits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", help="comma-separated ids; default all")
    ap.add_argument("--max-patches", type=int, default=6, help="per image for count/same/bg (as when they were checked)")
    a = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"], os.environ["CUDA_VISIBLE_DEVICES"] = "PCI_BUS_ID", str(a.gpu)
    cases = load_cases(a.data)
    if a.cases:
        cases = [c for c in cases if c["id"] in a.cases.split(",")]
    missing = [str(edit_path(a, m, c["key"])) for c in cases for m in MODELS if not edit_path(a, m, c["key"]).exists()]
    if missing:
        sys.exit(f"{len(missing)} edits missing, e.g. {missing[:2]}")
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "judged.jsonl"
    done = {json.loads(l)["task"] for l in open(path, encoding="utf-8")} if path.exists() else set()
    tasks = tasks_for(a, cases)
    left = [t for t in tasks if t[0] not in done]
    print(f"{len(tasks)} judgements, {len(left)} to do", flush=True)
    if not left:
        return

    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.analysis.steering_direction.follow_eval import OPTIONS, Judge

    judge = Judge(max_patches=4)  # the clause question exactly as in follow_eval.py
    tok = judge.proc.tokenizer

    def ask(images, question, letters):
        msgs = [{"role": "user", "content": [*({"type": "image", "image": Image.open(p).convert("RGB")} for p in images),
                                             {"type": "text", "text": question}]}]
        b = judge.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", images_kwargs={"max_patches": a.max_patches})
        b = {k: v.to(judge.model.device) for k, v in b.items()}
        b["pixel_values"] = b["pixel_values"].to(judge.torch.bfloat16)
        ids = [tok.convert_tokens_to_ids(x) for x in letters]
        with judge.torch.no_grad():
            logits = judge.model(**b).logits[0, -1, ids].float()
        return judge.torch.softmax(logits, -1).tolist()

    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for n, (task, kind, c, model, images, i) in enumerate(left, 1):
            r = {"task": task, "kind": kind, "id": c["id"], "key": c["key"], "model": model}
            if kind == "clause":
                p = judge(*images, c["clauses"][i][0])
                r.update(clause=i, text=c["clauses"][i][0], p=p, answer=OPTIONS[max(range(4), key=p.__getitem__)])
            else:
                question, letters = QUESTIONS[kind]
                p = ask(images, question, letters)
                r.update(p=p, answer=letters[max(range(len(p)), key=p.__getitem__)])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0 or n == len(left):
                print(f"{n}/{len(left)} {(time.time() - t0) / n:.2f} s each", flush=True)


if __name__ == "__main__":
    main()
