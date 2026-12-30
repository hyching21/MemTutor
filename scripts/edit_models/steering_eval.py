"""Evaluate the steering groups with FireRed-Image-Edit-1.1 next to the original FLUX.1-Kontext edits.

Groups: the 8 comparison groups of experiments/steering_eval (paper_beta0 = Original MemCoach, the
steering variants, flux_empty = empty instruction), 310 photos each, suggestions used as given.

    python steering_eval.py prepare                     # CPU: links, square crops, items files
    python steering_eval.py judge --gpu 4               # InternVL3.5-8B, several processes may share the work
    python steering_eval.py embed --gpu 4               # DINOv2 / CLIP similarity to the original

Everything goes to experiments/steering_firered/ (ROOT; set STEERING_FIRERED_ROOT for another folder). The scores,
judgements and tables there are in git, the images are not. Reused, never recomputed:
  FLUX scores (ours: edits/scores_*.jsonl, ResMem: resmem/scores.jsonl), FLUX clause judgements
  (follow/judged.jsonl, and its control clauses, which do not depend on the editor), FLUX DINO/CLIP
  (preserve/emb.npz), the crop baseline (crop_baseline/scores.jsonl, resmem crop/*), all from
  experiments/steering_eval; and the judgements of the 60 cases of experiments/editor_selection (same
  questions, same settings) for both editors.

Judge questions (letter probabilities, the judge never knows which editor made an edit):
  clause  follow_eval.QUESTION with follow_eval.Judge (max_patches 4), unchanged; clauses as follow_eval
          takes them: the Gemma-labelled clauses (llm_labels.json, "none" skipped). The 77 dorth_fallback
          suggestions of runs that file does not cover (dorth_m0p2, dorth_m0p1) use
          dorth_fallback/labels.json. They were judged before those labels existed, so
          their 2 "none" clauses have an answer in judge/, which the report leaves out.
  same / bg / count   judge_edits.py's questions (max_patches 6), as in round 1.
"""

import argparse
import csv
import fcntl
import glob
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("STEERING_FIRERED_ROOT", REPO / "experiments/steering_firered"))
SE = REPO / "experiments/steering_eval"
SELECTION = REPO / "experiments/editor_selection"
PHOTOS = REPO / "dataset/ppr10k"
GROUPS = ["paper_beta0", "orig_fixed_m0p5", "dorth_fixed_m0p3", "orig_per_image", "dorth_per_image",
          "orig_per_image_cont", "dorth_fallback", "flux_empty"]
RUNS = ["beta_0", "beta_m0p5", "beta_p0p5", "dorth_m0p3", "dorth_p0p5", "dorth_m0p2", "dorth_m0p1"]
EDITORS = {"flux": "links/flux", "firered": "firered-image-edit-1.1"}  # folder of <key>.png under ROOT


def text_of(actions):
    return ", ".join(actions) if isinstance(actions, list) else actions


def job_key(image, text):
    return hashlib.md5(f"{image}\n{text}".encode()).hexdigest()[:16]


def groups():
    """{group: {photo: record + key}}"""
    out = {}
    for g in GROUPS:
        out[g] = {}
        for l in open(SE / g / "dataset.jsonl"):
            r = json.loads(l)
            r["key"] = job_key(r["source_image_path"], text_of(r["actions"]))
            out[g][r["source_image_path"]] = r
    return out


def edit_file(editor, key):
    return ROOT / EDITORS[editor] / f"{key}.png"


# ---------------------------------------------------------------- prepare
def prepare(a):
    from PIL import Image

    (ROOT / "links").mkdir(parents=True, exist_ok=True)
    for name, target in (("photos", PHOTOS), ("flux", SE / "edits")):
        if not (ROOT / "links" / name).exists():
            os.symlink(target, ROOT / "links" / name)
    G = groups()
    keys = sorted({r["key"] for g in G.values() for r in g.values()})
    sq = ROOT / "square"
    sq.mkdir(exist_ok=True)
    made, have = 0, []
    for k in keys:
        f = edit_file("firered", k)
        if not f.exists():
            continue
        have.append(k)
        if not (sq / f"{k}.png").exists():
            im = Image.open(f).convert("RGB")
            s = min(im.size)
            l, t = (im.width - s) // 2, (im.height - s) // 2
            im.crop((l, t, l + s, t + s)).save(sq / f"{k}.tmp", format="PNG")
            (sq / f"{k}.tmp").rename(sq / f"{k}.png")
            made += 1
    with open(ROOT / "items_firered.jsonl", "w") as f:
        for k in have:
            f.write(json.dumps({"name": f"edit/firered/{k}", "file": f"firered-image-edit-1.1/{k}.png"}) + "\n")
            f.write(json.dumps({"name": f"square/firered/{k}", "file": f"square/{k}.png"}) + "\n")
    photos = list(G["paper_beta0"])
    check = random.Random(0).sample(keys, 60)
    with open(ROOT / "items_check.jsonl", "w") as f:  # do our predictor calls give the numbers of steering_eval?
        for p in photos:
            f.write(json.dumps({"name": f"photo/{p}", "file": f"links/photos/{p}"}) + "\n")
        for k in check:
            f.write(json.dumps({"name": f"flux/{k}", "file": f"links/flux/{k}.png"}) + "\n")
    print(f"{len(keys)} unique edits, {len(have)} FireRed edits finished, {made} square crops made")


# ---------------------------------------------------------------- clauses
def clause_table(G):
    """{key: [(index, clause, category)]} for every edit of a non-empty group, as follow_eval.collect does."""
    sys.path.insert(0, str(REPO))
    from src.analysis.steering_direction.llm_label import split_actions, split_clauses

    L = json.load(open(REPO / "experiments/steering_direction/llm_eval/llm_labels.json"))
    runs = {}
    for n in RUNS:
        files = glob.glob(str(REPO / f"experiments/steering_slider/{n}/ppr10k/InternVL3_5-8B-HF/inference_prompt/dataset*.jsonl"))
        runs[n] = {(r := json.loads(l))["source_image_path"]: r for f in sorted(files) for l in open(f)}
    fallback = json.load(open(SE / "dorth_fallback/labels.json"))
    out, mismatch, unlabelled = {}, 0, set()
    for g in GROUPS:
        if g == "flux_empty":
            continue
        for p, r in G[g].items():
            if r["key"] in out:
                continue
            run = next(n for n in RUNS if p in runs[n] and runs[n][p]["actions"] == r["actions"])
            lab = L[run][p] if run in L else fallback.get(p) if g == "dorth_fallback" else None
            if lab:
                if split_clauses(split_actions(r["actions"])) != lab["actions"]:
                    mismatch += 1
                out[r["key"]] = [(i, c, cat) for i, (c, cat) in enumerate(zip(lab["actions"], lab["category"])) if cat != "none"]
            else:
                acts = split_clauses(split_actions(r["actions"]))
                out[r["key"]] = [(i, c, "unlabelled") for i, c in enumerate(acts)]
                unlabelled.add(r["key"])
    return out, mismatch, unlabelled


# ---------------------------------------------------------------- judge
def judge_tasks(G):
    clauses, mismatch, unlabelled = clause_table(G)
    keys = sorted({r["key"] for g in G.values() for r in g.values()})
    photo_of = {r["key"]: p for g in G.values() for p, r in g.items()}
    tasks = []  # (task id, kind, editor, key, photo, clause index, clause text, category)
    for p in sorted(G["paper_beta0"]):
        tasks.append((f"photo|count|{p}", "count", "photo", None, p, None, None, None))
    for e in EDITORS:
        for k in keys:
            p = photo_of[k]
            for kind in ("count", "same", "bg"):
                tasks.append((f"{e}|{kind}|{k}", kind, e, k, p, None, None, None))
            for i, c, cat in clauses.get(k, []):
                tasks.append((f"{e}|clause|{k}_{i}", "clause", e, k, p, i, c, cat))
    return tasks, mismatch, unlabelled


def reused():
    """Judgements that already exist: {task id: record}."""
    out = {}
    for l in open(SE / "follow/judged.jsonl"):  # the FLUX clause judgements
        r = json.loads(l)
        if not r["control"]:
            out[f"flux|clause|{r['key']}"] = {"p": r["p"], "answer": r["answer"], "source": "steering_eval/follow/judged.jsonl"}
    r1 = SELECTION / "judge/judged.jsonl"  # same questions and settings, 60 cases
    if r1.exists():
        jobs = {}
        for l in open(r1):
            r = json.loads(l)
            e = {"flux1-kontext": "flux", "firered-image-edit-1.1": "firered", "photo": "photo"}.get(r["model"])
            if e is None:
                continue
            if r["kind"] == "clause":
                jobs.setdefault((e, r["key"]), {})[r["text"]] = r
            elif r["kind"] == "count" and e == "photo":
                pass  # photos are keyed by id there; asked again (310 questions)
            else:
                out[f"{e}|{r['kind']}|{r['key']}"] = {"p": r["p"], "answer": r["answer"], "source": "round1"}
        out["_round1_clauses"] = jobs
    return out


def judge(a):
    os.environ["CUDA_DEVICE_ORDER"], os.environ["CUDA_VISIBLE_DEVICES"] = "PCI_BUS_ID", str(a.gpu)
    sys.path.insert(0, str(REPO))
    from judge_edits import QUESTIONS

    G = groups()
    tasks, mismatch, unlabelled = judge_tasks(G)
    old = reused()
    r1c = old.pop("_round1_clauses", {})
    out = ROOT / "judge"
    (out / "locks").mkdir(parents=True, exist_ok=True)
    done = set()
    for f in glob.glob(str(out / "judged_*.jsonl")):
        done |= {json.loads(l)["task"] for l in open(f)}
    # reused records are written once, by whichever process gets the lock first
    with open(out / "locks" / "_reuse", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not (out / "reused.jsonl").exists():
            with open(out / "reused.tmp", "w") as f:
                for t in tasks:
                    tid, kind, e, k, p, i, c, cat = t
                    r = old.get(tid)
                    if r is None and kind == "clause" and c in r1c.get((e, k), {}):
                        x = r1c[(e, k)][c]
                        r = {"p": x["p"], "answer": x["answer"], "source": "round1"}
                    if r is not None:
                        f.write(json.dumps({"task": tid, "kind": kind, "editor": e, "key": k, "photo": p, "clause": i,
                                            "text": c, "category": cat, **r}) + "\n")
            (out / "reused.tmp").rename(out / "reused.jsonl")
    done |= {json.loads(l)["task"] for l in open(out / "reused.jsonl")}
    missing = {e: sum(1 for t in tasks if t[2] == e and t[3] and not edit_file(e, t[3]).exists()) for e in EDITORS}
    left = [t for t in tasks if t[0] not in done and (t[2] == "photo" or edit_file(t[2], t[3]).exists())]
    print(f"{len(tasks)} judgements ({mismatch} clause splits differ from the labels, {len(unlabelled)} unlabelled "
          f"suggestions); {len(done)} done or reused, {len(left)} to do here; edits not there yet: {missing}", flush=True)
    if not left or a.dry:
        return

    from PIL import Image

    from src.analysis.steering_direction.follow_eval import OPTIONS, Judge

    J = Judge(max_patches=4)
    tok = J.proc.tokenizer

    def ask(images, question, letters):
        msgs = [{"role": "user", "content": [*({"type": "image", "image": Image.open(p).convert("RGB")} for p in images),
                                             {"type": "text", "text": question}]}]
        b = J.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt", images_kwargs={"max_patches": 6})
        b = {k: v.to(J.model.device) for k, v in b.items()}
        b["pixel_values"] = b["pixel_values"].to(J.torch.bfloat16)
        ids = [tok.convert_tokens_to_ids(x) for x in letters]
        with J.torch.no_grad():
            logits = J.model(**b).logits[0, -1, ids].float()
        return J.torch.softmax(logits, -1).tolist()

    # claim work per (editor, key): all questions of one edit go to one process
    by_unit = {}
    for t in left:
        by_unit.setdefault((t[2], t[3] or t[4]), []).append(t)
    t0, n = time.time(), 0
    with open(out / f"judged_{os.getpid()}.jsonl", "a") as f:
        for unit, ts in by_unit.items():
            lk = open(out / "locks" / hashlib.md5(str(unit).encode()).hexdigest(), "w")
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                lk.close()
                continue
            if (out / "locks" / (hashlib.md5(str(unit).encode()).hexdigest() + ".done")).exists():
                lk.close()
                continue
            for tid, kind, e, k, p, i, c, cat in ts:
                photo = PHOTOS / p
                r = {"task": tid, "kind": kind, "editor": e, "key": k, "photo": p, "clause": i, "text": c, "category": cat}
                if kind == "clause":
                    pr = J(photo, edit_file(e, k), c)
                    r.update(p=pr, answer=OPTIONS[max(range(4), key=pr.__getitem__)])
                else:
                    q, letters = QUESTIONS[kind]
                    images = [photo] if e == "photo" else ([edit_file(e, k)] if kind == "count" else [photo, edit_file(e, k)])
                    pr = ask(images, q, letters)
                    r.update(p=pr, answer=letters[max(range(len(pr)), key=pr.__getitem__)])
                f.write(json.dumps(r) + "\n")
                f.flush()
                n += 1
                if n % 200 == 0:
                    print(f"{n} judged, {(time.time() - t0) / n:.2f} s each", flush=True)
            (out / "locks" / (hashlib.md5(str(unit).encode()).hexdigest() + ".done")).touch()
            lk.close()
    print(f"done: {n} judged here", flush=True)


# ---------------------------------------------------------------- embed
def embed_images(paths, cache, check=()):
    """preserve_eval.embed (DINOv2-base CLS, CLIP L/14 image embedding, unit vectors, same processors),
    with one change for transformers 5, where get_image_features returns an output object: its
    pooler_output is the same projected embedding. `check`: cached names embedded again and compared."""
    import numpy as np

    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["names"], zip(z["dino"], z["clip"])))
    pre = set(have)
    todo = [n for n in paths if n not in have] + [n for n in check if n in pre]
    if not todo:
        return have
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "to embed:", len(todo), flush=True)
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dm = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    cm = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
    new = {}
    for s in range(0, len(todo), 32):
        names = todo[s:s + 32]
        ims = [Image.open(paths[n]).convert("RGB") for n in names]
        with torch.no_grad():
            d = dm(**dp(images=ims, return_tensors="pt").to(dev)).last_hidden_state[:, 0]
            c = cm.get_image_features(**cp(images=ims, return_tensors="pt").to(dev))
            c = getattr(c, "pooler_output", c)
        d = torch.nn.functional.normalize(d.float(), dim=-1).cpu().numpy()
        c = torch.nn.functional.normalize(c.float(), dim=-1).cpu().numpy()
        for n, x, y in zip(names, d, c):
            new[n] = (x, y)
        print(f"{s + len(names)}/{len(todo)}", flush=True)
    for n in check:
        if n in pre:
            print(f"check {n}: DINO cos {float(have[n][0] @ new[n][0]):.5f}  CLIP cos {float(have[n][1] @ new[n][1]):.5f}")
    have.update({n: v for n, v in new.items() if n not in pre})
    names = list(have)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, names=np.array(names, dtype=object), dino=np.stack([have[n][0] for n in names]),
             clip=np.stack([have[n][1] for n in names]))
    tmp.rename(cache)
    return have


def embed(a):
    os.environ["CUDA_DEVICE_ORDER"], os.environ["CUDA_VISIBLE_DEVICES"] = "PCI_BUS_ID", str(a.gpu)
    import shutil

    out = ROOT / "preserve"
    out.mkdir(exist_ok=True)
    cache = out / "emb.npz"
    first = not cache.exists() and (SE / "preserve/emb.npz").exists()
    if first:  # the FLUX, original and teacher-shot embeddings
        shutil.copy2(SE / "preserve/emb.npz", cache)
    G = groups()
    paths = {}
    for p, r in G["paper_beta0"].items():
        paths[f"orig/{p}"] = PHOTOS / p
        paths[f"tgt/{p}"] = PHOTOS / r["target_image_path"]
    for g in G.values():
        for r in g.values():
            paths[f"edit/{r['key']}"] = edit_file("flux", r["key"])
            if edit_file("firered", r["key"]).exists():
                paths[f"firered/{r['key']}"] = edit_file("firered", r["key"])
    check = random.Random(0).sample(sorted(n for n in paths if n.startswith(("edit/", "orig/"))), 20) if first else ()
    have = embed_images(paths, cache, check)
    write_similarity(have, G)
    print("done", flush=True)


def write_similarity(emb, G):
    """preserve/similarity.csv: cosine similarity to the original photo, all that the report needs of emb.npz."""
    rows = {}
    for g in G.values():
        for p, r in g.items():
            for n in (f"tgt/{p}", f"edit/{r['key']}", f"firered/{r['key']}"):
                if n in emb:
                    rows[n] = (float(emb[n][0] @ emb[f"orig/{p}"][0]), float(emb[n][1] @ emb[f"orig/{p}"][1]))
    with open(ROOT / "preserve/similarity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "dino", "clip"])
        w.writerows([n, *v] for n, v in sorted(rows.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["prepare", "judge", "embed"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="judge: write the reused records and count, judge nothing")
    a = ap.parse_args()
    {"prepare": prepare, "judge": judge, "embed": embed}[a.what](a)
