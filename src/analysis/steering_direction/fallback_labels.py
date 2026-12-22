"""Kind-of-advice labels and follow rate for dorth_fallback, on the CPU
(float32: this CPU has no fast bfloat16).

230 of its 310 suggestions are the dorth -0.3 ones, which already have Gemma labels and InternVL
judgements. This script adds only what is missing, with the same models, questions and options as
llm_label.py and follow_eval.py.

  --step=label   Gemma 3 12B labels the clauses of the replaced suggestions. --check=N also relabels
                 N clauses that were labelled on the GPU, to see that the CPU gives the same answer.
  --step=judge   InternVL judges the clauses on the new edits (run several with --shard/--n_shards).
                 --check=N does the same comparison.

Output: experiments/steering_eval/dorth_fallback/{labels.json, follow_<shard>.jsonl}

    CUDA_VISIBLE_DEVICES= bash scripts/schedule_python.sh src/analysis/steering_direction/fallback_labels.py --step=label
"""

import copy
import json
import random
import time

import src.analysis.steering_direction.hf_cache  # noqa: F401

import numpy as np
import torch

from src.analysis.steering_direction.analyze_slider import split_actions
from src.analysis.steering_direction.edit_eval import job_key, text_of
from src.analysis.steering_direction.follow_eval import OPTIONS, QUESTION
from src.analysis.steering_direction.llm_label import QUESTIONS, best, split_clauses
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

ROOT = resolve_project_relative_path("experiments/steering_eval")
OUT = ROOT / "dorth_fallback"
LLM = resolve_project_relative_path("experiments/steering_direction/llm_eval/llm_labels.json")


def rows(g):
    return {(r := json.loads(l))["source_image_path"]: r for l in open(ROOT / g / "dataset.jsonl")}


def split_known():
    """({photo: labels already known}, {photo: clauses to label})"""
    L, F = json.load(open(LLM)), rows("dorth_fallback")
    known, todo = {}, {}
    for p, r in F.items():
        src = next((s for g, s in (("dorth_fixed_m0p3", "dorth_m0p3"), ("paper_beta0", "beta_0"))
                    if text_of(REF[g][p]["actions"]) == text_of(r["actions"])), None)
        if src:
            known[p] = {"actions": L[src][p]["actions"], "category": L[src][p]["category"]}
        else:
            todo[p] = split_clauses(split_actions(r["actions"]))
    return known, todo, L


REF = {g: rows(g) for g in ("dorth_fixed_m0p3", "paper_beta0")}


class Prefix:
    """Letter probabilities for prompts that start the same way: the shared start is computed once."""

    def __init__(self, model, letters):
        self.model, self.letters, self.ids, self.cache = model, letters, None, None

    @torch.inference_mode()
    def __call__(self, ids, others, extra=None):
        """ids: this prompt (1-D). others: prompts sharing the start. extra: image inputs for the start."""
        if self.ids is None:
            m = min(len(x) for x in [ids, *others]) - 1
            n = next((i for i in range(m) if any(x[i] != ids[i] for x in others)), m)
            self.ids = ids[:n]
            self.cache = self.model(input_ids=ids[None, :n], use_cache=True, logits_to_keep=1, **(extra or {})).past_key_values
        n = len(self.ids)
        assert torch.equal(ids[:n], self.ids)
        out = self.model(input_ids=ids[None, n:], past_key_values=copy.deepcopy(self.cache), use_cache=True, logits_to_keep=1,
                         cache_position=torch.arange(n, len(ids)))
        return out.logits[0, -1, self.letters].float().softmax(-1).tolist()


def label(check):
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

    known, todo, L = split_known()
    texts = [c for v in todo.values() for c in v]
    print(len(known), "photos known,", len(todo), "to label,", len(texts), "clauses", flush=True)
    tok = AutoTokenizer.from_pretrained("google/gemma-3-12b-it")
    model = Gemma3ForConditionalGeneration.from_pretrained("google/gemma-3-12b-it", dtype=torch.float32).eval()
    options, template = QUESTIONS["category"]
    run = Prefix(model, [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDE"])

    def ask(cs):
        ids = {c: tok(tok.apply_chat_template([{"role": "user", "content": template.replace("{text}", c)}], tokenize=False,
                      add_generation_prompt=True), return_tensors="pt", add_special_tokens=False)["input_ids"][0] for c in set(cs)}
        out, t0 = {}, time.time()
        for i, c in enumerate(ids, 1):
            out[c] = np.array(run(ids[c], list(ids.values())))
            if i % 20 == 0:
                print(f"{i}/{len(ids)} {(time.time() - t0) / i:.1f} s each", flush=True)
        return out

    if check:
        ref = [(a, c) for d in L["dorth_m0p3"].values() for a, c in zip(d["actions"], d["category"])]
        ref = random.Random(0).sample(ref, check)
        q = ask([a for a, _ in ref])
        print(f"check: same label as on the GPU for {np.mean([best('category', q[a]) == c for a, c in ref]):.0%} of {check}", flush=True)
    q = ask(texts)
    res = dict(known)
    res.update({p: {"actions": v, "category": [best("category", q[c]) for c in v]} for p, v in todo.items()})
    json.dump({p: res[p] for p in rows("dorth_fallback")}, open(OUT / "labels.json", "w"), indent=1, ensure_ascii=False)
    print("wrote labels.json")


def judge(shard, n_shards, check):
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    (known, todo, _), F = split_known(), rows("dorth_fallback")
    old = {(r := json.loads(l))["key"]: r for l in open(ROOT / "follow" / "judged.jsonl")}
    jobs = []
    for p, r in F.items():
        k = job_key(p, text_of(r["actions"]))
        for i, c in enumerate(todo.get(p, [])):  # "none" clauses are dropped in the report
            if f"{k}_{i}" not in old:
                jobs.append({"key": f"{k}_{i}", "photo": p, "clause": c, "i": i, "edit": k})
    if check:
        c = random.Random(0).sample([r for r in old.values() if not r["control"]], check)
        jobs = [{"key": r["key"], "photo": r["photo"], "clause": r["clause"], "category": r["category"],
                 "edit": r["edit"].split("/")[-1][:-4], "gpu": r["answer"]} for r in c]
    path = OUT / (f"follow_check_{shard}.jsonl" if check else f"follow_{shard}.jsonl")
    done = {json.loads(l)["key"] for l in open(path)} if path.exists() else set()
    edits = sorted({j["edit"] for j in jobs})[shard::n_shards]  # keep the clauses of one edit together
    jobs = [j for j in jobs if j["edit"] in edits and j["key"] not in done]
    print(len(jobs), "clauses to judge", flush=True)
    name = "OpenGVLab/InternVL3_5-8B-HF"
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.float32).eval()
    proc = AutoProcessor.from_pretrained(name)
    letters = [proc.tokenizer.convert_tokens_to_ids(x) for x in "ABCD"]
    by = {}
    for j in jobs:
        by.setdefault(j["edit"], []).append(j)
    t0, i = time.time(), 0
    with open(path, "a") as f:
        for edit, js in by.items():
            ims = [Image.open(x).convert("RGB") for x in (resolve_dataset_image_path("ppr10k", js[0]["photo"]), ROOT / "edits" / f"{edit}.png")]
            enc = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": ims[0]}, {"type": "image", "image": ims[1]},
                   {"type": "text", "text": QUESTION.format(clause=c)}]}], add_generation_prompt=True, tokenize=True, return_dict=True,
                   return_tensors="pt", images_kwargs={"max_patches": 4}) for c in [x["clause"] for x in js] + ["Zoom out"]]
            run = Prefix(model, letters)
            for j, e in zip(js, enc):
                p = run(e["input_ids"][0], [x["input_ids"][0] for x in enc], {"pixel_values": e["pixel_values"].float()})
                f.write(json.dumps({**j, "p": p, "answer": OPTIONS[int(np.argmax(p))]}) + "\n")
                f.flush()
                i += 1
            print(f"{i}/{len(jobs)} {(time.time() - t0) / i:.1f} s each", flush=True)


def main(step: str, threads: int = 16, shard: int = 0, n_shards: int = 1, check: int = 0):
    torch.set_num_threads(threads)
    label(check) if step == "label" else judge(shard, n_shards, check)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
