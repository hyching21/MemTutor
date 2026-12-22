"""Perplexity of each comparison group's OWN suggestions. This is not the paper's definition (the
steered model reading the teacher's suggestion): see teacher_ppl.py for that. It follows the
released runner and config (src/pipelines/evaluation/perplexity/runner.py): the plain InternVL3.5-8B (no steering)
reads the photo plus the suggestion as its answer; perplexity of the answer tokens.
Lower = the suggestion reads more like something the model itself would write.

Differences to the authors' runner: reads our groups (experiments/steering_eval/<group>/
dataset.jsonl) and the teacher suggestions on the same photos, computes each identical
(photo, suggestion) pair once, and keeps finished pairs so a stopped run continues.

Output: experiments/steering_eval/perplexity/scores.jsonl and report.txt

Usage (from project root, one free GPU with ~20 GB):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
      bash scripts/schedule_python.sh src/analysis/steering_direction/ppl_eval.py
    --limit=5   only the first 5 photos (quick test)
    --report_only
"""

import json

import numpy as np

from src.analysis.steering_direction.edit_eval import job_key, text_of
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

GROUPS = "paper_beta0,orig_fixed_m0p5,dorth_fixed_m0p3,orig_per_image,dorth_per_image,orig_per_image_cont"
BASE = "paper_beta0"


def load_texts(root, groups):
    """{group: {photo: suggestion text}}, teacher from the text the LLM labels used."""
    texts = {}
    for g in groups:
        texts[g] = {(r := json.loads(l))["source_image_path"]: text_of(r["actions"]) for l in open(root / g / "dataset.jsonl")}
    items = json.load(open(resolve_project_relative_path("experiments/steering_direction/llm_eval/items.json")))
    texts["teacher"] = {p: d["raw"] for p, d in items["teacher"].items() if p in texts[BASE]}
    return texts


def report(texts, ppl, out):
    photos = [p for p in texts[BASE] if all(job_key(p, texts[g].get(p, "")) in ppl for g in texts if p in texts[g])]
    photos = [p for p in photos if p in texts["teacher"]]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(photos), (5000, len(photos)))
    lines = [f"{len(photos)} photos (perplexity of the suggestion; lower = more natural for the plain model)",
             f"{'group':20s} {'mean':>7s} {'median':>7s}   {'mean log-ppl diff to ' + BASE:>34s}"]
    L = {g: np.log([ppl[job_key(p, texts[g][p])] for p in photos]) for g in texts}
    for g in texts:
        x = np.exp(L[g])
        s = f"{g:20s} {x.mean():7.2f} {np.median(x):7.2f}"
        if g != BASE:
            d = L[g] - L[BASE]
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            s += f"   {d.mean():+7.3f} [{lo:+.3f}, {hi:+.3f}]  (x{np.exp(d.mean()):.2f})"
        lines.append(s)
    print("\n".join(lines))
    (out / "report.txt").write_text("\n".join(lines) + "\n")


def main(root: str = "experiments/steering_eval", groups: str = GROUPS, limit: int = 0, report_only: bool = False):
    root = resolve_project_relative_path(root)
    out = root / "perplexity"
    out.mkdir(exist_ok=True)
    texts = load_texts(root, groups.split(","))
    ppl = {}
    if (out / "scores.jsonl").exists():
        ppl = {(r := json.loads(l))["key"]: r["ppl"] for l in open(out / "scores.jsonl")}
    photos = list(texts[BASE])[: limit or None]
    jobs = {job_key(p, t[p]): (p, t[p]) for t in texts.values() for p in photos if p in t}
    todo = [(k, v) for k, v in jobs.items() if k not in ppl]
    print(f"{len(jobs)} unique (photo, suggestion) pairs, {len(todo)} to do", flush=True)

    if todo and not report_only:
        import time

        from src.models.image_text_to_text.model_factory import get_model
        from src.models.image_text_to_text.utils.prompt_builder import PromptBuilder
        from src.pipelines.evaluation.perplexity.perplexity import compute_perplexity
        from src.pipelines.method.input.prompts import SYSTEM_PROMPT, USER_PROMPT

        model = get_model({"provider": "hf", "name": "OpenGVLab/InternVL3_5-8B-HF"})
        builder = PromptBuilder({"system_prompt": SYSTEM_PROMPT, "user_prompt": USER_PROMPT["inference_prompt"]})
        t0 = time.time()
        with open(out / "scores.jsonl", "a") as f:
            for i, (k, (p, t)) in enumerate(todo, 1):
                prompt = builder.get_prompt(text_image_pairs=[("Image:", resolve_dataset_image_path("ppr10k", p))],
                                            assistant_prompt=t, image_before_text=True)
                ppl[k] = compute_perplexity(model, prompt)
                f.write(json.dumps({"key": k, "image": p, "text": t, "ppl": ppl[k]}) + "\n")
                f.flush()
                if i % 50 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.2f} s each", flush=True)
    report(texts, ppl, out)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
