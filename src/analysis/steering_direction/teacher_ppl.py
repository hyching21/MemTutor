"""Perplexity as the paper defines it (Sec. 3.2 and 5.1): how likely does the evaluated model, i.e. the
STEERED model, find the teacher's (ground-truth) suggestion? Lower = closer to the teacher.

This is not what ppl_eval.py measures: there the plain model reads each group's OWN suggestion
(fluency of the output). Both condition on the photo and the inference prompt.

Every steering vector scores the same teacher text of the same photo. The groups that choose beta per
photo are put together from these runs, with the same choice as in <group>/dataset.jsonl.

Output: experiments/steering_eval/teacher_ppl/scores.jsonl (resumable) and report.txt

Usage (from project root, one GPU with about 19 GB free):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
      bash scripts/schedule_python.sh src/analysis/steering_direction/teacher_ppl.py
    --report_only
"""

import json
import time

import numpy as np

from src.analysis.steering_direction.analyze_slider import load_run
from src.analysis.steering_direction.edit_eval import text_of
from src.analysis.steering_direction.ppl_eval import load_texts
from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

V = "experiments/steering_direction/{}/vectors/{}.pt"
RUNS = {"plain": None, "beta_0": V.format("slider", "beta_0"), "dorth_m0p3": V.format("slider_dorth", "dorth_m0p3"),
        "beta_m0p5": V.format("slider", "beta_m0p5"), "beta_p0p5": V.format("slider", "beta_p0p5"),
        "dorth_p0p5": V.format("slider_dorth", "dorth_p0p5"), "dorth_m0p2": V.format("slider_dorth", "dorth_m0p2"),
        "dorth_m0p1": V.format("slider_dorth", "dorth_m0p1")}
GROUPS = ["paper_beta0", "orig_fixed_m0p5", "dorth_fixed_m0p3", "orig_per_image", "dorth_per_image",
          "orig_per_image_cont", "dorth_fallback"]
BASE = "paper_beta0"


def main(root: str = "experiments/steering_eval", report_only: bool = False):
    root = resolve_project_relative_path(root)
    out = root / "teacher_ppl"
    out.mkdir(exist_ok=True)
    texts = load_texts(root, [BASE])
    photos, teacher = list(texts[BASE]), texts["teacher"]
    path = out / "scores.jsonl"
    ppl = {(r["run"], r["photo"]): r["ppl"] for r in map(json.loads, open(path))} if path.exists() else {}
    todo = [(p, r) for p in photos for r in RUNS if (r, p) not in ppl]
    print(len(todo), "to do", flush=True)
    if todo and not report_only:
        import torch

        from src.models.image_text_to_text.utils.prompt_builder import PromptBuilder
        from src.pipelines.evaluation.perplexity.perplexity import compute_perplexity
        from src.pipelines.method.core.inference_manager import InferenceManager
        from src.pipelines.method.input.prompts import SYSTEM_PROMPT, USER_PROMPT

        vec = {r: torch.load(resolve_project_relative_path(f), weights_only=True) for r, f in RUNS.items() if f}
        m = InferenceManager({"model": {"provider": "hf", "name": "OpenGVLab/InternVL3_5-8B-HF"},
                              "prompt": {"version": "inference_prompt"},
                              "activation_settings": {"coeff": 55, "target_layer": 12, "module": "residual",
                                                      "steering_vector_file": RUNS["beta_0"]}})
        builder = PromptBuilder({"system_prompt": SYSTEM_PROMPT, "user_prompt": USER_PROMPT["inference_prompt"]})
        t0 = time.time()
        with open(path, "a") as f:
            for i, (p, r) in enumerate(todo, 1):
                prompt = builder.get_prompt(text_image_pairs=[("Image:", resolve_dataset_image_path("ppr10k", p))],
                                            assistant_prompt=teacher[p], image_before_text=True)
                if r == "plain":
                    x = compute_perplexity(m._model, prompt)
                else:
                    m._steering_vector = vec[r]
                    x = m.compute_perplexity(prompt)
                ppl[r, p] = x
                f.write(json.dumps({"run": r, "photo": p, "ppl": x}) + "\n")
                f.flush()
                if i % 100 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.2f} s each", flush=True)

    photos = [p for p in photos if all((r, p) in ppl for r in RUNS)]
    sug = {r: load_run(f"steering_slider/{r}") for r in RUNS if r != "plain"}
    x = {"plain model (no steering)": np.array([ppl["plain", p] for p in photos])}
    for g in GROUPS:
        rows = {(r := json.loads(l))["source_image_path"]: r for l in open(root / g / "dataset.jsonl")}
        pick = {p: next(r for r in sug if text_of(sug[r][p]["actions"]) == text_of(rows[p]["actions"])) for p in photos}
        x[g] = np.array([ppl[pick[p], p] for p in photos])
    idx = np.random.default_rng(0).integers(0, len(photos), (5000, len(photos)))
    L = [f"{len(photos)} photos. Perplexity of the TEACHER's suggestion under the steered model (the paper's definition; lower = better)",
         f"{'group':28s}{'mean':>7s}{'median':>8s}   {'mean diff to ' + BASE:>26s}"]
    for g, v in x.items():
        s = f"{g:28s}{v.mean():7.2f}{np.median(v):8.2f}"
        if g != BASE:
            d = v - x[BASE]
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            s += f"   {d.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]"
        L.append(s)
    print("\n".join(L))
    (out / "report.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
