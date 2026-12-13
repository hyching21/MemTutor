"""Paired activation extraction for steering-direction analysis.

For each selected source image x_i, run three forward passes with the same
prompt used to build the MemCoach steering vector (training_prompt):

    teacher    : image + teacher actions (MemBench)        -> "positive"
    student    : image + student zero-shot actions         -> "negative"
    image_only : image, no assistant turn                  -> router input

Unlike `TrainingManager`, rows are aligned by index (row i is the same image in
every condition) and carry `scene_id`, so d_i = teacher_i - student_i is valid.

Stored per condition and layer (residual stream, decoder layer output):
    mean_prompt   : mean over all non-pad tokens (identical to the paper's
                    `mean_prompt` aggregation)
    mean_response : mean over tokens after the shared prefix, i.e. the
                    assistant text (teacher/student only)
    last_token    : last non-pad token

The shared prefix (system + image + user prompt + "<|im_start|>assistant\\n")
is byte-identical across conditions, and attention is causal, so its
activations are identical too. With `mean_prompt`, d_i therefore also contains
a length term  S_prefix * (1/N_teacher - 1/N_student); `mean_response` removes
it. Token counts are saved so the analysis can compare both.

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/extract_paired_activations.py \\
        --student_path experiments/ppr10k_data_student/ppr10k/InternVL3_5-8B-HF/zero_shot_memorability_prompt \\
        --layers 12 --selection lowest
"""

import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.models.image_text_to_text.model_factory import get_model
from src.models.image_text_to_text.utils.prompt_builder import PromptBuilder
from src.pipelines.method.core.activation_steer import _MAPPING_MODEL_ID_TO_LAYERS_PATH
from src.pipelines.method.input.prompts import SYSTEM_PROMPT, USER_PROMPT
from src.utils._logging_utils import setup_logging
from src.utils._runtime_paths import (
    resolve_dataset_image_path,
    resolve_project_relative_path,
)

setup_logging()
logger = logging.getLogger(__name__)

CONDITIONS = ("teacher", "student", "image_only")


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def _read_jsonl(path: Path) -> list[dict]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_student(student_path: str) -> dict[str, dict]:
    """source_image_path -> student record. Reads every dataset*.jsonl shard."""
    path = resolve_project_relative_path(student_path)
    files = (
        [path]
        if path.is_file()
        else sorted(
            p
            for p in path.iterdir()
            if p.name.startswith("dataset") and p.suffix == ".jsonl"
        )
    )
    if not files:
        raise FileNotFoundError(f"No dataset*.jsonl found in {path}")
    by_image = {}
    for fp in files:
        for rec in _read_jsonl(fp):
            by_image[rec["source_image_path"]] = rec
    logger.info(f"Loaded {len(by_image)} student records from {len(files)} file(s)")
    return by_image


def build_pairs(
    teacher_files: dict[str, str],
    student_path: str,
    selection: str,
    limit: int | None,
) -> list[dict]:
    """Join teacher (MemBench) and student records on source_image_path.

    selection="lowest": one image per scene, the lowest source_score entry, as
    in `max_delta_scene_pair` used to build the paper's steering vector.
    selection="all": every MemBench pair.
    """
    student = _load_student(student_path)
    pairs, n_missing, n_empty = [], 0, 0
    for split, fp in teacher_files.items():
        records = _read_jsonl(resolve_project_relative_path(fp))
        if selection == "lowest":
            by_scene = defaultdict(list)
            for r in records:
                by_scene[r["scene_id"]].append(r)
            records = [
                sorted(v, key=lambda x: x["source_score"])[0]
                for v in by_scene.values()
            ]
        elif selection != "all":
            raise ValueError(f"Unknown selection '{selection}'")

        for r in records:
            s = student.get(r["source_image_path"])
            if s is None:
                n_missing += 1
                continue
            if not r.get("actions") or not s.get("actions"):
                n_empty += 1
                continue
            pairs.append(
                {
                    "split": split,
                    "scene_id": r["scene_id"],
                    "source_image_path": r["source_image_path"],
                    "target_image_path": r["target_image_path"],
                    "source_score": r["source_score"],
                    "target_score": r["target_score"],
                    "teacher_actions": list(r["actions"]),
                    "student_actions": list(s["actions"]),
                }
            )
    logger.info(
        f"Built {len(pairs)} pairs (missing student: {n_missing}, empty actions: {n_empty})"
    )
    pairs.sort(key=lambda p: (p["split"], int(p["scene_id"]), p["source_image_path"]))
    return pairs[:limit] if limit else pairs


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class LayerCapture:
    """Forward hooks that keep the residual-stream output of selected layers."""

    def __init__(self, hf_model, layers: list[int]):
        from operator import attrgetter

        path = _MAPPING_MODEL_ID_TO_LAYERS_PATH.get(
            hf_model.model_id, "model.language_model.layers"
        )
        self._modules = attrgetter(path)(hf_model.raw_model)
        self._layers = layers
        self.acts: dict[int, torch.Tensor] = {}
        self._hooks = []

    def _hook(self, idx):
        def fn(module, inp, out):
            self.acts[idx] = out[0] if isinstance(out, tuple) else out

        return fn

    def __enter__(self):
        for idx in self._layers:
            self._hooks.append(self._modules[idx].register_forward_hook(self._hook(idx)))
        return self.acts

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()


class PairedExtractor:
    def __init__(self, model_cfg: dict, layers: list[int], dataset_name: str):
        self.model = get_model(model_cfg)
        self.layers = layers
        self.dataset_name = dataset_name
        self.prompt_builder = PromptBuilder(
            {
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": USER_PROMPT["training_prompt"],
            }
        )
        offloaded = {
            k: v
            for k, v in (getattr(self.model.raw_model, "hf_device_map", None) or {}).items()
            if str(v) in ("cpu", "disk")
        }
        if offloaded:
            raise RuntimeError(
                "Model was partly offloaded to CPU/disk (GPU memory taken by another "
                f"process?): {list(offloaded)[:5]}... Pick a free GPU and rerun."
            )
        n = self.model.num_text_hidden_layers
        assert all(0 <= l < n for l in layers), f"layers must be in [0, {n})"

    def _encode(self, batch: list[dict], condition: str):
        prompts = []
        for p in batch:
            assistant = None
            if condition == "teacher":
                assistant = ", ".join(p["teacher_actions"])
            elif condition == "student":
                assistant = ", ".join(p["student_actions"])
            prompts.append(
                self.prompt_builder.get_prompt(
                    [
                        (
                            "Image:",
                            resolve_dataset_image_path(
                                self.dataset_name, p["source_image_path"]
                            ),
                        )
                    ],
                    assistant_prompt=assistant,
                    image_before_text=True,
                )
            )
        # identical to TrainingManager._collate_fn_support_set
        return self.model.raw_processor.apply_chat_template(
            PromptBuilder.get_message_variable(prompts, unwrap_image=True),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            padding=True,
            return_tensors="pt",
        )

    @torch.no_grad()
    def _forward(self, enc):
        dtype = next(self.model.raw_model.parameters()).dtype
        with torch.autocast(device_type=self.model.device, dtype=dtype):
            with LayerCapture(self.model, self.layers) as acts:
                self.model.raw_model(**enc.to(self.model.device))
        return {l: acts[l].float() for l in self.layers}

    def run_batch(self, batch: list[dict], check_prefix: bool = False) -> dict:
        encs = {c: self._encode(batch, c) for c in CONDITIONS}
        # The processor LEFT-pads batches (despite tokenizer.padding_side="right"),
        # so always select real tokens through the attention mask.
        masks = {c: encs[c]["attention_mask"].bool() for c in CONDITIONS}
        lengths = {c: masks[c].sum(1).tolist() for c in CONDITIONS}
        prefix = lengths["image_only"]

        def real(x, c, b):  # (T, ...) -> (n_real, ...)
            return x[b][masks[c][b].to(x.device)]

        for c in ("teacher", "student"):
            for b in range(len(batch)):
                a = real(encs[c]["input_ids"], c, b)[: prefix[b]]
                ref = real(encs["image_only"]["input_ids"], "image_only", b)
                if not torch.equal(a, ref):
                    raise RuntimeError(
                        f"Prefix mismatch for {batch[b]['source_image_path']} ({c})"
                    )

        out = {c: defaultdict(list) for c in CONDITIONS}
        acts_by_cond = {}
        for c in CONDITIONS:
            acts = self._forward(encs[c])
            acts_by_cond[c] = acts
            for l in self.layers:
                h = acts[l]
                mp, mr, lt = [], [], []
                for b in range(len(batch)):
                    hb = real(h, c, b)
                    mp.append(hb.mean(0))
                    lt.append(hb[-1])
                    if c != "image_only":
                        mr.append(hb[prefix[b] :].mean(0))
                out[c][f"mean_prompt/{l}"].append(torch.stack(mp).cpu())
                out[c][f"last_token/{l}"].append(torch.stack(lt).cpu())
                if c != "image_only":
                    out[c][f"mean_response/{l}"].append(torch.stack(mr).cpu())

        if check_prefix:  # causal attention -> shared prefix should match
            for l in self.layers:
                for b in range(len(batch)):
                    p = prefix[b]
                    ref = real(acts_by_cond["image_only"][l], "image_only", b)
                    for c in ("teacher", "student"):
                        hb = real(acts_by_cond[c][l], c, b)[:p]
                        diff = (hb - ref).abs().max().item()
                        scale = ref.abs().max().item()
                        logger.info(
                            f"[prefix check] layer {l} sample {b} {c}: "
                            f"max|diff|={diff:.4g} (max|act|={scale:.4g})"
                        )

        del acts_by_cond
        return {
            "acts": out,
            "n_tokens": {
                "prefix": prefix,
                "teacher": lengths["teacher"],
                "student": lengths["student"],
            },
        }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main(
    student_path: str = "experiments/ppr10k_data_student/ppr10k/InternVL3_5-8B-HF/zero_shot_memorability_prompt",
    teacher_train: str = "dataset/train.jsonl",
    teacher_test: str = "dataset/test.jsonl",
    layers: str | int | tuple = "12",
    selection: str = "lowest",
    batch_size: int = 4,
    limit: int | None = None,
    model_name: str = "OpenGVLab/InternVL3_5-8B-HF",
    dataset_name: str = "ppr10k",
    out_path: str | None = None,
    use_flash_attention_2: bool = True,
    num_shards: int = 1,
    shard_id: int = 0,
    merge: bool = False,
):
    """Multi-GPU: launch one process per GPU with --num_shards N --shard_id i,
    then run once more with --num_shards N --merge True to combine the shards."""
    if isinstance(layers, (tuple, list)):
        layer_list = [int(x) for x in layers]
    else:
        layer_list = [int(x) for x in str(layers).split(",")]

    teacher_files = {"train": teacher_train}
    if teacher_test:
        teacher_files["test"] = teacher_test

    if out_path is None:
        tag = "L" + "-".join(map(str, layer_list))
        out_path = (
            f"experiments/steering_direction/paired_acts_{selection}_{tag}"
            + (f"_limit{limit}" if limit else "")
            + ".pt"
        )
    out_file = resolve_project_relative_path(out_path)
    os.makedirs(out_file.parent, exist_ok=True)

    def shard_file(i):
        return out_file.with_name(f"{out_file.stem}.shard{i}of{num_shards}.pt")

    if merge:
        merge_shards([shard_file(i) for i in range(num_shards)], out_file)
        return

    pairs = build_pairs(teacher_files, student_path, selection, limit)
    if not pairs:
        raise RuntimeError("No pairs to process")
    if num_shards > 1:
        if not 0 <= shard_id < num_shards:
            raise ValueError(f"shard_id must be in [0, {num_shards})")
        bounds = np.linspace(0, len(pairs), num_shards + 1).astype(int)
        pairs = pairs[bounds[shard_id] : bounds[shard_id + 1]]
        out_file = shard_file(shard_id)
        logger.info(
            f"Shard {shard_id}/{num_shards}: rows {bounds[shard_id]}..{bounds[shard_id + 1] - 1}"
        )

    extractor = PairedExtractor(
        {
            "provider": "hf",
            "name": model_name,
            "use_flash_attention_2": use_flash_attention_2,
        },
        layer_list,
        dataset_name,
    )

    acts = {c: defaultdict(list) for c in CONDITIONS}
    n_tokens = defaultdict(list)
    for start in tqdm(range(0, len(pairs), batch_size), desc="Paired extraction"):
        batch = pairs[start : start + batch_size]
        res = extractor.run_batch(batch, check_prefix=(start == 0))
        for c in CONDITIONS:
            for k, v in res["acts"][c].items():
                acts[c][k].extend(v)
        for k, v in res["n_tokens"].items():
            n_tokens[k].extend(v)

    payload = {
        "meta": [{k: v for k, v in p.items()} for p in pairs],
        "layers": layer_list,
        "acts": {
            c: {k: torch.cat(v, 0) for k, v in acts[c].items()} for c in CONDITIONS
        },  # each tensor: (N, hidden_dim), row i <-> meta[i]
        "n_tokens": {k: torch.tensor(v) for k, v in n_tokens.items()},
        "config": {
            "student_path": student_path,
            "teacher_files": teacher_files,
            "selection": selection,
            "model_name": model_name,
            "prompt_version": "training_prompt",
            "module": "residual",
        },
    }
    torch.save(payload, out_file)
    logger.info(f"Saved {len(pairs)} paired rows to {out_file}")


def merge_shards(files: list[Path], out_file: Path):
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing shard files: {missing}")
    parts = [torch.load(f, weights_only=False) for f in files]
    base = parts[0]
    for p in parts[1:]:
        if p["layers"] != base["layers"] or p["config"] != base["config"]:
            raise ValueError("Shards were produced with different settings")
    merged = {
        "meta": [m for p in parts for m in p["meta"]],
        "layers": base["layers"],
        "acts": {
            c: {k: torch.cat([p["acts"][c][k] for p in parts], 0) for k in base["acts"][c]}
            for c in base["acts"]
        },
        "n_tokens": {
            k: torch.cat([p["n_tokens"][k] for p in parts], 0) for k in base["n_tokens"]
        },
        "config": base["config"],
    }
    paths = [m["source_image_path"] for m in merged["meta"]]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate rows across shards")
    torch.save(merged, out_file)
    logger.info(f"Merged {len(files)} shards ({len(paths)} rows) into {out_file}")


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    import fire

    fire.Fire(main)
