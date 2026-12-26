"""Edit photos with one open-weight model, using the photography suggestions exactly as given.

    source scripts/edit_models/env.sh
    python scripts/edit_models/run_edit.py --model qwen-image-edit-2511 --gpu 3 \
        --jobs jobs.jsonl --image-root photos/ --out outputs/round1

--jobs   JSONL, one edit per line. Either the repo's dataset.jsonl format
         {"source_image_path": ..., "actions": str | [str]} or {"image": ..., "prompt": ...}.
         Several files may be given; identical (photo, prompt) pairs are edited once.
--out    results go to <out>/<model>/: <key>.png, records_<shard>.jsonl, run.json, errors_<shard>.jsonl.
         <key> is the one edit_eval.py uses, so the original FLUX edits can be matched by file name.
Rerun the same command to continue an interrupted run. Use --shard 0/2 and 1/2 with different
--gpu values to split a run over two cards.

The prompt is never rewritten. Steps, guidance and negative prompt are the ones on each official
model card; the seed is 0 for every model, as in the FLUX runs. By default each pipeline chooses its
own output size (about 1 megapixel, in the photo's aspect ratio). --size 1024x1024 reproduces the
size of the original FLUX runs; LongCat-Image-Edit has no such option and refuses it.
"""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

QWEN_EDIT = dict(pipeline="QwenImageEditPlusPipeline", transformer="QwenImageTransformer2DModel",
                 params=dict(num_inference_steps=40, true_cfg_scale=4.0, negative_prompt=" "))
MODELS = {
    "qwen-image-edit-2511": QWEN_EDIT | dict(gguf="gguf/qwen-image-edit-2511-Q6_K.gguf"),
    "firered-image-edit-1.1": QWEN_EDIT | dict(gguf="gguf/FireRed-Image-Edit-1.1-Q6_K.gguf"),
    "qwen-image-2.1": dict(pipeline="QwenImage21Pipeline", params=dict(num_inference_steps=40)),
    "longcat-image-edit": dict(pipeline="LongCatImageEditPipeline", fixed_size=True,
                               params=dict(num_inference_steps=50, guidance_scale=4.5, negative_prompt="")),
    "flux2-klein-9b": dict(pipeline="Flux2KleinPipeline", params=dict(num_inference_steps=4, guidance_scale=1.0)),
    # The paper's own editor, with the settings of src/models/image_text_to_image/_flux_kontext.py.
    "flux1-kontext-dev": dict(pipeline="FluxKontextPipeline", params=dict(num_inference_steps=28, guidance_scale=2.5)),
    # Not a candidate; same code path as the gated 9B.
    "flux2-klein-4b": dict(pipeline="Flux2KleinPipeline", params=dict(num_inference_steps=4, guidance_scale=1.0)),
}

EXIT_GPU_FULL = 75


def job_key(image, prompt):
    """Same as src/analysis/steering_direction/edit_eval.py."""
    return hashlib.md5(f"{image}\n{prompt}".encode()).hexdigest()[:16]


def read_jobs(files):
    jobs = {}
    for f in files:
        for n, line in enumerate(open(f, encoding="utf-8"), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            image = r.get("image", r.get("source_image_path"))
            prompt = r.get("prompt", r.get("actions"))
            if isinstance(prompt, list):  # joined like edit_eval.py does
                prompt = ", ".join(prompt)
            if not image or prompt is None:
                sys.exit(f"{f}:{n}: needs image+prompt or source_image_path+actions")
            jobs.setdefault(job_key(image, prompt), (image, prompt))
    return sorted(jobs.items(), key=lambda kv: kv[1])


def more_jobs(out):
    """Edits of every jobs file listed in <out>/queue.txt: a process that is done with its own shard goes on with
    these, so that it keeps its GPU. Without that file nothing changes."""
    f = out / "queue.txt"
    files = [x for x in f.read_text().split() if Path(x).exists()] if f.exists() else []
    return read_jobs(files) if files else []


def claim(folder, key):
    """Lock one edit, or None if another process is on it. The kernel drops the lock when the process ends."""
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    f = open(folder / key, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()


def gpu_processes(gpu):
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid,used_memory,process_name",
                          "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    return out.strip()


def available_ram_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20


def load(model, model_dir):
    import diffusers
    import torch

    spec, kw = MODELS[model], {}
    if "gguf" in spec:  # 41 GB in bf16: the 6-bit version fits a 24 GB card
        cls = getattr(diffusers, spec["transformer"])
        kw["transformer"] = cls.from_single_file(
            str(model_dir / spec["gguf"]), config=str(model_dir), subfolder="transformer", torch_dtype=torch.bfloat16,
            quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=torch.bfloat16))
    pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True, **kw)
    pipe.enable_model_cpu_offload()  # text encoder, transformer and VAE take turns on the GPU
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_without_encoder(model, model_dir):
    """Same weights and pipeline without the text encoder: transformer and VAE stay on the GPU.

    For --embeds: the prompts were encoded beforehand by encode_prompts.py, with the same pipeline, so the
    process needs a few GiB of host RAM instead of about 34.
    """
    import diffusers
    import torch

    spec = MODELS[model]
    transformer = getattr(diffusers, spec["transformer"]).from_single_file(
        str(model_dir / spec["gguf"]), config=str(model_dir), subfolder="transformer", torch_dtype=torch.bfloat16,
        quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=torch.bfloat16))
    pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(
        str(model_dir), transformer=transformer, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_kontext(model_dir, prompts):
    """Like Editor in edit_eval.py: encode all prompts, drop the encoders, keep a small part of the transformer in RAM."""
    import gc

    import torch
    from diffusers import FluxKontextPipeline, FluxTransformer2DModel

    kw = dict(torch_dtype=torch.bfloat16, local_files_only=True)
    enc = FluxKontextPipeline.from_pretrained(str(model_dir), transformer=None, vae=None, **kw).to("cuda")
    emb = {}
    with torch.no_grad():
        for t in dict.fromkeys(prompts):
            e, pooled, _ = enc.encode_prompt(prompt=t, prompt_2=None, device="cuda", max_sequence_length=512)
            emb[t] = (e.cpu(), pooled.cpu())
    del enc, e, pooled
    gc.collect()
    torch.cuda.empty_cache()
    transformer = FluxTransformer2DModel.from_pretrained(str(model_dir), subfolder="transformer", device_map="auto",
                                                         max_memory={0: "20GiB", "cpu": "40GiB"}, **kw)
    pipe = FluxKontextPipeline.from_pretrained(str(model_dir), transformer=transformer, text_encoder=None,
                                               text_encoder_2=None, **kw)
    pipe.vae.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    def run(image, prompt, **k):
        e, pooled = (x.to("cuda") for x in emb[prompt])
        return pipe(image=image, prompt_embeds=e, pooled_prompt_embeds=pooled, **k)
    return run


def hold_gpu(gib=18):
    """Take the memory these models need now and keep it until the process ends.

    Otherwise the card looks idle while weights load and between stages, and another job moves in.
    PyTorch reuses the reserved memory, and gives it back by itself if an allocation would not fit.
    """
    import torch

    torch.empty(int(gib * 2**30), dtype=torch.uint8, device="cuda")  # freed into PyTorch's own pool at once
    torch.cuda.empty_cache = lambda: None  # offloading would otherwise return the pool after every stage


def describe(model, model_dir, size, seed):
    """Everything that determines the images. Stored in run.json and checked when resuming."""
    import diffusers
    import torch
    import transformers

    from download_weights import WEIGHTS

    repo, revision, _, gguf = WEIGHTS[model]
    return {
        "model": model, "repo": repo, "revision": revision,
        "precision": f"{gguf[0]}@{gguf[1]}/{gguf[2]} (text encoder and VAE bf16)" if gguf else "bf16",
        "pipeline": MODELS[model]["pipeline"], "params": MODELS[model]["params"],
        "size": size or "pipeline default", "seed": seed, "prompt_rewriting": False,
        "offload": "20 GiB of the transformer on the GPU" if model == "flux1-kontext-dev" else "model_cpu_offload",
        "versions": {"torch": torch.__version__, "diffusers": diffusers.__version__,
                     "transformers": transformers.__version__},
    }


def claim_dir(out, config):
    """Create run.json, or check that the folder belongs to exactly this configuration."""
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"run.json.{os.getpid()}"
    tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    try:
        os.link(tmp, out / "run.json")  # atomic, so parallel shards cannot race
    except FileExistsError:
        old = json.loads((out / "run.json").read_text())
        diff = [k for k in config if old.get(k) != config[k]]
        if diff:
            sys.exit(f"{out} holds results made with different settings ({', '.join(diff)}); choose another --out")
    finally:
        tmp.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--gpu", required=True, type=int, help="index shown by nvidia-smi")
    ap.add_argument("--jobs", required=True, nargs="+")
    ap.add_argument("--image-root", default=".", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models-dir", default=os.environ.get("EDIT_MODELS"), type=Path)
    ap.add_argument("--shard", default="0/1", help="i/n: process only part i of n")
    ap.add_argument("--limit", type=int, help="only the first N edits")
    ap.add_argument("--size", help="WIDTHxHEIGHT; default: the pipeline's own choice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-gpu", action="store_true", help="run even if the GPU is in use")
    ap.add_argument("--embeds", type=Path, help="folder of prompt embeddings from encode_prompts.py (<key>.pt); "
                    "edits without one are left to other processes. Qwen-Image-Edit models only")
    ap.add_argument("--min-ram", type=float, default=60,
                    help="GiB of host RAM that must be available: about 40 for the offloaded weights, the rest "
                         "stays free for other users of the server")
    a = ap.parse_args()

    if a.models_dir is None:
        ap.error("source env.sh first, or pass --models-dir")
    spec, model_dir = MODELS[a.model], a.models_dir / a.model
    size = {}
    if a.size:
        if spec.get("fixed_size"):
            ap.error(f"{a.model} always follows the photo's aspect ratio; --size is not supported")
        size = dict(zip(("width", "height"), map(int, a.size.lower().split("x"))))
    shard, n_shards = map(int, a.shard.split("/"))
    if not 0 <= shard < n_shards:
        ap.error("--shard i/n needs 0 <= i < n")

    jobs = read_jobs(a.jobs)[: a.limit]
    missing = sorted({i for _, (i, _) in jobs if not (a.image_root / i).is_file()})
    if missing:
        sys.exit(f"{len(missing)} photos not found under {a.image_root}, e.g. {missing[:3]}")
    if not (model_dir / ".complete").exists():
        sys.exit(f"no complete weights in {model_dir}; run download_weights.py {a.model}")
    out = a.out / a.model
    todo = [j for j in jobs[shard::n_shards] if not (out / f"{j[0]}.png").exists()]
    print(f"{a.model} shard {a.shard}: {len(jobs)} edits in total, {len(todo)} to do here", flush=True)
    own = {k for k, _ in todo}
    for j in more_jobs(a.out):
        if j[0] not in own and not (out / f"{j[0]}.png").exists() and (a.image_root / j[1][0]).is_file():
            todo.append(j)
    if len(todo) > len(own):
        print(f"then up to {len(todo) - len(own)} more from {a.out}/queue.txt", flush=True)

    busy = gpu_processes(a.gpu)
    if busy and not a.force_gpu:
        sys.exit(f"GPU {a.gpu} is in use, choose another one:\n{busy}")
    if todo and available_ram_gib() < a.min_ram:
        sys.exit(f"only {available_ram_gib():.0f} GiB of host RAM available, {a.min_ram:.0f} needed; try again later")
    os.environ["CUDA_DEVICE_ORDER"], os.environ["CUDA_VISIBLE_DEVICES"] = "PCI_BUS_ID", str(a.gpu)  # before torch

    if todo and a.model != "flux1-kontext-dev":  # that one fills the card by itself and does not fit next to a reserve
        import torch

        try:
            hold_gpu()
        except torch.OutOfMemoryError:
            print("the GPU has too little free memory, stopping", flush=True)
            sys.exit(EXIT_GPU_FULL)
    claim_dir(out, describe(a.model, model_dir, a.size, a.seed))
    if not todo:
        return

    import torch
    from diffusers.utils import load_image

    t0 = time.time()
    if a.model == "flux1-kontext-dev":
        pipe = load_kontext(model_dir, [prompt for _, (_, prompt) in todo])
    elif a.embeds:
        pipe = load_without_encoder(a.model, model_dir)
    else:
        pipe = load(a.model, model_dir)
    print(f"loaded in {time.time() - t0:.0f} s on {torch.cuda.get_device_name()}", flush=True)
    failed = 0
    for n, (key, (image, prompt)) in enumerate(todo, 1):
        lock = claim(a.out / "locks", key)  # kept until the next edit
        if lock is None or (out / f"{key}.png").exists():
            continue  # another process has it
        extra = {}
        if a.embeds:
            if not (a.embeds / f"{key}.pt").exists():
                lock.close()
                continue  # not encoded yet: left to a process with the text encoder
            e = torch.load(a.embeds / f"{key}.pt")
            extra = {k: (v.to("cuda") if v is not None else None) for k, v in e.items()}
            extra["prompt"] = None
            params = {k: v for k, v in spec["params"].items() if k != "negative_prompt"}  # encoded in e
        try:
            photo = load_image(str(a.image_root / image))  # applies EXIF rotation, converts to RGB
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            with torch.inference_mode():
                # CPU noise: the same seed gives the same start on every card
                im = pipe(image=photo, **({"prompt": prompt} | extra), generator=torch.Generator("cpu").manual_seed(a.seed),
                          **(params if a.embeds else spec["params"]), **size).images[0]
            sec = time.time() - t
            if max(hi for _, hi in im.convert("RGB").getextrema()) == 0:
                raise RuntimeError("the output is completely black")
            record = {"key": key, "image": image, "prompt": prompt, "seconds": round(sec, 2),
                      "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                      "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                      "peak_ram_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                      "input_size": photo.size, "output_size": im.size, "gpu": torch.cuda.get_device_name(),
                      "first_edit_after_load": n == 1, "finished": time.strftime("%F %T"),
                      "prompt_encoded_beforehand": bool(a.embeds)}
            im.save(out / f"{key}.tmp", format="PNG")
            with open(out / f"records_{shard}of{n_shards}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            (out / f"{key}.tmp").rename(out / f"{key}.png")  # a .png is always complete and has a record
            print(f"{n}/{len(todo)} {key} {sec:.1f} s, peak {record['peak_vram_reserved_gib']} GiB", flush=True)
        except Exception as e:  # keep going; a rerun retries the failed ones
            failed += 1
            with open(out / f"errors_{shard}of{n_shards}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "image": image, "prompt": prompt, "error": repr(e),
                                    "traceback": traceback.format_exc()}, ensure_ascii=False) + "\n")
            print(f"{n}/{len(todo)} {key} FAILED {e!r}", flush=True)
            if isinstance(e, torch.OutOfMemoryError):  # the offload hooks are unusable afterwards; start afresh
                print("out of GPU memory, stopping; run again to continue", flush=True)
                sys.exit(EXIT_GPU_FULL)
            torch.cuda.empty_cache()
    if failed:
        sys.exit(f"{failed} edits failed, see {out}/errors_{shard}of{n_shards}.jsonl")


if __name__ == "__main__":
    main()
