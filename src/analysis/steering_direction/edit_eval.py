"""Edit every test photo with FLUX.1-Kontext following the suggestions of each
comparison group, then score the result with the memorability predictor.

Same model, prompt handling, steps, guidance and seed as
src/pipelines/evaluation/editing/runner.py, but:
  - fits 24 GB cards: with one visible GPU a small part of the FLUX transformer stays in
    CPU memory; with two it is split over both (the cards then take turns, so one process
    per card is faster overall)
  - text is encoded first, then the text encoders are freed
  - an identical (photo, suggestion) pair shared by several groups is edited once
  - finished edits are kept, so an interrupted run continues where it stopped
  - photos are processed one by one for all groups, so a partial run is comparable

  - scores are clamped to [0, 1] like the published ones (the predictor skips this for a
    single image)

Output: experiments/steering_eval/edits/<key>.png and scores_<shard>.jsonl

Usage (from project root; one process per free GPU):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
      bash scripts/schedule_python.sh src/analysis/steering_direction/edit_eval.py --shard=0 --n_shards=4
    --check=8   edit 8 photos with the PAPER's published suggestions and compare with its scores

Aspect-ratio check (the authors' runner always outputs 1024x1024, so FLUX re-frames every photo):
    ... edit_eval.py --aspect --out_name=edits_aspect --n_photos=100 \
        --groups=paper_beta0,orig_per_image,flux_empty --shard=0 --n_shards=4
    --aspect     output in the Kontext resolution closest to the photo's aspect ratio
                 (the same size FLUX already resizes the input photo to)
    --n_photos   a fixed random subset of the photos, saved in <out_name>/photos.json
"""

import gc
import glob
import hashlib
import json
import time

import numpy as np
import torch

from src.utils._runtime_paths import resolve_dataset_image_path, resolve_project_relative_path

MODEL = "black-forest-labs/FLUX.1-Kontext-dev"
GROUPS = ("paper_beta0,orig_fixed_m0p5,dorth_fixed_m0p3,orig_per_image,dorth_per_image,orig_per_image_cont,"
          "flux_empty")  # flux_empty: no suggestion (" "), like the authors' editing_baseline.yaml


def text_of(actions):
    return ", ".join(actions) if isinstance(actions, list) else actions


def job_key(image, text):
    return hashlib.md5(f"{image}\n{text}".encode()).hexdigest()[:16]


def collect_jobs(root, groups):
    """Unique (photo, suggestion) pairs, grouped by photo."""
    jobs = {}
    for g in groups:
        for line in open(root / g / "dataset.jsonl"):
            r = json.loads(line)
            t = text_of(r["actions"])
            jobs.setdefault(job_key(r["source_image_path"], t), (r["source_image_path"], t))
    return sorted(jobs.items(), key=lambda kv: kv[1])


class Editor:
    def __init__(self, texts):
        from diffusers import FluxKontextPipeline, FluxTransformer2DModel

        enc = FluxKontextPipeline.from_pretrained(MODEL, transformer=None, vae=None, torch_dtype=torch.bfloat16).to("cuda:0")
        self.emb = {}
        with torch.no_grad():
            for t in dict.fromkeys(texts):
                e, pooled, _ = enc.encode_prompt(prompt=t, prompt_2=None, device="cuda:0", max_sequence_length=512)
                self.emb[t] = (e.cpu(), pooled.cpu())
        del enc
        gc.collect()
        torch.cuda.empty_cache()
        transformer = FluxTransformer2DModel.from_pretrained(
            MODEL, subfolder="transformer", torch_dtype=torch.bfloat16,
            device_map="auto",
            max_memory={0: "12GiB", 1: "14GiB"} if torch.cuda.device_count() > 1 else {0: "20GiB", "cpu": "40GiB"},
        )
        self.pipe = FluxKontextPipeline.from_pretrained(
            MODEL, transformer=transformer, text_encoder=None, text_encoder_2=None, torch_dtype=torch.bfloat16
        )
        self.pipe.vae.to("cuda:0")
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, image_path, text, aspect=False):
        from diffusers.utils import load_image

        e, pooled = (x.to("cuda:0") for x in self.emb[text])
        image = load_image(str(image_path))
        size = aspect_size(image) if aspect else {}
        return self.pipe(image=image, prompt_embeds=e, pooled_prompt_embeds=pooled, **size,
                         guidance_scale=2.5, num_inference_steps=28, generator=torch.manual_seed(0)).images[0]


def aspect_size(image):
    """The Kontext resolution FLUX resizes this input to (pipeline_flux_kontext.py, _auto_resize)."""
    from diffusers.pipelines.flux.pipeline_flux_kontext import PREFERRED_KONTEXT_RESOLUTIONS

    _, w, h = min((abs(image.width / image.height - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS)
    return {"width": w, "height": h}


def photo_subset(root, out_name, n, seed):
    """A fixed random subset of the evaluation photos, stored so every shard and report uses it."""
    path = root / out_name / "photos.json"
    if not path.exists():
        photos = sorted(json.loads(l)["source_image_path"] for l in open(root / "paper_beta0" / "dataset.jsonl"))
        path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(sorted(np.random.default_rng(seed).choice(photos, n, replace=False).tolist()), open(path, "w"))
    return set(json.load(open(path)))


def score(jobs, out, shard):
    """Score every finished edit that has no score yet; returns {key: score}."""
    from PIL import Image

    from src.models.target_predictor.model_factory import get_model

    scores = {(r := json.loads(l))["key"]: r["score"] for f in glob.glob(str(out / "scores_*.jsonl")) for l in open(f)}
    predictor = get_model({"model": {"provider": "ours", "mlp_checkpoint_path":
                                     "ckpt/target_predictor/memorability/ours/model_weights.pth"}})
    with open(out / f"scores_{shard}.jsonl", "a") as f:
        for key, (img, text) in jobs:
            if key in scores or not (out / f"{key}.png").exists():
                continue
            scores[key] = min(max(float(predictor.predict(Image.open(out / f"{key}.png")).item()), 0.0), 1.0)
            f.write(json.dumps({"key": key, "image": img, "text": text, "score": scores[key]}) + "\n")
    return scores


def main(
    root: str = "experiments/steering_eval",
    groups: str | tuple = GROUPS,
    shard: int = 0,
    n_shards: int = 1,
    check: int = 0,
    count_only: bool = False,
    seed: int = 0,
    out_name: str = "edits",
    n_photos: int = 0,
    aspect: bool = False,
):
    root = resolve_project_relative_path(root)
    jobs = collect_jobs(root, groups.split(",") if isinstance(groups, str) else groups)
    if n_photos:
        subset = photo_subset(root, out_name, n_photos, seed)
        jobs = [j for j in jobs if j[1][0] in subset]
    print(f"{len(jobs)} unique edits for all groups")
    if count_only:
        return
    published = {}
    out = root / ("check" if check else out_name)
    out.mkdir(parents=True, exist_ok=True)
    if check:
        P = [json.loads(l) for l in open(root / "paper_artifact" / "published.jsonl")]
        P = [P[i] for i in np.random.default_rng(seed).choice(len(P), 8, replace=False)[:check]]
        jobs = []
        for r in P:
            img, t = r["entry_input"]["source_image_path"], text_of(r["entry_input"]["actions"])
            jobs.append((job_key(img, t), (img, t)))
            published[job_key(img, t)] = r
    else:
        photos = sorted({img for _, (img, _) in jobs})
        mine = set(photos[shard::n_shards])
        jobs = [j for j in jobs if j[1][0] in mine]
    all_jobs, jobs = jobs, [j for j in jobs if not (out / f"{j[0]}.png").exists()]
    print(f"shard {shard}/{n_shards}: {len(jobs)} edits to do", flush=True)
    if not jobs:
        score(all_jobs, out, shard)
        return

    edit = Editor([t for _, (_, t) in jobs])
    t0 = time.time()
    for i, (key, (img, text)) in enumerate(jobs, 1):
        im = edit(resolve_dataset_image_path("ppr10k", img), text, aspect)
        im.save(out / f"{key}.tmp", format="PNG")
        (out / f"{key}.tmp").rename(out / f"{key}.png")  # a .png is always complete
        if check or i % 10 == 0:
            print(f"{i}/{len(jobs)}  {(time.time() - t0) / i:.1f} s per edit", flush=True)
    for d in range(torch.cuda.device_count()):
        print(f"GPU {d} peak {torch.cuda.max_memory_allocated(d) / 2**30:.1f} GiB", flush=True)
    del edit
    gc.collect()
    torch.cuda.empty_cache()
    scores = score(all_jobs, out, shard)
    if check:
        print(f"{'photo':16s} {'source':>7s} {'paper':>7s} {'ours':>7s}")
        diff = []
        for k, r in published.items():
            e = r["entry_input"]
            diff.append(abs(scores[k] - r["target_score"]))
            print(f"{e['source_image_path']:16s} {e['source_score']:7.3f} {r['target_score']:7.3f} {scores[k]:7.3f}")
        print(f"mean |ours - paper| {np.mean(diff):.4f}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
