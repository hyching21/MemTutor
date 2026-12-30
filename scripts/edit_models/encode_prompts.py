"""Encode the prompts of a Qwen-Image-Edit model beforehand, for run_edit.py --embeds.

The pipeline itself is run up to the point where it has encoded the prompt and the negative prompt
(with the photo, as it does in every edit), and the two results are saved as <out>/<key>.pt. The
transformer is not loaded, so the process needs only the text encoder (about 17 GiB on the GPU).

    python encode_prompts.py --model firered-image-edit-1.1 --gpu 4 --jobs jobs.jsonl \
        --image-root photos/ --out embeds/ [--skip-done outputs/x/firered-image-edit-1.1] [--shard 0/2]
"""

import argparse
import os
import sys
import time
from pathlib import Path

from run_edit import MODELS, gpu_processes, read_jobs


class Encoded(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=[m for m, s in MODELS.items() if "gguf" in s])
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--jobs", required=True, nargs="+")
    ap.add_argument("--image-root", default=".", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--skip-done", type=Path, help="folder of finished edits (<key>.png) that need no encoding")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--models-dir", default=os.environ.get("EDIT_MODELS"), type=Path)
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    done = lambda k: (a.out / f"{k}.pt").exists() or (a.skip_done and (a.skip_done / f"{k}.png").exists())
    todo = [j for j in read_jobs(a.jobs)[i::n] if not done(j[0])]
    print(f"{len(todo)} prompts to encode", flush=True)
    if not todo:
        return
    if gpu_processes(a.gpu):
        sys.exit(f"GPU {a.gpu} is in use")
    os.environ["CUDA_DEVICE_ORDER"], os.environ["CUDA_VISIBLE_DEVICES"] = "PCI_BUS_ID", str(a.gpu)

    import diffusers
    import torch
    from diffusers.utils import load_image

    spec, model_dir = MODELS[a.model], a.models_dir / a.model
    pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(
        str(model_dir), transformer=None, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    encode, got = pipe.encode_prompt, []

    def capture(*args, **kw):  # called for the prompt, then for the negative prompt
        got.append(encode(*args, **kw))
        if len(got) == 2:
            raise Encoded
        return got[-1]

    pipe.encode_prompt = capture
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for m, (key, (image, prompt)) in enumerate(todo, 1):
        if done(key):
            continue
        got.clear()
        try:
            with torch.inference_mode():
                pipe(image=load_image(str(a.image_root / image)), prompt=prompt, **spec["params"])
        except Encoded:
            pass
        (pe, pm), (ne, nm) = got
        cpu = lambda t: None if t is None else t.cpu()
        tmp = a.out / f"{key}.pt.{os.getpid()}"
        torch.save({"prompt_embeds": cpu(pe), "prompt_embeds_mask": cpu(pm),
                    "negative_prompt_embeds": cpu(ne), "negative_prompt_embeds_mask": cpu(nm)}, tmp)
        tmp.rename(a.out / f"{key}.pt")
        if m % 50 == 0:
            print(f"{m}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)
    print(f"done: {len(todo)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
