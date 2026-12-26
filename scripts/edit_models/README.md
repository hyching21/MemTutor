# Image editors: choosing a replacement for FLUX, and all steering groups with it

MemCoach's advice is tested by letting an image editor carry it out. FLUX.1 Kontext often does not, so we compared
five open-weight editors on 60 photos, chose FireRed-Image-Edit-1.1, and edited all 310 test photos again with it.
Nothing here changes MemCoach or its evaluation code; the judge and both predictors are called as they are in `src/`.

## Where the poster's numbers come from

| Poster | Script | Result (in git) |
|---|---|---|
| Table 1, FLUX columns | `src/analysis/steering_direction/all_metrics.py` | `experiments/steering_eval/all_metrics.txt` |
| Table 1, FireRed columns | `steering_report.py` | `experiments/steering_firered/report/summary.md`, section 1 |
| Table 2 | `judge_report.py` | `experiments/editor_selection/judge/summary.md` |
| Figure 3, 141 / 30 of 310 photos | `steering_report.py` | `experiments/steering_firered/report/per_case.csv`, group `paper_beta0` |
| Figure 4 | `steering_report.py` | `experiments/steering_firered/report/summary.md`, section 5 |

Names on the poster: MemCoach = `paper_beta0`, Ours without check = `dorth_fixed_m0p3`, Ours = `dorth_fallback`,
Empty instruction = `flux_empty`.

For Ours with FLUX, section 5 gives 45% of the requests carried out and `all_metrics.txt` 44%: the exact value is 44.57%
here, where two clauses in which the model refused to give advice are left out, and 44.49% with them.

**Read with Table 1:** against MemCoach, the higher RM of Ours is significant only with FLUX and the paper's predictor
(+1.21 [+0.15, +2.26]); with FireRed it is +0.76 [-0.32, +1.85], and IR does not differ clearly with either editor.
The second predictor, ResMem, does not confirm the gain (same `summary.md`).

## Recompute the tables (no photos, no GPU)

    python scripts/edit_models/steering_report.py     # about a minute
    python scripts/edit_models/judge_report.py

Both read only files that are in git.

## Files

| Script | What it does | GPU |
|---|---|---|
| `setup_env.sh`, `env.sh`, `requirements.txt`, `download_weights.py` | separate environment, pinned weights | no |
| `run_edit.py` | edits photos with one model | yes |
| `run_all.py` | runs `run_edit.py` on several GPUs and watches the RAM | yes |
| `compare.py` | photo and every model's edit side by side | no |
| `judge_edits.py`, `judge_report.py` | InternVL3.5-8B judges the 60 cases; Table 2 | first one |
| `encode_prompts.py` | encodes the prompts beforehand, saves RAM | yes |
| `steering_firered.sh` | all steps for the 310 photos, in order | yes |
| `steering_eval.py` | square crops, judge, DINO / CLIP similarity | yes |
| `score_mem.py` | memorability with the paper's predictor and ResMem | yes |
| `steering_report.py` | Table 1 (FireRed), Figures 3 and 4 | no |

`experiments/editor_selection/` holds the 60 cases (`input/`), judgements (`judge/`) and
the settings and times of each model. `experiments/steering_firered/` holds scores, judgements, similarities and the
report of the 310 photos. The edited images are not in git (MemBench is CC BY-NC-ND 4.0): ask the team or run the steps.

| `--model` | Weights | Official settings used | Peak VRAM | Seconds per edit |
|---|---|---|---:|---:|
| `qwen-image-edit-2511` | GGUF Q6_K (unsloth), encoder bf16 | 40 steps, CFG 4.0 | 19.4 GiB | 340–356 |
| `firered-image-edit-1.1` | GGUF Q6_K (vantagewithai), encoder bf16 | 40 steps, CFG 4.0 | 18.6 GiB | 340–378 |
| `qwen-image-2.1` | bf16 | 40 steps, no CFG | 20.2 GiB | 86–96 |
| `longcat-image-edit` | bf16 | 50 steps, CFG 4.5 | 18.0 GiB | 193–251 |
| `flux2-klein-9b` | bf16 (gated, needs an HF login) | 4 steps, guidance 1.0 | 19.3 GiB | 40 |

Measured on one RTX 3090 (24 GB) with two edits of one 1024x704 test photo; this is a function test, not a quality comparison.
`flux2-klein-4b` is not a candidate. It is the ungated sibling, used to test the klein code path (9.1 GiB, 19–25 s).

## Setup

    export EDIT_DATA=/path/with/200GB
    bash scripts/edit_models/setup_env.sh
    source scripts/edit_models/env.sh
    python scripts/edit_models/download_weights.py

FLUX.2-klein-9B is gated: accept its licence on Hugging Face and run `hf auth login` first. Photos go to
`dataset/ppr10k`, ResMem to `ckpt/resmem`; both are explained in the main README.

## Run

**All 310 photos with FireRed**, from edits to tables (about 5 minutes per edit, 1594 edits):

    bash scripts/edit_models/steering_firered.sh "0 1 2 3"

**The 60 cases:**

    R=experiments/editor_selection
    python scripts/edit_models/run_all.py --gpus 0 1 2 --jobs $R/input/jobs.jsonl --image-root dataset/ppr10k --out $R
    python scripts/edit_models/judge_edits.py --gpu 0 --data $R/input --edits $R --out $R/judge
    python scripts/edit_models/judge_report.py

The judge also needs the photos in `$R/input/photos` and the FLUX edits in `$R/input/flux_original` (`<edit_key>.png`).

**Any photos with one model:**

    python scripts/edit_models/run_edit.py --model qwen-image-2.1 --gpu 0 --jobs jobs.jsonl --image-root photos/ --out outputs/test

- `--jobs` takes the repo's `dataset.jsonl` files as they are (`source_image_path`, `actions`), or lines of
  `{"image": ..., "prompt": ...}`. Output names match `edit_eval.py`, so original FLUX edits line up by file name.
- Rerun the same command to continue. `--shard 0/2` and `--shard 1/2` split a run over two GPUs; do not change
  the number of shards while a run is active.
- `run.json` holds model revision, settings and package versions; `records_*.jsonl` holds time, peak VRAM and RAM
  per edit; `errors_*.jsonl` holds failures, which a rerun tries again.
- The script stops if the GPU is in use or if the output folder was made with other settings.
- Output is about 1 megapixel in the photo's aspect ratio. The original FLUX runs were 1024x1024;
  `--size 1024x1024` does the same for every model except LongCat, whose pipeline has no such option.
- Host RAM: each process needs roughly 30-40 GB. The script refuses to start with less than 60 GiB available.
  It checks only at the start, so start parallel runs a few minutes apart and check `free -h` in between.
