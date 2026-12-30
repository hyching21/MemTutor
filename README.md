# MemTutor: Adaptive Activation Steering for Photo Memorability Coaching

This repository is a copy of [laitifranz/MemCoach](https://github.com/laitifranz/MemCoach) (CVPR 2026) plus our own work.
MemCoach adds one fixed steering vector to InternVL3.5-8B so that it suggests how to make a photo more memorable.
Because every photo gets the same vector, different photos get similar advice: 87% of it is about posing.
We **adapt the steering to each photo**, without training the language model, and test the advice with two image editors.

Our code is in two folders; the authors' code is unchanged:

| Folder | What it covers |
|---|---|
| [`src/analysis/steering_direction/`](src/analysis/steering_direction) | the method, the quality of the advice, the evaluation with FLUX ([README](src/analysis/steering_direction)) |
| [`scripts/edit_models/`](scripts/edit_models) | the comparison of image editors, the evaluation with FireRed ([README](scripts/edit_models/README.md)) |

## Method in short

1. **Find a direction.** At layer 12 we find a direction `u` that separates posing advice from other advice (content, framing, light),
   and remove its overlap with MemCoach's vector.
2. **Steer.** `v = v_MemCoach + beta * |v_MemCoach| * u`. `beta = 0` is MemCoach; `beta < 0` gives less posing advice.
3. **Check and fall back.** Each photo starts at `beta = -0.3`. If the advice breaks a rule (it only describes the photo, removes a person,
   changes the place, or changes the clothes), we try -0.2, then -0.1, then 0. Of 310 photos, 230 / 55 / 23 / 2 use these four strengths.
4. **Edit and evaluate.** An image editor (FLUX.1 Kontext or FireRed-Image-Edit-1.1) carries out the advice, and the result is scored.

| Name on the poster | Folder name | Meaning |
|---|---|---|
| MemCoach | `paper_beta0` | the paper's method (`beta = 0`), our baseline |
| Ours without check | `dorth_fixed_m0p3` | `beta = -0.3` for every photo |
| **Ours** | `dorth_fallback` | check and fall back |
| Empty instruction | `flux_empty` | no advice given to the editor, the lower reference |

## Main results (310 test photos)

IR = share of photos whose predicted memorability rises after the edit. RM = mean relative change.

| Advice from | FLUX IR | FLUX RM | FireRed IR | FireRed RM |
|---|---|---|---|---|
| Empty instruction | 66.5% | +3.82% | 75.2% | +4.91% |
| MemCoach | 77.4% | +6.93% | 84.5% | +8.82% |
| Ours without check | 78.1% | +7.55% | 81.9% | +9.09% |
| **Ours** | **79.0%** | **+8.13%** | **85.2%** | **+9.59%** |
| Teacher (upper reference) | 85.4% | +11.92% | - | - |

| Quality of the advice | MemCoach | Ours without check | Ours | Teacher |
|---|---|---|---|---|
| Posing share | 87% | 54% | 63% | 42% |
| Own photo in the top 10 of 310 (high) | 34.2% | 45.8% | 44.8% | 49.4% |
| Posing share per photo, correlation with the teacher (high) | 0.11 | 0.18 | 0.28 | - |
| Perplexity of the teacher's advice (low) | 4.99 | 4.83 | 4.83 | - |
| Unusable advice, by our rules (low) | 1.3% | 25.8% | 0% by construction | 34.8% |
| Requests carried out by FLUX / FireRed (high) | 55% / 72% | 41% / 59% | 44% / 63% | - |

- **Better advice:** ours fits its own photo more often and is closer to the teacher's.
- **Memorability:** ours has the highest mean IR and RM with both editors. The RM difference to MemCoach is +1.20 [+0.15, +2.26] with FLUX and +0.77 [-0.32, +1.85] with FireRed (95% CI).
- **Editors:** on 60 photos where FLUX had failed, FireRed carries out 65% of the requests, the most of the five editors we tried.
  On all 310 photos it carries out about 18 points more than FLUX. Both editors carry out less of our advice than of MemCoach's.

### Where the poster's numbers come from

| Poster | Script | Result file |
|---|---|---|
| "Stand straight", 69 / 8 photos | count in the suggestions | `experiments/steering_eval/{paper_beta0,dorth_fallback}/dataset.jsonl` |
| What the advice is about; Figure 2; Table 1, FLUX | `all_metrics.py` | `experiments/steering_eval/all_metrics.txt` |
| Figure 1, photos per `beta` | `fallback.py` | `experiments/steering_eval/dorth_fallback/dataset.jsonl`, field `run` |
| Table 1, empty instruction with FLUX | `edit_report.py` | `experiments/steering_eval/report.txt` |
| Table 1, FireRed; Figures 3 and 4 | `scripts/edit_models/steering_report.py` | `experiments/steering_firered/report/` |
| Table 2 | `scripts/edit_models/judge_report.py` | `experiments/editor_selection/judge/summary.md` |

More detail: [method README](src/analysis/steering_direction/README.md) (scripts, result files, how to rerun).


## Folders

| Path | Content |
|---|---|
| `src/analysis/steering_direction/` | **our code**: method and FLUX evaluation (table below) |
| `scripts/edit_models/` | **our code**: image editors and FireRed evaluation ([README](scripts/edit_models/README.md)) |
| `src/pipelines/`, `src/models/`, `src/utils/`, `config/`, the rest of `scripts/`, `web/` | the authors' code |
| `ckpt/memcoach/`, `ckpt/target_predictor/` | the paper's steering vector and memorability predictor |
| `dataset/` | MemBench photos (download, not in git) |
| `experiments/steering_direction/` | direction analysis, steering vectors, suggestion labels (`llm_eval/`) |
| `experiments/steering_slider/<run>/` | suggestions generated with each vector |
| `experiments/steering_eval/` | evaluation with FLUX and quality of the advice; most subfolders have a `report.txt` |
| `experiments/editor_selection/` | six image editors on 60 photos where FLUX had failed |
| `experiments/steering_firered/` | all groups again with FireRed, 310 photos |
| `experiments/ppr10k_data_student/` | suggestions of the model without steering |

## Setup

Python 3.12, Linux, NVIDIA GPU (RTX 3090, RTX 4090). Run everything from the project folder.

```bash
uv sync --frozen
uv pip install matplotlib
```

Photos (needed by everything that opens an image):

```bash
uv run hf download --repo-type dataset laitifranz/MemBench --local-dir dataset/
unzip dataset/images.zip -d dataset/ && mv dataset/images dataset/ppr10k
```

FLUX.1-Kontext-dev and Gemma 3 are gated: accept their terms on Hugging Face, then run `uv run hf auth login`.

## How to run

**Just read the results:** open the files under "Where the poster's numbers come from". Nothing to install.

**Recompute the main tables** (no photos or GPU needed, the inputs are in git):

```bash
bash scripts/schedule_python.sh src/analysis/steering_direction/all_metrics.py
bash scripts/schedule_python.sh src/analysis/steering_direction/fallback.py
bash scripts/schedule_python.sh scripts/edit_models/steering_report.py
bash scripts/schedule_python.sh scripts/edit_models/judge_report.py
```

**Rerun the experiments:** see the [method README](src/analysis/steering_direction/README.md) (advice, FLUX) and the [editor README](scripts/edit_models/README.md) (FireRed).

## Not in git

| What | Size | How to get it |
|---|---|---|
| MemBench photos | 15 GB | download, see Setup |
| FLUX images (`edits/`, `edits_aspect/`) and `compare/` sheets | 2.4 GB | ask the team, or run the FLUX step |
| FireRed images and those of the other editors | - | ask the team, or see `scripts/edit_models/README.md` |
| activations `paired_acts_*.pt` | 1.6 GB | `extract_paired_activations.py` |
| image embeddings `preserve/emb.npz` | 15 MB | `preserve_eval.py` |
| `experiments/target_predictor/`: memorability scores of the original photos, needed by `run_slider.sh` | 13 MB | `generate_target_scores.py`, see above |
| `experiments/steering_repro/`: three reruns of `beta = 0` that check reproducibility, not used by any script | 1 MB | not needed |
| ResMem and aesthetic weights | 500 MB | see Setup |

MemBench is licensed CC BY-NC-ND 4.0, so please do not publish the photos or edited versions of them.

## Credits

Method, data and base code: Laiti et al., *How to Take a Memorable Picture? Empowering Users with Actionable Feedback*, CVPR 2026. Code licence: see [LICENSE](LICENSE).
