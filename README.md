# MemTutor: Adaptive Activation Steering for Photo Memorability Coaching

This repository is a copy of [laitifranz/MemCoach](https://github.com/laitifranz/MemCoach) (CVPR 2026) plus our own work.
MemCoach adds one fixed steering vector to InternVL3.5-8B so that it suggests how to make a photo more memorable.
Because every photo gets the same vector, different photos get similar advice: 87% of it is about posing.
We **adapt the steering to each photo**, without training the language model, and test the advice with two image editors.

Our code is in two folders; the authors' code is unchanged:

| Folder | What it covers |
|---|---|
| [`src/analysis/steering_direction/`](src/analysis/steering_direction) | the method, the quality of the advice, the evaluation with FLUX |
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
- **Memorability:** ours has the highest mean IR and RM with both editors. The RM difference to MemCoach is +1.21 [+0.15, +2.26] with FLUX
  and +0.76 [-0.32, +1.85] with FireRed (95% CI). The second predictor, ResMem, does not confirm it.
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

### Other settings we tried

Before check-and-fall-back we compared these groups with FLUX. None of them has a significantly higher RM than MemCoach.
`orig` uses `u` as it is; `dorth` removes the part of `u` that overlaps with MemCoach's vector.
The "per image" groups choose `beta` with a small ridge regression on the photo's activations.

| Group | `beta` | IR | RM | RM with ResMem | Posing share | Repeated clauses |
|---|---|---|---|---|---|---|
| `paper_beta0` | 0 (MemCoach) | 77.4% | +6.93% | +4.55% | .87 | .213 |
| `orig_fixed_m0p5` | -0.5 | 72.9% | +6.96% | +3.72% | .26 | .114 |
| `dorth_fixed_m0p3` | -0.3 | 78.1% | +7.55% | +4.45% | .54 | .193 |
| `orig_per_image` | +0.5 or -0.5 per photo | 75.8% | +6.86% | +3.57% | .57 | .103 |
| `dorth_per_image` | +0.5 or -0.3 per photo | 77.7% | +6.70% | +4.49% | .71 | .195 |
| `orig_per_image_cont` | -0.5, 0 or +0.5 per photo | 74.5% | +7.42% | +4.12% | .43 | .075 |
| `flux_empty` | no advice | 66.5% | +3.82% | +1.68% | - | - |

About the evaluation itself:

- Only cropping the original to a square, without FLUX, already gives RM +3.91%.
- FLUX carries out about 55% of posing clauses but only 28% of semantic ones (judged by InternVL; 82% agreement with one human on 57 clauses).
- The two memorability predictors agree only weakly (r = 0.29 on the original photos).

More detail: [PROGRESS_REPORT.md](PROGRESS_REPORT.md).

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

Inside `experiments/steering_direction/` (finding the direction and building the vectors):

| Path | Content |
|---|---|
| `analysis_paired_acts_.../` | is the teacher-student difference one direction or several: `report.txt`; `_paper2` / `_paper4` = the same analysis with 2 / 4 suggestion categories; `overview.png` and per-photo tables in the subfolders |
| `layer_check.txt`, `.json` | comparison of layers 8, 12, 16, 20 |
| `slider/` | the `orig` direction: `axis.pt` (the direction `u`), `vectors/` (one steering vector per `beta`, plus random controls), `manifest.json` (list of runs) |
| `slider_dorth/`, `slider_torth/` | the same for the `dorth` and `torth` directions |
| `slider/slider_report.txt`, `slider.png`, `slider_examples.txt` | effect of `beta` on the kind of advice, with examples |
| `slider/per_image_beta*.txt` | offline test of choosing `beta` per photo; `_llm` = Gemma labels (the version we report), `_dorth` = `dorth` direction, `_no-1...` = without the listed `beta` values |
| `slider_compare/` | `orig`, `dorth`, `torth` and random directions in one table |
| `llm_eval/` | `items.json` (suggestions to label), `llm_labels.json` (Gemma labels), `llm_report.txt` (summary), `human_*` and `agreement.txt` (human check) |
| `paired_acts_*.pt` | activations (**not in git**) |

Inside `experiments/steering_slider/` (generated suggestions, one folder per vector). The name is `<direction>_<beta>`, where `m` = minus, `p` = plus and `0p5` = 0.5, so `beta_m0p5` is the `orig` direction with `beta = -0.5`:

| Folder | Direction |
|---|---|
| `beta_0` | none, the paper's vector |
| `beta_*` | `orig` |
| `dorth_*` | `dorth`: `orig` without the part that overlaps with the paper's vector |
| `torth_*` | like `dorth`, but computed from the teacher activations only (tried, not used in the final groups) |
| `rand_*` | random direction of the same size, as a control |

In each one, `ppr10k/InternVL3_5-8B-HF/inference_prompt/dataset.jsonl` has one suggestion per photo (field `actions`) and `metadata.json` has the settings.

Inside `experiments/steering_eval/`:

| Path | Content |
|---|---|
| `all_metrics.txt`, `.csv` | **every metric for MemCoach, ours without check, ours and the teacher** |
| `dorth_fallback/` | **our method**: `dataset.jsonl` (advice and the `beta` run it comes from), `report.txt` (IR / RM), `metrics.txt`, labels and follow answers |
| `unusable/` | share of advice that breaks each rule |
| `report.txt` | IR / RM of the other groups |
| `index.csv` | which edited image belongs to which photo, group and suggestion |
| `<group>/dataset.jsonl` | the suggestions of each group |
| `edits/`, `edits_aspect/` | FLUX images (**images not in git**), scores; `edits_aspect` keeps the photo's aspect ratio (100 photos) |
| `compare/` | original next to all edits, one sheet per photo (**not in git**) |
| `perplexity/`, `template/` | perplexity of our own suggestions under the unsteered model (not the paper's definition); repeated suggestions |
| `teacher_ppl/` | perplexity as the paper defines it: the teacher's suggestion under the steered model |
| `follow/` | did FLUX follow the suggestion, and the human check (`audit/`) |
| `crop_baseline/`, `resmem/`, `preserve/`, `aesthetic/` | crop only; second predictor; similarity to the original; aesthetics |

## Scripts

In `src/analysis/steering_direction/`, in order of use. Each file starts with a description and its usage.
The scripts for the image editors are listed in [`scripts/edit_models/README.md`](scripts/edit_models/README.md).

| Script | What it does | GPU |
|---|---|---|
| `extract_paired_activations.py` | activations for teacher and student suggestions on the same photo | yes |
| `analyze_directions.py`, `interpret_residuals.py`, `layer_check.py` | is there more than one direction, what does it mean, which layer | no |
| `build_slider_vectors.py` | builds the steering vectors for each `beta` | no |
| `run_slider.sh` | generates suggestions with each vector | yes |
| `analyze_slider.py` | did `beta` change the kind of advice | no |
| `llm_label.py`, `llm_report.py`, `llm_agreement.py` | label the suggestions with Gemma 3, summary, human check | first one |
| `per_image_beta.py` | offline test of choosing `beta` per photo | no |
| `assemble_groups.py` | writes the `dataset.jsonl` of the groups | no |
| `unusable_advice.py` | the rules of the check; share of unusable advice | no |
| `fallback.py` | **check and fall back**: `--build` picks the advice of each photo; without it, IR / RM | no |
| `run_edit_eval.sh`, `edit_eval.py` | edits the photos with FLUX and scores them | yes |
| `edit_report.py`, `edit_index.py` | IR / RM table; `index.csv` and `compare/` sheets | no |
| `ppl_eval.py`, `template_eval.py` | perplexity of our own suggestions; repeated suggestions | first one |
| `teacher_ppl.py` | perplexity as the paper defines it | yes |
| `follow_eval.py`, `follow_vs_mem.py` | did FLUX follow the suggestion; effect on memorability | first one |
| `follow_audit_make.py`, `follow_audit_agreement.py` | sheets for the human check; agreement | no |
| `crop_baseline.py`, `resmem_eval.py`, `preserve_eval.py` | extra evaluations (run `preserve_eval.py` before `aesthetic_eval.py`) | yes |
| `aesthetic_eval.py`, `category_vs_memorability.py` | aesthetics; kind of advice vs memorability | no |
| `fallback_labels.py`, `fallback_metrics.py`, `fallback_compare.py` | topic labels and follow rate, text and image metrics, comparison sheets for `dorth_fallback` | no (slow on CPU) |
| `all_metrics.py` | the table with every metric | no |
| `infer_new_prompt.py`, `rewrite_photographer.py` | two side tests on the wording of the advice, not used in the results | yes |
| `hf_cache.py`, `git_add_project.sh` | helper for the model cache; stages the files for GitHub | no |

## Setup

Python 3.12, Linux, NVIDIA GPU (we used 24 GB cards). Run everything from the project folder.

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

Only for `aesthetic_eval.py`:

```bash
mkdir -p ckpt/aesthetic && curl -L -o "ckpt/aesthetic/sac+logos+ava1-l14-linearMSE.pth" "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth"
```

Only for `resmem_eval.py` (about 490 MB):

```bash
mkdir -p ckpt/resmem && curl -L -o resmem.zip "https://files.pythonhosted.org/packages/03/2d/4f163c5ff98d1557191ff3d09d2ca843f7b9a75d8939a7cbb14670d2a4ac/resmem-1.1.6-py3-none-any.whl" && unzip resmem.zip "resmem/*" -d ckpt/resmem && rm resmem.zip
```

## How to run

**Just read the results:** open the files under "Where the poster's numbers come from". Nothing to install.

**Recompute tables without photos or GPU** (the inputs are in git):

```bash
bash scripts/schedule_python.sh src/analysis/steering_direction/all_metrics.py
bash scripts/schedule_python.sh src/analysis/steering_direction/fallback.py
bash scripts/schedule_python.sh scripts/edit_models/steering_report.py
bash scripts/schedule_python.sh scripts/edit_models/judge_report.py
bash scripts/schedule_python.sh src/analysis/steering_direction/follow_vs_mem.py
bash scripts/schedule_python.sh src/analysis/steering_direction/follow_audit_agreement.py
bash scripts/schedule_python.sh src/analysis/steering_direction/category_vs_memorability.py
bash scripts/schedule_python.sh src/analysis/steering_direction/llm_report.py
```

**Make the FLUX images again** (GPU ids as in `nvidia-smi`; each card needs about 22 GB free). It can be stopped and started again.

```bash
bash src/analysis/steering_direction/run_edit_eval.sh "0 1"
bash scripts/schedule_python.sh src/analysis/steering_direction/edit_report.py
bash scripts/schedule_python.sh src/analysis/steering_direction/edit_index.py
```

**Edit with FireRed instead** (separate environment, about 5 minutes per edit): see [`scripts/edit_models/README.md`](scripts/edit_models/README.md).

**From the beginning** (activations -> vectors -> photo scores -> suggestions -> labels -> groups):

```bash
bash scripts/schedule_python.sh src/analysis/steering_direction/extract_paired_activations.py --layers 8,12,16,20
bash scripts/schedule_python.sh src/analysis/steering_direction/build_slider_vectors.py
bash scripts/schedule_python.sh src/analysis/steering_direction/build_slider_vectors.py --orthogonalize=True --prefix=dorth --betas="-0.3,-0.2,-0.1,0,0.5" --random_betas="" --reuse_baseline=steering_slider/beta_0 --out_dir=experiments/steering_direction/slider_dorth
bash scripts/schedule_python.sh src/pipelines/membench_gen/generate_target_scores.py --mlp_checkpoint_path "ckpt/target_predictor/memorability/ours/model_weights.pth"
bash src/analysis/steering_direction/run_slider.sh "0 1"
MANIFEST=experiments/steering_direction/slider_dorth/manifest.json bash src/analysis/steering_direction/run_slider.sh "0 1"
bash scripts/schedule_python.sh src/analysis/steering_direction/llm_label.py
bash scripts/schedule_python.sh src/analysis/steering_direction/assemble_groups.py
bash scripts/schedule_python.sh src/analysis/steering_direction/fallback.py --build
```

Then edit the advice of our method and rebuild its tables (needs `preserve/emb.npz` and the ResMem weights):

```bash
EXTRA_ARGS="--groups=dorth_fallback" bash src/analysis/steering_direction/run_edit_eval.sh "0 1"
bash scripts/schedule_python.sh src/analysis/steering_direction/fallback.py
bash scripts/schedule_python.sh src/analysis/steering_direction/fallback_labels.py --step=label
bash scripts/schedule_python.sh src/analysis/steering_direction/fallback_labels.py --step=judge
bash scripts/schedule_python.sh src/analysis/steering_direction/fallback_metrics.py
bash scripts/schedule_python.sh src/analysis/steering_direction/all_metrics.py
```

These commands overwrite the results that are in git. `flux_empty/dataset.jsonl` is not made by `assemble_groups.py`; keep the one in git.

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
