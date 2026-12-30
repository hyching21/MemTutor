# Method, advice quality and FLUX evaluation

Details for the [main README](../../../README.md): other settings, scripts, result files and how to rerun. All paths are from the project root.

Contents: [Scripts](#scripts) · [How to rerun](#how-to-rerun) · [Result files](#result-files) · [Other settings we tried](#other-settings-we-tried)

## Scripts

In this folder, in order of use. Each file starts with a description and its usage.
The scripts for the image editors are listed in [`scripts/edit_models/README.md`](scripts/edit_models/README.md).

| Script | What it does | 
|---|---|
| `extract_paired_activations.py` | activations for teacher and student suggestions on the same photo |
| `analyze_directions.py`, `interpret_residuals.py`, `layer_check.py` | is there more than one direction, what does it mean, which layer |
| `build_slider_vectors.py` | builds the steering vectors for each `beta` |
| `run_slider.sh` | generates suggestions with each vector |
| `analyze_slider.py` | did `beta` change the kind of advice |
| `llm_label.py`, `llm_report.py`, `llm_agreement.py` | label the suggestions with Gemma 3, summary, human check |
| `per_image_beta.py` | offline test of choosing `beta` per photo |
| `assemble_groups.py` | writes the `dataset.jsonl` of the groups |
| `unusable_advice.py` | the rules of the check; share of unusable advice |
| `fallback.py` | **check and fall back**: `--build` picks the advice of each photo; without it, IR / RM |
| `run_edit_eval.sh`, `edit_eval.py` | edits the photos with FLUX and scores them |
| `edit_report.py`, `edit_index.py` | IR / RM table; `index.csv` and `compare/` sheets |
| `ppl_eval.py`, `template_eval.py` | perplexity of our own suggestions; repeated suggestions |
| `teacher_ppl.py` | perplexity as the paper defines it |
| `follow_eval.py`, `follow_vs_mem.py` | did FLUX follow the suggestion; effect on memorability |
| `follow_audit_make.py`, `follow_audit_agreement.py` | sheets for the human check; agreement |
| `crop_baseline.py`, `resmem_eval.py`, `preserve_eval.py` | extra evaluations (run `preserve_eval.py` before `aesthetic_eval.py`) |
| `aesthetic_eval.py`, `category_vs_memorability.py` | aesthetics; kind of advice vs memorability |
| `fallback_labels.py`, `fallback_metrics.py`, `fallback_compare.py` | topic labels and follow rate, text and image metrics, comparison sheets for `dorth_fallback` |
| `all_metrics.py` | the table with every metric | no |
| `infer_new_prompt.py`, `rewrite_photographer.py` | two side tests on the wording of the advice, not used in the results |
| `hf_cache.py`, `git_add_project.sh` | helper for the model cache; stages the files for GitHub |

## How to rerun

First follow the setup in the [main README](../../../README.md#setup).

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

### Extra downloads

Only for `aesthetic_eval.py`:

```bash
mkdir -p ckpt/aesthetic && curl -L -o "ckpt/aesthetic/sac+logos+ava1-l14-linearMSE.pth" "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth"
```

Only for `resmem_eval.py` (about 490 MB):

```bash
mkdir -p ckpt/resmem && curl -L -o resmem.zip "https://files.pythonhosted.org/packages/03/2d/4f163c5ff98d1557191ff3d09d2ca843f7b9a75d8939a7cbb14670d2a4ac/resmem-1.1.6-py3-none-any.whl" && unzip resmem.zip "resmem/*" -d ckpt/resmem && rm resmem.zip
```

## Result files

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

## Other settings we tried

Before check-and-fall-back we compared these groups with FLUX. None of them has a significantly higher RM than MemCoach.
`orig` uses `u` as it is; `dorth` removes the part of `u` that overlaps with MemCoach's vector.
The "per image" groups choose `beta` with a small ridge regression on the photo's activations.

| Group | `beta` | IR | RM | Posing share | Repeated clauses |
|---|---|---|---|---|---|
| `paper_beta0` | 0 (MemCoach) | 77.4% | +6.93% | .87 | .213 |
| `orig_fixed_m0p5` | -0.5 | 72.9% | +6.96% | .26 | .114 |
| `dorth_fixed_m0p3` | -0.3 | 78.1% | +7.55% | .54 | .193 |
| `orig_per_image` | +0.5 or -0.5 per photo | 75.8% | +6.86% | .57 | .103 |
| `dorth_per_image` | +0.5 or -0.3 per photo | 77.7% | +6.70% | .71 | .195 |
| `orig_per_image_cont` | -0.5, 0 or +0.5 per photo | 74.5% | +7.42% | .43 | .075 |
| `flux_empty` | no advice | 66.5% | +3.82% | - | - |

About the evaluation itself:

- Only cropping the original to a square, without FLUX, already gives RM +3.91%.
- FLUX carries out about 55% of posing clauses but only 28% of semantic ones (judged by InternVL; 82% agreement with one human on 57 clauses).