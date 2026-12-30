# Steering groups under FLUX.1-Kontext vs FireRed-Image-Edit-1.1

310 of 310 photos complete for all 8 groups under both editors (FireRed edits scored: 1594 of 1594).

Clause labels: llm_labels.json, and dorth_fallback/labels.json for the suggestions it does not cover (0 splits differ, 0 suggestions unlabelled). 9744 clause judgements used, 4 left out (labelled 'none').

## [1] SigLIP+MLP (paper's predictor): IR / RM, difference to Original MemCoach (paired 95% CI)

**FLUX.1-Kontext**

| group | IR | RM | IR − MemCoach | RM − MemCoach |
|---|---|---|---|---|
| Original MemCoach (paper_beta0) | 77.4% | +6.93% | | |
| orig_fixed_m0p5 | 72.9% | +6.96% | -4.5 [-10.3, +1.3] | +0.03 [-1.36, +1.40] |
| dorth_fixed_m0p3 | 78.1% | +7.55% | +0.6 [-4.2, +5.2] | +0.63 [-0.48, +1.76] |
| orig_per_image | 75.8% | +6.86% | -1.6 [-7.1, +3.9] | -0.07 [-1.30, +1.16] |
| dorth_per_image | 77.7% | +6.70% | +0.3 [-4.8, +5.5] | -0.23 [-1.36, +0.89] |
| orig_per_image_cont | 74.5% | +7.42% | -2.9 [-7.7, +1.9] | +0.49 [-0.67, +1.61] |
| dorth_fallback | 79.0% | +8.13% | +1.6 [-2.9, +6.1] | +1.21 [+0.15, +2.26] |
| empty instruction (flux_empty) | 66.5% | +3.82% | -11.0 [-16.8, -5.5] | -3.11 [-4.10, -2.15] |
| crop baseline (center square, no edit) | 72.3% | +3.91% | -5.2 [-10.6, +0.6] | -3.02 [-4.08, -1.96] |

Edit − crop baseline, RM: paper_beta0 +3.02 [+1.96, +4.08]; dorth_fallback +4.22 [+3.06, +5.36]; flux_empty -0.10 [-0.95, +0.75]

**FireRed (native)**

| group | IR | RM | IR − MemCoach | RM − MemCoach |
|---|---|---|---|---|
| Original MemCoach (paper_beta0) | 84.5% | +8.82% | | |
| orig_fixed_m0p5 | 73.5% | +7.15% | -11.0 [-16.8, -5.2] | -1.68 [-3.17, -0.22] |
| dorth_fixed_m0p3 | 81.9% | +9.09% | -2.6 [-7.7, +2.6] | +0.27 [-0.97, +1.52] |
| orig_per_image | 73.5% | +6.80% | -11.0 [-16.5, -5.2] | -2.02 [-3.32, -0.71] |
| dorth_per_image | 78.7% | +8.26% | -5.8 [-10.6, -1.0] | -0.56 [-1.74, +0.58] |
| orig_per_image_cont | 76.5% | +7.79% | -8.1 [-12.9, -3.2] | -1.03 [-2.29, +0.22] |
| dorth_fallback | 85.2% | +9.59% | +0.6 [-3.9, +5.2] | +0.76 [-0.32, +1.85] |
| empty instruction (flux_empty) | 75.2% | +4.91% | -9.4 [-15.2, -3.5] | -3.91 [-5.14, -2.65] |
| crop baseline (center square, no edit) | 72.3% | +3.91% | -12.3 [-18.1, -6.5] | -4.91 [-6.05, -3.72] |

Edit − crop baseline, RM: paper_beta0 +4.91 [+3.72, +6.05]; dorth_fallback +5.67 [+4.33, +7.04]; flux_empty +1.00 [-0.17, +2.18]

**FireRed (square crop)**

| group | IR | RM | IR − MemCoach | RM − MemCoach |
|---|---|---|---|---|
| Original MemCoach (paper_beta0) | 80.3% | +9.86% | | |
| orig_fixed_m0p5 | 74.5% | +8.62% | -5.8 [-11.0, -0.6] | -1.24 [-2.64, +0.13] |
| dorth_fixed_m0p3 | 83.2% | +10.06% | +2.9 [-2.3, +8.1] | +0.20 [-1.01, +1.37] |
| orig_per_image | 76.8% | +8.05% | -3.5 [-8.7, +1.3] | -1.81 [-3.08, -0.55] |
| dorth_per_image | 81.9% | +9.74% | +1.6 [-2.9, +6.1] | -0.12 [-1.32, +1.05] |
| orig_per_image_cont | 76.8% | +8.79% | -3.5 [-7.7, +0.6] | -1.07 [-2.26, +0.11] |
| dorth_fallback | 86.5% | +10.72% | +6.1 [+1.3, +11.0] | +0.87 [-0.19, +1.94] |
| empty instruction (flux_empty) | 80.0% | +7.10% | -0.3 [-5.2, +4.5] | -2.76 [-4.07, -1.48] |
| crop baseline (center square, no edit) | 72.3% | +3.91% | -8.1 [-13.5, -2.6] | -5.95 [-7.03, -4.84] |

Edit − crop baseline, RM: paper_beta0 +5.95 [+4.84, +7.03]; dorth_fallback +6.81 [+5.57, +8.05]; flux_empty +3.18 [+2.18, +4.18]

## [2] Steering effect (group − Original MemCoach), FireRed vs FLUX

Difference of differences: (group − MemCoach) under FireRed minus the same under FLUX, RM, paired CI.

| group | pred | FLUX: RM − MemCoach | FireRed: RM − MemCoach | FireRed − FLUX |
|---|---|---|---|---|
| orig_fixed_m0p5 | ours | +0.03 [-1.36, +1.40] | -1.68 [-3.17, -0.22] | -1.71 [-3.35, -0.04] |
| dorth_fixed_m0p3 | ours | +0.63 [-0.48, +1.76] | +0.27 [-0.97, +1.52] | -0.35 [-1.80, +1.04] |
| orig_per_image | ours | -0.07 [-1.30, +1.16] | -2.02 [-3.32, -0.71] | -1.95 [-3.55, -0.33] |
| dorth_per_image | ours | -0.23 [-1.36, +0.89] | -0.56 [-1.74, +0.58] | -0.34 [-1.78, +1.09] |
| orig_per_image_cont | ours | +0.49 [-0.67, +1.61] | -1.03 [-2.29, +0.22] | -1.52 [-2.99, -0.04] |
| dorth_fallback | ours | +1.21 [+0.15, +2.26] | +0.76 [-0.32, +1.85] | -0.44 [-1.73, +0.87] |
| flux_empty | ours | -3.11 [-4.10, -2.15] | -3.91 [-5.14, -2.65] | -0.80 [-2.31, +0.76] |

## [3] Ranking of the methods by RM (1 = highest), MemCoach and the 6 steering variants

| method | FLUX.1-Kontext ours | FireRed (native) ours | FireRed (square crop) ours |
|---|---|---|---|
| paper_beta0 | 5 (+6.93) | 3 (+8.82) | 3 (+9.86) |
| orig_fixed_m0p5 | 4 (+6.96) | 6 (+7.15) | 6 (+8.62) |
| dorth_fixed_m0p3 | 2 (+7.55) | 2 (+9.09) | 2 (+10.06) |
| orig_per_image | 6 (+6.86) | 7 (+6.80) | 7 (+8.05) |
| dorth_per_image | 7 (+6.70) | 4 (+8.26) | 4 (+9.74) |
| orig_per_image_cont | 3 (+7.42) | 5 (+7.79) | 5 (+8.79) |
| dorth_fallback | 1 (+8.13) | 1 (+9.59) | 1 (+10.72) |

- ours: FLUX vs FireRed (native): Spearman +0.61, Kendall +0.52 (7 methods)
- ours: FLUX vs FireRed (square crop): Spearman +0.61, Kendall +0.52 (7 methods)

## [4] FireRed native output vs its central square (RM, paired CI)

| group | pred | native | square | square − native |
|---|---|---|---|---|
| paper_beta0 | ours | +8.82% | +9.86% | +1.04 [+0.28, +1.78] |
| orig_fixed_m0p5 | ours | +7.15% | +8.62% | +1.47 [+0.52, +2.44] |
| dorth_fixed_m0p3 | ours | +9.09% | +10.06% | +0.96 [+0.11, +1.76] |
| orig_per_image | ours | +6.80% | +8.05% | +1.25 [+0.33, +2.17] |
| dorth_per_image | ours | +8.26% | +9.74% | +1.48 [+0.65, +2.29] |
| orig_per_image_cont | ours | +7.79% | +8.79% | +1.00 [+0.07, +1.94] |
| dorth_fallback | ours | +9.59% | +10.72% | +1.14 [+0.34, +1.91] |
| flux_empty | ours | +4.91% | +7.10% | +2.18 [+1.33, +3.01] |

## [5] Instruction following and content preservation (InternVL3.5-8B judge)

Clause yes = share of clauses judged A (yes), pooled; complete = every clause of the suggestion yes. People lost = fewer people counted in the edit than in the photo; identity = 'someone missing, replaced or added'; background = 'a different place' (partly different in brackets). DINO / CLIP: cosine similarity to the original; unrecog. = DINO below the teacher's re-shoot of the same scene.

| group | editor | clause yes | partly | complete | people lost | identity | background | DINO | CLIP | unrecog. |
|---|---|---|---|---|---|---|---|---|---|---|
| paper_beta0 | flux | 55% | 17% | 28% | 4% | 6% | 2% (3%) | 0.837 | 0.914 | 12% |
| paper_beta0 | firered | 72% | 14% | 43% | 1% | 10% | 1% (3%) | 0.805 | 0.908 | 13% |
| orig_fixed_m0p5 | flux | 29% | 9% | 3% | 8% | 21% | 21% (9%) | 0.774 | 0.876 | 20% |
| orig_fixed_m0p5 | firered | 50% | 12% | 6% | 10% | 25% | 25% (24%) | 0.707 | 0.849 | 33% |
| dorth_fixed_m0p3 | flux | 41% | 11% | 8% | 3% | 12% | 10% (5%) | 0.790 | 0.895 | 17% |
| dorth_fixed_m0p3 | firered | 59% | 10% | 16% | 3% | 15% | 9% (10%) | 0.757 | 0.881 | 22% |
| orig_per_image | flux | 38% | 11% | 11% | 5% | 12% | 8% (7%) | 0.827 | 0.906 | 12% |
| orig_per_image | firered | 60% | 12% | 25% | 6% | 17% | 11% (14%) | 0.778 | 0.890 | 19% |
| dorth_per_image | flux | 49% | 14% | 15% | 2% | 8% | 4% (5%) | 0.836 | 0.913 | 10% |
| dorth_per_image | firered | 65% | 11% | 28% | 3% | 11% | 5% (5%) | 0.797 | 0.899 | 15% |
| orig_per_image_cont | flux | 33% | 12% | 9% | 6% | 15% | 12% (7%) | 0.802 | 0.894 | 15% |
| orig_per_image_cont | firered | 55% | 12% | 16% | 7% | 21% | 15% (19%) | 0.741 | 0.871 | 26% |
| dorth_fallback | flux | 45% | 13% | 12% | 2% | 7% | 2% (5%) | 0.818 | 0.908 | 13% |
| dorth_fallback | firered | 63% | 9% | 24% | 2% | 12% | 2% (4%) | 0.774 | 0.890 | 19% |
| flux_empty | flux | – | – | – | 1% | 1% | 0% (4%) | 0.912 | 0.949 | 1% |
| flux_empty | firered | – | – | – | 0% | 4% | 23% (20%) | 0.877 | 0.926 | 9% |

Judge control (photo shown as its own edit, 460 clauses, editor-independent, from steering_eval/follow): yes 1.3%.

## [6] Instruction following vs memorability

- ours: per method, change of clause-yes rate (FireRed − FLUX, points) vs change of RM: paper_beta0 +17 pt / +1.89; orig_fixed_m0p5 +22 pt / +0.19; dorth_fixed_m0p3 +18 pt / +1.54; orig_per_image +22 pt / -0.06; dorth_per_image +17 pt / +1.56; orig_per_image_cont +22 pt / +0.38; dorth_fallback +18 pt / +1.45
- ours: same suggestion, FireRed minus FLUX (n=2162 edits, 7 methods): RM change per +100 pt clause-yes rate +3.36 [+0.76, +5.94] (bootstrap over photos, 2,000); corr +0.08
- ours, flux: RM of completely followed edits +8.06% (n=266) vs the rest +7.11% (n=1896)
- ours, firered: RM of completely followed edits +7.73% (n=490) vs the rest +8.38% (n=1672)

