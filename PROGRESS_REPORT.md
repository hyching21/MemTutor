# Progress report: input-dependent steering for MemCoach

Status: 2026-12-19. All numbers are on the 310 MemBench test photos unless stated otherwise. Brackets are 95% confidence intervals.

## Summary

- **Goal:** MemCoach adds one fixed steering vector for every photo. We make the steering depend on the photo, without training the language model.
- **What worked:** we can control the kind of advice, choose it per photo better than chance, and get more varied suggestions.
- **Best group: check and fall back** (section 5.4). Highest IR (79.0%) and RM (+8.13%), and it avoids the unusable advice that our rules can detect. Its RM is 1.21 points above the paper [0.14, 2.26], but a second memorability model does not confirm this, so it is only preliminary evidence.
- **Closer to the teacher than the paper's method** (section 5.5). On the paper's own perplexity metric, `dorth_fallback` is significantly better: 4.83 against 4.99 (lower is better).
- **All metrics in one table:** section 5.6. `dorth_fallback` is better than the paper on closeness to the teacher and fit to the photo, unclear on memorability, and worse on how much of the advice FLUX follows (44% against 55%).
- **What did not work:** none of the other groups is significantly better than the paper on memorability (IR / RM).
- **Main problem:** stronger steering also produces advice a photographer cannot use (change the background, remove the person).
- **Extra finding:** the memorability score is not very reliable. Cropping the photo to a square already gives RM +3.9%.

## 1. What we did

1. **Analysed the paper's vector.** Its suggestions are 87% posing advice ("face the camera"); the teacher's are 42%.
2. **Tried to split the photos into groups**, one vector per group. This did not work, but it led us to the next step (section 2).
3. **Found a direction `u`** (posing vs other advice) at layer 12 of InternVL3.5-8B, and added it to the paper's vector:
   `v = v_paper + beta * |v_paper| * u`. `beta = 0` is the paper; `beta < 0` gives less posing advice.
4. **Chose `beta` per photo** with a small ridge regression on the photo's activations.
5. **Edited the photos with FLUX.1-Kontext** following each suggestion, and scored them.
6. **Checked the evaluation itself** with extra metrics and baselines (section 5.3).
7. **Added check and fall back**: if a suggestion is unusable, use a weaker `beta` for that photo (section 5.4).

## 2. From grouping to the direction `u`

**Data.** For each of 1567 photos (1253 train, 314 test) we have a good suggestion (teacher, from MemBench) and the model's own suggestion (student). We run InternVL on both and take the difference of the activations at layer 12:
`d_i = teacher_i - student_i`. The mean over the training photos, `d_mean`, is the same idea as the paper's fixed vector.

### 2.1 First idea: one vector per group of photos

If photos need different advice, perhaps each group of photos should have its own vector. We tried two ways of grouping:

- **By kind of advice** (keyword labels of the teacher's suggestion): 9, 4 or 2 categories. The 4 are posing / semantics / framing / lighting; the 2 are posing / non-posing.
- **By clustering** (k-means on `d_i - d_mean`), tested with 2 to 8 clusters.

| Question | Result | Meaning |
|---|---|---|
| Do photos share one direction? | `d_mean` alone explains 57.8% of `d_i` | mostly yes, but 42% is left over |
| Does the leftover part form clear clusters? | silhouette 0.11-0.14 (1 = clear, 0 = none) | no clear clusters |
| Do the clusters match the kinds of advice? | NMI at most 0.21 (1 = same grouping) | hardly |

Then we tested whether a group vector predicts `d_i` of unseen photos better than `d_mean` does. The score is the share of the leftover part that is explained: 0 = no better than one fixed vector, below 0 = worse.

| Method | If the correct group were known | Group guessed from the photo (real use) |
|---|---|---|
| 9 categories | +0.074 | -0.011 |
| 4 categories | +0.075 | -0.018 |
| 2 categories | +0.055 | -0.001 |
| 2 clusters | +0.070 | -0.014 |
| 4 clusters | +0.161 | -0.051 |
| 8 clusters | +0.236 | -0.097 |
| no groups, continuous prediction (ridge) | - | **+0.102** |

**Conclusion:** groups would help only if we already knew the right one. Guessing the group from the photo makes it worse than the paper's single vector, because a wrong guess applies the wrong vector. Predicting a continuous value works better than choosing a group.

> 中文：一開始想把照片分組，每組用自己的向量。結果各組之間沒有明顯界線，而且從照片猜組別常猜錯，猜錯後比論文的單一向量還差。所以放棄硬分組，改成連續調整。

### 2.2 How we found `u`

1. We looked at what the leftover part `d_i - d_mean` contains (PCA). At one end of the largest component the teacher says "raise, head, hand, tilt" (posing); at the other end "background, change, replace, remove" (changing the scene).
2. So we split the training photos by the teacher's main kind of advice: 532 posing and 721 non-posing.
3. `u` is the difference between the two averages, scaled to length 1:
   `u = normalize( mean d_i of posing photos - mean d_i of non-posing photos )`
4. Check on the test photos: the position along `u` separates posing from non-posing photos with AUC 0.92 (0.5 = chance, 1 = perfect). Layers 8, 12, 16 and 20 give nearly the same result, so we kept layer 12.
5. Check that `u` really controls the output: moving `beta` from -0.5 to +0.5 raises the posing share from 26% to 98%, while a random direction of the same size changes it much less (section 3).

The two groups are used only to find `u`. After that every photo uses the same `u`, and only the strength `beta` changes.

> 中文：把「老師建議以姿勢為主」的 532 張和「其他建議為主」的 721 張各取平均，兩個平均相減就是 `u`。它像一個滑桿：往正的方向推，姿勢建議變多；往負的方向推，背景、物件、光線的建議變多。

### 2.3 `orig`, `dorth` and `torth`

`u` partly points the same way as the paper's vector (cosine 0.36). Subtracting `u` therefore also weakens the paper's vector. `dorth` and `torth` remove this overlap, so the strength of the paper's vector stays the same.

| Name | Activations used to compute `u` | Overlap with the paper's vector |
|---|---|---|
| `orig` | teacher - student | kept |
| `dorth` | teacher - student (`d` = difference) | removed (`orth` = orthogonal) |
| `torth` | teacher only (`t` = teacher) | removed |

**`dorth` vs `torth`:** the only difference is whether the student is subtracted. The student has its own habits, such as vague advice ("make the lighting more dramatic"), and these also end up in `d`. `torth` tests whether leaving the student out gives a cleaner direction.

**Result:** it does not. The two directions are almost the same (cosine 0.97 before removing the overlap), and `torth` breaks more often. At `beta = -0.5`, 74% of the `torth` outputs describe the photo, remove the person or refuse, against 56% for `dorth` and 10% for `orig`. We dropped `torth` and used `dorth` at a smaller strength, -0.3 (5%).

> 中文：`dorth` 用「老師 − 學生」算方向，`torth` 只用老師。兩者都去掉和論文向量重疊的部分，所以論文向量的強度不變。實測兩個方向幾乎相同，但 `torth` 更容易輸出壞掉的建議，所以沒有採用。

## 3. Combinations tried

**Suggestion text only** (18 settings, 314 photos):

| Direction | `beta` values | Result |
|---|---|---|
| none (paper) | 0 | baseline |
| `orig` (`u` as it is) | -1, -0.5, +0.5, +1 | -1 breaks the output; -0.5 usable |
| `dorth` (`u` without its overlap with the paper's vector) | -1, -0.5, -0.3, -0.2, -0.1, +0.5 | breaks between -0.3 and -0.5; -0.3 chosen |
| `torth` (like `dorth`, but `u` from the teacher only) | -1, -0.5, +0.5 | many broken outputs, dropped |
| random direction (control) | -1, -0.5, +0.5, +1 | at 0.5 much weaker than `orig`, so the effect comes from `u` |

**Full evaluation with FLUX images** (8 groups):

| Group | `beta` |
|---|---|
| `paper_beta0` | 0 for every photo (the paper) |
| `orig_fixed_m0p5` | -0.5 for every photo |
| `dorth_fixed_m0p3` | -0.3 for every photo |
| `orig_per_image` | +0.5 or -0.5, chosen per photo |
| `dorth_per_image` | +0.5 or -0.3, chosen per photo |
| `orig_per_image_cont` | -0.5, 0 or +0.5, chosen per photo |
| `dorth_fallback` | -0.3; if the suggestion is unusable, -0.2, then -0.1, then 0 |
| `flux_empty` | no suggestion given to FLUX (lower reference) |

`dorth` -0.1 and -0.2 were never edited with FLUX for all photos, so they have no IR / RM of their own. Only the 78 of these suggestions that `dorth_fallback` uses were edited.

## 4. Metrics

| Metric | Question it answers | From |
|---|---|---|
| IR | how many photos become more memorable | paper |
| RM | by how much on average | paper |
| Perplexity | how likely the steered model finds the teacher's suggestion (low = closer to the teacher) | paper |
| Perplexity of our own suggestions | would the unsteered model write this sentence | added (not the paper's definition, see below) |
| Posing share | is it only posing advice (labelled by Gemma 3; checked by one human, kappa 0.87) | added |
| Unusable advice | does it describe the photo, remove people, change background or clothes (keyword rules) | added |
| Repeated clauses | is the same sentence used for many photos | added |
| Own-photo rank (CLIP) | does the suggestion fit this photo rather than others | added |
| Follow rate | did FLUX do what was asked (InternVL judge; 82% agreement with one human on 57 clauses) | added |
| ResMem | does a second memorability model agree | added |
| DINO similarity | is it still the same photo | added |
| Aesthetic score | does the photo look better | added |
| Crop / empty-instruction baselines | how much gain comes without any advice | added |

**Perplexity: ours is not the paper's.** The paper lets the *steered* model read the *teacher's* suggestion: low means the model has moved closer to the teacher. We let the *unsteered* model read each group's *own* suggestion. The two numbers must not be compared. The paper's version is in section 5.5.

> 中文：論文的 perplexity 是「引導後的模型讀老師的建議」，我們算的是「原始模型讀自己的建議」，兩者不能比較。

## 5. Results

### 5.1 Memorability (higher is better)

| Group | IR | RM | RM difference to paper | RM scored by ResMem |
|---|---|---|---|---|
| `paper_beta0` | 77.4% | +6.93% | - | +4.55% |
| `orig_fixed_m0p5` | 72.9% | +6.96% | +0.03 [-1.37, +1.39] | +3.72% |
| `dorth_fixed_m0p3` | 78.1% | +7.55% | +0.63 [-0.52, +1.71] | +4.45% |
| `orig_per_image` | 75.8% | +6.86% | -0.07 [-1.31, +1.13] | +3.57% |
| `dorth_per_image` | 77.7% | +6.70% | -0.23 [-1.33, +0.89] | +4.49% |
| `orig_per_image_cont` | 74.5% | +7.42% | +0.49 [-0.64, +1.55] | +4.12% |
| `dorth_fallback` | **79.0%** | **+8.13%** | **+1.21 [+0.14, +2.26]** | +4.33% |
| `flux_empty` | 66.5% | +3.82% | -3.11 [-4.07, -2.15] | +1.68% |

**RM scored by ResMem** = the same photos and the same RM formula, but memorability is predicted by a different public model, ResMem, instead of the paper's predictor. It checks whether the result depends on which predictor is used (section 5.3, check 2).

> 中文：圖片和算法都一樣，只是換另一個記憶度模型（ResMem）來打分，用來確認結論不是只在論文的評分模型上成立。

Only the RM of `dorth_fallback` is above the paper with an interval that excludes 0 (details and limits in section 5.4). All other differences of our groups include 0, so they are **not significant**. No IR difference is significant. With ResMem, `orig_per_image` is slightly worse than the paper (-0.98 [-1.99, -0.02]).

### 5.2 Suggestions and images

| Group | Posing share | Unusable advice | Repeated clauses | Perplexity of own suggestion (median) | Own-photo rank | Clauses FLUX followed | DINO similarity | Aesthetic change |
|---|---|---|---|---|---|---|---|---|
| better is | near teacher | low | low | low | high | high | high | high |
| `paper_beta0` | .87 | **1%** | .213 | 7.84 | .804 | **55%** | **.837** | +.128 |
| `orig_fixed_m0p5` | .26 | 61% | .114 | **4.06** | .818 | 29% | .774 | +.116 |
| `dorth_fixed_m0p3` | .54 | 26% | .193 | 4.93 | **.852** | 41% | .790 | **+.148** |
| `orig_per_image` | .57 | 28% | .103 | 5.17 | .791 | 38% | .827 | +.101 |
| `dorth_per_image` | .71 | 12% | .195 | 5.43 | .822 | 49% | .836 | +.110 |
| `orig_per_image_cont` | **.43** | 39% | **.075** | 4.68 | .822 | 33% | .802 | +.117 |
| teacher | .42 | - | .003 | 4.81 | .873 | - | .569 | +.026 |

`dorth_fallback` was measured later (`fallback_metrics.py`). Its other metrics are in 5.6:

| Group | Repeated clauses | Own-photo rank | Own photo in top 10 | DINO similarity | Aesthetic change |
|---|---|---|---|---|---|
| `paper_beta0` | .213 | .803 | 34.2% | .837 | +.128 |
| `dorth_fallback` | .182 | .839 | 44.8% | .818 | +.140 |
| difference | -.031 [-.066, +.004] | **+.036 [+.010, +.062]** | **+10.6 points [4.2, 17.1]** | **-.020 [-.034, -.006]** (worse) | +.012 [-.015, +.038] |

Its advice fits its own photo significantly better than the paper's, and the edits are slightly less similar to the original.

- **Better than the paper:** repeated clauses (the three `orig` groups), own-photo rank (`dorth_fixed_m0p3`, and `dorth_fallback` in the table above).
- **No clear change:** aesthetics.
- **Lower, but not proof of better advice:** perplexity of own suggestion (all groups). Closer to what the unsteered model writes also means less effect of the steering.
- **Worse than the paper:** unusable advice and follow rate (all groups); DINO similarity (the two fixed groups and `orig_per_image_cont`).
- **Choosing `beta` per photo works:** correlation with the teacher's kind of advice is .36 (`orig`) and .39 (`dorth`), against .06 and .09 when the choices are shuffled between photos. It did not turn into higher memorability.

### 5.3 How reliable is the evaluation?

IR and RM depend on three things: the predictor that gives the score, FLUX, which makes the image, and the suggestion. We want to measure only the suggestion, so we checked the other two.

| # | What we did | Result | Meaning |
|---|---|---|---|
| 1 | **No advice at all.** (a) FLUX with an empty instruction; (b) crop the original to a square, no FLUX | RM +3.82% and +3.91% | about half of the paper's +6.93% comes without any advice |
| 2 | **Another memorability model.** Scored all photos again with ResMem | correlation between the two models 0.29 on the originals; they agree on "up or down" for 60% of the edits | the score depends on the model |
| 3 | **Keep the photo's shape.** FLUX normally outputs a square; we repeated 3 groups on 100 photos with the original shape | RM falls: paper 7.36 to 4.84, `orig_per_image` 6.76 to 3.24, empty 4.19 to 0.52 | the square output inflates the score |
| 4 | **Did FLUX follow the advice?** InternVL compared before and after, for 4609 clauses | followed: posing 55%, semantics 28%, lighting 27%, framing 20% | much advice is never tested, above all non-posing advice |
| 5 | **Is that judge right?** (a) showed it unchanged photos; (b) one person judged 60 clauses without seeing its answers | (a) 1% wrongly "followed"; (b) 82% agreement (posing 90%, semantics 75%; 57 valid clauses) | good enough for averages, not for single photos |
| 6 | **Does following the advice help?** Compared edits of the same photo | RM +2.25 points [1.02, 3.63] from nothing followed to all followed | yes, the advice has a real effect |
| 7 | **Is FLUX the reason we do not beat the paper?** Compared only photos where both suggestions were at least partly followed | RM differences -0.68 to +1.21, none significant | FLUX is not the main reason |
| 8 | **Is it still the same photo?** DINO similarity between edit and original | RM +1.17 points [0.61, 1.74] for every 0.1 less similar | the score rewards changing the photo more |
| 9 | **Does it look better?** Aesthetic score (LAION) | paper +0.128, ours +0.101 to +0.148, no significant difference | no gain or loss in looks |

**More on check 1.** The predictor sees the whole photo squeezed into a square. Squeezing alone changes nothing (RM -0.11%), and adding black borders changes nothing either (-0.07%). Only the crop raises the score, probably because the person becomes larger in the frame.

**More on check 2.** With ResMem every group is still better than the empty instruction (+1.9 to +2.9 points, all significant), so giving advice does help. But no group beats the paper there either. The teacher's real photos drop from +20.4% with the paper's predictor to +2.3% with ResMem. A likely reason is that the paper's predictor was also used to choose those photos.

**What we can and cannot say**

- Can say: giving advice is better than giving none; our groups and the paper are about equal. Both hold with two memorability models, with two exceptions: `orig_per_image` is slightly worse than the paper with ResMem, and `dorth_fallback` is slightly better with the paper's predictor only.
- Cannot say: that a small RM difference between groups means better advice, or that the full +7% comes from the advice.

> 中文重點：
> 1. 不給任何建議，只裁成正方形，分數就上升 3.9%，約為論文成績的一半。
> 2. 換一個記憶度模型，兩者的評分只有弱相關（0.29），但結論相同：有建議比沒建議好，而我們沒有任何一組在兩個模型上都顯著超過論文（`orig_per_image` 在 ResMem 下略差；`dorth_fallback` 只在論文的模型下略好）。
> 3. FLUX 常常沒有照做，尤其是非姿勢的建議；但只看有照做的照片，我們仍沒有顯著超過論文。
> 4. 照片改得越多，分數越高，所以高分不一定代表建議比較好。

### 5.4 Check and fall back (`dorth_fallback`)

**Why.** 26% of the `dorth` -0.3 suggestions are unusable, and the share grows with the strength: 1% at -0.1, 11% at -0.2, 26% at -0.3, 72% at -0.5.

**How.** For each photo, start with the `beta = -0.3` suggestion and check it with keyword rules. A suggestion is unusable if it does one of these:

- only describes the photo
- removes a person
- replaces the background, or removes scenery nobody can move (trees, buildings)
- changes or removes clothes, or changes the hairstyle

If so, try -0.2, then -0.1, then 0. So each photo gets the strongest steering that still passes the rules. No training is needed.

| `beta` used | -0.3 | -0.2 | -0.1 | 0 |
|---|---|---|---|---|
| photos | 230 | 55 | 23 | 2 |

This is not the same as going back to the paper: only 2 photos end at `beta = 0`.

**All 310 photos**

| Scored by | Group | IR | RM | RM difference, fall-back minus this group |
|---|---|---|---|---|
| paper's predictor | `paper_beta0` | 77.4% | +6.93% | +1.21 [+0.14, +2.26] |
| | `dorth_fixed_m0p3` | 78.1% | +7.55% | +0.58 [-0.04, +1.28] |
| | `dorth_fallback` | **79.0%** | **+8.13%** | - |
| ResMem | `paper_beta0` | 65.2% | +4.55% | -0.22 [-1.19, +0.71] |
| | `dorth_fixed_m0p3` | 67.7% | +4.45% | -0.11 [-0.85, +0.70] |
| | `dorth_fallback` | 67.1% | +4.33% | - |

**Only the 80 photos whose suggestion was replaced**

| Scored by | RM before (`beta` -0.3) | RM after | Difference |
|---|---|---|---|
| paper's predictor | +6.00% | +8.25% | +2.25 [-0.11, +4.83] |
| ResMem | +4.85% | +4.41% | -0.44 [-3.25, +2.62] |

**Reading**

- Removing unusable advice shows no significant change in memorability, up or down, with either model.
- It is not proof that we beat the paper. The RM difference has p about 0.025, but we compared six groups with the paper; corrected for that it is about 0.15. ResMem shows no difference.
- 0% unusable is true only for our rules, because the same rules do the selecting. After reading the remaining hits of a wider keyword search we found 1 more bad suggestion; other wordings can still be missed.

**Two versions of the rules.** The first version missed about 11 bad suggestions, so we extended the rules by reading the suggestions, not by looking at scores. This changed 15 photos. RM went from +8.04% to +8.13% and the difference to the paper from +1.11 to +1.21, so the result does not depend on this change.

> 中文：每張照片先用 β=−0.3；建議不合理就退到 −0.2、−0.1、0。它的 IR 和 RM 是所有組中最高，RM 比論文高 1.21；但我們比了六組，校正後不顯著，換成 ResMem 評分也沒有差距，所以只能當作初步證據。換掉不合理的建議，分數沒有顯著改變。

### 5.5 Perplexity as the paper defines it

The steered model reads the teacher's suggestion for the same photo. Lower means the model is closer to the teacher.

| Group | Perplexity (mean) | Difference to paper |
|---|---|---|
| no steering | 5.27 | +0.28 [+0.17, +0.40] |
| `paper_beta0` | 4.99 | - |
| `orig_fixed_m0p5` | **4.67** | **-0.33 [-0.40, -0.25]** |
| `dorth_fixed_m0p3` | 4.83 | **-0.16 [-0.21, -0.10]** |
| `dorth_fallback` | 4.83 | **-0.16 [-0.20, -0.11]** |
| `orig_per_image_cont` | 4.76 | **-0.23 [-0.31, -0.14]** |
| `dorth_per_image` | 5.60 | +0.61 [+0.47, +0.77] |
| `orig_per_image` | 5.93 | +0.94 [+0.72, +1.18] |

- **The reproduction is correct:** our `paper_beta0` gives 4.99, the same value as the paper. Without steering we get 5.27; the paper reports 5.49.
- **A negative `beta` brings the model closer to the teacher.** The paper's vector lowers perplexity by 0.28; `dorth_fallback` lowers it by another 0.16.
- **A positive `beta` is clearly worse** (+0.5 for every photo: 8.00 for `orig`, 6.78 for `dorth`). This is why the two groups that choose between +0.5 and a negative value do badly.
- **Limit:** it measures closeness to the teacher's wording and content, not whether the advice can be used. `orig_fixed_m0p5` has the lowest perplexity, but 61% of its suggestions are unusable.

> 中文：照論文的定義重算，β=0 是 4.99，和論文完全相同，代表復現正確。我們的「檢查 + 退回」是 4.83，顯著比論文更接近老師。β 往正方向調則明顯變差。

### 5.6 All metrics in one table

310 photos. Differences are paired with 95% bootstrap intervals. Full output: `experiments/steering_eval/all_metrics.txt` (`all_metrics.py`).

| Metric (better is) | Paper | `dorth` -0.3 | `dorth_fallback` | Teacher | Fall-back minus paper | Verdict for fall-back |
|---|---|---|---|---|---|---|
| IR, % (high) | 77.42 | 78.06 | 79.03 | 99.68 | +1.61 [-2.90, +6.13] | no clear change |
| RM, % (high) | 6.93 | 7.55 | 8.13 | 20.38 | +1.21 [+0.15, +2.26] | better alone, not after correction for 6 methods |
| IR, second predictor ResMem, % (high) | 65.16 | 67.74 | 67.10 | 55.48 | +1.94 [-3.55, +7.74] | no clear change |
| RM, ResMem, % (high) | 4.55 | 4.45 | 4.33 | 2.28 | -0.22 [-1.20, +0.72] | no clear change |
| Perplexity of the teacher's advice (low) | 4.99 | 4.83 | 4.83 | - | -0.16 [-0.21, -0.11] | **better** |
| Posing share, % (near teacher) | 86.70 | 54.09 | 62.92 | 41.83 | -23.86 [-27.17, -20.50] | **closer to teacher** |
| Content share, % (near teacher) | 10.98 | 35.36 | 27.67 | 37.18 | +16.81 [+13.86, +19.77] | **closer to teacher** |
| Framing share, % (near teacher) | 1.95 | 6.67 | 6.62 | 9.36 | +4.63 [+3.01, +6.27] | **closer to teacher** |
| Lighting share, % (near teacher) | 0.37 | 3.88 | 2.79 | 11.63 | +2.42 [+1.50, +3.40] | **closer to teacher** |
| Posing share per photo, correlation with teacher (high) | +0.11 | +0.18 | +0.28 | 1 | +0.17 [+0.03, +0.32] | **better** |
| Unusable advice, % (low) | 1.29 | 25.81 | 0.00 | 34.84 | -1.29 [-2.58, -0.32] | 0 by construction |
| Advice followed by FLUX, % per photo (high) | 56.89 | 40.38 | 44.89 | - | -12.59 [-17.40, -7.74] | **worse** |
| Repeated clauses (low) | 0.213 | 0.193 | 0.182 | .003 | -0.031 [-0.066,+0.004] | no clear change |
| Cross-photo similarity (low) | 0.779 | 0.714 | 0.749 | .848 | -0.030 [-0.047,-0.013] | not a valid measure (teacher is highest) |
| Own-photo rank (high) | 0.803 | 0.852 | 0.839 | .873 | +0.036 [+0.010,+0.062] | **better** |
| Own photo in top 10 (high) | 0.342 | 0.458 | 0.448 | .494 | +0.106 [+0.042,+0.171] | **better** |
| DINO similarity (high) | 0.837 | 0.790 | 0.818 | .569 | -0.020 [-0.034,-0.006] | **slightly worse** |
| CLIP similarity (high) | 0.914 | 0.895 | 0.908 | - | -0.006 [-0.013,+0.001] | no clear change |
| Aesthetic change (high) | 0.128 | 0.148 | 0.140 | +.026 | +0.012 [-0.015,+0.038] | no clear change |
| Words per suggestion | 26.752 | 40.981 | 37.626 | - | +10.874 [+8.558,+13.152] | longer |

How to read the teacher column:

- Advice metrics use the teacher's text. Image metrics (IR, RM, DINO, aesthetics) use the **real target photo**, so they are not comparable with FLUX edits.
- FLUX edits made from the teacher's advice (published by the authors, 309 of these photos) give **IR 85.4%, RM +11.92%**. That is the fair comparison for IR and RM.
- "-" means not measured.

New findings:

- **The teacher breaks our feasibility rules in 35% of photos** (108 of 310: background 73, clothes 38, removing a person 25; a suggestion can break several). It describes the difference to another photo of the scene, so it writes "remove the person on the left" or "change the background". Steering towards the teacher therefore brings unusable advice with it (26% for `dorth` -0.3), which is why the check is needed. "Closer to the teacher" is not the same as "better advice".
- **The teacher writes more per photo** (5.5 clauses, against 3.8 for `dorth_fallback` and 3.3 for the paper), which gives it more chances to break a rule.
- **`dorth_fallback` picks posing advice for more fitting photos:** correlation with the teacher +0.28 against +0.11, difference +0.17 [+0.03, +0.32]. It is still a weak correlation.
- **FLUX follows less of the advice:** pooled over clauses 44% against 55% for the paper and 41% for `dorth` -0.3. Content requests are harder for FLUX than posing requests (5.3).

The labels and follow answers for the 77 photos with new advice were computed on the CPU with the same models. Checks against the earlier GPU answers: 48 of 48 labels and 6 of 6 follow answers agree (the follow check is small).

## 6. Conclusion and next steps

`dorth_fallback` is our best method: highest IR and RM, steering chosen per photo, and none of the unusable advice our rules can detect. It is also significantly closer to the teacher than the paper's method (perplexity 4.83 against 4.99). Its advantage in memorability over the paper is not confirmed by a second model.

Other things we tried on the suggestion text (not edited with FLUX):

- **New prompt** asking only for advice that can be done on the spot. Unusable advice falls from 26% to 11% (`dorth` -0.3) and from 1% to 0% (paper). But it creates a new template: 64% and 53% of the suggestions now ask for a lower camera. The wording needs another version.
- **Rewriting in a photographer's voice**, 30 photos only. Shorter text (37.9 to 23.0 words), but about 9 of 30 `dorth` rewrites had clear problems.

**Limits:** one language model, one editing model, one human annotator; keyword rules can miss cases.

## Sources

`experiments/steering_eval/*/report.txt`, `experiments/steering_eval/report.txt`, `experiments/steering_eval/follow/follow_vs_mem.txt`, `experiments/steering_direction/slider_compare/slider_report.txt`, `experiments/steering_direction/analysis_paired_acts_lowest_L8-12-16-20/report*.txt`, `experiments/steering_direction/layer_check.txt`, `experiments/steering_direction/slider*/manifest.json`, `experiments/steering_direction/llm_eval/`, `experiments/steering_direction/slider/per_image_beta_llm*.txt`. Unusable advice: `experiments/steering_eval/unusable/report.txt`. Perplexity (paper's definition): `experiments/steering_eval/teacher_ppl/report.txt`. Fall-back: `experiments/steering_eval/dorth_fallback/report.txt`, `dorth_fallback/metrics.txt`, `dorth_fallback/labels.json`, `dorth_fallback/follow_*.jsonl`. All metrics: `experiments/steering_eval/all_metrics.txt` and `.csv`; picture sheets in `dorth_fallback/compare/`.
