#!/usr/bin/env bash
# FireRed-Image-Edit-1.1 over the 8 steering groups (310 photos each, 1594 unique edits), then scores and tables.
#
#   source scripts/edit_models/env.sh
#   bash scripts/edit_models/steering_firered.sh "0 1"      # GPU ids; idle 24 GB cards
#
# Every step skips what is finished, so the same command continues a stopped run. To stop: touch
# experiments/steering_firered/STOP (editing) or Ctrl-C. Prompts are encoded first, so that an editing process
# needs about 2 GiB of host RAM instead of 35; checked to give a bit-identical image.
set -euo pipefail
cd "$(dirname "$0")/../.."
read -ra GPUS <<< "$1"
S=scripts/edit_models OUT=${STEERING_FIRERED_ROOT:-experiments/steering_firered} M=firered-image-edit-1.1
JOBS=$(ls experiments/steering_eval/{paper_beta0,orig_fixed_m0p5,dorth_fixed_m0p3,orig_per_image,dorth_per_image,orig_per_image_cont,dorth_fallback,flux_empty}/dataset.jsonl | xargs)

python -u $S/encode_prompts.py --model $M --gpu "${GPUS[0]}" --jobs $JOBS --image-root dataset/ppr10k \
  --out "$OUT/embeds" --skip-done "$OUT/$M"
python -u $S/run_all.py --gpus "${GPUS[@]}" --max-parallel ${#GPUS[@]} --idle 60 --stagger 60 --jobs "$JOBS" \
  --tasks $M/16 --image-root dataset/ppr10k --out "$OUT" --edit-args="--embeds $OUT/embeds"

python -u $S/steering_eval.py prepare
CUDA_VISIBLE_DEVICES=${GPUS[0]} python -u $S/score_mem.py --round "$OUT" --items "$OUT/items_firered.jsonl"
python -u $S/steering_eval.py embed --gpu "${GPUS[0]}"
pids=()
for g in "${GPUS[@]}"; do python -u $S/steering_eval.py judge --gpu "$g" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
python $S/steering_report.py
