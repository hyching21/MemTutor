#!/usr/bin/env bash
# Generate steered feedback on the test split for every vector listed in the
# slider manifest, spreading the runs over the given GPUs (one queue per GPU,
# runs inside a queue are sequential). Uses the paper's own inference pipeline
# (src/pipelines/method/inference.py, config_paper) and only swaps the vector.
#
# Usage (from project root):
#   bash src/analysis/steering_direction/run_slider.sh "2 4 5 6 7"
#   bash src/analysis/steering_direction/run_slider.sh "2 4" --dry-run
#   MANIFEST=experiments/steering_direction/slider_dorth/manifest.json bash ... (other variant)
#   ONLY="rand_m0p5 rand_p0p5" bash src/analysis/steering_direction/run_slider.sh "2 4"
#
# GPU ids follow nvidia-smi numbering (CUDA_DEVICE_ORDER=PCI_BUS_ID).
# Outputs: experiments/steering_slider/<name>/ppr10k/InternVL3_5-8B-HF/inference_prompt/dataset.jsonl
# Logs:    experiments/steering_direction/slider/logs/<name>.log
set -o errexit -o nounset -o pipefail

GPUS=(${1:?"pass GPU ids, e.g. \"2 4 5\""})
DRY_RUN=${2:-}
ONLY=${ONLY:-}  # optional space-separated run names; default = every run in the manifest
MANIFEST=${MANIFEST:-experiments/steering_direction/slider/manifest.json}
LOG_DIR=experiments/steering_direction/slider/logs

cd "$(dirname "$0")"
while [ ! -f pyproject.toml ]; do cd ..; done
[ -f "$MANIFEST" ] || { echo "Missing $MANIFEST: run build_slider_vectors.py first" >&2; exit 1; }
mkdir -p "$LOG_DIR"

# refuse GPUs that already hold >1 GB (the model would be offloaded to CPU)
for g in "${GPUS[@]}"; do
    used=$(nvidia-smi --id="$g" --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$used" -gt 1024 ]; then
        echo "GPU $g already uses ${used} MiB; pick free GPUs (nvidia-smi)" >&2
        exit 1
    fi
done

mapfile -t RUNS < <(.venv/bin/python -c "
import json
only = set('$ONLY'.split())
for r in json.load(open('$MANIFEST'))['runs']:
    if r.get('reused'):
        continue
    if not only or r['name'] in only:
        print(r['name'], r['task_name'], r['vector_path'])
")

run_queue() {
    local gpu=$1; shift
    for line in "$@"; do
        read -r name task vec <<<"$line"
        local extra=""
        [ "$DRY_RUN" = "--dry-run" ] && extra="runtime.dry_run=true"
        echo "[GPU $gpu] start $name"
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu \
            bash scripts/schedule_python.sh src/pipelines/method/inference.py \
            --config-name config_paper \
            activation_settings.steering_vector_file="$vec" \
            task_name="$task" \
            runtime.overwrite=true $extra \
            >"$LOG_DIR/$name.log" 2>&1 \
            && echo "[GPU $gpu] done  $name" \
            || echo "[GPU $gpu] FAILED $name (see $LOG_DIR/$name.log)"
    done
}

n=${#GPUS[@]}
for i in "${!GPUS[@]}"; do
    queue=()
    for j in "${!RUNS[@]}"; do
        [ $((j % n)) -eq "$i" ] && queue+=("${RUNS[$j]}")
    done
    [ ${#queue[@]} -gt 0 ] && run_queue "${GPUS[$i]}" "${queue[@]}" &
done
wait
echo "All slider runs finished. Next: bash scripts/schedule_python.sh src/analysis/steering_direction/analyze_slider.py"
