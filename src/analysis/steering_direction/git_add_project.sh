#!/usr/bin/env bash
# Stage everything teammates need for GitHub (nothing is committed or pushed).
# experiments/ is git-ignored, so the small result files are added by name with -f.
# Left out on purpose: photos and edited images, model weights, activations, logs.
#
# Usage (from anywhere): bash src/analysis/steering_direction/git_add_project.sh
set -o errexit -o nounset -o pipefail
cd "$(dirname "$0")"
while [ ! -f pyproject.toml ]; do cd ..; done

git add .gitignore README.md README_PROJECT.md src/analysis/steering_direction

find experiments/steering_direction experiments/steering_slider experiments/steering_eval \
     experiments/ppr10k_data_student -type f -size -5000k \
     \( -name '*.txt' -o -name '*.csv' -o -name '*.json' -o -name '*.jsonl' \
        -o -path '*/vectors/*.pt' -o -name 'axis.pt' \
        -o -path 'experiments/steering_direction/*.png' \) \
     ! -path '*/logs*/*' ! -path '*/check/*' ! -path '*/pilot*' ! -name '*_old_validity.json' \
     -print0 | xargs -0 git add -f

big=$(git diff --cached --name-only --diff-filter=AM -z | xargs -0 -I{} find {} -size +50M)
[ -z "$big" ] || { echo "too big for GitHub: $big" >&2; exit 1; }
echo "$(git diff --cached --name-only | wc -l) files staged, $(git diff --cached --name-only -z --diff-filter=AM | xargs -0 du -ch | tail -1 | cut -f1) in total"
echo "check with: git status"
