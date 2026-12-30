#!/usr/bin/env bash
# Build the separate inference environment (does not touch the MemCoach one). Needs uv and EDIT_DATA, see env.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env.sh"
[ -x "$EDIT_ENV/bin/python" ] || uv venv --python 3.11 "$EDIT_ENV"
uv pip install --python "$EDIT_ENV/bin/python" --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.14.1+cu126 torchvision==0.29.1+cu126
uv pip install --python "$EDIT_ENV/bin/python" -r "$here/requirements.txt"
