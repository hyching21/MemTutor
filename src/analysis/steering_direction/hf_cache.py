"""Import before transformers / open_clip: use the shared Hugging Face cache next to the
project folder (../hf-cache/hub) if there is one. HF_HUB_CACHE, if already set, wins; without
either, the normal Hugging Face default (~/.cache/huggingface) is used."""

import os
from pathlib import Path

_shared = Path(__file__).resolve().parents[4] / "hf-cache" / "hub"
if _shared.is_dir():
    os.environ.setdefault("HF_HUB_CACHE", str(_shared))
