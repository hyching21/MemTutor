"""Download the weights of the replacement edit models, at pinned revisions.

    source scripts/edit_models/env.sh
    python scripts/edit_models/download_weights.py                 # all models
    python scripts/edit_models/download_weights.py flux2-klein-9b  # one model

Safe to rerun: finished files are skipped. Files that are byte-identical between models
(checked by the SHA-256 the Hub publishes) are hard-linked instead of downloaded again.
If the default Xet transfer stalls, set HF_HUB_DISABLE_XET=1 and rerun.
FLUX.2-klein-9B is gated: accept its licence on the model page and run `hf auth login` first.
"""

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(os.environ["EDIT_MODELS"])
QWEN_EDIT = "Qwen/Qwen-Image-Edit-2511"
# name: (repo, revision, files to skip, (gguf repo, revision, file) or None)
BIG = ["transformer/*.safetensors"]
WEIGHTS = {
    "qwen-image-edit-2511": (QWEN_EDIT, "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9", BIG,
                             ("unsloth/Qwen-Image-Edit-2511-GGUF", "52838251db242ddd8e8d0118de36c71006d7c397",
                              "qwen-image-edit-2511-Q6_K.gguf")),
    "firered-image-edit-1.1": ("FireRedTeam/FireRed-Image-Edit-1.1", "3bc3f2a12722fd9883eb6357500de191d56baaf5", BIG,
                               ("vantagewithai/FireRed-Image-Edit-1.1-GGUF", "6882be7fafd594a3655d9fbcf5474ef141c34a86",
                                "FireRed-Image-Edit-1.1-Q6_K.gguf")),
    "qwen-image-2.1": ("Qwen/Qwen-Image-2.1", "d26bb61231c349cf6b7896fa83353113880e1ba3", [], None),
    "longcat-image-edit": ("meituan-longcat/LongCat-Image-Edit", "7b54ef423aa7854be7861600024be5c56ab7875a", [], None),
    "flux2-klein-9b": ("black-forest-labs/FLUX.2-klein-9B", "1498bcb8aaebb230bae82c34b02ecc4087beebac",
                       ["flux-2-klein-9b.safetensors"], None),
    # The paper's editor (gated as well).
    "flux1-kontext-dev": ("black-forest-labs/FLUX.1-Kontext-dev", "5b73edc910e96f4bf9588a4708e2b9a6d0755123",
                          ["flux1-kontext-dev.safetensors"], None),
    # Not a candidate: the ungated sibling, used only to test the FLUX.2 klein code path.
    "flux2-klein-4b": ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294",
                       ["flux-2-klein-4b.safetensors"], None),
}


def known_files():
    """{sha256: path} of weights already on disk: the HF cache names blobs by hash."""
    blobs = Path(os.environ["HF_HOME"]).glob("hub/models--*/blobs/*")
    return {p.name: p for p in blobs if len(p.name) == 64 and p.stat().st_size > 5e7}


def download(name, have):
    repo, revision, skip, gguf = WEIGHTS[name]
    out = ROOT / name
    for f in HfApi().list_repo_tree(repo, revision=revision, recursive=True):
        lfs = getattr(f, "lfs", None)
        if not lfs or f.size < 5e7 or Path(f.path).match(skip[0] if skip else "-"):
            continue
        dst = out / f.path
        if not dst.exists() and lfs.sha256 in have and have[lfs.sha256].exists():
            src = have[lfs.sha256]
            assert src.stat().st_size == f.size, f"{src} is incomplete"
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            print(f"  reused {src} -> {dst}", flush=True)
        have[lfs.sha256] = dst
    linked = [str(p.relative_to(out)) for p in out.rglob("*.safetensors") if p.stat().st_nlink > 1]
    snapshot_download(repo, revision=revision, local_dir=out, ignore_patterns=skip + linked + ["assets/*"], max_workers=4)
    if gguf:
        hf_hub_download(gguf[0], gguf[2], revision=gguf[1], local_dir=out / "gguf")
    (out / ".complete").write_text(revision)  # run_edit.py refuses models without it
    print(f"{name}: ready in {out}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in WEIGHTS if n not in ("flux2-klein-4b", "flux1-kontext-dev")]
    have, failed = known_files(), []
    for n in names:
        try:
            download(n, have)
        except Exception as e:  # one unavailable model must not block the others
            failed.append(n)
            print(f"{n}: FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)
    sys.exit(f"failed: {', '.join(failed)}" if failed else 0)
