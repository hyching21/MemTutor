"""Build steering vectors that move along the posing <-> non-posing axis.

Causal test of the axis found in the residual analysis: if pushing the paper's
steering vector along u changes the share of posing suggestions the model
generates (and a random direction of the same size does not), the axis is a
usable "slider".

    u      = unit( mean_i r_i[posing] - mean_i r_i[non_posing] )   (layer L)
             r_i = d_i - d_bar, d_i = teacher - student activations,
             labels = paper2 scheme (dominant category of teacher actions)
    v_beta = v_paper ;  v_beta[L] += beta * ||v_paper[L]|| * u

beta = 0 reproduces the paper. Random controls use a unit direction
orthogonal to u with the same scaling.

Variants (to separate "type of advice" from "steering strength"):
  axis_source="teacher"  u from teacher activations only (t[posing] - t[non]),
                         instead of d = t - s (which also carries the student's
                         generic mode)
  orthogonalize=True     remove the component of u along v_paper[L], so moving
                         along u keeps the paper-direction strength at 1x
Use a separate out_dir per variant; reuse_baseline points the beta=0 entry at an
already generated paper run instead of generating it again.

Writes <out_dir>/vectors/<name>.pt (same shape/dtype as the paper vector),
<out_dir>/axis.pt and <out_dir>/manifest.json (consumed by run_slider.sh and
analyze_slider.py).

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/build_slider_vectors.py
"""

import json
import logging
import os

import numpy as np
import torch

from src.analysis.steering_direction.analyze_directions import label_samples
from src.utils._logging_utils import setup_logging
from src.utils._runtime_paths import resolve_project_relative_path

setup_logging()
logger = logging.getLogger(__name__)


def _name(kind: str, beta: float) -> str:
    s = f"{abs(beta):g}".replace(".", "p")
    sign = "0" if beta == 0 else ("p" if beta > 0 else "m")
    return f"{kind}_{sign}{'' if beta == 0 else s}"


def main(
    acts_path: str = "experiments/steering_direction/paired_acts_lowest_L8-12-16-20.pt",
    key: str = "mean_response/12",
    base_vector: str = "ckpt/memcoach/memcoach_internvl_paper.pt",
    layer: int = 12,
    betas: str | tuple = "-1,-0.5,0,0.5,1",
    random_betas: str | tuple = "-1,1",
    out_dir: str = "experiments/steering_direction/slider",
    seed: int = 0,
    axis_source: str = "d",
    orthogonalize: bool = False,
    prefix: str = "beta",
    reuse_baseline: str | None = None,
):
    to_list = lambda x: [float(b) for b in (x if isinstance(x, (tuple, list)) else str(x).split(",")) if str(b) != ""]
    beta_list, rand_list = to_list(betas), to_list(random_betas)

    data = torch.load(resolve_project_relative_path(acts_path), weights_only=False)
    if f"/{layer}" not in key:
        raise ValueError(f"key {key} does not match layer {layer}")
    tr = np.array([m["split"] == "train" for m in data["meta"]])
    meta = [m for m, t in zip(data["meta"], tr) if t]
    if axis_source == "d":
        D = (data["acts"]["teacher"][key] - data["acts"]["student"][key]).double().numpy()[tr]
    elif axis_source == "teacher":
        D = data["acts"]["teacher"][key].double().numpy()[tr]
    else:
        raise ValueError(f"axis_source must be d|teacher, got {axis_source}")
    cats, _ = label_samples(meta, None, "paper2")
    pos, non = cats == "posing", cats == "non_posing"
    axis = D[pos].mean(0) - D[non].mean(0)  # same as residual-mean difference
    u = axis / np.linalg.norm(axis)

    base = torch.load(resolve_project_relative_path(base_vector), weights_only=True)
    scale = float(base[layer].float().norm())
    cos_raw = float(u @ base[layer].double().numpy() / scale)
    if orthogonalize:
        vh = base[layer].double().numpy() / scale
        u = u - (u @ vh) * vh
        u = u / np.linalg.norm(u)
    u_t = torch.tensor(u, dtype=torch.float32)
    cos_u_base = float(torch.nn.functional.cosine_similarity(u_t, base[layer].float(), dim=0))

    g = torch.Generator().manual_seed(seed)
    r = torch.randn(u_t.shape, generator=g)
    r = r - (r @ u_t) * u_t  # orthogonal to u
    r = r / r.norm()

    out = resolve_project_relative_path(out_dir)
    os.makedirs(out / "vectors", exist_ok=True)
    manifest = []
    for kind, direction, bl in ((prefix, u_t, beta_list), ("rand", r, rand_list)):
        for b in bl:
            if kind == "rand" and b == 0:
                continue
            v = base.clone()
            v[layer] = (base[layer].float() + b * scale * direction).to(base.dtype)
            name = "beta_0" if b == 0 else _name(kind, b)
            path = out / "vectors" / f"{name}.pt"
            torch.save(v, path)
            entry = {
                "name": name,
                "kind": "random" if kind == "rand" else "axis",
                "beta": b,
                "vector_path": os.path.relpath(path, resolve_project_relative_path(".")),
                "task_name": f"steering_slider/{name}",
            }
            if b == 0 and reuse_baseline:
                entry["task_name"], entry["reused"] = reuse_baseline, True
            manifest.append(entry)

    torch.save({"u": u_t, "random": r, "scale": scale, "layer": layer}, out / "axis.pt")
    info = {
        "acts_path": acts_path,
        "key": key,
        "base_vector": base_vector,
        "layer": layer,
        "n_train_posing": int(pos.sum()),
        "n_train_non_posing": int(non.sum()),
        "base_norm_at_layer": scale,
        "axis_source": axis_source,
        "orthogonalize": orthogonalize,
        "cos(u_raw, base vector)": cos_raw,
        "cos(u, base vector)": cos_u_base,
        "runs": manifest,
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(info, f, indent=2)
    logger.info(
        f"u from {pos.sum()} posing / {non.sum()} non-posing train images; "
        f"||v_paper[{layer}]||={scale:.4f}, cos(u, v_paper)={cos_u_base:+.3f}"
    )
    for m in manifest:
        logger.info(f"  {m['name']:10s} beta={m['beta']:+g} -> {m['vector_path']}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
