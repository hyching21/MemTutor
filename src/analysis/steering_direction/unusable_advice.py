"""Share of suggestions a photographer cannot use, by keyword rules (a lower bound: other wordings
are missed).

  describe    only describes the photo
  rm_person   removes a person (not "from the background")
  background  replaces the background or the place, or removes scenery nobody can move (trees, buildings)
  clothes     changes or removes clothes, or changes the hairstyle

Output: experiments/steering_eval/unusable/report.txt (runs with the old and the new prompt)

Usage (from project root, no GPU):
    bash scripts/schedule_python.sh src/analysis/steering_direction/unusable_advice.py
"""

import json
import re

import numpy as np

from src.analysis.steering_direction.analyze_slider import load_run
from src.analysis.steering_direction.edit_eval import text_of
from src.utils._runtime_paths import resolve_project_relative_path

_WEAR = r"(clothes|clothing|outfits?|attires?|costumes?|dress(es)?|gowns?|suits?|shirts?|hairstyles?|hair ?styles?)"
_SCENERY = (r"(trees?|tree stump|mountains?|hills?|buildings?|houses?|skyscrapers?|sky|clouds?|sunset|sea|ocean|lake|river|"
            r"beach|pool|fields?|rocks?|cliffs?|walls?|windows?|stairs|staircase|fences?|railings?|bridge|road|street)")
_PLACE = r"(background|setting|backdrop|scenery|environment)"
RULES = {k: re.compile(v, re.I) for k, v in {
    "describe": r"^\s*(the|this) (image|photo|picture|scene)\b|^\s*(a|an|the) (wo)?man (is|in|with|sits|stands)\b"
                r"|\b(image|photo) (shows|depicts|features)",
    "rm_person": r"\bremove (the|all|any) (((?!objects?|items?|things?)\w+ ){0,2}(person|people|girl|boy|man|woman|child|individuals?|couple|bride|"
                 r"groom|subject|human)s?)\b(?!['’]s|s['’]| (in|from) the (back|fore)ground)",
    # replace the place, ask for another one, or remove things nobody can move
    "background": rf"\b(change|alter|modify|replace|switch|transform|remove) (the |any )?(\w+ )?{_PLACE}\b"
                  r"(?! (distract|element|object|clutter|people))"
                  r"|background (to|with) (a|an|something)\b"
                  rf"|\b(adjust|shift) the {_PLACE} to (a|an|be plain|be a|something|include)\b"
                  rf"|\b(add|introduce) (a |an )?(\w+ ){{0,3}}{_PLACE}\b(?! element)"
                  rf"|\b(replac\w+|chang\w+) (it|them|the {_PLACE} elements|[^.;]{{0,40}}) (with|to) (a|an) (\w+ ){{0,2}}({_PLACE}|sky|wall)\b"
                  rf"|\bremove (the |any |all )?(\w+ )?{_SCENERY}\b(?! (branch|leaves|leaf|reflection))"
                  rf"|\bremove the {_PLACE} elements such as\b",
    "clothes": rf"\b(change|alter|modify|replace|switch|update)\b[^.,;]{{0,25}}\b{_WEAR}\b"
               rf"|\badjust\b[^.,;]{{0,25}}\b{_WEAR} to (a|an) (different|new|more|simpler|\w+er)\b(?! (\w+ )?(pose|position|stance))"
               rf"|\bremove the (\w+ ){{0,2}}{_WEAR}\b(?! (mannequin|stand))"
               rf"|\bhave (the |him|her|them|both )?(\w+ )?(wear|dressed in)\b[^.,;]{{0,30}}\b{_WEAR}\b"
               rf"|\bdressed in (formal|casual|matching|different|traditional) {_WEAR}\b",
}.items()}
GROUPS = ["paper_beta0", "orig_fixed_m0p5", "dorth_fixed_m0p3", "orig_per_image", "dorth_per_image", "orig_per_image_cont"]
NEW = "inference_feasible_prompt"


def broken_rules(text):
    return [k for k, p in RULES.items() if p.search(text)]


def main(root: str = "experiments/steering_eval"):
    root = resolve_project_relative_path(root)
    read = lambda g: {(r := json.loads(l))["source_image_path"]: text_of(r["actions"]) for l in open(root / g / "dataset.jsonl")}
    texts = {g: read(g) for g in GROUPS}
    photos = list(texts["paper_beta0"])
    for run in ("beta_0", "dorth_m0p1", "dorth_m0p2", "dorth_m0p3"):
        texts["run " + run] = {p: text_of(r["actions"]) for p, r in load_run(f"steering_slider/{run}").items()}
    for run in ("beta_0", "dorth_m0p3"):
        if t := load_run(f"steering_slider/{run}", prompt=NEW):
            texts["NEW PROMPT " + run] = {p: text_of(r["actions"]) for p, r in t.items()}
    lines = [f"{len(photos)} photos; share of suggestions that break a rule", f"{'':24s}" + "".join(f"{k:>12s}" for k in RULES) + f"{'any':>8s}{'words':>8s}"]
    for n, t in texts.items():
        b = [broken_rules(t[p]) for p in photos]
        lines.append(f"{n:24s}" + "".join(f"{np.mean([k in x for x in b]):12.1%}" for k in RULES)
                     + f"{np.mean([bool(x) for x in b]):8.1%}{np.mean([len(t[p].split()) for p in photos]):8.1f}")
    (root / "unusable").mkdir(exist_ok=True)
    (root / "unusable" / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import fire

    fire.Fire(main)
