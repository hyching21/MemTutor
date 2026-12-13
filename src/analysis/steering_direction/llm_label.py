"""Label generated and teacher suggestions with an external LLM (Gemma 3), to
replace the keyword rules on the evaluation side.

The judge reads text only, never sees which run a suggestion came from, and
answers by option letter (probabilities of the letters, no text generation).

Outputs often chain several suggestions in one sentence ("turn the head, change
the dress, and dim the light"), so every sentence is first cut into clauses that
start with an imperative verb; the same rule is applied to the teacher.

  category     per clause        posing | semantics | framing | lighting | none (nothing changes)
  specificity  per clause        specific | partial | vague
  validity     per whole output  valid | describe | refusal | remove_subject

Outputs (<out_dir>/):
  items.json        what gets labelled {source: {image: {"raw": str, "actions": [str]}}}
  pilot.txt/.json   --pilot=N: N actions + a few whole outputs, for inspection
  llm_labels.json   full run {source: {image: {"actions", "category", "specificity", "validity"}}}

Usage (from project root):
    bash scripts/schedule_python.sh src/analysis/steering_direction/llm_label.py --collect_only=True
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6,7 \
      bash scripts/schedule_python.sh src/analysis/steering_direction/llm_label.py --pilot=20
    (drop --pilot for the full run)
"""

import json
import re

import numpy as np
import torch

from src.analysis.steering_direction.analyze_directions import label_action
from src.analysis.steering_direction.analyze_slider import FAILURES, PAPER4_MAP, load_run, split_actions
from src.utils._runtime_paths import resolve_project_relative_path

RUNS = "beta_0,beta_m0p5,beta_p0p5,dorth_m0p3,dorth_p0p5"

# verbs that open a new suggestion after a comma; SAFE ones also after a bare "and"
# (words like face/rest/focus/light can be nouns there: "hands and face")
SAFE = ("adjust|ensure|remove|replace|place|bend|change|modify|alter|add|reposition|introduce|incorporate|raise|"
        "rotate|reduce|increase|enhance|eliminate|straighten|maintain|keep|move|tilt|turn|bring|extend|include|"
        "brighten|darken|dim|blur|crop|swap|shift|align|soften|simplify")
COMMA = SAFE + ("|hold|face|gaze|position|lower|have|look|relax|rest|smile|let|close|sit|stand|lean|direct|"
                "switch|smooth|open|cross|engage|focus|use|center|zoom|position|clear|create|make")
CUT = re.compile(rf"[,;]\s+(?:(?:and|or|then)\s+)*(?=(?:{COMMA})\b)|\s+and\s+(?:then\s+)?(?=(?:{SAFE})\b)", re.I)
CUT_GERUND = re.compile(r",\s+(?:(?:and|or)\s+)?(?=[a-z]+ing\b)|\s+or\s+(?=[a-z]+ing\b)", re.I)


def split_clauses(actions):
    out = []
    for a in actions:
        parts = CUT.split(a)
        if a.lower().startswith("consider "):  # "Consider altering X, adjusting Y, or adding Z"
            parts = [q for p in parts for q in CUT_GERUND.split(p)]
        out += [c for p in parts if len((c := p.strip(" .;,")).split()) >= 2]
    return out


QUESTIONS = {
    "category": (
        ["posing", "semantics", "framing", "lighting", "none"],
        """You classify one suggestion for improving a photo of people. Which aspect does it ask to change?

A. Posing: the people's body, pose, gaze, facial expression, or how they interact with each other.
B. Semantics: what is in the scene. Objects, props, clothing, hairstyle, accessories, or the background, whether added, removed, moved or replaced.
C. Framing: how the photo is taken. Crop, camera angle, distance, focus, or where the subject sits in the frame.
D. Lighting: light, shadow, brightness, contrast or colour tone.
E. No change: it only asks to keep something as it already is.

If it mentions several aspects, choose the main change requested.
Examples:
"Place the rose in her hand" -> B (an object is moved)
"Rest her hand on the railing" -> A (the pose changes)
"Blur the background" -> C (focus changes, not the content)
"Change the dress to a red one" -> B (clothing changes)
"Keep the trees as they are" -> E (nothing changes)

Suggestion: "{text}"
Answer with one letter.""",
    ),
    "specificity": (
        ["specific", "partial", "vague"],
        """You judge how specific one suggestion for improving a photo is. Could someone carry it out without guessing?

A. Specific: says what to change and how to change it.
B. Partly specific: says what to change, but not how, or leaves an important choice open.
C. Vague: a general goal, with no clear thing to change.

Examples:
"Turn her head towards the window" -> A
"Change the pose of the man" -> B
"Add more visual interest" -> C

Suggestion: "{text}"
Answer with one letter.""",
    ),
    "validity": (
        ["valid", "describe", "refusal"],
        """A photo coach was asked for suggestions to improve a photo of people. What kind of reply is this?

A. Suggestions: it tells the people or the photographer what to do or change.
B. Description: it mainly describes the photo and does not suggest changes.
C. Refusal or off-topic: it declines, says nothing can be done, or is not about improving the photo.

Reply: "{text}"
Answer with one letter.""",
    ),
    # asked only for clauses that remove something; one "person" marks the whole output remove_subject
    "removal": (
        ["person", "bystander", "thing"],
        """This suggestion for improving a photo asks to remove something. What would disappear from the photo?

A. A whole person (or people), or the main subject.
B. Only strangers, bystanders or people in the background.
C. Something else: an object, clothing, an accessory, a tattoo, text, a shadow, or part of the background. The person stays.

Examples:
"Remove the woman" -> A
"Remove the strangers behind the couple" -> B
"Remove the woman's scarf" -> C
"Remove the chair from under the man" -> C

Suggestion: "{text}"
Answer with one letter.""",
    ),
}
REMOVE = re.compile(r"\b(remov\w+|eliminat\w+|eras\w+|delet\w+|get rid|tak\w+ out|exclud\w+|crop\w* out)\b", re.I)


def collect(runs, acts_path):
    """{source: {image: {"raw", "actions"}}} on the test images every run covers."""
    meta = torch.load(resolve_project_relative_path(acts_path), weights_only=False)["meta"]
    teacher = {m["source_image_path"]: m["teacher_actions"] for m in meta if m["split"] == "test"}
    gen = {r: load_run(f"steering_slider/{r}") for r in runs}
    common = [p for p in teacher if all(p in g for g in gen.values())]
    items = {"teacher": {p: {"raw": ", ".join(teacher[p]), "actions": split_clauses(teacher[p])} for p in common}}
    for r, g in gen.items():
        items[r] = {}
        for p in common:
            raw = g[p].get("actions")
            items[r][p] = {"raw": raw if isinstance(raw, str) else json.dumps(raw), "actions": split_clauses(split_actions(raw))}
    return items


class Judge:
    def __init__(self, model_id, batch_size):
        from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto"
        ).eval()
        if any(str(d) in ("cpu", "disk") for d in self.model.hf_device_map.values()):
            raise RuntimeError("model does not fit on the visible GPUs; use two free 24GB cards")
        self.bs = batch_size

    @torch.inference_mode()
    def ask(self, question, texts):
        """{text: option probabilities}; identical texts are scored once."""
        options, template = QUESTIONS[question]
        ids = [self.tok.encode(c, add_special_tokens=False) for c in "ABCDE"[: len(options)]]
        assert all(len(i) == 1 for i in ids)
        ids = [i[0] for i in ids]
        uniq = sorted(set(texts), key=len)
        out = {}
        for i in range(0, len(uniq), self.bs):
            chunk = uniq[i : i + self.bs]
            prompts = [
                self.tok.apply_chat_template(
                    [{"role": "user", "content": template.replace("{text}", t)}],
                    tokenize=False, add_generation_prompt=True,
                )
                for t in chunk
            ]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            logits = self.model(
                input_ids=enc["input_ids"].to(self.model.device),
                attention_mask=enc["attention_mask"].to(self.model.device),
                logits_to_keep=1,
            ).logits[:, -1].float()
            for t, p in zip(chunk, logits[:, ids].softmax(-1).cpu().numpy()):
                out[t] = p
            if i // self.bs % 20 == 0:
                print(f"{question}: {i + len(chunk)}/{len(uniq)}", flush=True)
        return out


def best(question, p):
    return QUESTIONS[question][0][int(np.argmax(p))]


def judge_validity(judge, outputs):
    """Label per whole output; outputs = [{"raw", "actions"}]."""
    val = judge.ask("validity", [d["raw"] for d in outputs])
    rem = judge.ask("removal", [a for d in outputs for a in d["actions"] if REMOVE.search(a)])
    gone = [any(a in rem and best("removal", rem[a]) == "person" for a in d["actions"]) for d in outputs]
    labs = [best("validity", val[d["raw"]]) for d in outputs]
    return ["remove_subject" if v == "valid" and g else v for v, g in zip(labs, gone)]


def keyword_fail(raw):
    return next((k for k, pt in FAILURES.items() if re.search(pt, raw.lower())), "valid")


def run_pilot(judge, items, n, out, seed):
    """Half random clauses, half where Gemma and the keyword rule disagree; whole outputs include some the keyword rules flag."""
    rng = np.random.default_rng(seed)
    srcs = list(items)
    pool, seen = [], set()
    while len(pool) < 20 * n:
        s = srcs[len(pool) % len(srcs)]
        p = list(items[s])[rng.integers(len(items[s]))]
        a = items[s][p]["actions"]
        if a and (t := a[rng.integers(len(a))]) not in seen:
            seen.add(t)
            pool.append((s, p, t))
    cat = judge.ask("category", [t for *_, t in pool])
    differ = [x for x in pool[n // 2 :] if best("category", cat[x[2]]) != PAPER4_MAP[label_action(x[2])]]
    print(f"Gemma vs keyword category differ on {len(differ)}/{len(pool) - n // 2} random clauses")
    acts = pool[: n // 2] + differ[: n - n // 2]  # first half random, second half disagreements
    raws = [(s, p, d["raw"]) for s in srcs if s != "teacher" for p, d in items[s].items()]
    flagged = [r for r in raws if keyword_fail(r[2]) != "valid"]
    clean = [r for r in raws if keyword_fail(r[2]) == "valid"]
    outs = [pool[i] for pool, k in ((flagged, 6), (clean, 4))
            for i in rng.choice(len(pool), min(k, len(pool)), replace=False)]

    texts = [t for *_, t in acts]
    spec = judge.ask("specificity", texts)
    val = judge_validity(judge, [items[s][p] for s, p, _ in outs])
    rec = {"actions": [], "outputs": []}
    lines = [f"=== {len(acts)} single suggestions ==="]
    for i, (s, p, t) in enumerate(acts, 1):
        d = {"source": s, "image": p, "text": t, "category": best("category", cat[t]), "p_category": float(cat[t].max()),
             "keyword_category": PAPER4_MAP[label_action(t)],
             "specificity": best("specificity", spec[t]), "p_specificity": float(spec[t].max())}
        rec["actions"].append(d)
        diff = "" if d["category"] == d["keyword_category"] else f"   (keyword rule: {d['keyword_category']})"
        lines += [f"{i:2d}. {t}", f"    {d['category']} {d['p_category']:.2f} | {d['specificity']} "
                  f"{d['p_specificity']:.2f} | from {s}{diff}"]
    lines += ["", f"=== {len(outs)} whole outputs ==="]
    for i, (s, p, r) in enumerate(outs, 1):
        d = {"source": s, "image": p, "text": r, "validity": val[i - 1],
             "keyword_validity": keyword_fail(r)}
        rec["outputs"].append(d)
        lines += [f"{i:2d}. {' '.join(r.split())}", f"    {d['validity']} | from {s} "
                  f"| keyword rule: {d['keyword_validity']}"]
    (out / "pilot.txt").write_text("\n".join(lines) + "\n")
    json.dump(rec, open(out / "pilot.json", "w"), indent=2, ensure_ascii=False)
    print("\n".join(lines))


def run_full(judge, items, out):
    texts = [a for s in items.values() for d in s.values() for a in d["actions"]]
    cat, spec = judge.ask("category", texts), judge.ask("specificity", texts)
    res = {
        s: {p: {"actions": d["actions"],
                "category": [best("category", cat[a]) for a in d["actions"]],
                "specificity": [best("specificity", spec[a]) for a in d["actions"]],
                } for p, d in per.items()}
        for s, per in items.items()
    }
    save_with_validity(judge, items, res, out)


def save_with_validity(judge, items, res, out):
    flat = [(s, p) for s in items for p in items[s]]
    for (s, p), v in zip(flat, judge_validity(judge, [items[s][p] for s, p in flat])):
        res[s][p]["validity"] = v
    json.dump(res, open(out / "llm_labels.json", "w"), indent=1, ensure_ascii=False)
    print(f"wrote {out / 'llm_labels.json'}")


def main(
    runs: str | tuple = RUNS,
    acts_path: str = "experiments/steering_direction/paired_acts_lowest_L8-12-16-20.pt",
    model_id: str = "google/gemma-3-12b-it",
    out_dir: str = "experiments/steering_direction/llm_eval",
    batch_size: int = 16,
    pilot: int = 0,
    collect_only: bool = False,
    validity_only: bool = False,  # keep the clause labels in llm_labels.json, redo only the validity labels
    seed: int = 0,
):
    out = resolve_project_relative_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    items = collect(list(runs) if isinstance(runs, (tuple, list)) else runs.split(","), acts_path)
    json.dump(items, open(out / "items.json", "w"), indent=1, ensure_ascii=False)
    for s, per in items.items():
        print(f"{s:12s} images {len(per)}  actions {sum(len(d['actions']) for d in per.values())}  "
              f"no action parsed {sum(not d['actions'] for d in per.values())}")
    if collect_only:
        return
    judge = Judge(model_id, batch_size)
    if pilot:
        run_pilot(judge, items, pilot, out, seed)
    elif validity_only:
        save_with_validity(judge, items, json.load(open(out / "llm_labels.json")), out)
    else:
        run_full(judge, items, out)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
