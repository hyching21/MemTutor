"""Tables and review pages from judge_edits.py's answers (CPU only).

    python scripts/edit_models/judge_report.py [--round experiments/editor_selection]

Reads <round>/judge/judged.jsonl, <round>/input/{jobs.jsonl,index.csv}, <round>/<model>/records_*.jsonl.
Writes into <round>/judge/: summary.csv, summary.md, per_case.csv, clauses.csv and,
if <round>/input/photos is there, the pages review.html and structure.html.

A change the suggestion itself asks for is not a failure. REQUESTED lists, per case, what the
suggestion text asks to change (set by reading the 60 suggestions; check it in summary.md).
"""

import argparse
import collections
import csv
import html
import json
import statistics
from pathlib import Path

from judge_edits import MODELS

REQUESTED = {  # case id -> changes the suggestion asks for
    **dict.fromkeys(["04", "05", "06", "07", "09", "11", "12", "18", "19", "25", "27", "29", "47", "48", "53"], {"background"}),
    "08": {"background", "people"},  # adds a photographer, replaces the scenery
    "28": {"background", "people"},  # removes the taxi and the people around it
}
COUNT = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}  # E = 4 or more
UNSURE = 0.75  # a count/same/bg answer below this probability is listed for checking by eye
SHORT = {"flux1-kontext": "FLUX.1 Kontext", "flux2-klein-9b": "Klein 9B", "qwen-image-2.1": "Qwen-Image-2.1",
         "qwen-image-edit-2511": "Qwen-Edit-2511", "firered-image-edit-1.1": "FireRed-1.1", "longcat-image-edit": "LongCat"}


def pct(x):
    return f"{100 * x:.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=Path, default=Path(__file__).resolve().parents[2] / "experiments/editor_selection")
    a = ap.parse_args()
    out = a.round / "judge"
    rows = [json.loads(l) for l in open(out / "judged.jsonl", encoding="utf-8")]
    J = {r["task"]: r for r in rows}
    jobs = {j["id"]: j for j in map(json.loads, open(a.round / "input/jobs.jsonl", encoding="utf-8"))}
    index = {r["id"]: r for r in csv.DictReader(open(a.round / "input/index.csv", encoding="utf-8-sig"))}
    ids = sorted(jobs)

    seconds, gpus = collections.defaultdict(dict), collections.defaultdict(collections.Counter)
    for m, folder in MODELS.items():
        for f in (a.round / folder).glob("records_*.jsonl") if folder else []:
            for r in map(json.loads, open(f, encoding="utf-8")):
                seconds[m][r["key"]] = r["seconds"]
                gpus[m][r["gpu"].replace("NVIDIA GeForce ", "")] += 1

    per_case, clause_rows = [], []
    for i in ids:
        req = REQUESTED.get(i, set())
        cp = J[f"count/{i}/photo"]
        for m in MODELS:
            cl = sorted((r for r in rows if r["kind"] == "clause" and r["id"] == i and r["model"] == m), key=lambda r: r["clause"])
            ans = collections.Counter(r["answer"] for r in cl)
            ce, sa, bg = J[f"count/{i}/{m}"], J[f"same/{i}/{m}"], J[f"bg/{i}/{m}"]
            n0, n1 = COUNT[cp["answer"]], COUNT[ce["answer"]]
            fewer, more = n1 < n0 and n1 < 4, n1 > n0 and n0 < 4
            missing = fewer and "people" not in req
            added = more and "people" not in req
            identity = sa["answer"] == "B" and not fewer and not more
            bg_unintended = bg["answer"] == "C" and "background" not in req
            full = all(r["answer"] in ("yes", "already") for r in cl)
            unsure = [f"{k} {max(r['p']):.2f}" for k, r in (("count", ce), ("same", sa), ("bg", bg)) if max(r["p"]) < UNSURE]
            if max(cp["p"]) < UNSURE:
                unsure.append(f"photo count {max(cp['p']):.2f}")
            if (fewer or more) and sa["answer"] == "A":
                unsure.append("count changed but people judged the same")
            for r in cl:
                ref = next(x for k, x in (("judge_done", "yes"), ("judge_partly", "partly"), ("judge_not_done", "no"))
                           if r["text"] in index[i][k].split(" | ")) if m == "flux1-kontext" else ""
                if ref and ref != r["answer"]:
                    unsure.append(f"clause differs from index.csv: {r['text']}")
                clause_rows.append({"id": i, "model": m, "clause": r["clause"] + 1, "text": r["text"], "answer": r["answer"],
                                    **{f"p_{o}": round(q, 3) for o, q in zip(("yes", "partly", "no", "already"), r["p"])},
                                    "index_csv_answer": ref})
            per_case.append({
                "id": i, "model": m, "type": jobs[i]["type"], "photo": jobs[i]["image"], "key": jobs[i]["key"],
                "suggestion": jobs[i]["prompt"], "requested_changes": " ".join(sorted(req)),
                "clauses": len(cl), "yes": ans["yes"], "partly": ans["partly"], "no": ans["no"], "already": ans["already"],
                "clause_rate": round(ans["yes"] / len(cl), 3), "fully_executed": full,
                "people_photo": cp["answer"], "people_edit": ce["answer"], "same_people": sa["answer"] == "A",
                "background": {"A": "same", "B": "partly different", "C": "different"}[bg["answer"]],
                "person_missing": missing, "person_added": added, "identity_changed": identity,
                "background_changed_unintended": bg_unintended,
                "clean": full and not (missing or added or identity or bg_unintended),
                "seconds": seconds[m].get(jobs[i]["key"], ""), "check_by_eye": "; ".join(unsure),
                "p_count": round(max(ce["p"]), 2), "p_same": round(max(sa["p"]), 2), "p_bg": round(max(bg["p"]), 2)})

    def write_csv(name, data):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    write_csv("per_case.csv", per_case)
    write_csv("clauses.csv", clause_rows)

    summary = []
    for m in MODELS:
        x = [r for r in per_case if r["model"] == m]
        c = [r for r in clause_rows if r["model"] == m]
        s = list(seconds[m].values())
        summary.append({
            "model": m, "cases": len(x), "generated": f"{len(s)}/60" if MODELS[m] else "given",
            "clause_yes": pct(sum(r["answer"] == "yes" for r in c) / len(c)),
            "clause_partly": pct(sum(r["answer"] == "partly" for r in c) / len(c)),
            "clause_no": pct(sum(r["answer"] == "no" for r in c) / len(c)),
            "fully_executed": pct(sum(r["fully_executed"] for r in x) / len(x)),
            "person_missing": pct(sum(r["person_missing"] for r in x) / len(x)),
            "person_added": pct(sum(r["person_added"] for r in x) / len(x)),
            "identity_changed": pct(sum(r["identity_changed"] for r in x) / len(x)),
            "background_changed_unintended": pct(sum(r["background_changed_unintended"] for r in x) / len(x)),
            "clean": pct(sum(r["clean"] for r in x) / len(x)),
            "clean_cases": sum(r["clean"] for r in x),
            "seconds_median": round(statistics.median(s)) if s else "",
            "seconds_mean": round(statistics.mean(s)) if s else "",
            "hours_for_60": round(sum(s) / 3600, 2) if s else "",
            "gpu": ", ".join(f"{g} x{n}" for g, n in gpus[m].items()),
            "to_check_by_eye": sum(bool(r["check_by_eye"]) for r in x)})
    write_csv("summary.csv", summary)

    cols = [("model", "Model"), ("clause_yes", "Clauses done"), ("clause_partly", "partly"), ("fully_executed", "Whole suggestion done"),
            ("person_missing", "Person missing"), ("person_added", "Person added"), ("identity_changed", "Identity changed"),
            ("background_changed_unintended", "Background changed (not asked)"), ("clean", "Done and no failure"),
            ("seconds_median", "s / edit (median)"), ("hours_for_60", "h for 60"), ("gpu", "GPU")]
    md = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(s[k]) if k != "model" else SHORT[s[k]] for k, _ in cols) + " |" for s in summary]
    md += ["", "Changes the suggestion asks for (not counted as failures): " +
           "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in sorted(REQUESTED.items()))]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    if not (a.round / "input/photos").exists():
        return

    # ----- review.html: summary, per-model good and bad cases, cases all models fail, answers to check
    e = html.escape
    by = {(r["id"], r["model"]): r for r in per_case}

    def tags(r):
        t = []
        if not r["fully_executed"]:
            t.append(f"clauses {r['yes']}/{r['clauses']}")
        t += [n for k, n in (("person_missing", "person missing"), ("person_added", "person added"),
                             ("identity_changed", "identity changed"), ("background_changed_unintended", "background changed"))
              if r[k]]
        return ", ".join(t) or "clean"

    def case_block(i, note=""):
        j = jobs[i]
        lines = "".join(f"<li><b>{SHORT[m]}</b>: {e(tags(by[i, m]))}"
                        + (f" <span class=chk>check: {e(by[i, m]['check_by_eye'])}</span>" if by[i, m]["check_by_eye"] else "")
                        + "</li>" for m in MODELS)
        return (f"<div class=case id=c{i}><h3>{i} <small>{e(j['type'])}; FLUX problem noted by the team: "
                f"{e(j.get('flux_problem') or '-')}</small></h3><p>{e(j['prompt'])}</p>{note}<ul>{lines}</ul>"
                f"<a href='../compare/{i}.jpg'><img loading=lazy src='../compare/{i}.jpg'></a></div>")

    parts = ["<!DOCTYPE html><meta charset='utf-8'><title>Image-edit backends: judged results</title><style>"
             "body{font:14px sans-serif;margin:20px;max-width:1500px}table{border-collapse:collapse}"
             "td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}td:first-child,th:first-child{text-align:left}"
             "img{max-width:100%;border:1px solid #ddd}.case{margin:20px 0 40px}.chk{color:#b60}small{color:#666}"
             "nav a{margin-right:12px}</style>",
             "<h1>Image-edit backends: 60 cases judged by InternVL3.5-8B</h1>",
             "<p>Clauses: the repo's follow_eval question. People and background: one question each, letter probabilities. "
             "Changes the suggestion itself asks for are not failures. Anatomy is not judged: mark it on "
             "<a href='structure.html'>structure.html</a>.</p><table><tr>"
             + "".join(f"<th>{h}</th>" for _, h in cols) + "</tr>"]
    parts += ["<tr>" + "".join(f"<td>{e(str(s[k]) if k != 'model' else SHORT[s[k]])}</td>" for k, _ in cols) + "</tr>"
              for s in summary]
    parts.append("</table><nav><p>" + "".join(f"<a href='#m-{m}'>{SHORT[m]}</a>" for m in MODELS)
                 + "<a href='#allfail'>all models fail</a><a href='#check'>answers to check</a></p></nav>")
    for m in MODELS:
        good = [i for i in ids if by[i, m]["clean"]]
        bad = [i for i in ids if not by[i, m]["clean"]]
        fixed = [i for i in good if not by[i, "flux1-kontext"]["clean"]] if m != "flux1-kontext" else []
        parts.append(f"<h2 id='m-{m}'>{SHORT[m]}</h2><p>clean in {len(good)}/60"
                     + (f"; clean where FLUX.1 Kontext was not: {len(fixed)} ({', '.join(fixed)})" if m != "flux1-kontext" else "")
                     + "</p><p>clean: " + " ".join(f"<a href='#c{i}'>{i}</a>" for i in good)
                     + "</p><p>failed: " + " ".join(f"<a href='#c{i}' title='{e(tags(by[i, m]))}'>{i}</a>" for i in bad) + "</p>")
    allfail = [i for i in ids if not any(by[i, m]["clean"] for m in MODELS)]
    parts.append(f"<h2 id=allfail>No model is clean ({len(allfail)} cases)</h2>"
                 + " ".join(f"<a href='#c{i}'>{i}</a>" for i in allfail))
    check = [i for i in ids if any(by[i, m]["check_by_eye"] for m in MODELS)]
    parts.append(f"<h2 id=check>Judge answers to check by eye ({len(check)} cases)</h2>"
                 "<p>An answer with probability below 0.75, a change in the number of people while the people were judged "
                 "the same, or (FLUX) a clause answer that differs from index.csv.</p>"
                 + " ".join(f"<a href='#c{i}'>{i}</a>" for i in check))
    parts.append("<h2>All 60 cases</h2>" + "".join(case_block(i) for i in ids))
    (out / "review.html").write_text("\n".join(parts), encoding="utf-8")

    # ----- structure.html: mark anatomical defects by hand; kept in the browser, exported as CSV
    from PIL import Image, ImageOps

    thumbs = out / "thumbs"
    thumbs.mkdir(exist_ok=True)
    cells = []
    for i in ids:
        row = [f"<td class=t><b>{i}</b><br><small>{e(jobs[i]['prompt'][:160])}</small></td>"]
        for name, path in [("photo", a.round / "input/photos" / jobs[i]["image"])] + [
                (m, (a.round / "input/flux_original" if MODELS[m] is None else a.round / MODELS[m]) / f"{jobs[i]['key']}.png")
                for m in MODELS]:
            t = thumbs / f"{i}_{name}.jpg"
            if not t.exists():
                im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                im.thumbnail((420, 420))
                im.save(t, quality=85)
            box = "" if name == "photo" else (f"<br><label><input type=checkbox data-id='{i}' data-model='{name}'> defect</label>")
            row.append(f"<td><a href='{path.resolve().as_uri()}' target=_blank><img loading=lazy src='thumbs/{t.name}'></a>"
                       f"<br><small>{e(SHORT.get(name, 'photo'))}</small>{box}</td>")
        cells.append("<tr>" + "".join(row) + "</tr>")
    (out / "structure.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Mark anatomical defects</title><style>"
        "body{font:13px sans-serif;margin:16px}td{vertical-align:top;padding:4px}td.t{width:200px}"
        "img{max-width:210px;max-height:260px}#bar{position:sticky;top:0;background:#fff;padding:8px;border-bottom:1px solid #ccc}"
        "</style><div id=bar>Tick an edit that has a clear anatomical or structural defect (face, hands, limbs, body, objects). "
        "Ticks stay in this browser. Click a picture for full size. <button onclick='dl()'>Download CSV</button> "
        "<span id=n></span></div><table>" + "".join(cells) + "</table><script>"
        "const K='structure-marks-round1',S=JSON.parse(localStorage.getItem(K)||'{}');"
        "const boxes=[...document.querySelectorAll('input[type=checkbox]')];"
        "function upd(){document.getElementById('n').textContent=Object.values(S).filter(x=>x).length+' marked'}"
        "boxes.forEach(b=>{const k=b.dataset.id+'/'+b.dataset.model;b.checked=!!S[k];"
        "b.onchange=()=>{S[k]=b.checked;localStorage.setItem(K,JSON.stringify(S));upd()}});upd();"
        "function dl(){const r=['id,model,defect',...boxes.map(b=>b.dataset.id+','+b.dataset.model+','+(b.checked?1:0))];"
        "const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([r.join('\\n')],{type:'text/csv'}));"
        "a.download='structure_marks.csv';a.click()}</script>", encoding="utf-8")
    print(f"wrote {out}/review.html, structure.html, per_case.csv, clauses.csv, summary.csv")


if __name__ == "__main__":
    main()
