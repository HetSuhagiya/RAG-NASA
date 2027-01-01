"""Render the saved development run as a standalone HTML report."""
from collections import defaultdict
from html import escape
import json
from statistics import mean, median
from evaluate import DATA, KS, score


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def bar(label, value, caption, color):
    return (f'<div class="row"><span>{label}</span><div class="track">'
            f'<div style="width:{value:.3%};background:{color}"></div></div>'
            f'<b>{caption}</b></div>')


def render():
    dev = {q["id"]: q for q in read("golden_dataset.json") if q["split"] == "dev"}
    runs = read("retrieval.json")
    assert list(dev) == [r["id"] for r in runs]
    answers = read("answers.json") if (DATA / "answers.json").exists() else []
    metrics = defaultdict(list)
    categories = defaultdict(list)
    failures = []
    for run in runs:
        q = dev[run["id"]]
        groups = [{s["chunk_id"] for s in g} for g in q["evidence"]]
        if not groups:
            continue
        for k in KS:
            m = score(groups, run["ranked"], k)
            assert run["metrics"][str(k)] == m, "Refresh retrieval results after changing labels"
            metrics[k].append(m)
        m = run["metrics"]["5"]
        categories[q["category"]].append(m["complete"])
        if not m["complete"]:
            missing = [sorted(g)[0] for g in groups if not g.intersection(run["ranked"][:5])]
            failures.append(f'<details><summary>{q["id"]} · {escape(q["question"])}</summary>'
                            f'<p>{escape(q["reference_answer"])}</p>Missing source examples: '
                            f'<code>{", ".join(missing)}</code><p>Retrieved IDs in order</p>'
                            f'<ol>{"".join(f"<li>{x}</li>" for x in run["ranked"][:5])}</ol></details>')
    n = len(metrics[5])
    out = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NASA press kits · Retrieval evaluation</title>
<style>
body{font:16px/1.55 system-ui;color:#183047;background:#f2f5f8;margin:auto;max-width:880px;padding:4vw}
header,section{padding:24px;margin-bottom:18px;border-radius:14px;background:white}
header{background:#112e48;color:white}h1,h2{line-height:1.18;margin:8px 0 14px}small{letter-spacing:1px}
.row{display:grid;grid-template-columns:25% 1fr 23%;align-items:center;font-size:14px;margin:8px 0;gap:8px}
.row b{text-align:right;font-variant-numeric:tabular-nums}.track{background:#edf1f6;border-radius:5px;overflow:hidden}
.track div{height:17px}details{border-top:1px solid #d9e1eb;padding:11px 0;overflow-wrap:anywhere}
summary{cursor:pointer;font-weight:600}code,ol{font-size:13px}p{margin:8px 0}article{margin:20px 0}
</style><header><small>RAG-NASA / DEVELOPMENT RUN</small><h1>Can search find the evidence?</h1>''',
           f'<p>At five passages, {n-len(failures)} of {n} answerable questions have all labelled evidence. '
           f'{len(runs)-n} unsupported questions are excluded from ranking metrics.</p>',
           f'<p>BGE-large-en-v1.5 · Qdrant · Median top-10 retrieval {median(r["latency_ms"] for r in runs):.1f} ms</p></header>',
           '<section><h2>Evidence coverage by retrieval depth</h2>'
           '<p>Any hit credits one matching passage. Complete requires a match for every required fact group. '
           'Recall averages the fraction of groups found per question. All bars run from 0 to 100%.</p>']
    for k in KS:
        out.append(f'<article><b>Top {k}</b> · Mean reciprocal rank {mean(m["rr"] for m in metrics[k]):.3f}')
        for key, label, color in [('hit','Any hit','#5078be'),('recall','Recall','#518497'),('complete','Complete','#007767')]:
            v = mean(m[key] for m in metrics[k])
            out.append(bar(label, v, f'{v:.1%}', color))
        out.append('</article>')
    out.append('</section><section><h2>Missing evidence at five passages</h2>'
               '<p>Longer bars mean more questions with incomplete evidence. Small groups are sensitive to a single miss.</p>')
    for label, values in sorted(categories.items(), key=lambda pair: mean(pair[1])):
        out.append(bar(label.title(), 1-mean(values), f'{len(values)-sum(values)} / {len(values)}', '#c95a32'))
    out.append('</section><section><h2>Review missed evidence</h2>'
               '<p>Expand a question to compare the reference with the retrieved passage IDs. '
               'Equivalent passages may still be missing from the labels.</p>')
    out.extend(failures)
    if answers:
        out.append('</section><section><h2>Qwen3 8B · Answer samples</h2>'
                   '<p>Expand to compare with the reference. Citation numbers refer to the ordered source list. '
                   'A valid number alone cannot confirm factual support.</p>')
        for a in answers:
            q = dev[a["id"]]
            assert a["sources"] == next(r["ranked"][:5] for r in runs if r["id"] == a["id"])
            ref = q["reference_answer"] or "Expected to abstain"
            out.append(f'<details><summary>{q["id"]} · {escape(q["question"])}</summary>'
                       f'<p><b>Reference</b> · {escape(ref)}</p><p>{escape(a["answer"]).replace(chr(10), "<br>")}</p>'
                       f'<ol>{"".join(f"<li>{s}</li>" for s in a["sources"])}</ol>'
                       f'{a["generation_seconds"]} s · Invalid citation IDs {a["invalid_ids"]}</details>')
    out.append('</section></html>')
    (DATA / 'report.html').write_text('\n'.join(out), encoding='utf-8')


if __name__ == '__main__':
    render()
