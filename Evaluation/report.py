"""Render the saved development run as an HTML report and README chart."""
from base64 import b64encode
from collections import defaultdict
from html import escape
import json
from statistics import mean, median
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from evaluate import DATA, KS, score


def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def chart(metrics, categories):
    fig = Figure(figsize=(10, 7), layout="constrained")
    coverage, misses = fig.subplots(2, 1, height_ratios=[4, 6])
    labels = [f"Top {k}" for k in KS]
    full = [mean(m["complete"] for m in metrics[k]) for k in KS]
    hit = [mean(m["hit"] for m in metrics[k]) for k in KS]
    left = [0] * len(KS)
    for values, color, label in [(full, "#007767", "Complete"), (hit, "#88b5ef", "Partial"),
                                 ([1] * len(KS), "#e1e7ef", "No match")]:
        coverage.barh(labels, [v - l for v, l in zip(values, left)], left=left, color=color, label=label)
        left = values
    coverage.bar_label(coverage.containers[0], labels=[f"{v:.1%}" for v in full],
                       label_type="center", color="white")
    coverage.set_title("Evidence coverage by retrieval depth", loc="left")
    coverage.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)

    groups = sorted(categories.items(), key=lambda pair: mean(pair[1]))
    names = {"multi": "Multi-part", "number": "Numerical", "fact": "Factual"}
    bars = misses.barh([names.get(k, k.title()) for k, _ in groups],
                       [1 - mean(v) for _, v in groups], color="#bf542a")
    misses.bar_label(bars, labels=[f"{len(v)-sum(v)} of {len(v)}" for _, v in groups], padding=5)
    misses.set_title("Questions missing evidence at Top-5", loc="left")
    for ax in (coverage, misses):
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[:].set_visible(False)
    path = DATA / "coverage.svg"
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    return b64encode(path.read_bytes()).decode("ascii")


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
img{width:100%;height:auto}details{border-top:1px solid #d9e1eb;padding:11px 0;overflow-wrap:anywhere}
summary{cursor:pointer;font-weight:600}code,ol{font-size:13px}p{margin:8px 0}
</style><header><small>RAG-NASA / DEVELOPMENT RUN</small><h1>Can search find the evidence?</h1>''',
           f'<p>At five passages, {n-len(failures)} of {n} answerable questions have all labelled evidence. '
           f'{len(runs)-n} unsupported questions are excluded from ranking metrics.</p>',
           f'<p>BGE-large-en-v1.5 · Qdrant · Median top-10 retrieval {median(r["latency_ms"] for r in runs):.1f} ms</p></header>',
           '<section><h2>Evidence coverage by retrieval depth</h2>'
           '<p>Any hit credits one matching passage. Complete requires a match for every required fact group. '
           'Recall averages the fraction of groups found per question. All bars run from 0 to 100%.</p>']
    for k in KS:
        recall = mean(m["recall"] for m in metrics[k])
        mrr = mean(m["rr"] for m in metrics[k])
        out.append(f'<p>Top {k} · Recall {recall:.1%} · Mean reciprocal rank {mrr:.3f}</p>')
    out.append(f'<img alt="Evidence coverage and category misses" src="data:image/svg+xml;base64,{chart(metrics, categories)}">')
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
