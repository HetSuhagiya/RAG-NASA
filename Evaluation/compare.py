"""Build a standalone side-by-side review from a complete --compare run."""
import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
from statistics import mean, median, quantiles

from matplotlib.figure import Figure
from report import DATA, read


def review(reranked=False):
    questions = {q["id"]: q for q in read("golden_dataset.json") if q["split"] == "dev"}
    rankings = {row["id"]: row["ranked"] for row in read("retrieval.json")}
    corpus = {c["chunk_id"]: c for c in read("../processed/embeddings/chunks.json")}
    answers = read("comparison.json")
    modes = {"retrieved": "Qdrant top 5", "gold": "Labelled passages"}
    description = "The labelled run uses one passage per required group, or no passages for unsupported questions. Reference answers are never sent to the model."
    target = DATA / "comparison.html"
    if reranked:
        target = DATA / "reranking.html"
        rescored = {row["id"]: row for row in read("reranked.json")}
        answers = [a for a in answers if a["context"] == "retrieved"]
        answers.extend(dict(a, context="reranked") for a in read("reranked_answers.json"))
        modes = {"retrieved": "Qdrant top 5", "reranked": "Reranked top 5"}
        description = ("The cross-encoder scores the same ten candidates for each question. "
                       "Both runs use five passages, with reference answers excluded.")
    pairs = {(a["id"], a["context"]): a for a in answers}
    if len(pairs) != len(answers) or set(pairs) != {(i, m) for i in questions for m in modes}:
        raise ValueError("Expected one answer per development question and context. Finish answer generation first.")

    cards = []
    for i, q in questions.items():
        groups = [{s["chunk_id"] for s in g} for g in q["evidence"]]
        reference = q["reference_answer"] or "Expected to decline"
        if reranked:
            assert sorted(rescored[i]["ranked"]) == sorted(rankings[i])
        cards.append(f'<article><small>{i} · {escape(q["category"])}</small>'
                     f'<h2>{escape(q["question"])}</h2><p>Reference · {escape(reference)}</p><div>')
        for mode, label in modes.items():
            a = pairs[i, mode]
            if mode == "retrieved":
                expected = rankings[i][:5]
            elif mode == "reranked":
                expected = rescored[i]["ranked"][:5]
            else:
                expected = list(dict.fromkeys(g[0]["chunk_id"] for g in q["evidence"]))
            if a["sources"] != expected or a["question"] != q["question"]:
                raise ValueError(f"Inputs changed for {i}. Refresh the comparison.")
            cited = {expected[n-1] for n in a["citations"] if 1 <= n <= len(expected)}
            a["covered"] = all(g & cited for g in groups)
            a["declined"] = "do not contain sufficient information" in " ".join(a["answer"].lower().split())
            status = "Invalid citation" if a["invalid_ids"] else "No citations"
            if cited and not a["invalid_ids"]:
                status = "All groups cited" if groups and a["covered"] else "Check sources"
            cards.append(f'<section><b>{label}</b> · {a["generation_seconds"]:.1f} s'
                         f'<p>{escape(a["answer"])}</p><small>{status}</small>')
            for n, source in enumerate(expected, 1):
                c = corpus[source]
                marker = " · cited" if source in cited else ""
                cards.append(f'<details><summary>[S{n}] {escape(c["document_name"])} · p. {c["page_number"]}'
                             f'{marker}</summary><p>{escape(c["text"])}</p></details>')
            cards.append('</section>')
        cards.append('</div></article>')

    fig = Figure(figsize=(9, 6 if reranked else 3.6), layout="constrained")
    if reranked:
        top, ax = fig.subplots(2, 1)
        for offset, runs, color in [(-0.18, read("retrieval.json"), "#006f72"),
                                    (0.18, rescored.values(), "#49599c")]:
            values = [mean(r["metrics"][k]["complete"] for r in runs if r["metrics"][k])
                      for k in ("1", "3", "5", "10")]
            bars = top.bar([i + offset for i in range(4)], values, width=.36, color=color)
            top.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3)
        top.set(xticks=range(4), xticklabels=["Top 1","Top 3","Top 5","Top 10"],
                ylim=(0,1.05), yticks=[], title="Questions with complete labelled evidence")
        top.spines[:].set_visible(False)
    else:
        ax = fig.subplots()
    summary = []
    for offset, (mode, label), color in zip((0.17, -0.17), modes.items(), ("#006f72", "#49599c")):
        supported = [pairs[i, mode] for i, q in questions.items() if q["evidence"]]
        controls = [pairs[i, mode] for i, q in questions.items() if not q["evidence"]]
        counts = [sum(bool(a["citations"]) for a in supported), sum(a["covered"] for a in supported),
                  sum(a["declined"] for a in controls)]
        totals = [len(supported), len(supported), len(controls)]
        bars = ax.barh([2+offset, 1+offset, offset], [x/n for x,n in zip(counts, totals)],
                       height=0.30, label=label, color=color)
        ax.bar_label(bars, labels=[f"{x}/{n}" for x,n in zip(counts, totals)], padding=4)
        times = [a["generation_seconds"] for a in supported]
        invalid = sum(bool(pairs[i, mode]["invalid_ids"]) for i in questions)
        line = (f'{label} · median {median(times):.2f} s · P95 {quantiles(times, n=20, method="inclusive")[18]:.2f} s'
                f' · {invalid} responses with invalid citation IDs')
        print(line, counts)
        summary.append(f'<p>{line}</p>')
    ax.set(yticks=[2,1,0], yticklabels=["Includes a citation","Cites all evidence groups","Declines unsupported query"],
           xlim=(0,1.14), xticks=[0,.25,.5,.75,1], xticklabels=["0%","25%","50%","75%","100%"])
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0,1), ncols=2, frameon=False)
    image = BytesIO()
    fig.savefig(image, format="svg", metadata={"Date": None})
    html = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG comparison</title>
<style>
body{max-width:1120px;margin:auto;padding:3vw;font:16px/1.5 system-ui;background:#eef3f7;color:#16324a}
article,header{background:white;padding:24px;border-radius:14px;margin-bottom:18px}
div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:24px}
section{border-top:3px solid #006f72;padding-top:12px;overflow-wrap:anywhere}section+section{border-color:#49599c}
small,summary{color:#315973}summary{cursor:pointer;font-size:14px}details{margin-top:8px}
p{white-space:pre-line}img{width:100%;max-width:900px}h2{line-height:1.25}</style>
<header><small>RAG-NASA / Qwen3 8B / Development</small><h1>Does the answer cite the expected evidence?</h1>
<p>Each question uses the same prompt with two sets of passages. ''' + description + '''</p>
<p>The first two horizontal bars measure citation presence and labelled source overlap on answerable questions. They do not establish correctness. The last matches the requested refusal phrase. Expand a source to check the actual evidence.</p>'''
    html += f'<img alt="Citation and refusal checks" src="data:image/svg+xml;base64,{b64encode(image.getvalue()).decode()}">'
    html += '<p>Generation time excludes retrieval and covers answerable questions only.</p>'
    target.write_text(html + "".join(summary) + "</header>" + "".join(cards) + "</html>", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranked", action="store_true")
    review(parser.parse_args().reranked)
