"""Order text in Astra's three NASA press kits. Python 3.9+, no packages.
Original elements stay unchanged. reading_order references their zero-based indices.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "Data" / "processed"


def group_headings(lines, indices):
    """Merge wrapped heading lines only when style, block and geometry agree."""
    groups = []
    for i in indices:
        e = lines[i]
        if groups and e["element_type"] in ("H1", "H2", "H3", "H4"):
            prev = lines[groups[-1][-1]]
            x, y, right, _ = e["bbox"]
            a, b, end, _ = prev["bbox"]
            size = e["font_size"]
            same = all(e[k] == prev[k] for k in
                       ("block_id", "font", "font_size", "element_type"))
            if (same and e["line_id"] == prev["line_id"] + 1
                    and .45 * size < y-b <= 1.6 * size
                    and not (e["element_type"] == "H4" and
                             "," in prev["text"] and "," in e["text"] and
                             not prev["text"].endswith(","))
                    and min(end, right) > max(x, a)
                    and not re.match(r"^\d+[.)]\s", e["text"])):
                groups[-1].append(i)
                continue
        groups.append([i])

    items = []
    for ids in groups:
        rows = [lines[i] for i in ids]
        x, y, r, b = zip(*(e["bbox"] for e in rows))
        items.append(dict(source_indices=ids, element_type=rows[0]["element_type"],
                          text=" ".join(e["text"] for e in rows),
                          bbox=[min(x), min(y), max(r), max(b)]))
    return items


def top_down(items):
    """Keep lines at nearly the same height together, left to right."""
    rows = []
    for item in sorted(items, key=lambda a: a["bbox"][1]):
        if not rows or item["bbox"][1] - rows[-1][0]["bbox"][1] > 3:
            rows.append([])
        rows[-1].append(item)
    return [item for row in rows for item in sorted(row, key=lambda a:a["bbox"][0])]


def order_region(items, width, cuts, depth=0):
    """Find a vertical strip of white space shared by multiple lines.
    A line crossing it ends the region. Recurse for a possible third column.
    """
    rows = top_down(items)
    if depth >= 2 or len(rows) < 4:
        return rows
    candidates = {round(i["bbox"][0])-5 for i in rows
                  if .25*width < i["bbox"][0] < .83*width}
    best = None
    for x in sorted(candidates):
        left, right, start = [], [], 0
        for j, item in enumerate(rows+[None]):
            if item and item["bbox"][2] <= x-3:
                left.append(item)
                continue
            if item and item["bbox"][0] >= x+3:
                right.append(item)
                continue
            if min(len(left),len(right)) >= 2:
                overlap = min(max(a["bbox"][3] for a in col) for col in (left,right)) - max(
                    min(a["bbox"][1] for a in col) for col in (left,right))
                # Require substantial text on both sides, not just bullet markers.
                spans = [max(a["bbox"][2]-a["bbox"][0] for a in col)
                         for col in (left,right)]
                if overlap >= 15 and min(spans) > 55:
                    score = (min(len(left),len(right)), overlap, j-start)
                    if best is None or score > best[0]:
                        best = (score,start,j,left,right,x)
            left, right, start = [], [], j+1
    if not best:
        return rows
    _, start, stop, left, right, x = best
    cuts.append(x)
    before, after = rows[:start], rows[stop:]
    # Keep a heading aligned to the left above both columns if it precedes both.
    while left and left[0]["element_type"].startswith("H") and (
            left[0]["bbox"][3] < right[0]["bbox"][1]-3):
        before.append(left.pop(0))
    # A heading below BOTH columns starts the next region.
    for col, other in ((left,right),(right,left)):
        if not other:
            continue
        for pos, a in enumerate(col):
            if (a["element_type"].startswith("H") and
                    a["bbox"][1] > max(b["bbox"][3] for b in other)+5):
                after = col[pos:] + after
                del col[pos:]
                break
    return (order_region(before,width,cuts,depth) +
            order_region(left,width,cuts,depth+1) +
            order_region(right,width,cuts,depth+1) +
            order_region(after,width,cuts,depth))


def process(page):
    lines = page["elements"]
    n = page["page_number"]
    if n <= 2:
        return dict(page, reading_order=[], excluded_indices=list(range(len(lines))),
                    layout_status="front_matter", column_cuts=[])
    skip = [i for i,e in enumerate(lines) if e["element_type"]=="page_number"
            or (e["bbox"][1]<25 and page.get("running_header")
                and e["text"] in page["running_header"])]
    items = group_headings(lines, [i for i in range(len(lines)) if i not in skip])
    # Keep image credits available as metadata outside the narrative.
    credits = [a for a in items if a["element_type"] == "image_credit"]
    items = [a for a in items if a["element_type"] != "image_credit"]
    cuts = []
    ordered = order_region(items, page["page_width"], cuts)
    ids = [i for a in ordered+credits for i in a["source_indices"]]
    if sorted(ids+skip) != list(range(len(lines))):
        raise ValueError(f"Lost or duplicated source line on page {n}")
    return dict(page, reading_order=ordered, image_credits=credits, excluded_indices=skip,
                layout_status="column_split" if cuts else "top_down", column_cuts=cuts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"hierarchy")
    parser.add_argument("--output",type=Path,default=ROOT/"reading_order")
    args = parser.parse_args()
    files = sorted(args.input.glob("*.json"))
    if not files or args.input.resolve()==args.output.resolve():
        parser.error("Check input JSON files and choose a separate output folder")
    args.output.mkdir(parents=True,exist_ok=True)
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        pages = [process(page) for page in data]
        dest = args.output/f.name
        dest.write_text(json.dumps(pages,ensure_ascii=False,indent=2),encoding="utf-8")
        with dest.with_suffix(".txt").open("w",encoding="utf-8") as preview:
            for p in pages[2:]:
                print("\nPDF page",p["page_number"],"|"," > ".join(p["section_path"]),
                      "|",p["layout_status"],file=preview)
                for a in p["reading_order"]:
                    print(a["text"],file=preview)
        print(f.name,dict(Counter(p["layout_status"] for p in pages)))
        print("Merged heading groups:",sum(len(a["source_indices"])>1
              for p in pages for a in p["reading_order"]))
        print("Saved:",dest, dest.with_suffix(".txt"))


if __name__=="__main__":
    main()
