"""One self-contained HTML file. No scripts from the internet, prints well."""
from html import escape as e

from .evaluate import THESIS
from .retrieval import LABELS

CSS = """
:root{color-scheme:light dark;--bg:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--s1:#257de0;--s2:#f47230}
@media(prefers-color-scheme:dark){:root{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--s1:#338ced;--s2:#e76624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 20px 64px}h1{font-size:28px;line-height:1.2;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px}
.sub,.note{color:var(--ink2)}.note{font-size:14px}.card{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:20px;margin:16px 0}
.advice b{font-size:21px;line-height:1.3;display:block;margin-bottom:6px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.tiles div{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:14px 16px;font-size:14px;color:var(--ink2)}
.tiles strong{display:block;font-size:26px;line-height:1.25;color:var(--ink)}.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--grid);vertical-align:top;overflow-wrap:break-word}th{color:var(--ink2);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}ul{padding-left:20px}li{margin:4px 0}svg{width:100%;height:auto;display:block}
svg text{fill:var(--ink2);font:13px system-ui,"Segoe UI",sans-serif}svg .lab{fill:var(--ink);font-weight:600}.hit{fill:transparent}.hit:hover{fill:var(--grid);fill-opacity:.5}
.key{display:flex;gap:20px;flex-wrap:wrap;font-size:14px;margin-bottom:8px}.key i{display:inline-block;width:18px;height:3px;border-radius:2px;margin-right:7px;vertical-align:middle}
@media print{body{background:#fff}.card,.tiles div,tr{break-inside:avoid}}
"""

KIND = {
    "conflict": ("Possible conflicts", "Two documents give different numbers for what looks like the same thing. An AI will pick one and sound sure. Decide which is right."),
    "empty": ("Empty or unreadable", "The AI sees nothing here, even if a person sees a page. Scans need text recognition first."),
    "versions": ("Several versions", "Keep the current one and archive the rest outside the AI's reach."),
    "stale": ("Possibly out of date", "Ask the owner whether it still holds."),
    "near-duplicate": ("Almost the same", "Merge, or remove one."),
    "duplicate": ("Exact copies", "Remove the extra copies."),
    "undated": ("No date", "Add a last-updated line and an owner."),
}


def pct(x):
    return f"{100 * x:.0f}%"


def _table(head, rows, num=()):
    h = "".join(f'<th{" class=n" if i in num else ""}>{e(str(c))}</th>' for i, c in enumerate(head))
    b = "".join(
        "<tr>" + "".join(f'<td{" class=n" if i in num else ""}>{e(str(c))}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows
    )
    return f'<div class="wrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def growth_chart(points):
    w, h, left, right, top, bottom = 780, 320, 46, 150, 16, 46
    n = len(points)
    x = lambda i: left + i * (w - left - right) / max(1, n - 1)
    y = lambda v: top + (1 - v) * (h - top - bottom)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Expected share of correct answers as the document set grows">']
    for v in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<line x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var({"--axis" if v == 0 else "--grid"})"/>'
                   f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{pct(v)}</text>')
    now = next(i for i, p in enumerate(points) if p.factor == 1)
    out.append(f'<line x1="{x(now):.1f}" x2="{x(now):.1f}" y1="{top}" y2="{h - bottom}" stroke="var(--axis)" stroke-dasharray="2 4"/>')
    for i, p in enumerate(points):
        out.append(f'<text x="{x(i):.1f}" y="{h - bottom + 19}" text-anchor="middle">{p.docs}</text>')
    out.append(f'<text x="{x(now):.1f}" y="{h - 8}" text-anchor="middle">today</text><text x="{w - right:.1f}" y="{h - 8}" text-anchor="end">documents, projected</text>')
    ends = []
    for var, name, get in (("--s1", "Search-based", lambda p: p.rag), ("--s2", "Full-context", lambda p: p.full_context)):
        for a, b, dash in ((0, now, ""), (now, n - 1, ' stroke-dasharray="6 5"')):
            pts = " ".join(f"{x(i):.1f},{y(get(points[i])):.1f}" for i in range(a, b + 1))
            out.append(f'<polyline points="{pts}" fill="none" stroke="var({var})" stroke-width="2"{dash}/>')
        for i, p in enumerate(points):
            out.append(f'<circle cx="{x(i):.1f}" cy="{y(get(p)):.1f}" r="4.5" fill="var({var})" stroke="var(--card)" stroke-width="2"/>')
        ends.append([y(get(points[-1])), f"{name} {pct(get(points[-1]))}"])
    if abs(ends[0][0] - ends[1][0]) < 18:
        hi, lo = sorted(ends, key=lambda t: t[0])
        lo[0] = hi[0] + 18
    out += [f'<text class="lab" x="{w - right + 12}" y="{yy + 4:.1f}">{t}</text>' for yy, t in ends]
    step = (w - left - right) / max(1, n - 1)
    for i, p in enumerate(points):
        tip = (f"{p.docs} documents, about {p.tokens:,} tokens\nSearch-based {pct(p.rag)}\nFull-context {pct(p.full_context)}"
               + ("\nProjected" if p.extrapolated else ""))
        out.append(f'<rect class="hit" x="{x(i) - step / 2:.1f}" y="{top}" width="{step:.1f}" height="{h - top - bottom}"><title>{e(tip)}</title></rect>')
    key = '<div class="key"><span><i style="background:var(--s1)"></i>Search-based (RAG)</span><span><i style="background:var(--s2)"></i>Full-context</span></div>'
    return key + "".join(out) + "</svg>"


def render(r: dict) -> str:
    a, s, fit, k = r["advice"], r["search"], r["fit"], r["k"]
    lo, hi = s.interval(k)
    kinds: dict[str, list] = {}
    for f in r["findings"]:
        kinds.setdefault(f.kind, []).append(f)
    P = [f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(r["title"])}</title><style>{CSS}</style></head><body><main>']
    P.append(f'<h1>{e(r["title"])}</h1><p class="sub">Knowledge Readiness Check, {r["today"].isoformat()}</p>')
    P.append(f'<div class="card advice"><b>{e(a.headline)}</b>Recommended setup: {e(a.choice)}. Confidence: {a.confidence}.<ul>'
             + "".join(f"<li>{e(x)}</li>" for x in a.reasons) + "</ul></div>")
    issues = sum(1 for f in r["findings"] if f.kind != "undated")
    P.append('<div class="tiles">'
             f'<div><strong>{len(r["docs"])}</strong>documents read</div>'
             f'<div><strong>{r["tokens"]:,}</strong>tokens ({e(r["counter"].label)})</div>'
             f'<div><strong>{pct(s.rate(k))}</strong>right document in top {k} ({pct(lo)} to {pct(hi)})</div>'
             f'<div><strong>{issues}</strong>document problems to look at</div></div>')

    P.append("<h2>What to fix first</h2>")
    if not kinds:
        P.append("<p>No problems found by the automatic checks.</p>")
    for i, (kind, fs) in enumerate(kinds.items(), 1):
        name, why = KIND[kind]
        P.append(f'<h3>{i}. {name} ({len(fs) if kind != "undated" else len(fs[0].docs)})</h3><p>{why}</p>'
                 + _table(["Documents", "What we saw"], [(", ".join(f.docs[:12]) + (" and more" if len(f.docs) > 12 else ""), f.detail) for f in fs[:25]]))
        if len(fs) > 25:
            P.append(f'<p class="note">Showing 25 of {len(fs)}.</p>')
    if r["skipped"]:
        P.append(f'<p class="note">{len(r["skipped"])} files were skipped because of their type: {e(", ".join(r["skipped"][:10]))}.</p>')

    P.append("<h2>Does everything fit in the model?</h2>")
    P.append(_table(["Model limit (tokens)", "Room for documents", "Documents that fit", "Test questions covered"],
                    [(f"{f.limit:,}", f"{f.budget:,}", f"{len(f.included)} of {f.total_docs}", pct(f.coverage)) for f in r["fits"]], (0, 1, 2, 3)))

    P.append("<h2>Can the search find the right document?</h2>")
    P.append(_table(["Search method", "Top 1", "Top 3", "Top 5", "Top 10", "MRR"],
                    [(LABELS[x.method], *(pct(x.rate(i)) for i in (1, 3, 5, 10)), f"{x.mrr:.2f}") for x in r["methods"]], (1, 2, 3, 4, 5)))
    P.append(f'<p class="note">{s.n} questions. The recommendation uses "{e(LABELS[s.method])}", chosen before the test. MRR is 1.00 when the right document is always first. '
             f'On average {pct(r["overlap"])} of the words in a question also appear in its source document. The higher this is, the easier the test was for keyword search.'
             + (" No meaning-based search was tested." if all(x.method != "embeddings" for x in r["methods"]) else "") + "</p>")
    missed = [q for q in r["questions"] if q.id in s.ranks and not (s.ranks[q.id] and s.ranks[q.id] <= k)]
    if missed:
        P.append(f"<h3>Questions the search missed ({len(missed)})</h3>" + _table(["Question", "Answer is in"], [(q.question, ", ".join(q.sources)) for q in missed[:20]]))

    ans = r.get("answers")
    if ans and ans.rows:
        P.append("<h2>Real answers, both ways</h2>")
        rows = []
        for p, name in (("rag", "Search-based"), ("full", "Full-context")):
            acc, (l, h), n = ans.accuracy(p)
            (c1, n1), (c0, n0) = ans.split(p)
            rows.append((name, pct(acc), f"{pct(l)} to {pct(h)}", n, f"{c1} of {n1}", f"{c0} of {n0}"))
        P.append(_table(["Setup", "Correct", "95% interval", "Questions", "Correct when the model saw the source", "Correct when it did not"], rows, (1, 2, 3, 4, 5)))
        P.append(f'<p class="note">Model: {e(ans.model)}. Context limit {fit.limit:,} tokens. Graded by {e(ans.grader)}. Check a sample of the grades by hand before quoting these numbers.</p>')

    P.append("<h2>What happens as the documents grow?</h2>")
    P.append(f'<div class="card">{growth_chart(r["growth"])}</div>')
    P.append(_table(["Documents", "Tokens", f"Source found in top {k}", "Search-based correct", "Full-context correct", "Basis"],
                    [(p.docs, f"{p.tokens:,}", pct(p.hit), pct(p.rag), pct(p.full_context), "projected" if p.extrapolated else "search measured") for p in r["growth"]], (0, 1, 2, 3, 4)))
    P.append(f'<p class="note">This is an estimate for a {fit.limit:,} token limit, not a promise. Search quality up to today was measured on this folder. Larger sizes continue the trend. The curve assumes average document order, so its value for today can differ from the tested answers. '
             f'The step from "source found" to "answer correct" uses {e(r["rates_label"])}.</p>')

    P.append("<h2>What this check cannot tell you</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in a.cautions))
    P.append(f"<li>The thesis rates come from one small model (Qwen3-4B), a 5,000 token limit set by the hardware, English news articles, and questions whose answer sits in one article. "
             f"There, the model was right {pct(THESIS['full_in'])} of the time when the article was in its context and {pct(THESIS['full_out'])} when it was cut off.</li>"
             "<li>Speed, cost, access rights and questions that need several documents were not tested.</li>"
             "<li>Conflicts, copies and dates are found by rules. A person has to confirm them.</li></ul>")
    if r["question_problems"]:
        by: dict[str, list] = {}
        for i, msg in r["question_problems"]:
            by.setdefault(msg, []).append(i)
        P.append("<h2>Notes on the question set</h2>" + _table(["Note", "Questions"], [(m, ", ".join(v[:30])) for m, v in by.items()]))
    P.append("</main></body></html>")
    return "\n".join(P)
