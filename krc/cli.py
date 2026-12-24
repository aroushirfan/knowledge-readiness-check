"""Command line: krc check, krc questions, krc agreement."""
import argparse
import csv
import json
import sys
from datetime import date, datetime
from pathlib import Path

from . import answers as ans
from . import decide, evaluate, health, loader, questions, report
from .stats import agreement
from .text import TokenCounter


def _copies(findings):
    same = {}
    for f in findings:
        if f.kind == "duplicate":
            for i in f.docs:
                same[i] = set(f.docs)
    return same


def _save_answers(result, path):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pipeline", "question", "reference", "answer", "source_seen", "correct", "human"])
        for r in result.rows:
            w.writerow([r.id, r.pipeline, r.question, r.reference, r.answer, r.source_seen, r.correct, ""])


def check(a):
    corpus = loader.load_folder(a.folder)
    if not corpus.documents:
        raise SystemExit("No txt, md, pdf or docx files found.")
    qs = questions.load(a.questions)
    counter = TokenCounter(a.chars_per_token, a.tiktoken)
    findings = health.check(corpus.documents, a.today, a.stale_months)
    same = _copies(findings)
    docs = [d for d in corpus.documents if d.text]
    if not evaluate.usable(qs, docs):
        raise SystemExit("None of the questions point to a document in this folder. Check the 'sources' column.")
    kw = {"embed_model": a.embed_model} if a.embed_model else {}
    names = ["bm25", "tfidf", "chars", "hybrid"] + (["embeddings"] if a.embed_model else [])
    methods = [evaluate.evaluate_search(docs, qs, m, same, **(kw if m == "embeddings" else {})) for m in names]
    search = next(m for m in methods if m.method == a.search)
    kw = kw if a.search == "embeddings" else {}
    limits = sorted({a.context, *a.compare})
    fits = [evaluate.context_fit(docs, qs, n, counter, a.reserve, same) for n in limits]
    fit = next(f for f in fits if f.limit == a.context)

    result, rates, label = None, None, "accuracy rates from the thesis, not from this company"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.answers:
        llm = ans.LLM(allow_external=a.allow_external)
        print(f"Asking {llm.model} at {llm.base}")
        result = ans.run(docs, qs, llm, counter, a.context, a.k, a.search, a.reserve, same, a.judge,
                         lambda s: print(f"\r{s}   ", end="", flush=True), **kw)
        print()
        _save_answers(result, out / "answers.csv")
        rates = {}
        for pipe, seen, unseen in (("full", "full_in", "full_out"), ("rag", "rag_hit", "rag_miss")):
            for key, (c, n) in zip((seen, unseen), result.split(pipe)):
                if n >= 10:  # too few answers to replace the thesis rate
                    rates[key] = c / n
        if rates:
            label = f"rates measured here with {result.model}" + ("" if len(rates) == 4 else ", filled in with thesis rates where fewer than 10 answers were available")
    grow = evaluate.growth(docs, qs, a.context, counter, a.k, a.search, a.reserve, rates, same_as=same, full_hit=search.rate(a.k), **kw)
    used = evaluate.usable(qs, docs)
    tokens = sum(counter.count(d.text) for d in docs)
    advice = decide.decide(tokens, fit, search, a.k, a.growth / 100, sum(not q.verified for q in used), result)
    data = dict(title=a.title or f"{Path(a.folder).resolve().name}", today=a.today, docs=corpus.documents, tokens=tokens, counter=counter,
                skipped=corpus.skipped, findings=findings, questions=used, question_problems=questions.problems(qs, corpus),
                overlap=questions.wording_overlap(used, corpus), methods=methods, search=search, k=a.k, fits=fits, fit=fit,
                growth=grow, answers=result, advice=advice, rates_label=label)
    (out / "report.html").write_text(report.render(data), encoding="utf-8")
    summary = {
        "documents": len(corpus.documents), "tokens": tokens, "token_method": counter.label, "context_limit": a.context,
        "fits": fit.fits, "question_coverage": round(fit.coverage, 4), "questions": search.n,
        "search": {m.method: {**{f"hit@{k}": round(m.rate(k), 4) for k in evaluate.KS}, "mrr": round(m.mrr, 4)} for m in methods},
        "findings": {k: sum(f.kind == k for f in findings) for k in health.PRIORITY},
        "advice": advice.choice, "confidence": advice.confidence,
        "growth": [vars(p) for p in grow],
    }
    if result:
        summary["answers"] = {p: dict(zip(("accuracy", "ci95", "n"), result.accuracy(p))) for p in ("rag", "full")}
        summary["answers"]["mcnemar"] = dict(zip(("rag_only", "full_only", "p"), result.p_value()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lo, hi = search.interval(a.k)
    print(f"{len(corpus.documents)} documents, {tokens:,} tokens, limit {a.context:,}, fits: {'yes' if fit.fits else 'no'}")
    print(f"Search finds the source in the top {a.k}: {search.rate(a.k):.0%} ({lo:.0%} to {hi:.0%}, {search.n} questions)")
    if result:
        for p in ("rag", "full"):
            acc, (l, h), n = result.accuracy(p)
            print(f"{p}: {acc:.0%} correct ({l:.0%} to {h:.0%}, n={n})")
    print(f"Problems: {', '.join(f'{v} {k}' for k, v in summary['findings'].items() if v) or 'none'}")
    print(f"Advice: {advice.headline} [{advice.choice}, confidence {advice.confidence}]")
    print(f"Report: {(out / 'report.html').resolve()}")


def template(a):
    """An empty question sheet, one row per document, ready to fill in by hand."""
    corpus = loader.load_folder(a.folder)
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists already. Add --force to replace it.")
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "answer", "sources", "accept", "verified"])
        n = 0
        for d in corpus.documents:
            if len(d.text.split()) >= 15:
                for _ in range(a.per_doc):
                    n += 1
                    w.writerow([f"q{n:03d}", "", "", d.id, "", "no"])
    print(f"{n} empty rows in {out}. Write questions the way a colleague would ask them, then set verified to yes.")


def agree(a):
    """Compare the automatic grades with the 'human' column of answers.csv."""
    with open(a.file, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["human"].strip()]
    if not rows:
        raise SystemExit("Fill the 'human' column with yes or no first.")
    po, kappa = agreement([r["correct"] == "True" for r in rows], [questions._truthy(r["human"]) for r in rows])
    print(f"{len(rows)} answers checked by hand. Agreement {po:.1%}, Cohen's kappa {kappa:.2f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="krc", description="Knowledge Readiness Check")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="run the check and write an HTML report")
    c.add_argument("folder")
    c.add_argument("questions", help="CSV or JSONL with question, answer, sources, verified")
    c.add_argument("--out", default="out")
    c.add_argument("--title")
    c.add_argument("--context", type=int, default=32768, help="context limit of the model you plan to use, in tokens")
    c.add_argument("--compare", type=int, nargs="*", default=[8192, 32768, 128000], help="other limits to show in the report")
    c.add_argument("--reserve", type=int, default=1500, help="tokens kept free for instructions and the answer")
    c.add_argument("--growth", type=float, default=30, help="expected growth of the documents, percent a year")
    c.add_argument("--search", default="hybrid", choices=["bm25", "tfidf", "chars", "hybrid", "embeddings"])
    c.add_argument("--embed-model", help="also test embeddings with this sentence-transformers model")
    c.add_argument("-k", type=int, default=5, help="how many results the model would read")
    c.add_argument("--chars-per-token", type=float, default=4.0)
    c.add_argument("--tiktoken", action="store_true", help="count tokens with tiktoken instead of estimating")
    c.add_argument("--stale-months", type=int, default=24)
    c.add_argument("--today", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), default=date.today())
    c.add_argument("--answers", action="store_true", help="let a model answer the questions (see KRC_LLM_BASE_URL)")
    c.add_argument("--judge", action="store_true", help="grade with the model instead of text matching")
    c.add_argument("--allow-external", action="store_true", help="document text may be sent to a server that is not this computer")
    c.set_defaults(run=check)
    q = sub.add_parser("questions", help="make an empty question sheet for a folder")
    q.add_argument("folder")
    q.add_argument("--out", default="questions.csv")
    q.add_argument("--per-doc", type=int, default=2)
    q.add_argument("--force", action="store_true")
    q.set_defaults(run=template)
    g = sub.add_parser("agreement", help="compare automatic grades with your own")
    g.add_argument("file")
    g.set_defaults(run=agree)
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if a.cmd == "check" and a.search == "embeddings" and not a.embed_model:
        a.embed_model = "BAAI/bge-m3"
    try:
        a.run(a)
    except (FileNotFoundError, ValueError, RuntimeError, PermissionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0
