"""Turn the thesis data into a folder and question set this tool can read.

The article texts belong to their publishers, so everything is written to private/, which git ignores.
Run: python demo/from_thesis.py <folder with week1.json, week2.json, week3.json, qa_progress.jsonl, ...>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from krc.evaluate import THESIS


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main(src):
    src, out = Path(src), Path(__file__).parent.parent / "private" / "thesis"
    results = rows(src / "pipeline_results.jsonl")
    verdict = {(r["qa_id"], r["batch"], r["pipeline"]): str(r["correct"]) == "True" for r in rows(src / "judge_progress.jsonl")}
    for week in ("week1", "week2", "week3"):
        folder = out / week
        folder.mkdir(parents=True, exist_ok=True)
        for i, a in enumerate(json.loads((src / f"{week}.json").read_text(encoding="utf-8"))):
            (folder / f"article_{i:04d}.txt").write_text(f"{a['title']}\n\n{a['text']}", encoding="utf-8")
        with (out / f"{week}.jsonl").open("w", encoding="utf-8") as f:
            for r in results:
                if r["batch"] == week and r["pipeline"] == "rag":
                    f.write(json.dumps({"id": r["qa_id"], "question": r["question"], "answer": r["reference_answer"],
                                        "sources": [r["source_article_id"] + ".txt"], "verified": False}) + "\n")

    # Does "covered x rate_in + not covered x rate_out" explain the drop? Fit on weeks 1 and 2, predict week 3.
    seen = defaultdict(lambda: [0, 0])
    for r in results:
        if r["pipeline"] == "cag":
            s = seen[r["batch"], str(r["source_article_included"]) == "True"]
            s[0] += verdict[r["qa_id"], r["batch"], "cag"]
            s[1] += 1
    fit = {inside: [sum(seen[w, inside][j] for w in ("week1", "week2")) for j in (0, 1)] for inside in (True, False)}
    rate = {k: c / n for k, (c, n) in fit.items()}
    c_in, n_in = seen["week3", True]
    c_out, n_out = seen["week3", False]
    n = n_in + n_out
    print(f"Fitted on 30 and 75 articles: {rate[True]:.1%} when the article is in the context, {rate[False]:.1%} when cut off")
    print(f"369 articles, full-context: predicted {(n_in * rate[True] + n_out * rate[False]) / n:.1%}, observed {(c_in + c_out) / n:.1%}")
    print(f"Rates used by the tool (75 and 369 pooled): {', '.join(f'{k} {v:.1%}' for k, v in THESIS.items())}")
    print(f"Written to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
