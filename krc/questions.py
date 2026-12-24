"""Load and sanity-check the question set."""
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from .loader import Corpus
from .text import words


@dataclass
class Question:
    id: str
    question: str
    answer: str
    sources: list[str]
    verified: bool = False
    accept: list[str] = field(default_factory=list)  # other wordings that also count as correct


def _truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "x"}


def _list(v) -> list[str]:
    return [str(x).strip() for x in (v if isinstance(v, list) else str(v or "").split(";")) if str(x).strip()]


def load(path: str | Path) -> list[Question]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    out = []
    for i, r in enumerate(rows, 1):
        if not (r.get("question") or "").strip():
            raise ValueError(f"{p.name}, row {i}: no question text")
        src = _list(r.get("sources") or r.get("source"))
        out.append(
            Question(str(r.get("id") or f"q{i:03d}"), r["question"].strip(), str(r.get("answer") or "").strip(),
                     src, _truthy(r.get("verified", "")), _list(r.get("accept")))
        )
    if len({q.id for q in out}) != len(out):
        raise ValueError(f"{p.name}: question ids must be unique")
    return out


def problems(questions: list[Question], corpus: Corpus) -> list[tuple[str, str]]:
    """Things a person should look at before trusting the scores."""
    docs, out = corpus.by_id(), []
    for q in questions:
        if not q.sources:
            out.append((q.id, "No source document given"))
        missing = [s for s in q.sources if s not in docs]
        if missing:
            out.append((q.id, f"Source not in the folder: {', '.join(missing)}"))
        elif q.sources and q.answer:
            have = set(words(" ".join(docs[s].text for s in q.sources)))
            wordings = [w for w in (words(a) for a in [q.answer, *q.accept]) if w]
            if all(sum(w in have for w in ws) / len(ws) < 0.5 for ws in wordings):
                out.append((q.id, "Most words of the answer do not appear in the source, check it by hand"))
        if not q.answer:
            out.append((q.id, "No reference answer"))
        if not q.verified:
            out.append((q.id, "Not marked as checked by a person"))
    return out


def wording_overlap(questions: list[Question], corpus: Corpus) -> float:
    """Average share of question words that also appear in the source document.

    Close to 1 means the questions copy the documents, which flatters keyword search.
    """
    docs, shares = corpus.by_id(), []
    for q in questions:
        have = set(words(" ".join(docs[s].text for s in q.sources if s in docs)))
        want = set(words(q.question))
        if have and want:
            shares.append(len(want & have) / len(want))
    return sum(shares) / len(shares) if shares else 0.0
