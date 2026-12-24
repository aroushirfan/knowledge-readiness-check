"""Measure search quality, context fit, and what happens as the document set grows."""
import random
from dataclasses import dataclass
from math import log2

from .loader import Document
from .questions import Question
from .retrieval import Index
from .stats import wilson
from .text import TokenCounter

KS = (1, 3, 5, 10)

# Measured in the thesis (Qwen3-4B, English AI news, one article per question, 5,000-token context).
# Pooled over the 75 and 369 article batches. Used only when answers were not measured here.
THESIS = {
    "full_in": (73 + 73) / 160,  # answer correct when the source was in the context
    "full_out": (2 + 11) / 645,  # answer correct when the source had been cut off
    "rag_hit": (123 + 614) / 781,  # answer correct when search found the source
    "rag_miss": (1 + 5) / 24,  # answer correct when search missed it
}


@dataclass
class SearchResult:
    method: str
    ranks: dict[str, int | None]  # question id -> rank of the first correct document

    @property
    def n(self) -> int:
        return len(self.ranks)

    def hits(self, k: int) -> int:
        return sum(1 for r in self.ranks.values() if r and r <= k)

    def rate(self, k: int) -> float:
        return self.hits(k) / self.n if self.n else 0.0

    def interval(self, k: int) -> tuple[float, float]:
        return wilson(self.hits(k), self.n)

    @property
    def mrr(self) -> float:
        return sum(1 / r for r in self.ranks.values() if r) / self.n if self.n else 0.0


def usable(questions: list[Question], docs: list[Document]) -> list[Question]:
    ids = {d.id for d in docs if d.text}
    return [q for q in questions if any(s in ids for s in q.sources)]


def evaluate_search(docs, questions, method="hybrid", same_as=None, **kw) -> SearchResult:
    """`same_as` maps a document to its exact copies, so finding a copy counts as finding it."""
    same_as = same_as or {}
    index = Index(docs, method, **kw)
    ranks = {}
    for q in usable(questions, docs):
        good = {c for s in q.sources for c in same_as.get(s, {s})}
        found = index.search(q.question, max(KS))
        ranks[q.id] = next((i for i, d in enumerate(found, 1) if d in good), None)
    return SearchResult(method, ranks)


@dataclass
class ContextFit:
    limit: int
    budget: int  # what is left for documents after the reserve
    included: list[str]
    total_docs: int
    covered: int  # questions with a source inside the context
    questions: int

    @property
    def fits(self) -> bool:
        return len(self.included) == self.total_docs

    @property
    def coverage(self) -> float:
        return self.covered / self.questions if self.questions else 0.0


def context_fit(docs, questions, limit: int, counter: TokenCounter, reserve: int = 1500, same_as=None) -> ContextFit:
    """Fill the context in folder order until the first document that does not fit, like the thesis did."""
    same_as = same_as or {}
    budget, used, inc = max(0, limit - reserve), 0, []
    for d in docs:
        n = counter.count(d.text)
        if used + n > budget:
            break
        used += n
        inc.append(d.id)
    have, qs = set(inc), usable(questions, docs)
    cov = sum(1 for q in qs if any(c in have for s in q.sources for c in same_as.get(s, {s})))
    return ContextFit(limit, budget, inc, len(docs), cov, len(qs))


@dataclass
class GrowthPoint:
    factor: float  # 1.0 = the folder as it is today
    docs: int
    tokens: int
    hit: float | None
    full_context: float
    rag: float | None
    extrapolated: bool


def growth(docs, questions, limit, counter, k=5, method="hybrid", reserve=1500, rates=None, repeats=8, seed=7,
           fractions=(0.25, 0.5, 0.75), ahead=(2, 4, 8), same_as=None, full_hit=None, **kw) -> list[GrowthPoint]:
    """Measure search on random smaller folders, then extend the trend to larger ones.

    Points up to factor 1 are measured. Points beyond are a straight line in log2(size) through
    them, never allowed to rise. Full-context accuracy is always modelled from coverage:
    accuracy = covered x rate_in + not covered x rate_out.
    """
    r = {**THESIS, **(rates or {})}
    rng, qs = random.Random(seed), usable(questions, docs)
    total = sum(counter.count(d.text) for d in docs)
    budget = max(0, limit - reserve)

    def full(tokens):
        cov = min(1.0, budget / tokens) if tokens else 1.0
        return cov * r["full_in"] + (1 - cov) * r["full_out"]

    def rag(hit):
        return hit * r["rag_hit"] + (1 - hit) * r["rag_miss"]

    pts = []
    for f in fractions:
        size, rates_seen = max(2, round(f * len(docs))), []
        for _ in range(repeats):
            sub = rng.sample(docs, size)
            here = usable(qs, sub)
            if here:  # a sample of questions keeps large folders fast
                here = rng.sample(here, min(len(here), 100))
                rates_seen.append(evaluate_search(sub, here, method, same_as, **kw).rate(k))
        if rates_seen:
            h = sum(rates_seen) / len(rates_seen)
            pts.append(GrowthPoint(f, size, round(total * f), h, full(total * f), rag(h), False))
    h = full_hit if full_hit is not None else evaluate_search(docs, qs, method, same_as, **kw).rate(k)
    pts.append(GrowthPoint(1.0, len(docs), total, h, full(total), rag(h), False))

    xs, ys = [log2(p.factor) for p in pts], [p.hit for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    var = sum((x - mx) ** 2 for x in xs)
    slope = min(0.0, sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var) if var else 0.0
    for f in ahead:
        e = max(0.0, h + slope * log2(f))
        pts.append(GrowthPoint(float(f), round(len(docs) * f), round(total * f), e, full(total * f), rag(e), True))
    return pts
