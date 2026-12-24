"""Turn the measurements into one recommendation with reasons and an honest confidence level."""
from dataclasses import dataclass, field
from math import log

from .evaluate import ContextFit, SearchResult

TESTED_CONTEXT = 5000  # the largest full context the thesis measured
GOOD_HIT = 0.85  # the search has to find the source at least this often


@dataclass
class Advice:
    choice: str  # "full-context", "search-based (RAG)" or "hybrid"
    headline: str
    confidence: str  # low, medium
    reasons: list[str] = field(default_factory=list)
    cautions: list[str] = field(default_factory=list)
    months_until_full: float | None = None


def months_until(tokens: int, budget: int, yearly_growth: float) -> float | None:
    """Months until the documents outgrow the context at a steady yearly growth rate."""
    if tokens > budget:
        return 0.0
    if yearly_growth <= 0 or tokens == 0:
        return None
    return 12 * log(budget / tokens) / log(1 + yearly_growth)


def decide(tokens: int, fit: ContextFit, search: SearchResult, k: int, yearly_growth: float, unverified: int,
           answers=None, horizon: int = 24) -> Advice:
    hit, (lo, hi), n = search.rate(k), search.interval(k), search.n
    left = months_until(tokens, fit.budget, yearly_growth)
    good, weak = lo >= GOOD_HIT, hit < GOOD_HIT
    reasons, cautions = [], []
    reasons.append(
        f"The documents are about {tokens:,} tokens and the model limit leaves room for {fit.budget:,}. "
        + ("Everything fits today." if fit.fits else f"Only {len(fit.included)} of {fit.total_docs} documents fit, "
           f"which covers {fit.coverage:.0%} of the test questions.")
    )
    if n:
        reasons.append(f"Search put the right document in its top {k} for {hit:.0%} of {n} questions "
                       f"(95% interval {lo:.0%} to {hi:.0%}).")
    if fit.fits and left is not None and left < horizon:
        reasons.append(f"At {yearly_growth:.0%} growth a year the documents stop fitting in about {left:.0f} months.")

    if fit.fits and (left is None or left >= horizon):
        choice = "full-context"
        head = "Give the model everything. The document set is small enough and stays that way for now."
    elif fit.fits:
        choice = "hybrid"
        head = "Start with everything in the context, and build search now, because you will outgrow it."
    elif weak and fit.coverage >= 0.5:
        choice = "hybrid"
        head = "Keep the most used documents always in the context, and improve search for the rest."
    else:
        choice = "search-based (RAG)"
        head = "Use search. The documents do not fit, and whatever is cut off cannot be answered."
        if weak:
            head = "Use search, but fix the search first. The documents do not fit, and search misses too much today."

    if answers is not None and answers.rows:
        (ra, rci, rn), (fa, fci, _) = answers.accuracy("rag"), answers.accuracy("full")
        a, b, p = answers.p_value()
        reasons.append(
            f"Measured with {answers.model}: search-based {ra:.0%} correct ({rci[0]:.0%} to {rci[1]:.0%}), full-context "
            f"{fa:.0%} ({fci[0]:.0%} to {fci[1]:.0%}) on the same {rn} questions. "
            + (f"The difference is unlikely to be chance (McNemar p = {p:.2g})." if p < 0.05
               else f"The difference could be chance (McNemar p = {p:.2g}).")
        )
        if p < 0.05 and ((a > b and choice == "full-context") or (b > a and choice.startswith("search"))):
            cautions.append(f"The measured answers favour {'search' if a > b else 'full-context'}, against the size-based "
                            "advice. Trust the measurement for this model and look at the wrong answers by hand.")
    else:
        cautions.append("Answers were not tested with a model here. The advice rests on size, search quality and "
                        "accuracy rates borrowed from the thesis.")
        if fit.fits and tokens > TESTED_CONTEXT:
            cautions.append(f"Fitting is not the same as answering well. The thesis only tested full contexts up to "
                            f"{TESTED_CONTEXT:,} tokens, so test real answers before relying on this.")
    if n < 30:
        cautions.append(f"Only {n} usable questions, so the intervals are wide. Aim for at least 50.")
    if unverified:
        cautions.append(f"{unverified} questions were not checked by a person.")
    if not good and not weak:
        cautions.append(f"Search looks good, but with this many questions it could still be below {GOOD_HIT:.0%}.")
    solid = n >= 50 and not unverified and answers is not None and (good or weak or choice == "full-context")
    return Advice(choice, head, "medium" if solid else "low", reasons, cautions, left)
