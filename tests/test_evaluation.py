import pytest

from krc import decide, evaluate, questions
from krc.evaluate import SearchResult
from krc.loader import Corpus, Document
from krc.questions import Question
from krc.retrieval import Index
from krc.stats import agreement, mcnemar_exact, wilson
from krc.text import TokenCounter

DOCS = [
    Document("cats", "Cats", "Cats sleep for sixteen hours and like fish."),
    Document("dogs", "Dogs", "Dogs need three walks a day and like meat."),
    Document("fish", "Goldfish", "Goldfish live in cold water without a heater."),
]
QS = [Question("1", "How long do cats sleep?", "sixteen hours", ["cats"], True),
      Question("2", "How many walks do dogs need?", "three", ["dogs"], True),
      Question("3", "Goldfish water temperature?", "cold", ["fish"], True)]


# These numbers are printed in the thesis tables, so the statistics must reproduce them.
@pytest.mark.parametrize("c,n,lo,hi", [(48, 54, 77.8, 94.8), (75, 135, 47.1, 63.7), (619, 670, 90.1, 94.2), (84, 670, 10.2, 15.3)])
def test_wilson_matches_thesis(c, n, lo, hi):
    a, b = wilson(c, n)
    assert (round(a * 100, 1), round(b * 100, 1)) == (lo, hi)


def test_mcnemar_matches_thesis():
    assert mcnemar_exact(1, 3) == 0.625
    assert mcnemar_exact(54, 5) == pytest.approx(1.9067358802971057e-11)
    assert mcnemar_exact(540, 5) == pytest.approx(6.894738295836982e-153)


def test_no_data_means_no_knowledge():
    assert wilson(0, 0) == (0, 1) and mcnemar_exact(0, 0) == 1


def test_kappa():
    assert agreement([True, False], [True, False]) == (1, 1)
    assert agreement([True, True, False, False], [True, False, True, False]) == (0.5, 0)


@pytest.mark.parametrize("method", ["bm25", "tfidf", "chars", "hybrid"])
def test_every_search_method_finds_easy_answers(method):
    r = evaluate.evaluate_search(DOCS, QS, method)
    assert r.rate(1) == 1 and r.mrr == 1


def test_character_search_handles_finnish_endings():
    docs = [Document("a", "Lomat", "Kesälomatoiveet kirjataan kalenteriin."), Document("b", "Matkat", "Matkalaskut lähetetään ajoissa.")]
    assert Index(docs, "chars").search("kesälomatoiveiden kirjaus")[0] == "a"


def test_unknown_words_and_unknown_method():
    assert Index(DOCS, "bm25").search("zzz") == []
    with pytest.raises(ValueError):
        Index(DOCS, "magic")


def test_hit_rate_and_mrr():
    r = SearchResult("x", {"a": 1, "b": 4, "c": None, "d": 2})
    assert (r.hits(1), r.hits(3), r.hits(5)) == (1, 2, 3)
    assert r.mrr == pytest.approx((1 + 0.25 + 0.5) / 4)


def test_a_copy_of_the_source_counts():
    docs = [Document("copy", "Cats", DOCS[0].text), *DOCS[1:], DOCS[0]]
    assert evaluate.evaluate_search(docs, QS[:1], "bm25").ranks["1"] == 2
    assert evaluate.evaluate_search(docs, QS[:1], "bm25", {"cats": {"cats", "copy"}}).ranks["1"] == 1


def test_context_fills_in_order_and_stops():
    docs = [Document(str(i), "t", "x" * 400) for i in range(5)]
    qs = [Question(str(i), "q", "a", [str(i)]) for i in range(5)]
    f = evaluate.context_fit(docs, qs, 1250, TokenCounter(4), reserve=1000)
    assert f.included == ["0", "1"] and not f.fits and f.coverage == 0.4
    assert evaluate.context_fit(docs, qs, 1500, TokenCounter(4), reserve=1000).fits
    assert evaluate.context_fit(docs, qs, 500, TokenCounter(4), reserve=1000).included == []


def test_growth_never_promises_improvement():
    g = evaluate.growth(DOCS, QS, 1600, TokenCounter(4), k=1, reserve=1500, ahead=(2, 16, 1024))
    ahead = [p for p in g if p.extrapolated]
    now = next(p for p in g if p.factor == 1)
    assert all(p.hit <= now.hit for p in ahead) and all(0 <= p.hit <= 1 for p in g)
    assert ahead[-1].full_context < 0.05 < now.full_context


def test_coverage_model_reproduces_thesis_drop():
    """5,000 tokens of room and 42,565 tokens of news gave 12.5 percent in the thesis."""
    r, cov = evaluate.THESIS, 5000 / 42565
    assert cov * r["full_in"] + (1 - cov) * r["full_out"] == pytest.approx(0.125, abs=0.01)


def advice(tokens, limit, hits, n=100, growth=0.0, coverage=0.1, unverified=0, answers=None):
    budget = limit - 1500
    fits = tokens <= budget
    f = evaluate.ContextFit(limit, budget, ["d"] * (10 if fits else 1), 10, round(coverage * n), n)
    s = SearchResult("bm25", {str(i): 1 if i < hits else None for i in range(n)})
    return decide.decide(tokens, f, s, 5, growth, unverified, answers)


def test_decisions():
    assert advice(3000, 32768, 95).choice == "full-context"
    assert advice(25000, 32768, 95, growth=0.5).choice == "hybrid"
    assert advice(90000, 32768, 95).choice.startswith("search")
    weak = advice(90000, 32768, 50)
    assert weak.choice.startswith("search") and "fix the search first" in weak.headline
    assert advice(40000, 32768, 50, coverage=0.7).choice == "hybrid"


def test_confidence_stays_low_without_measured_answers():
    a = advice(3000, 32768, 95)
    assert a.confidence == "low" and any("not tested with a model" in c for c in a.cautions)


def test_large_full_context_gets_a_warning():
    assert any("Fitting is not the same" in c for c in advice(20000, 32768, 95).cautions)


def test_months_until():
    assert decide.months_until(1000, 2000, 1.0) == pytest.approx(12)
    assert decide.months_until(3000, 2000, 0.3) == 0
    assert decide.months_until(1000, 2000, 0) is None


def test_question_file_checks(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("id,question,answer,sources,verified\n1,How long do cats sleep?,sixteen hours,cats,yes\n2,Q?,purple elephants,dogs,no\n3,Q?,a,nowhere,yes\n", encoding="utf-8")
    qs = questions.load(p)
    msgs = {(i, m[:20]) for i, m in questions.problems(qs, Corpus(DOCS))}
    assert not [1 for i, _ in msgs if i == "1"]
    assert ("2", "Most words of the an") in msgs and ("2", "Not marked as checke") in msgs and ("3", "Source not in the fo") in msgs


def test_duplicate_ids_and_missing_text_are_refused(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"id":1,"question":"a"}\n{"id":1,"question":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        questions.load(p)
    p.write_text('{"id":1,"question":" "}', encoding="utf-8")
    with pytest.raises(ValueError, match="no question"):
        questions.load(p)
