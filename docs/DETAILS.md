# Knowledge Readiness Check, details for developers

The simple version is in the [README](../README.md).

A company wants an AI assistant that answers from its own documents. This tool checks a sample of those documents and answers three questions.

1. Which documents will cause wrong answers? It looks for conflicts, copies, old versions, stale and unreadable files.
2. Which setup fits? The assistant can search for the right document first (RAG), read everything at once (full-context), or do a bit of both.
3. What happens when the documents grow?

You get one HTML report. No API key is needed, and nothing leaves the computer unless you allow it.

It grew out of my bachelor's thesis at Metropolia, [Comparing RAG and CAG](https://urn.fi/URN:NBN:fi:amk-2026112332156).

## Try it

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
.venv/Scripts/krc check demo/corpus demo/questions.jsonl --context 5000 --today 2026-12-24
```

Then open `out/report.html`. On Mac and Linux the folder is `.venv/bin`.

The demo company, Lumivaara Pumps Oy, is made up. So are its 44 documents and 62 questions. I planted the problems on purpose so I could see whether the tool finds them.

## Your own documents

```
krc questions my-folder --out questions.csv
krc check my-folder questions.csv --context 32768 --growth 30
```

The first command makes an empty sheet. Write questions the way a colleague would ask them, add the answer, and set `verified` to yes after a person has checked it. The result is only as good as these questions.

Useful options are `--compare` for other context limits, `-k` for how many results the model reads, and `--embed-model BAAI/bge-m3` to test meaning-based search (`pip install -e ".[embeddings]"`).

## Test real answers

Any OpenAI-compatible server works, for example llama.cpp on the same computer.

```
$env:KRC_LLM_BASE_URL = "http://127.0.0.1:8080/v1"
krc check demo/corpus demo/questions.jsonl --context 5000 --answers
krc agreement out/answers.csv
```

A server on another machine is refused until you add `--allow-external`, because document text would leave the computer. The last command compares the automatic grades with your own, after you fill in the `human` column.

## Results so far

**Fictional demo, 44 documents, 62 questions, 5,000 token limit.** The full report is in [demo/example-report.html](../demo/example-report.html).

- All planted problems were found. That is 2 conflicts, 2 empty files, 1 old version, 4 stale files, 1 copy and 2 files without a date. I planted them myself, so this shows the checks work and not how many problems they would miss in a real folder.
- Search put the right document in the top 5 for 87% of the questions (95% interval 77% to 93%). It missed questions in other words, such as "vacation" for "holiday".
- A very small local model (Qwen3.5-0.8B) answered all questions both ways. **It was a tie, 39 of 62 each.** They failed in different ways. Full-context got 39 of 46 right when the document fitted and 0 of 16 when it was cut off. Search-based got 39 of 54 right when the document was found and 0 of 8 when it was not.
- Reading all 124 answers showed one correct answer graded as wrong, and a few graded as correct that also contained a wrong detail. Text matching is a rough grader.

**Thesis data, up to 369 news articles and 670 questions.**

| Articles | BM25 hit@5 | Default search hit@5 | bge-m3 in the thesis |
|---|---|---|---|
| 30 | 100% | 100% | 96.3% |
| 75 | 97.8% | 97.8% | 97.8% |
| 369 | 98.7% | 98.7% | 96.9% |

Keyword search did at least as well as embeddings here. The questions were generated from the articles and share their words, so do not expect this from real users.

The growth model was fitted on 30 and 75 articles only. It predicted 14.2% correct for full-context with 369 articles, and the thesis measured 12.5%.

The article texts belong to their publishers and are not in this repository. `demo/from_thesis.py` rebuilds the test from the thesis data folder.

## How it decides

| Situation | Advice |
|---|---|
| Everything fits, and still will in two years | full-context |
| Everything fits now but will not later | hybrid, start with everything and build search |
| It does not fit | search-based |
| It does not fit, and search finds the source less than 85% of the time | fix the search first, or keep the most used documents always in the context |

Confidence is never higher than medium. It stays low when answers were not tested, when there are fewer than 50 questions, or when some were not checked by a person.

## Limits

- The growth curve uses answer rates from my thesis unless you test real answers. Those come from one small model (Qwen3-4B), a 5,000 token limit set by the hardware, English news articles, and questions whose answer sits in one article.
- The 85% line is my judgement, not a research result.
- Keyword search looks better when questions reuse the words in the documents. The report shows how much they overlap.
- Conflicts are found by comparing numbers in similar sentences. It misses conflicts written in very different words, and it can flag two sentences that are both right.
- Tokens are estimated from characters. Use `--tiktoken` or `--chars-per-token` for a closer count.
- Speed, cost, access rights and questions that need several documents are not tested.

## Tests

```
.venv/Scripts/python -m pytest
```

The statistics are tested against the numbers printed in the thesis.
