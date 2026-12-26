# Knowledge Readiness Check

A company wants an AI that answers questions from its own documents. **Are the documents ready for that?** This tool checks them and writes a report.

![The first page of a report about a made-up company](docs/report.png)

## The problem
If one document says "30 days to return it" and another says "14 days", the AI picks one and sounds very sure. The AI isn't broken, the documents are. It's better to find this before you pay for an AI.

## What it does
1. **Finds bad documents.** Ones that disagree, old ones, copies and empty ones.
2. **Says how the AI should read them.** It can look up the right document for each question, or read everything every time. The best way depends on how many documents there are.
3. **Looks ahead.** What happens when the company has many more documents?

You get one report that opens in your browser. The documents stay on your computer unless you choose something else.

The idea comes from my bachelor's thesis at Metropolia, [Comparing RAG and CAG](https://urn.fi/URN:NBN:fi:amk-2026112332156).

## Try it
You need [Python](https://www.python.org/downloads/) and Windows. Open PowerShell in this folder and paste these lines one by one.

```powershell
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\krc check demo/corpus demo/questions.jsonl --context 5000 --today 2026-12-24
```

Then open `out/report.html`. Want to see one without installing anything? Download [demo/example-report.html](demo/example-report.html) and open it.

## Does it work?
I made up a pump company with 44 documents and hid problems in them. The tool found all of them. But I hid them myself, so real folders will be harder.

## Is it finished?
It works on the example. What is left:
- Try it on a real company's documents.
- It can miss two documents that disagree when they use very different words.
- The report itself still uses some difficult words.

How to use your own documents, and all the numbers, are in [docs/DETAILS.md](docs/DETAILS.md).

Built in December 2026 with Claude Code.
