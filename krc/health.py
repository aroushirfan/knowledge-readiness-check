"""Find documents that would hurt any AI answering setup: empty, duplicate, stale, conflicting."""
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .loader import Document
from .text import words


@dataclass
class Finding:
    kind: str  # empty, duplicate, near-duplicate, stale, undated, versions, conflict
    docs: list[str]
    detail: str


# What to fix first: a conflict gives a confident wrong answer, a duplicate mostly wastes space.
PRIORITY = {"conflict": 1, "empty": 2, "versions": 3, "stale": 4, "near-duplicate": 5, "duplicate": 6, "undated": 7}

_CODE = re.compile(r"\b(?=[\w-]*[a-z])(?=[\w-]*\d)[a-z][\w-]*\b", re.I)  # model codes such as LK-40
_NUM = re.compile(r"\d+(?:[.,:]\d+)*")
_DATE_LINE = re.compile(r"\b(updated|reviewed|effective|päivitetty|version|document id)\b", re.I)


def _norm(text: str) -> str:
    return " ".join(words(text, stop=False))


def find_empty(docs: list[Document], min_words: int = 15) -> list[Finding]:
    out = []
    for d in docs:
        if d.error:
            out.append(Finding("empty", [d.id], f"Could not be read ({d.error})"))
        elif len(d.text.split()) < min_words:
            n = len(d.text.split())
            hint = " Possibly a scanned PDF without text." if d.id.lower().endswith(".pdf") and n == 0 else ""
            out.append(Finding("empty", [d.id], f"Only {n} words of text.{hint}"))
    return out


def find_duplicates(docs: list[Document], threshold: float = 0.8) -> list[Finding]:
    usable = [d for d in docs if len(d.text.split()) >= 15]
    groups: dict[str, list[Document]] = defaultdict(list)
    for d in usable:
        groups[hashlib.sha256(_norm(d.text).encode()).hexdigest()].append(d)
    for g in groups.values():  # the plainest name first, so "x.md" is kept over "x-copy.md"
        g.sort(key=lambda d: (len(d.id), d.id))
    out = [Finding("duplicate", [d.id for d in g], "Same text") for g in groups.values() if len(g) > 1]

    reps = [g[0] for g in groups.values()]
    shingles, index = [], defaultdict(list)
    for i, d in enumerate(reps):
        w = _norm(d.text).split()
        s = {" ".join(w[j : j + 5]) for j in range(len(w) - 4)}
        shingles.append(s)
        for x in s:
            index[x].append(i)
    shared: dict[tuple[int, int], int] = defaultdict(int)
    for ids in index.values():
        if len(ids) <= 50:  # boilerplate shared by very many files says nothing
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    shared[ids[a], ids[b]] += 1
    for (a, b), n in sorted(shared.items()):
        j = n / (len(shingles[a]) + len(shingles[b]) - n)
        if j >= threshold and not _different_items(reps[a], reps[b]):
            out.append(Finding("near-duplicate", [reps[a].id, reps[b].id], f"{j:.0%} of the wording is shared"))
    return out


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    return date(y, m + 1, min(d.day, 28))


def find_stale(docs: list[Document], today: date, months: int = 24) -> list[Finding]:
    out, undated = [], []
    for d in docs:
        if d.error or not d.text:
            continue
        if d.updated is None:
            undated.append(d.id)
        elif _add_months(d.updated, months) < today:
            out.append(Finding("stale", [d.id], f"Last dated {d.updated.isoformat()} ({d.date_source})"))
    if undated:
        out.append(Finding("undated", undated, f"{len(undated)} documents carry no date, so nobody can tell if they are current"))
    return out


_VER = re.compile(r"(?:[\s_\-.]+(?:v(?:ersion)?[\s_\-.]?\d+(?:\.\d+)*|final|old|copy|draft|new|latest|(?:19|20)\d{2}|\(\d+\)))+$", re.I)


def find_versions(docs: list[Document]) -> list[Finding]:
    groups = defaultdict(list)
    for d in docs:
        folder, _, name = d.id.rpartition("/")
        stem = name.rsplit(".", 1)[0]
        groups[folder, _VER.sub("", stem).lower()].append((d.id, bool(_VER.search(stem))))
    return [
        Finding("versions", [i for i, _ in g], "Looks like several versions of one document")
        for g in groups.values()
        if len(g) > 1 and any(v for _, v in g)
    ]


_URL = re.compile(r"(?:https?://|www\.)\S+")


def _codes(text: str) -> set[str]:
    return {c.lower() for c in _CODE.findall(text)}


def _different_items(a: Document, b: Document) -> bool:
    """True when the titles name different products, so different numbers are expected."""
    ca, cb = _codes(a.title), _codes(b.title)
    return bool(ca and cb and ca != cb)


def find_conflicts(docs: list[Document], similarity: float = 0.6) -> list[Finding]:
    """Sentences that say nearly the same thing with different numbers. Candidates, not verdicts."""
    sents = []
    for d in docs:
        for s in re.split(r"(?<=[.!?])\s+|\n+", _URL.sub(" ", d.text)):  # numbers in links mean nothing
            s = s.strip(" -*|#")
            nums = tuple(sorted(_NUM.findall(_CODE.sub(" ", s))))
            if not nums or _DATE_LINE.search(s):
                continue
            key = frozenset(w for w in words(_NUM.sub(" ", s)) if len(w) > 2)
            if len(key) >= 3:
                sents.append((d, s, nums, key, _codes(s)))
    index = defaultdict(list)
    for i, (_, _, _, key, _) in enumerate(sents):
        for w in key:
            index[w].append(i)
    out, seen = [], set()
    for i, (d, s, nums, key, codes) in enumerate(sents):
        rare = sorted(key, key=lambda w: len(index[w]))[: max(1, len(key) - int(similarity * len(key)) + 1)]
        for j in sorted({j for w in rare for j in index[w] if j > i}):
            d2, s2, nums2, key2, codes2 = sents[j]
            if d2.id == d.id or nums == nums2 or codes != codes2 or _different_items(d, d2):
                continue
            if len(key & key2) / len(key | key2) >= similarity:
                pair = (d.id, d2.id, s, s2)
                if pair not in seen:
                    seen.add(pair)
                    out.append(Finding("conflict", [d.id, d2.id], f'"{s[:180]}" vs "{s2[:180]}"'))
    return out


def check(docs: list[Document], today: date, stale_months: int = 24) -> list[Finding]:
    dups = find_duplicates(docs)
    drop = {i for f in dups if f.kind == "duplicate" for i in f.docs[1:]}
    unique = [d for d in docs if d.id not in drop]
    found = (
        find_conflicts(unique) + find_empty(docs) + find_versions(unique) + find_stale(docs, today, stale_months) + dups
    )
    return sorted(found, key=lambda f: PRIORITY[f.kind])
