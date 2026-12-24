from datetime import date

import pytest

from krc import health, loader
from krc.loader import Document
from krc.text import TokenCounter, chunk

TODAY = date(2026, 12, 24)
FILLER = "This paragraph is here so that the document is long enough to be looked at by the checks at all."


def doc(i, text, **kw):
    return Document(i, text.split("\n")[0], text, **kw)


def test_reads_every_format_and_survives_a_broken_file(tmp_path):
    import docx
    from reportlab.pdfgen.canvas import Canvas

    (tmp_path / "a.md").write_text("# Title\nLast updated: 2026-01-02", encoding="utf-8")
    (tmp_path / "b.txt").write_bytes("Päivitetty 3.2.2025".encode("cp1252"))
    d = docx.Document()
    d.add_paragraph("Before")
    d.add_table(1, 2).rows[0].cells[1].text = "in table"
    d.save(tmp_path / "c.docx")
    c = Canvas(str(tmp_path / "d.pdf"))
    c.drawString(50, 700, "Text in a PDF")
    c.save()
    (tmp_path / "e.pdf").write_bytes(b"not a pdf")
    (tmp_path / "f.xlsx").write_bytes(b"x")
    corpus = loader.load_folder(tmp_path)
    by = corpus.by_id()
    assert by["a.md"].title == "Title" and by["a.md"].updated == date(2026, 1, 2)
    assert by["b.txt"].updated == date(2025, 2, 3)
    assert "Before" in by["c.docx"].text and "in table" in by["c.docx"].text
    assert "Text in a PDF" in by["d.pdf"].text
    assert by["e.pdf"].error
    assert corpus.skipped == ["f.xlsx"]


def test_impossible_date_is_ignored():
    assert loader.find_date("Last updated: 2026-13-45") is None


def test_unlabelled_date_is_not_an_update_date():
    assert loader.find_date("The meeting is on 2026-01-02") is None


def test_conflict_found_between_documents():
    a = doc("a.md", f"Returns\nCustomers can return an unused pump within 30 days of delivery.\n{FILLER}")
    b = doc("b.md", f"Questions\nCustomers can return an unused pump within 14 days of delivery.\n{FILLER}")
    found = health.find_conflicts([a, b])
    assert len(found) == 1 and "30 days" in found[0].detail and "14 days" in found[0].detail


def test_different_products_do_not_conflict():
    a = doc("a.md", "LV-20 guide\nLeave 10 cm of free space on both sides of the outdoor unit.")
    b = doc("b.md", "LV-70 guide\nLeave 20 cm of free space on both sides of the outdoor unit.")
    assert health.find_conflicts([a, b]) == []


def test_same_numbers_do_not_conflict():
    a = doc("a.md", "One\nCustomers can return an unused pump within 30 days.")
    b = doc("b.md", "Two\nCustomers can return an unused pump within 30 days.")
    assert health.find_conflicts([a, b]) == []


def test_numbers_inside_links_do_not_conflict():
    """Found on the thesis articles, where six pairs of comment links were reported."""
    a = doc("a.md", "One\nComments URL: https://news.example.com/item?id=49996542")
    b = doc("b.md", "Two\nComments URL: https://news.example.com/item?id=50021253")
    assert health.find_conflicts([a, b]) == []


def test_duplicates_keep_the_plainest_name_first():
    a, b = doc("terms-copy.md", FILLER), doc("terms.md", FILLER.upper())
    f = health.find_duplicates([a, b])
    assert [x.kind for x in f] == ["duplicate"] and f[0].docs == ["terms.md", "terms-copy.md"]


def test_near_duplicate():
    base = " ".join(f"word{i}" for i in range(200))
    f = health.find_duplicates([doc("a", base), doc("b", base + " extra ending here")])
    assert [x.kind for x in f] == ["near-duplicate"]


def test_stale_undated_and_fresh():
    docs = [doc("old", FILLER, updated=date(2024, 12, 23)), doc("edge", FILLER, updated=date(2024, 12, 24)), doc("none", FILLER)]
    f = {x.kind: x.docs for x in health.find_stale(docs, TODAY, 24)}
    assert f == {"stale": ["old"], "undated": ["none"]}


@pytest.mark.parametrize("name", ["plan_old.md", "plan v2.docx", "plan-final.txt", "plan 2023.md", "plan (1).md"])
def test_versions(name):
    assert len(health.find_versions([doc("plan.md", "x"), doc(name, "x")])) == 1


def test_versions_need_the_same_folder():
    assert health.find_versions([doc("a/plan.md", "x"), doc("b/plan_old.md", "x")]) == []


def test_chunks_lose_no_words_and_stay_small():
    text = "\n\n".join(" ".join(f"w{p}_{i}" for i in range(n)) for p, n in enumerate((50, 400, 100, 5)))
    parts = chunk(text, 180, 30)
    assert set(text.split()) == {w for p in parts for w in p.split()}
    assert max(len(p.split()) for p in parts) <= 210
    assert chunk("") == []


def test_token_estimate():
    assert TokenCounter(4).count("a" * 400) == 100
