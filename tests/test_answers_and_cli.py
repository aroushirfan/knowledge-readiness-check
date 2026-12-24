import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from krc import answers, cli
from krc.answers import grade_text, is_local

DEMO = Path(__file__).parent.parent / "demo"


@pytest.mark.parametrize("url,local", [
    ("http://127.0.0.1:8080/v1", True), ("http://localhost/v1", True), ("http://[::1]:1/v1", True),
    ("https://api.openai.com/v1", False), ("http://localhost.evil.com/v1", False), ("http://127.0.0.1.evil.com", False), ("http://192.168.1.5", False),
])
def test_is_local(url, local):
    assert is_local(url) is local


def test_external_server_needs_permission():
    with pytest.raises(PermissionError, match="written agreement"):
        answers.LLM("https://api.example.com/v1")
    assert answers.LLM("https://api.example.com/v1", allow_external=True)


def test_missing_server_setting(monkeypatch):
    monkeypatch.delenv("KRC_LLM_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="KRC_LLM_BASE_URL"):
        answers.LLM()


@pytest.mark.parametrize("answer,refs,ok", [
    ("You have 30 days.", ["30 days"], True),
    ("You have 130 days.", ["30 days"], False),
    ("NOT FOUND", ["30 days"], False),
    ("The price is 1,290 euros", ["1290 euros"], True),
    ("Send the serial number, two photos and your installation certificate", ["serial number, two photos and the installation certificate"], True),
    ("Fill the circuit to 1.8 bar", ["fill the circuit to 1.5 bar"], False),
    ("", ["x"], False),
])
def test_grading(answer, refs, ok):
    assert grade_text(answer, refs) is ok


class FakeModel(BaseHTTPRequestHandler):
    """Answers correctly only when the returns policy is in the documents it was given."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        found = "within 30 days of delivery" in body["messages"][0]["content"]
        data = json.dumps({"choices": [{"message": {"content": "<think>hm</think>30 days" if found else "NOT FOUND"}}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    s = HTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/v1"
    s.shutdown()


def test_demo_report_without_a_model(tmp_path, capsys):
    args = ["check", str(DEMO / "corpus"), str(DEMO / "questions.jsonl"), "--context", "5000", "--today", "2026-12-24", "--out", str(tmp_path)]
    assert cli.main(args) == 0
    s = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    # every planted problem is found, and nothing else is called a conflict
    assert s["findings"] == {"conflict": 2, "empty": 2, "versions": 1, "stale": 4, "near-duplicate": 0, "duplicate": 1, "undated": 1}
    assert s["advice"].startswith("search") and s["confidence"] == "low" and not s["fits"]
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Possible conflicts" in page and "src=" not in page and "http" not in page.replace("https://github.com", "")


def test_demo_with_answers_from_a_fake_model(tmp_path, monkeypatch, server):
    monkeypatch.setenv("KRC_LLM_BASE_URL", server)
    q = tmp_path / "q.jsonl"
    q.write_text('{"question":"How many days to return an unused pump?","answer":"30 days","sources":["sales/returns-policy.md"],"verified":true}', encoding="utf-8")
    assert cli.main(["check", str(DEMO / "corpus"), str(q), "--context", "2500", "--answers", "--out", str(tmp_path / "o")]) == 0
    s = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    assert s["answers"]["rag"]["accuracy"] == 1 and s["answers"]["full"]["accuracy"] == 0  # cut off at 1,000 tokens
    sheet = tmp_path / "o" / "answers.csv"
    text = sheet.read_text(encoding="utf-8-sig").splitlines()
    sheet.write_text("\n".join([text[0], *(t + "yes" for t in text[1:])]), encoding="utf-8")
    assert cli.main(["agreement", str(sheet)]) == 0


def test_html_in_documents_is_escaped(tmp_path):
    (tmp_path / "d").mkdir()
    bad = "<script>alert(1)</script>"
    (tmp_path / "d" / "a.md").write_text(f"{bad} Customers can return an unused pump within 30 days", encoding="utf-8")
    (tmp_path / "d" / "b.md").write_text(f"{bad} Customers can return an unused pump within 14 days", encoding="utf-8")
    (tmp_path / "q.jsonl").write_text(json.dumps({"question": bad, "answer": "30", "sources": ["a.md"]}), encoding="utf-8")
    assert cli.main(["check", str(tmp_path / "d"), str(tmp_path / "q.jsonl"), "--out", str(tmp_path / "o"), "--title", bad]) == 0
    assert bad not in (tmp_path / "o" / "report.html").read_text(encoding="utf-8")


def test_clear_errors(tmp_path, capsys):
    assert cli.main(["check", str(tmp_path / "nope"), "q.csv"]) == 2
    assert "Not a folder" in capsys.readouterr().err


def test_question_sheet(tmp_path):
    out = tmp_path / "q.csv"
    assert cli.main(["questions", str(DEMO / "corpus"), "--out", str(out), "--per-doc", "1"]) == 0
    assert len(out.read_text(encoding="utf-8-sig").splitlines()) == 1 + 42
    with pytest.raises(SystemExit, match="exists already"):
        cli.main(["questions", str(DEMO / "corpus"), "--out", str(out)])
