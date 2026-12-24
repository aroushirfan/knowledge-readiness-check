"""Read a folder of txt, md, pdf and docx files into plain text."""
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf", ".docx"}

# A date only counts as an update date when the text says so. File system dates are
# ignored on purpose: copying a folder resets them.
_LABEL = r"(?:last\s+updated|last\s+reviewed|updated|reviewed|effective(?:\s+from)?|päivitetty|voimassa\s+alkaen)"
_ISO = re.compile(_LABEL + r"\s*(?:on)?\s*:?\s*\**\s*(\d{4})-(\d{1,2})-(\d{1,2})", re.I)
_FIN = re.compile(_LABEL + r"\s*(?:on)?\s*:?\s*\**\s*(\d{1,2})\.(\d{1,2})\.(\d{4})", re.I)


@dataclass
class Document:
    id: str
    title: str
    text: str
    updated: date | None = None
    date_source: str = "none"  # "text", "file metadata" or "none"
    error: str = ""


@dataclass
class Corpus:
    documents: list[Document]
    skipped: list[str] = field(default_factory=list)

    def by_id(self) -> dict[str, Document]:
        return {d.id: d for d in self.documents}


def find_date(text: str) -> date | None:
    found = []
    for m in _ISO.finditer(text):
        found.append((int(m[1]), int(m[2]), int(m[3])))
    for m in _FIN.finditer(text):
        found.append((int(m[3]), int(m[2]), int(m[1])))
    dates = []
    for y, mo, d in found:
        try:
            dates.append(date(y, mo, d))
        except ValueError:
            pass
    return max(dates) if dates else None


def _read_docx(path: Path) -> tuple[str, date | None]:
    import docx

    doc = docx.Document(str(path))
    parts = []
    for block in doc.iter_inner_content():  # keeps tables in reading order
        if hasattr(block, "rows"):
            parts += [" | ".join(c.text.strip() for c in row.cells) for row in block.rows]
        else:
            parts.append(block.text)
    mod = doc.core_properties.modified
    return "\n".join(parts), mod.date() if mod else None


def _read_pdf(path: Path) -> tuple[str, date | None]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("password protected")
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    try:
        stamp = reader.metadata.modification_date if reader.metadata else None
    except Exception:
        stamp = None
    return text, stamp.date() if stamp else None


def _title(text: str, path: Path) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return path.stem


def load_file(path: Path, doc_id: str) -> Document:
    meta_date = None
    try:
        suffix = path.suffix.lower()
        if suffix == ".docx":
            text, meta_date = _read_docx(path)
        elif suffix == ".pdf":
            text, meta_date = _read_pdf(path)
        else:
            raw = path.read_bytes()
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1252", errors="replace")
    except Exception as exc:  # one broken file must not stop the whole check
        return Document(doc_id, path.stem, "", error=f"{type(exc).__name__}: {exc}"[:200])
    text = text.replace("\r\n", "\n").strip()
    in_text = find_date(text)
    updated = in_text or meta_date
    source = "text" if in_text else "file metadata" if meta_date else "none"
    return Document(doc_id, _title(text, path), text, updated, source)


def load_folder(folder: str | Path) -> Corpus:
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a folder: {root}")
    docs, skipped = [], []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if path.name.startswith((".", "~$")):
            continue
        if path.suffix.lower() in SUPPORTED:
            docs.append(load_file(path, rel))
        else:
            skipped.append(rel)
    return Corpus(docs, skipped)
