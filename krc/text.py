"""Tokenising, chunking and token estimates."""
import re

STOP = set(
    "a an and are as at be by can do does for from has have how i if in is it its of on or our should that the "
    "their there this to was we what when where which who why will with you your "
    "ja on ei se että olla oli ovat tai kuin myös mitä miten kun jos".split()
)
_WORD = re.compile(r"\w+(?:-\w+)*", re.UNICODE)


def words(text: str, stop: bool = True) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        parts = [w] + (w.split("-") if "-" in w else [])
        out += [p for p in parts if p and not (stop and p in STOP)]
    return out


class TokenCounter:
    """Characters per token by default. The real number depends on the model's tokenizer.

    The thesis corpus gives a reference point for English news text (see README). Finnish usually
    needs more tokens per character, so use a lower value such as 3.0 for Finnish documents.
    """

    def __init__(self, chars_per_token: float = 4.0, use_tiktoken: bool = False):
        self.cpt = chars_per_token
        self.enc = None
        if use_tiktoken:
            import tiktoken

            self.enc = tiktoken.get_encoding("o200k_base")

    @property
    def label(self) -> str:
        return "tiktoken o200k_base" if self.enc else f"estimate, {self.cpt:g} characters per token"

    def count(self, text: str) -> int:
        if self.enc:
            return len(self.enc.encode(text, disallowed_special=()))
        return round(len(text) / self.cpt)


def chunk(text: str, size: int = 180, overlap: int = 30) -> list[str]:
    """Split into passages of about `size` words, breaking at paragraphs where possible."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: list[str] = []
    cur: list[str] = []
    for p in paras:
        w = p.split()
        while len(w) > size:  # very long paragraph: hard split with overlap
            if cur:
                out.append(" ".join(cur))
                cur = []
            out.append(" ".join(w[:size]))
            w = w[size - overlap :]
        if cur and len(cur) + len(w) > size:
            out.append(" ".join(cur))
            cur = cur[-overlap:]
        cur += w
    if cur:
        out.append(" ".join(cur))
    return out
