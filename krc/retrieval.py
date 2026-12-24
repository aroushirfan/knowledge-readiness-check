"""Document search that works offline. Everything here is lexical unless embeddings are switched on."""
from collections import Counter, defaultdict
from math import log, sqrt

from .loader import Document
from .text import chunk, words

LABELS = {
    "bm25": "BM25 (keyword search)",
    "tfidf": "TF-IDF (keyword search)",
    "chars": "Character n-grams (tolerates word endings and typos)",
    "hybrid": "BM25 + character n-grams",
    "embeddings": "Embeddings (meaning-based search)",
}


class _BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        toks = [Counter(words(t)) for t in texts]
        self.n, lens = len(toks), [sum(t.values()) for t in toks]
        avg = (sum(lens) / self.n if self.n else 0) or 1
        post = defaultdict(list)
        for i, t in enumerate(toks):
            for w, f in t.items():
                post[w].append((i, f * (k1 + 1) / (f + k1 * (1 - b + b * lens[i] / avg))))
        self.post = {w: (log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)), p) for w, p in post.items()}

    def scores(self, query):
        out = defaultdict(float)
        for w in set(words(query)):
            idf, plist = self.post.get(w, (0, ()))
            for i, tf in plist:
                out[i] += idf * tf
        return out


class _TfIdf:
    def __init__(self, texts, grams):
        self.grams = grams
        toks = [Counter(grams(t)) for t in texts]
        df = Counter(w for t in toks for w in t)
        self.idf = {w: log((1 + len(toks)) / (1 + c)) + 1 for w, c in df.items()}
        self.post = defaultdict(list)
        for i, t in enumerate(toks):
            vec = {w: (1 + log(f)) * self.idf[w] for w, f in t.items()}
            norm = sqrt(sum(v * v for v in vec.values())) or 1
            for w, v in vec.items():
                self.post[w].append((i, v / norm))

    def scores(self, query):
        out = defaultdict(float)
        for w, f in Counter(self.grams(query)).items():
            if w in self.idf:
                q = (1 + log(f)) * self.idf[w]
                for i, v in self.post[w]:
                    out[i] += q * v
        return out


def _char_grams(text):
    out = []
    for w in words(text):
        w = f" {w} "
        out += [w[i : i + n] for n in (3, 4, 5) for i in range(len(w) - n + 1)]
    return out


class _Embeddings:
    def __init__(self, texts, model):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError('Embeddings need: pip install "knowledge-readiness-check[embeddings]"') from exc
        self.model = SentenceTransformer(model)
        self.vecs = self.model.encode(texts, normalize_embeddings=True)

    def scores(self, query):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return dict(enumerate((self.vecs @ q).tolist()))


class Index:
    """Search over chunks, report results per document."""

    def __init__(self, docs: list[Document], method: str = "hybrid", embed_model: str = "BAAI/bge-m3", chunk_words: int = 180):
        if method not in LABELS:
            raise ValueError(f"Unknown search method: {method}")
        self.method = method
        self.chunks, self.owner = [], []
        for d in docs:
            for c in chunk(d.text, chunk_words):
                # The title travels with every chunk, otherwise "the pump" has no name.
                self.chunks.append(c if c.startswith(d.title) else f"{d.title}\n{c}")
                self.owner.append(d.id)
        t = self.chunks
        self.engines = {
            "bm25": lambda: [_BM25(t)],
            "tfidf": lambda: [_TfIdf(t, words)],
            "chars": lambda: [_TfIdf(t, _char_grams)],
            "hybrid": lambda: [_BM25(t), _TfIdf(t, _char_grams)],
            "embeddings": lambda: [_Embeddings(t, embed_model)],
        }[method]()

    def search_chunks(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        ranked = [sorted(e.scores(query).items(), key=lambda x: (-x[1], x[0])) for e in self.engines]
        if len(ranked) == 1:
            return ranked[0][:k]
        fused = defaultdict(float)  # reciprocal rank fusion
        for r in ranked:
            for pos, (i, _) in enumerate(r[:200]):
                fused[i] += 1 / (60 + pos)
        return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]

    def search(self, query: str, k: int = 10) -> list[str]:
        out: list[str] = []
        for i, _ in self.search_chunks(query, len(self.chunks)):
            if self.owner[i] not in out:
                out.append(self.owner[i])
                if len(out) == k:
                    break
        return out
