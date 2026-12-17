import re
from pathlib import Path
from rank_bm25 import BM25Okapi

KB_DIR = Path(__file__).parent.parent / "knowledge_base"
_TOKEN_RE = re.compile(r"[а-яa-z0-9ё]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def chunk_text(text: str, max_chars: int = 700) -> list[str]:
    chunks, buf = [], ""
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        if buf and len(buf) + len(para) + 2 > max_chars:
            chunks.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks


class Retriever:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.docs = []
        if kb_dir.exists():
            for path in sorted(kb_dir.glob("*.md")):
                for i, ch in enumerate(chunk_text(path.read_text(encoding="utf-8"))):
                    self.docs.append({"id": f"{path.stem}#{i}", "source": path.stem, "text": ch})
        self._bm25 = BM25Okapi([tokenize(d["text"]) for d in self.docs]) if self.docs else None

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(self.docs)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self.docs[i], "score": float(scores[i])} for i in order if scores[i] > 0]