"""Document access: passages, BM25 ranking and evidence packs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from briefing.schema import Evidence

PASSAGE_CHARS = 900
_STOP = frozenset(
    "a an and are as at be by do does for from gitlab how in is it its of on or that the their "
    "this to was what when which who with".split()
)


class CorpusError(ValueError):
    """The documents are missing or differ from the lock file."""


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOP]


def split_passages(text: str, limit: int = PASSAGE_CHARS) -> list[str]:
    """Pack paragraphs up to ``limit`` characters. Each passage starts with its section heading."""
    passages: list[str] = []
    heading = ""
    current: list[str] = []

    def flush() -> None:
        if current:
            body = "\n".join(current)
            passages.append(f"{heading}\n{body}" if heading else body)
            current.clear()

    for line in text.splitlines():
        if re.match(r"#{1,6}\s", line):
            flush()
            heading = line.lstrip("# ").strip(" *")
        elif line.strip():
            if sum(map(len, current)) + len(line) > limit:
                flush()
            current.append(line.strip())
    flush()
    return passages


class Library:
    def __init__(self, documents: dict[str, tuple[str, str, str]]) -> None:
        """``documents`` maps an id to ``(title, url, text)``."""
        self.passages = [
            Evidence(evidence_id="", doc_id=doc_id, title=title, url=url, text=passage)
            for doc_id, (title, url, text) in documents.items()
            for passage in split_passages(text)
        ]
        if not self.passages:
            raise CorpusError("the corpus is empty; run scripts/fetch_corpus.py")
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for i, p in enumerate(self.passages):
            counts = Counter(tokenize(f"{p.title} {p.text}"))
            self.lengths.append(sum(counts.values()))
            for token, n in counts.items():
                self.postings[token].append((i, n))
        self.mean_length = sum(self.lengths) / len(self.lengths)

    @classmethod
    def load(cls, directory: Path, lock_file: Path | None) -> Library:
        if lock_file is None:
            files = {p.stem: (p.stem, "", p.read_text()) for p in sorted(directory.glob("*.md"))}
            return cls(files)
        documents = {}
        for doc_id, meta in json.loads(lock_file.read_text())["documents"].items():
            path = directory / f"{doc_id}.md"
            if not path.exists():
                raise CorpusError(f"{path} is missing; run scripts/fetch_corpus.py")
            text = path.read_text(encoding="utf-8")
            if hashlib.sha256(text.encode()).hexdigest() != meta["sha256"]:
                raise CorpusError(f"{path} differs from {lock_file}")
            documents[doc_id] = (meta["title"], meta["url"], text)
        return cls(documents)

    def search(self, query: str) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for token in set(tokenize(query)):
            posting = self.postings.get(token, [])
            idf = math.log(1 + (len(self.passages) - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.mean_length)
                scores[i] += idf * tf * 2.2 / (tf + norm)
        return sorted(scores, key=lambda i: (-scores[i], i))

    def evidence_pack(self, queries: list[str], size: int) -> list[Evidence]:
        """Take the best unseen passage of each query in turn, so no query dominates."""
        rankings = [iter(self.search(q)) for q in queries]
        chosen: list[int] = []
        while rankings and len(chosen) < size:
            for ranking in list(rankings):
                pick = next((i for i in ranking if i not in chosen), None)
                if pick is None:
                    rankings.remove(ranking)
                elif len(chosen) < size:
                    chosen.append(pick)
        return [
            self.passages[i].model_copy(update={"evidence_id": f"E{n}"})
            for n, i in enumerate(chosen, start=1)
        ]
