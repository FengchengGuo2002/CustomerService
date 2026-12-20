"""知识检索：加载 Markdown 知识库，并用 BM25 做关键词检索。

中文使用字符二元组分词（不引入分词库），英文/数字按连续串分词。
检索文本由 `title + section + content` 组成，使用标准 BM25 打分。
"""

import re
from collections import Counter
from math import log
from pathlib import Path

from app.rag.chunking import chunk_markdown
from app.rag.models import KnowledgeChunk, KnowledgeHit

DEFAULT_TOP_K = 3
DEFAULT_MIN_SCORE = 0.0

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")


def tokenize(text: str) -> list[str]:
    """把文本转成检索词：中文连续段输出二元组，英文/数字输出小写整词。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        part = match.group()
        if _CJK_RE.match(part):
            if len(part) == 1:
                tokens.append(part)
            else:
                tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens


def load_knowledge_chunks(directory: str | Path) -> list[KnowledgeChunk]:
    """读取目录下所有 Markdown 文件并切分。

    目录不存在时抛出 `FileNotFoundError`，由调用方决定如何兜底；
    空目录返回空列表。
    """
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"知识库目录不存在: {path}")
    chunks: list[KnowledgeChunk] = []
    for file in sorted(path.glob("*.md")):
        chunks.extend(chunk_markdown(file.read_text(encoding="utf-8"), source=file.name))
    return chunks


class KnowledgeRetriever:
    """内存 BM25 检索器：构建时加载切片并建立倒排统计，查询时返回 top-k。"""

    def __init__(
        self,
        chunks: list[KnowledgeChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.chunks = list(chunks)
        self._k1 = k1
        self._b = b
        self._doc_tokens = [
            tokenize(f"{chunk.title}\n{chunk.section}\n{chunk.content}")
            for chunk in self.chunks
        ]
        self._term_freqs = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lengths = [len(tokens) for tokens in self._doc_tokens]
        self._avg_doc_length = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )
        doc_freq: Counter[str] = Counter()
        for term_freq in self._term_freqs:
            doc_freq.update(term_freq.keys())
        total_docs = len(self.chunks)
        self._idf = {
            term: log(1 + (total_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    @classmethod
    def from_directory(cls, directory: str | Path) -> "KnowledgeRetriever":
        """从知识目录构建检索器（启动或首次调用时建索引）。"""
        return cls(load_knowledge_chunks(directory))

    def search(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[KnowledgeHit]:
        """按 BM25 分数降序返回前 `top_k` 条；分数不高于 `min_score` 的忽略。"""
        if top_k <= 0 or not self.chunks:
            return []
        terms = set(tokenize(query))
        if not terms:
            return []

        scores = [0.0] * len(self.chunks)
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for index, term_freq in enumerate(self._term_freqs):
                tf = term_freq.get(term, 0)
                if tf == 0:
                    continue
                length_norm = 1 - self._b + self._b * (
                    self._doc_lengths[index] / self._avg_doc_length
                )
                scores[index] += idf * tf * (self._k1 + 1) / (tf + self._k1 * length_norm)

        ranked = sorted(
            (
                (scores[index], self.chunks[index])
                for index in range(len(self.chunks))
                if scores[index] > min_score
            ),
            key=lambda pair: (-pair[0], pair[1].chunk_id),
        )
        return [
            KnowledgeHit(chunk=chunk, score=score)
            for score, chunk in ranked[:top_k]
        ]
