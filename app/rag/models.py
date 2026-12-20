"""知识层数据结构：知识切片与带分数的检索命中。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeChunk:
    """一个知识切片。

    Attributes:
        chunk_id: 切片唯一标识，格式为 `<文件名不含扩展名>#<序号>`。
        source: 来源文件名，例如 `退换货政策.md`，用于回答时标注来源。
        title: 文档标题（取 Markdown 一级标题），缺失时用文件名代替。
        section: 所属小节标题（二级及以下标题），无小节时为“正文”。
        content: 切片正文。
    """

    chunk_id: str
    source: str
    title: str
    section: str
    content: str


@dataclass(frozen=True)
class ActiveKnowledgeSnapshot:
    """数据库当前 active 发布版本组成的只读知识快照。

    release_ids 用于判断发布/回滚后是否需要重建索引；
    chunks 是这些发布版本包含的全部文档切片。
    """

    release_ids: tuple[int, ...]
    chunks: tuple[KnowledgeChunk, ...]


@dataclass(frozen=True)
class KnowledgeHit:
    """一次检索命中：切片 + 相关性分数。"""

    chunk: KnowledgeChunk
    score: float

    def to_dict(self) -> dict[str, object]:
        """转成工具返回给模型的 JSON 友好结构。"""
        return {
            "chunk_id": self.chunk.chunk_id,
            "source": self.chunk.source,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "content": self.chunk.content,
            "score": round(self.score, 4),
        }
