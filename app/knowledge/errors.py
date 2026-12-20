"""离线知识管理异常类型。

所有业务错误都继承 KnowledgeError，CLI 只需要捕获它就能把错误转成
可读的 stderr 输出和退出码 1；数据库连接等底层异常由 CLI 单独处理。
"""


class KnowledgeError(ValueError):
    """知识库管理相关错误的基类。"""


class KnowledgeImportError(KnowledgeError):
    """清单读取/校验、文档切片或导入写入失败。"""


class KnowledgeReleaseError(KnowledgeError):
    """发布版本不存在、状态不允许或 publish/rollback 切换失败。"""
