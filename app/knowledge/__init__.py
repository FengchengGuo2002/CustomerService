"""离线知识管理包。

模块职责：
- models：清单 JSON 的校验模型、文档切片准备和内容/元数据/快照/整批指纹计算；
- importer：编排一次导入（读取、幂等判断、写 draft 版本、记录任务）；
- store：持久化协议、状态类型和结果模型，具体数据库实现位于
  `app.db.knowledge_store.PostgresKnowledgeStore`；
- __main__：`python -m app.knowledge` 命令行入口（import/publish/rollback）；
- errors：业务异常层级。
"""
