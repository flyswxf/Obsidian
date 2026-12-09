---
alwaysApply: false
description: 当进行 Zotero 相关操作（检索、导入、整理论文）时触发，规范论文选取与入库要求。
---
1. 选取论文时优先选择较新工作（近 3 年内，首选 CCF-A 会议/期刊或最新 arXiv）。
2. 论文入库 Zotero 时必须附带 PDF 全文：先下载 PDF，再作为附件挂到对应条目下，不保留无 PDF 的条目。
3. 写操作复用本地 API key（禁止重复注册）：Zotero 10+ 本地写请求需 `Zotero-API-Key`。所有"始终允许"的 key 明文存于 Zotero profile 下的 `localAPIKeys.json`（路径以 `zotero.py status --json` 的 `profile` 字段为准）。写操作前先读该文件并复用任一 `remember:true` 的 key；仅在文件为空或返回 401 时才调用 `POST /api/local/authorize` 重新授权，避免重复弹窗与冗余 key 堆积。
