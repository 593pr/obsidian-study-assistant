# obsidian学习助手

基于 Obsidian Markdown 笔记的个人学习助手。支持笔记检索与引用、学习记录查询与写入、按薄弱点出题、多轮对话，以及证据不足时拒答。

## 功能

- 按 Markdown 标题切分笔记，使用向量检索与 BM25 关键词检索。
- 对笔记内容变更做增量索引；支持新增、修改、删除和强制重建。
- 根据检索到的笔记回答问题，并返回 Obsidian 引用。
- 将会话、学习记录和薄弱点保存在本地 SQLite 数据库。
- 通过工具查询时间范围内的学习记录，或记录新的学习进度。
- 根据未解决的薄弱点出题；答错后自动记为新的薄弱点。
- 提供命令行工具和 FastAPI 接口，支持 SSE 流式回答。

## 架构

```text
Obsidian Markdown
       │
       ▼
标题感知切块 ── 内容哈希增量同步
       │
       ├── 向量检索（Sentence Transformers + NumPy）
       └── 关键词检索（jieba + BM25）
                  │
                  ▼
         相关度阈值与混合排序
                  │
                  ▼
        LangGraph Agent + 工具
           │              │
           ▼              ▼
      LLM API         SQLite
```

语义查询使用向量与 BM25 混合检索；时间范围和学习状态查询使用 SQLite。低于相关度阈值时，系统不调用 LLM，并返回未检索到依据的结果。

## 设计说明

- **本地索引**：向量和文本块保存为 `vectors.npy`、`chunks.jsonl`，不依赖独立向量数据库。适合个人、小规模笔记库。
- **增量同步**：以文件内容哈希识别变更，不依赖修改时间；支持删除笔记对应的索引内容。
- **学习记录**：记录写入 SQLite，不修改 Obsidian 原始笔记。相同日期和主题的重复写入会进行幂等处理。
- **时间查询**：使用 SQL 日期范围查询，避免依赖语义检索来判断日期。
- **流式回答**：`/ask/stream` 使用单步检索和生成，不调用 Agent 工具；需要查询或写入学习记录时使用 `/ask`。

## 快速开始

需要 Python 3.12 或更高版本。首次建索引时，Sentence Transformers 会下载 embedding 模型；使用完整问答还需要配置兼容 OpenAI API 的模型服务凭证。

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[embed,dev]"
Copy-Item examples/demo.env .env

python -m study_agent.cli index
python -m study_agent.cli search "两路召回重合率太高，融合为什么没效果"
```

`search` 只执行本地检索，不需要 LLM API key。要使用问答功能，请在 `.env` 中将 `DEEPSEEK_API_KEY` 替换为有效密钥，然后运行：

```powershell
python -m study_agent.cli seed-demo
python -m study_agent.cli ask "我上周学了什么"
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[embed,dev]"
cp examples/demo.env .env

python -m study_agent.cli index
python -m study_agent.cli search "两路召回重合率太高，融合为什么没效果"
```

在 `.env` 中设置有效的 `DEEPSEEK_API_KEY` 后，可运行 `seed-demo` 和 `ask` 使用问答功能。

### 使用自己的笔记库

在 `.env` 中将 `VAULT_PATH` 设置为 Obsidian 库目录，再按需设置 `DEEPSEEK_API_KEY`。然后运行：

```bash
study-agent index
study-agent chat
```

如果已有学习进度 Markdown 表格，可先预览导入结果，再写入本地数据库：

```bash
study-agent import-progress --dry-run
study-agent import-progress
```

## 命令行

| 命令 | 说明 |
|---|---|
| `study-agent index [--force]` | 创建或更新笔记索引 |
| `study-agent search "问题"` | 检索笔记，不调用 LLM |
| `study-agent ask "问题"` | 单次问答 |
| `study-agent chat` | 多轮对话 |
| `study-agent stats` | 查看索引统计 |
| `study-agent seed-demo` | 写入公开示例学习记录 |
| `study-agent import-progress` | 导入学习进度 Markdown 表格 |

## HTTP API

启动服务：

```bash
uvicorn study_agent.api.app:app --host 127.0.0.1 --port 8000
```

交互式 API 文档：`http://127.0.0.1:8000/docs`

| 路由 | 说明 |
|---|---|
| `GET /healthz` | 服务健康状态 |
| `POST /ask` | 完整 Agent 问答，可调用学习记录工具 |
| `POST /ask/stream` | SSE 流式笔记问答，不调用工具 |
| `GET /sessions/{session_id}` | 查询会话消息和累计费用 |

## 配置

配置通过环境变量或项目根目录下的 `.env` 文件提供。常用项：

| 变量 | 说明 |
|---|---|
| `VAULT_PATH` | Obsidian 库路径 |
| `DEEPSEEK_API_KEY` | 模型服务 API key；变量名保留用于兼容配置 |
| `LLM_BASE_URL` | OpenAI-compatible API 地址 |
| `LLM_MODEL` | 模型名称 |
| `EMBED_MODEL` | Sentence Transformers 模型名称 |
| `ASSISTANT_DOMAIN` | 助手定位（谁在使用、笔记库主题）；留空为通用学习助手 |
| `INDEX_DIR` | 本地索引目录 |
| `DATABASE_URL` | SQLite 数据库地址 |
| `MIN_SIMILARITY` | 低于此语义相似度时拒绝回答 |

完整配置示例见 [.env.example](.env.example) 和 [examples/demo.env](examples/demo.env)。

## 隐私

笔记索引、会话和学习记录保存在本地。使用 LLM 问答时，用户问题、选中的笔记片段及必要的会话上下文会发送到 `.env` 配置的模型服务。纯 `search` 检索不调用模型服务。使用前请确认模型服务的数据处理政策适合你的笔记内容。

## 测试与评测

运行本地测试和静态检查：

```bash
pytest -q
ruff check src tests evals
```

测试使用 mock，不需要下载 embedding 模型或调用外部 API。GitHub Actions 在 push 和 pull request 时运行导入检查、Ruff 和 pytest。

`evals/` 包含端到端冒烟测试和 40 道分层评测。40 题针对开发者自己的笔记库编写，需要该笔记库的索引和有效 API key；时间题使用固定日期及独立的临时 SQLite 数据库。旧版报告中的 `32/32` 使用了已调整的判定规则，属于历史结果，不代表当前版本的评测表现。推理题需要人工检查，规则检查结果也不等同于准确率。

## 已知限制

- 面向单用户和个人笔记库，尚未提供用户认证或多用户数据隔离。
- NumPy 向量检索使用暴力点积，尚未针对大规模语料优化。
- `/ask/stream` 不调用工具，学习记录的查询和写入需要使用 `/ask`。
- 出题和判题由模型在对话中完成，尚未做独立判题器和题库持久化。
- 自动评测集与开发笔记同源，不能代表对其他语料的泛化能力。
- SQLite 是当前支持的数据库；不支持 PostgreSQL。

## 开发

安装开发依赖并运行测试：

```bash
python -m pip install -e ".[dev]"
pytest -q
ruff check src tests evals
```

运行需要本地 embedding 模型的端到端检查时，安装 `embed` extra，并按 `evals/` 脚本说明配置模型服务。
