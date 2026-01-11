# 🎓 学术研究助手 - Academic Research Agent

> 基于 **Agentic RAG**、**SOP工作流**和**知识图谱**的智能学术研究助手系统

## 📖 项目简介

本项目是一个功能完整的学术研究助手，通过对话式CLI界面帮助研究者完成论文搜索、分析、总结和知识管理。系统集成了ArXiv论文搜索、PDF解析、向量检索、知识图谱等核心功能，可以自动化完成从论文收集到综述生成的完整研究流程。

### 核心特性

- 🔍 **智能搜索**: 支持ArXiv论文搜索，自动中英文翻译
- 📥 **PDF下载**: 批量下载论文PDF，自动解析并添加到向量库
- 📖 **论文讲解**: AI驱动的单篇论文深度讲解
- 🔬 **工作流分析**: 自动筛选→深度阅读→综述生成
- 🧠 **RAG问答**: 基于已下载论文的知识问答
- 🕸️ **知识图谱**: 论文、作者、方法关系抽取与可视化

---

## 🏗️ 项目架构

```
academic_agent/
├── config/              # 配置管理
│   └── settings.py      # 环境变量和配置
├── core/                # 核心层
│   ├── llm.py          # LLM客户端 (DeepSeek V3)
│   └── embeddings.py   # 多语言嵌入模型
├── modules/             # 功能模块
│   ├── rag/            # Agentic RAG
│   │   ├── vector_store.py    # ChromaDB向量存储
│   │   ├── unified_retriever.py # 统一检索接口
│   │   ├── rag_agent.py        # RAG问答Agent
│   │   └── reader.py           # PDF解析器
│   ├── search/         # 论文搜索
│   │   ├── arxiv.py            # ArXiv API封装
│   │   └── paper_downloader.py # PDF下载器
│   ├── workflow/       # SOP工作流
│   │   ├── graph.py            # LangGraph状态机
│   │   └── states.py           # 工作流状态定义
│   └── kg/             # 知识图谱
│       ├── graph.py            # Neo4j图数据库
│       ├── builder.py          # 实体/关系抽取
│       ├── query.py            # 图谱查询
│       └── visualizer.py       # 可视化生成
├── cli/                 # 命令行界面
│   └── main.py         # 简洁的命令式CLI
├── agent/              # Agent入口
├── utils/              # 工具函数
└── data/               # 数据目录
    ├── papers/         # PDF下载目录
    └── chroma/         # 向量库持久化
```

---

## 🚀 快速开始

### 1. 环境准备

#### 安装Python依赖
```bash
pip install -r requirements.txt
```

#### 配置环境变量
```bash
# 复制配置模板
cp .env.example .env

# 编辑.env文件，填写必要的配置
# DEEPSEEK_API_KEY=your_api_key_here
# NEO4J_PASSWORD=your_neo4j_password
```

### 2. 启动Neo4j（Docker）

#### 使用docker-compose启动
```bash
docker-compose up -d
```

#### 验证Neo4j运行
- 访问: http://localhost:7474
- 用户名: `neo4j`
- 密码: 你设置的密码

### 3. 运行CLI

```bash
python cli/main.py
```

---

## 💡 CLI使用指南

### 命令列表

| 命令 | 说明 | 示例 |
|------|------|------|
| `search <query> [num]` | 搜索ArXiv论文 | `search transformer 5` |
| `download [id1,id2...]` | 下载PDF | `download 2301.07041` |
| `scan [num]` | 扫描本地PDF | `scan 10` |
| `list` | 列出所有论文 | `list` |
| `ask <问题>` | 知识问答 | `ask 什么是注意力机制？` |
| `explain <id>` | 讲解单篇论文 | `explain 2301.07041` |
| `analyze` | 分析论文（筛选+深读） | `analyze` |
| `survey` | 生成综述 | `survey` |
| `report` | 生成完整报告 | `report` |
| `kg build` | 构建知识图谱 | `kg build` |
| `kg stats` | 知识图谱统计 | `kg stats` |
| `status` | 显示系统状态 | `status` |
| `help` | 显示帮助 | `help` |
| `quit` | 退出 | `quit` |

### 典型使用流程

```
# 1. 搜索论文
> search 深度学习 5

# 2. 下载PDF（自动添加到向量库）
> download

# 3. 论文讲解
> explain 2301.07041

# 4. 知识问答
> ask 什么是Transformer？

# 5. 分析论文
> analyze

# 6. 生成综述
> survey
```

---

## 📚 核心模块说明

### 1. ArXiv搜索模块 ([modules/search/arxiv.py](modules/search/arxiv.py))

```python
from modules.search.arxiv import get_arxiv_searcher

searcher = get_arxiv_searcher(max_results=10)
papers = searcher.search("machine learning")  # 搜索论文
paper = searcher.get_paper_by_id("2301.07041")  # 根据ID获取
```

**功能**:
- ArXiv API论文搜索
- 支持分类过滤
- 返回结构化PaperInfo对象

### 2. PDF下载模块 ([modules/search/paper_downloader.py](modules/search/paper_downloader.py))

```python
from modules.search.paper_downloader import get_paper_downloader

downloader = get_paper_downloader()
downloader.download_paper(paper_info)  # 下载单篇
downloader.download_papers(papers_list)  # 批量下载
```

**功能**:
- 批量PDF下载
- 进度跟踪
- 文件名自动清理

### 3. PDF解析模块 ([modules/rag/reader.py](modules/rag/reader.py))

```python
from modules.rag.reader import get_pdf_reader

reader = get_pdf_reader()
content = reader.read_pdf("paper.pdf")
# content.text, content.metadata, content.sections
```

**功能**:
- PDF文本提取
- 元数据解析（标题、作者）
- 章节结构提取

### 4. 向量存储模块 ([modules/rag/vector_store.py](modules/rag/vector_store.py))

```python
from modules.rag.vector_store import get_vector_store

vs = get_vector_store()
vs.add_paper(paper_id, title, content, metadata)  # 添加论文
results = vs.search(query, top_k=5)  # 相似度搜索
```

**功能**:
- ChromaDB向量存储
- 多语言嵌入支持
- 文档分块管理

### 5. RAG问答模块 ([modules/rag/rag_agent.py](modules/rag/rag_agent.py))

```python
from modules.rag.rag_agent import get_rag_agent

agent = get_rag_agent()
response = agent.query("什么是Transformer？")
# response.answer, response.sources
```

**功能**:
- 统一检索接口（向量+图谱）
- 自我反思优化
- 来源引用追踪

### 6. SOP工作流模块 ([modules/workflow/graph.py](modules/workflow/graph.py))

```python
from modules.workflow.graph import get_research_workflow

workflow = get_research_workflow(topic="深度学习")
workflow.add_papers_from_arxiv("deep learning", max_results=10)
state = workflow.run()  # 完整流程
report = workflow.get_report()
```

**功能**:
- LangGraph状态机
- 筛选→深读→综述三阶段
- 自动报告生成

### 7. 知识图谱模块 ([modules/kg/](modules/kg/))

```python
from modules.kg.builder import get_graph_builder
from modules.kg.query import get_graph_query

builder = get_graph_builder()
builder.build_from_paper(paper_info, content)  # 构建图谱

gq = get_graph_query()
papers = gq.get_papers_by_author("Geoffrey Hinton")  # 查询作者论文
```

**功能**:
- Neo4j图数据库
- 实体/关系自动抽取
- 可视化HTML生成

---

## 🔧 技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| 框架 | LangChain + LangGraph | Agent框架与状态机 |
| LLM | DeepSeek V3 | 大语言模型 |
| 嵌入 | paraphrase-multilingual-mpnet | 多语言向量模型 |
| 向量库 | ChromaDB | 本地向量存储 |
| 图数据库 | Neo4j | 知识图谱存储 |
| PDF处理 | PyMuPDF | PDF解析 |

---

## ✅ 开发进度

- [x] **阶段1**: 基础框架搭建（配置、LLM、Embeddings）
- [x] **阶段2**: 论文搜索与下载（ArXiv API、PDF下载器）
- [x] **阶段3**: Agentic RAG（向量存储、统一检索、RAG问答）
- [x] **阶段4**: 知识图谱（Neo4j、实体抽取、可视化）
- [x] **阶段5**: SOP工作流（筛选、深读、综述）
- [x] **阶段6**: CLI界面（命令式交互、延迟加载）

---

## 🧪 模块测试

```bash
# 测试LLM连接
python -m core.llm

# 测试嵌入模型
python -m core.embeddings

# 测试向量存储
python -m modules.rag.vector_store

# 测试ArXiv搜索
python -m modules.search.arxiv

# 测试PDF下载
python -m modules.search.paper_downloader

# 测试CLI
python cli/main.py
```

---

## 📄 许可证

MIT License

---

## 🤝 贡献指南

1. Fork本项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

---

## 📞 联系方式

如有问题或建议，欢迎提Issue。
