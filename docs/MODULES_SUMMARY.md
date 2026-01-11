# Academic Research Assistant - 模块接口总结

## 项目架构

```
academic_agent/
├── core/                   # 核心模块
│   ├── llm.py             # DeepSeek V3 LLM
│   └── embeddings.py      # HuggingFace多语言嵌入
│
├── modules/
│   ├── rag/               # RAG检索模块
│   │   ├── vector_store.py
│   │   ├── unified_retriever.py
│   │   ├── rag_agent.py
│   │   ├── agent.py       # 工具调用RAG Agent
│   │   └── reader.py
│   │
│   ├── search/            # 搜索模块
│   │   ├── arxiv.py
│   │   └── paper_downloader.py
│   │
│   ├── workflow/          # SOP工作流
│   │   ├── graph.py       # LangGraph状态机
│   │   ├── states.py
│   │   ├── nodes.py
│   │   └── prompts.py
│   │
│   └── kg/                # 知识图谱
│       ├── graph.py
│       ├── extractor.py
│       ├── builder.py
│       ├── query.py
│       └── visualizer.py
│
├── config/
│   ├── settings.py
│   └── prompts.py
│
└── cli/                   # CLI入口（待实现）
```

---

## 核心模块接口

### 1. core/llm.py - LLM服务
```python
def get_llm(
    temperature: float = 0.7,
    model: str = "deepseek-chat",
    force_new: bool = False,
) -> LLMClient:
    """获取DeepSeek V3 LLM客户端"""

class LLMClient:
    def invoke(self, message: str, system_prompt: str = "") -> str:
        """调用LLM生成响应"""
```

### 2. core/embeddings.py - 嵌入模型
```python
def get_embeddings(
    provider: str = "huggingface",
    model_name: str = "paraphrase-multilingual-mpnet-base-v2",
    force_new: bool = False,
) -> EmbeddingsClient:
    """获取多语言嵌入模型客户端"""
```

---

## RAG模块接口

### 3. rag/vector_store.py - 向量存储
```python
def get_vector_store(
    embedding_provider: str = "huggingface",
    embedding_model_name: str = "paraphrase-multilingual-mpnet-base-v2",
    force_new: bool = False,
) -> VectorStore:
    """获取ChromaDB向量存储实例"""

class VectorStore:
    def add_paper(self, paper_id: str, title: str, content: str, metadata: dict) -> bool:
        """添加单篇论文到向量库"""

    def add_documents(self, documents: List[Document]) -> int:
        """批量添加文档"""

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """向量搜索"""

    def get_stats(self) -> Dict:
        """获取向量库统计信息"""

    def clear(self) -> None:
        """清空向量库"""
```

### 4. rag/unified_retriever.py - 统一检索器
```python
def get_retriever(
    mode: str = "agentic",  # vector | agentic | hybrid | full
    **kwargs
) -> UnifiedRetriever:
    """获取统一检索器"""

class UnifiedRetriever:
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        reflect: bool = True,
    ) -> Dict[str, Any]:
        """
        统一检索接口
        返回: {
            "query": str,
            "sources": List[Dict],      # 融合结果
            "vector_results": List[Dict],
            "graph_results": List[Dict],
            "reflection": Dict | None
        }
        """
```

### 5. rag/rag_agent.py - RAG问答Agent
```python
def get_rag_agent(
    vector_store: Optional[VectorStore] = None,
    retriever_mode: str = "agentic",
    temperature: float = 0.7,
    force_new: bool = False,
) -> RAGAgent:
    """获取RAG Agent实例"""

class RAGAgent:
    def query(
        self,
        question: str,
        context: Optional[str] = None,
        use_reflection: bool = True,
    ) -> RAGResponse:
        """处理用户查询"""

    def chat(self, message: str, history: List = None) -> str:
        """聊天模式（简化版）"""

    def batch_query(self, questions: List[str]) -> List[RAGResponse]:
        """批量查询"""
```

### 6. rag/agent.py - 工具调用RAG Agent
```python
def get_rag_agent_with_tools() -> AgentWithTools:
    """获取带工具调用的RAG Agent（支持搜索ArXiv、下载PDF）"""
```

### 7. rag/reader.py - PDF解析
```python
def get_pdf_reader() -> PDFReader:
    """获取PDF阅读器"""

class PDFReader:
    def read_pdf(self, file_path: str) -> PDFContent:
        """解析PDF文件"""

def read_pdf(file_path: str) -> PDFContent:
    """便捷函数：直接读取PDF"""
```

---

## 搜索模块接口

### 8. search/arxiv.py - ArXiv搜索
```python
def search_papers(
    query: str,
    max_results: int = 10,
    sort_by: str = "relevance",  # relevance | lastUpdatedDate
    fields: List[str] = None,
) -> List[ArxivPaper]:
    """搜索ArXiv论文"""

class ArxivPaper:
    id: str           # arXiv ID
    title: str
    authors: List[str]
    summary: str
    published: str
    pdf_url: str
    # ... 其他字段
```

### 9. search/paper_downloader.py - PDF下载
```python
def get_paper_downloader() -> PaperDownloader:
    """获取PDF下载器"""

class PaperDownloader:
    def download_pdf(self, url: str, save_path: str) -> bool:
        """下载PDF到指定路径"""
```

---

## SOP工作流接口

### 10. workflow/graph.py - LangGraph工作流
```python
class AcademicWorkflow:
    """学术研究工作流状态机"""

    # ========== 论文管理 ==========
    def add_papers_from_arxiv(
        self,
        query: str,
        max_results: int = 10,
        auto_download: bool = False,  # ⚠️ 需要用户确认
    ) -> int:
        """从ArXiv搜索并添加论文"""

    def add_papers_from_local(
        self,
        directory: str = None,
        max_papers: int = 10,
        parse_content: bool = True,
    ) -> int:
        """扫描本地PDF并添加"""

    def get_paper_list(self) -> List[Dict]:
        """获取论文列表"""

    def get_paper_details(self, paper_id: str) -> Dict:
        """获取论文详情"""

    # ========== 筛选阶段 ==========
    def screen_papers(
        self,
        paper_ids: List[str] = None,
        criteria: str = "",
    ) -> Dict:
        """筛选论文（相关性、质量评估）"""

    def get_screening_results(self) -> Dict:
        """获取筛选结果"""

    def get_top_papers(self, top_n: int = 5) -> List[Dict]:
        """获取高分论文"""

    def get_ranked_candidates(self, top_n: int = 10) -> List[Dict]:
        """获取排序后的候选论文列表"""

    # ========== 深度阅读 ==========
    def deep_read_paper(self, paper_id: str) -> Dict:
        """深度阅读单篇论文"""

    def deep_read_papers(self, paper_ids: List[str]) -> Dict:
        """批量深度阅读"""

    def get_deep_read_results(self) -> Dict:
        """获取深度阅读结果"""

    # ========== 综述阶段 ==========
    def generate_survey(self, paper_ids: List[str] = None) -> str:
        """生成综述"""

    def get_survey(self) -> str:
        """获取当前综述内容"""

    def save_survey_as_markdown(
        self,
        filepath: str = None,
        include_metadata: bool = True,
    ) -> str:
        """保存综述为Markdown"""

    # ========== 报告生成 ==========
    def get_report(
        self,
        include_screening: bool = True,
        include_deep_read: bool = True,
        include_survey: bool = True,
    ) -> Dict:
        """获取完整报告"""

    def save_report_as_markdown(
        self,
        filepath: str = None,
        include_survey: bool = True,
        include_logs: bool = False,
    ) -> str:
        """保存报告为Markdown"""

    # ========== 知识图谱集成 ==========
    def add_papers_to_knowledge_graph(
        self,
        paper_ids: List[str] = None,
    ) -> Dict[str, int]:
        """将论文添加到知识图谱"""

    def get_knowledge_graph_summary(self) -> Dict:
        """获取知识图谱摘要"""

    # ========== 工作流控制 ==========
    def run_full_workflow(
        self,
        query: str,
        max_papers: int = 10,
        auto_download: bool = False,
    ) -> Dict:
        """运行完整工作流"""

def get_academic_workflow() -> AcademicWorkflow:
    """获取工作流实例"""
```

### 11. workflow/states.py - 状态定义
```python
@dataclass
class WorkflowState:
    """工作流全局状态"""
    papers: Dict[str, Any]           # 所有论文
    current_paper_ids: List[str]     # 当前处理论文ID

@dataclass
class ScreeningState:
    """筛选阶段状态"""
    screening_results: Dict[str, float]  # paper_id -> 分数
    screening_notes: Dict[str, str]

@dataclass
class DeepReadState:
    """深度阅读状态"""
    deep_read_results: Dict[str, Dict]

@dataclass
class SurveyState:
    """综述状态"""
    survey_content: str
    survey_metadata: Dict
```

---

## 知识图谱接口

### 12. kg/graph.py - Neo4j连接
```python
def get_knowledge_graph() -> KnowledgeGraph:
    """获取知识图谱实例"""

class KnowledgeGraph:
    def execute_query(self, query: str, parameters: Dict = None) -> List[Dict]:
        """执行Cypher查询"""

    def create_node(self, label: str, properties: Dict) -> str:
        """创建节点"""

    def create_relationship(
        self,
        from_label: str,
        from_id: str,
        rel_type: str,
        to_label: str,
        to_id: str,
        properties: Dict = None,
    ) -> bool:
        """创建关系"""

    def get_statistics(self) -> Dict[str, int]:
        """获取图谱统计"""

    def delete_all(self) -> None:
        """删除所有数据"""
```

### 13. kg/extractor.py - 实体抽取
```python
def get_graph_extractor() -> GraphExtractor:
    """获取实体抽取器"""

class GraphExtractor:
    def extract_from_paper(
        self,
        paper_id: str,
        title: str,
        content: str,
    ) -> GraphData:
        """从论文中抽取实体和关系"""

class GraphData:
    entities: List[ExtractedEntity]
    relations: List[ExtractedRelation]
```

### 14. kg/builder.py - 图谱构建
```python
def get_graph_builder() -> GraphBuilder:
    """获取图谱构建器"""

class GraphBuilder:
    def add_paper_to_graph(
        self,
        paper_id: str,
        title: str,
        content: str,
    ) -> bool:
        """添加论文到知识图谱"""

    def batch_add_papers(self, papers: List[Dict]) -> Dict:
        """批量添加论文"""

    # 增量更新
    def paper_exists(self, paper_id: str) -> bool:
        """检查论文是否存在"""

    def update_paper(self, paper_id: str, title: str, content: str) -> bool:
        """更新论文"""

    def sync_papers(
        self,
        papers: List[Dict],
        mode: str = "merge",  # merge | update | replace
    ) -> Dict:
        """同步论文"""

    def get_graph_summary(self) -> Dict:
        """获取图谱摘要"""
```

### 15. kg/query.py - 图谱查询
```python
def get_graph_query() -> GraphQuery:
    """获取图谱查询器"""

class GraphQuery:
    def get_papers_by_author(self, author_name: str) -> List[Dict]:
        """按作者查询论文"""

    def get_coauthors(self, author_name: str) -> List[Dict]:
        """获取合作者"""

    def get_method_usage(self, method_name: str) -> Dict:
        """获取方法使用情况"""

    def get_concept_papers(self, concept: str) -> List[Dict]:
        """获取概念相关论文"""

    def get_graph_analytics(self) -> Dict:
        """获取图谱分析"""
```

### 16. kg/visualizer.py - 图谱可视化
```python
def get_graph_visualizer() -> GraphVisualizer:
    """获取可视化器"""

class GraphVisualizer:
    def generate_html(self, nodes: List, edges: List, title: str) -> str:
        """生成可视化HTML"""

    def save_visualization(
        self,
        nodes: List,
        edges: List,
        filepath: str = None,
        title: str = "Knowledge Graph",
    ) -> str:
        """保存可视化HTML"""

    def visualize_from_graph(
        self,
        center_node: str = None,
        depth: int = 2,
        max_nodes: int = 100,
        save_path: str = None,
    ) -> str:
        """从知识图谱生成可视化"""
```

---

## 配置文件

### 17. config/settings.py
```python
class Settings(BaseSettings):
    # LLM配置
    DEEPSEEK_API_KEY: str
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com/v1"

    # 嵌入模型配置
    EMBEDDING_PROVIDER: str = "huggingface"
    EMBEDDING_MODEL_NAME: str = "paraphrase-multilingual-mpnet-base-v2"

    # 向量数据库
    CHROMA_PERSIST_DIR: str
    CHROMA_COLLECTION_NAME: str = "academic_papers"

    # 知识图谱
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str
    NEO4J_DATABASE: str = "neo4j"

    # 文件路径
    BASE_DIR: str
    PAPERS_DOWNLOAD_DIR: str
    REPORTS_DIR: str
    WORKFLOWS_DIR: str

settings = Settings()
```

---

## 应用场景示例代码

### 场景1: 论文搜索与下载（需确认）
```python
from modules.workflow.graph import get_academic_workflow

workflow = get_academic_workflow()

# ArXiv搜索
count = workflow.add_papers_from_arxiv(
    query="quantum computing",
    max_results=10,
    auto_download=False,  # ⚠️ 需要用户确认
)

# 本地PDF扫描
count = workflow.add_papers_from_local(
    directory="./data/papers",
    max_papers=20,
)
```

### 场景2: 知识问答（自动）
```python
from modules.rag.rag_agent import get_rag_agent

agent = get_rag_agent()
response = agent.query("什么是量子神经网络？")
print(response.answer)
```

### 场景3: 完整工作流（需确认报告生成）
```python
from modules.workflow.graph import get_academic_workflow

workflow = get_academic_workflow()

# 运行工作流
result = workflow.run_full_workflow(
    query="large language models",
    max_papers=10,
    auto_download=False,
)

# 保存报告（⚠️ 需要用户确认）
workflow.save_report_as_markdown(
    filepath="./data/reports/llm_survey.md",
    include_survey=True,
)
```

### 场景4: 知识图谱查询（自动）
```python
from modules.kg.query import get_graph_query
from modules.kg.visualizer import get_graph_visualizer

query = get_graph_query()
papers = query.get_papers_by_author("Geoffrey Hinton")

# 可视化
viz = get_graph_visualizer()
viz.visualize_from_graph(center_node="Geoffrey Hinton")
```
