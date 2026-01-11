"""
配置管理模块
负责从环境变量加载配置，并提供统一的配置访问接口

知识存储协同关系：
- ChromaDB 向量库：存储论文全文、摘要、关键片段 → 用于语义检索、RAG问答
- Neo4j 知识图谱：存储实体关系（论文、作者、方法、数据集、引用）→ 用于关系查询、图谱分析
"""
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# 加载.env文件
load_dotenv()

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    """全局配置类"""

    # LLM配置（DeepSeek - 用于推理、问答、分析）
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    # Embedding配置（使用本地HuggingFace多语言模型，无需API密钥）
    # 模型: paraphrase-multilingual-mpnet-base-v2
    # 首次运行自动下载，支持50+语言包括中英文

    # Neo4j配置
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")

    # ChromaDB配置
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "data" / "chroma"))
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "academic_papers")

    # ArXiv配置
    ARXIV_MAX_RESULTS: int = int(os.getenv("ARXIV_MAX_RESULTS", "10"))
    PAPERS_DOWNLOAD_DIR: str = os.getenv("PAPERS_DOWNLOAD_DIR", str(BASE_DIR / "data" / "papers"))

    # 工作流和报告配置
    REPORTS_DIR: str = os.getenv("REPORTS_DIR", str(BASE_DIR / "data" / "reports"))
    WORKFLOWS_DIR: str = os.getenv("WORKFLOWS_DIR", str(BASE_DIR / "data" / "workflows"))

    # 日志配置
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls) -> tuple[bool, list[str]]:
        """
        验证必需的配置项
        Returns:
            (is_valid, missing_keys): 是否有效，缺失的配置项列表
        """
        missing = []
        if not cls.DEEPSEEK_API_KEY:
            missing.append("DEEPSEEK_API_KEY")
        if not cls.NEO4J_PASSWORD or cls.NEO4J_PASSWORD == "password":
            missing.append("NEO4J_PASSWORD (请在.env中设置)")

        return len(missing) == 0, missing

    @classmethod
    def print_status(cls):
        """打印配置状态（隐藏敏感信息）"""
        print("=" * 50)
        print("📋 当前配置状态")
        print("=" * 50)
        print(f"LLM: {cls.DEEPSEEK_MODEL}")
        print(f"LLM API Key: {'✅ 已配置' if cls.DEEPSEEK_API_KEY else '❌ 未配置'}")
        print(f"Embedding: paraphrase-multilingual-mpnet-base-v2 (本地HuggingFace)")
        print(f"Neo4j URI: {cls.NEO4J_URI}")
        print(f"Neo4j密码: {'✅ 已配置' if cls.NEO4J_PASSWORD != 'password' else '❌ 使用默认密码'}")
        print(f"ChromaDB目录: {cls.CHROMA_PERSIST_DIR}")
        print(f"论文下载目录: {cls.PAPERS_DOWNLOAD_DIR}")
        print(f"报告存储目录: {cls.REPORTS_DIR}")
        print(f"工作流状态目录: {cls.WORKFLOWS_DIR}")
        print(f"ArXiv最大结果数: {cls.ARXIV_MAX_RESULTS}")
        print("=" * 50)


# 全局单例实例
settings = Settings()


if __name__ == "__main__":
    # 测试配置
    is_valid, missing = settings.validate()
    if not is_valid:
        print("❌ 配置验证失败，缺少以下配置项:")
        for key in missing:
            print(f"   - {key}")
        print("\n请在.env文件中配置这些参数")
    else:
        print("✅ 配置验证通过")
    settings.print_status()
