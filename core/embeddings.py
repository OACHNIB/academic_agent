"""
Embeddings客户端封装模块
使用HuggingFace本地多语言嵌入模型
"""
from typing import List, Optional
from config.settings import settings


class EmbeddingsClient:
    """
    Embeddings客户端基类
    提供统一的文本嵌入接口
    """

    def __init__(self, model_name: Optional[str] = None):
        """
        初始化Embeddings客户端

        Args:
            model_name: 嵌入模型名称
        """
        self.model_name = model_name or "paraphrase-multilingual-mpnet-base-v2"
        self._embeddings = None
        self._initialize()

    def _initialize(self):
        """初始化底层嵌入模型"""
        raise NotImplementedError("子类必须实现_initialize方法")

    @property
    def embeddings(self):
        """获取底层嵌入模型实例"""
        if self._embeddings is None:
            self._initialize()
        return self._embeddings

    def embed_text(self, text: str) -> List[float]:
        """
        嵌入单个文本

        Args:
            text: 输入文本

        Returns:
            嵌入向量
        """
        return self.embeddings.embed_query(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        批量嵌入文本

        Args:
            texts: 输入文本列表

        Returns:
            嵌入向量列表
        """
        return self.embeddings.embed_documents(texts)

    def __repr__(self) -> str:
        return f"EmbeddingsClient(model={self.model_name})"


class HuggingFaceEmbeddings(EmbeddingsClient):
    """
    HuggingFace本地嵌入模型
    支持多语言（中英文等50+语言）
    使用Transformers库本地运行
    支持延迟加载（仅在首次使用时加载模型）
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-mpnet-base-v2", lazy_load: bool = True):
        """
        初始化HuggingFace嵌入

        Args:
            model_name: 模型名称或路径，默认使用多语言模型
            lazy_load: 是否延迟加载（默认True，首次使用时才加载模型）
        """
        self.model_name = model_name
        self._lazy_load = lazy_load
        self._embeddings = None
        self._initialized = False

        # 如果不延迟加载，立即初始化
        if not lazy_load:
            self._initialize()

    def _initialize(self):
        """初始化HuggingFace嵌入模型（延迟执行）"""
        if self._initialized:
            return

        try:
            from langchain_huggingface import HuggingFaceEmbeddings as LC_HFEmbeddings

            print(f"📦 正在加载HuggingFace嵌入模型: {self.model_name}")
            print("   (首次运行会自动下载模型，约420MB)")

            self._embeddings = LC_HFEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": "cpu"},  # 可改为"cuda"如果可用
                encode_kwargs={"normalize_embeddings": True},
            )
            self._initialized = True

            print(f"✅ HuggingFace嵌入模型加载成功")
        except ImportError:
            raise ImportError(
                "请先安装langchain-huggingface: pip install langchain-huggingface"
            )
        except Exception as e:
            print(f"⚠️ HuggingFace嵌入初始化失败: {e}")
            raise

    @property
    def embeddings(self):
        """获取底层嵌入模型实例（延迟加载）"""
        if self._embeddings is None:
            self._initialize()
        return self._embeddings


# ==================== 便捷函数 ====================

_embeddings_cache: Optional[EmbeddingsClient] = None


def get_embeddings(
    provider: str = "huggingface",
    model_name: Optional[str] = "paraphrase-multilingual-mpnet-base-v2",
    force_new: bool = False,
) -> EmbeddingsClient:
    """
    获取Embeddings客户端单例

    Args:
        provider: 嵌入模型提供商，目前仅支持 "huggingface"
        model_name: 模型名称（HuggingFace）
        force_new: 是否强制创建新实例

    Returns:
        Embeddings客户端实例
    """
    global _embeddings_cache

    if force_new or _embeddings_cache is None:
        if provider == "huggingface":
            _embeddings_cache = HuggingFaceEmbeddings(model_name=model_name)
        else:
            raise ValueError(f"不支持的嵌入提供商: {provider}，目前仅支持 'huggingface'")

    return _embeddings_cache


# ==================== 测试代码 ====================
if __name__ == "__main__":
    print("🧪 测试HuggingFace Embeddings客户端...")

    # 测试文本（中英文混合）
    test_texts = [
        "This is a test sentence for embedding.",
        "Machine learning is a subset of artificial intelligence.",
        "知识图谱增强信息检索。",
    ]

    print(f"\n📦 测试HuggingFace嵌入...")
    try:
        embeddings = get_embeddings()
        print(f"✅ 嵌入模型: {embeddings}")

        # 测试单个文本嵌入
        print("📝 测试单个文本嵌入...")
        vector = embeddings.embed_text(test_texts[0])
        print(f"向量维度: {len(vector)}")
        print(f"向量前5个值: {vector[:5]}")

        # 测试批量嵌入
        print("\n📝 测试批量嵌入...")
        vectors = embeddings.embed_texts(test_texts)
        print(f"嵌入向量数量: {len(vectors)}")
        print(f"每个向量维度: {[len(v) for v in vectors]}")

        print(f"✅ HuggingFace 测试通过！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
