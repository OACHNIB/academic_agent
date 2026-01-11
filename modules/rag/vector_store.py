"""
向量存储管理模块
使用ChromaDB存储和检索论文向量
"""
import os
from pathlib import Path
from typing import List, Dict, Optional, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

import chromadb
from chromadb.config import Settings

from config.settings import settings
from core.embeddings import get_embeddings


class VectorStore:
    """
    向量存储管理器
    使用ChromaDB存储论文向量
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_dir: Optional[str] = None,
        embedding_provider: str = "huggingface",
        embedding_model_name: Optional[str] = "paraphrase-multilingual-mpnet-base-v2",
    ):
        """
        初始化向量存储

        Args:
            collection_name: 集合名称
            persist_dir: 持久化目录
            embedding_provider: 嵌入模型提供商 ("huggingface", "qianwen", "zhipu", "auto")
                              默认使用huggingface，支持多语言
            embedding_model_name: 嵌入模型名称（仅当provider=huggingface时有效）
        """
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        self.embedding_provider = embedding_provider
        self.embedding_model_name = embedding_model_name

        # 确保目录存在
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        # 初始化ChromaDB客户端
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )

        # 获取或创建集合
        self.collection = self._get_or_create_collection()

        # 获取嵌入模型（使用指定的provider和model，默认延迟加载）
        if embedding_provider == "huggingface" and embedding_model_name:
            from core.embeddings import HuggingFaceEmbeddings
            # 延迟加载：模型将在首次使用时才加载
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model_name,
                lazy_load=True
            )
        else:
            self.embeddings = get_embeddings(provider=embedding_provider)

        # 文本切分器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )

    def _get_or_create_collection(self):
        """获取或创建集合"""
        try:
            # 尝试获取现有集合
            collection = self.client.get_collection(
                name=self.collection_name,
            )
            print(f"✅ 加载现有向量集合: {self.collection_name}")
        except:
            # 创建新集合
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            print(f"✅ 创建新向量集合: {self.collection_name}")

        return collection

    def add_paper(
        self,
        paper_content: Any,
        paper_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        添加论文到向量库

        Args:
            paper_content: 论文内容对象（PaperContent或类似）
            paper_id: 论文ID
            metadata: 额外元数据

        Returns:
            是否添加成功
        """
        try:
            # 准备文本内容
            full_text = getattr(paper_content, 'full_text', '')
            if not full_text:
                print("⚠️ 论文内容为空，跳过")
                return False

            # 切分文本
            chunks = self.text_splitter.split_text(full_text)

            # 准备元数据
            base_metadata = {
                "paper_id": paper_id,
                "title": getattr(paper_content, 'title', ''),
                "authors": ", ".join(getattr(paper_content, 'authors', [])),
                "abstract": getattr(paper_content, 'abstract', ''),
            }
            if metadata:
                base_metadata.update(metadata)

            # 为每个chunk准备元数据
            chunk_metadatas = [
                {
                    **base_metadata,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                }
                for i in range(len(chunks))
            ]

            # 生成IDs
            ids = [f"{paper_id}_chunk_{i}" for i in range(len(chunks))]

            # 添加到集合
            self.collection.add(
                documents=chunks,
                metadatas=chunk_metadatas,
                ids=ids,
            )

            print(f"✅ 添加论文: {paper_id} ({len(chunks)} 个文本块)")
            return True

        except Exception as e:
            print(f"❌ 添加论文失败: {e}")
            return False

    def add_documents(
        self,
        documents: List[Document],
        ids: Optional[List[str]] = None,
    ) -> bool:
        """
        添加文档到向量库

        Args:
            documents: 文档列表
            ids: 文档ID列表

        Returns:
            是否添加成功
        """
        try:
            # 准备数据
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]

            # 生成IDs
            if ids is None:
                import hashlib
                ids = [
                    hashlib.md5(text.encode()).hexdigest()
                    for text in texts
                ]

            # 添加
            self.collection.add(
                documents=texts,
                metadatas=metadatas,
                ids=ids,
            )

            print(f"✅ 添加 {len(documents)} 个文档")
            return True

        except Exception as e:
            print(f"❌ 添加文档失败: {e}")
            return False

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        相似度搜索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_metadata: 元数据过滤条件

        Returns:
            搜索结果列表
        """
        try:
            # 查询
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                where=filter_metadata,
            )

            # 格式化结果
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    formatted_results.append({
                        "content": doc,
                        "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                        "distance": results['distances'][0][i] if results.get('distances') else None,
                    })

            return formatted_results

        except Exception as e:
            print(f"❌ 搜索失败: {e}")
            return []

    def delete_paper(self, paper_id: str) -> bool:
        """
        删除论文

        Args:
            paper_id: 论文ID

        Returns:
            是否删除成功
        """
        try:
            # 获取所有相关文档的ID
            results = self.collection.get(
                where={"paper_id": paper_id}
            )

            if results['ids']:
                self.collection.delete(ids=results['ids'])
                print(f"✅ 删除论文: {paper_id} ({len(results['ids'])} 个文本块)")
                return True
            else:
                print(f"⚠️ 未找到论文: {paper_id}")
                return False

        except Exception as e:
            print(f"❌ 删除失败: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """
        获取向量库统计信息

        Returns:
            统计信息字典
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "total_documents": count,
                "persist_dir": self.persist_dir,
            }
        except Exception as e:
            return {
                "error": str(e),
            }

    def clear(self):
        """清空向量库"""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self._get_or_create_collection()
            print(f"🗑️  已清空向量集合: {self.collection_name}")
        except Exception as e:
            print(f"❌ 清空失败: {e}")


# ==================== 便捷函数 ====================

_vector_store_cache: Optional[VectorStore] = None


def get_vector_store(
    collection_name: Optional[str] = None,
    embedding_provider: str = "huggingface",
    embedding_model_name: Optional[str] = "paraphrase-multilingual-mpnet-base-v2",
    force_new: bool = False,
) -> VectorStore:
    """
    获取向量存储单例

    Args:
        collection_name: 集合名称
        embedding_provider: 嵌入模型提供商
        embedding_model_name: 嵌入模型名称（HuggingFace）
        force_new: 是否强制创建新实例

    Returns:
        向量存储实例
    """
    global _vector_store_cache

    if force_new or _vector_store_cache is None:
        _vector_store_cache = VectorStore(
            collection_name=collection_name,
            embedding_provider=embedding_provider,
            embedding_model_name=embedding_model_name,
        )

    return _vector_store_cache


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from utils.encoding import fix_encoding
    fix_encoding()

    print("🧪 测试向量存储...")

    # 创建向量存储
    store = get_vector_store()

    # 添加测试文档
    print("\n📝 添加测试文档...")
    test_docs = [
        Document(
            page_content="机器学习是人工智能的一个分支，它使计算机能够在没有明确编程的情况下学习。",
            metadata={"source": "test1", "category": "AI"},
        ),
        Document(
            page_content="深度学习是机器学习的一个子集，使用神经网络来模拟人脑的工作方式。",
            metadata={"source": "test2", "category": "AI"},
        ),
        Document(
            page_content="自然语言处理是AI的一个领域，专注于计算机与人类语言之间的交互。",
            metadata={"source": "test3", "category": "NLP"},
        ),
    ]

    store.add_documents(test_docs)

    # 搜索测试
    print("\n🔍 搜索测试...")
    results = store.search("神经网络和深度学习", top_k=2)

    print(f"找到 {len(results)} 个结果:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['content'][:60]}...")
        print(f"   相似度: {result.get('distance', 'N/A')}")
        print(f"   来源: {result['metadata'].get('source', 'N/A')}")

    # 统计信息
    print(f"\n📊 向量库统计:")
    stats = store.get_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")

    print("\n✅ 向量存储测试完成！")
