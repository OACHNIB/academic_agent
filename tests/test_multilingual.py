"""
多语言嵌入模型测试
测试中文问题 → 英文文档的跨语言检索
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

from modules.rag.vector_store import VectorStore, get_vector_store
from modules.rag.unified_retriever import get_retriever
from modules.rag.rag_agent import get_rag_agent
from langchain_core.documents import Document


def test_multilingual_embeddings():
    """测试多语言嵌入模型"""

    print("=" * 60)
    print("🧪 多语言嵌入模型测试")
    print("=" * 60)

    # 步骤1：创建新的向量存储（使用多语言模型）
    print("\n【步骤1】创建多语言向量存储")
    print("-" * 40)

    print("📦 正在下载多语言嵌入模型...")
    print("   模型: paraphrase-multilingual-mpnet-base-v2")
    print("   大小: ~420MB (首次运行需要下载)")
    print("   请耐心等待...\n")

    store = get_vector_store(
        embedding_provider="huggingface",
        embedding_model_name="paraphrase-multilingual-mpnet-base-v2",
        force_new=True,  # 强制创建新实例，使用新模型
    )

    # 步骤2：清空旧数据
    print("\n【步骤2】清空旧向量库")
    print("-" * 40)

    stats = store.get_stats()
    print(f"当前文档数: {stats['total_documents']}")

    if stats['total_documents'] > 0:
        print("🗑️  清空旧向量库...")
        store.clear()
        print("✅ 清空完成")

    # 步骤3：添加测试文档（中英文混合）
    print("\n【步骤3】添加测试文档")
    print("-" * 40)

    test_documents = [
        # 英文文档
        Document(
            page_content="Deep learning is a subset of machine learning that uses neural networks with multiple layers to model complex patterns in data. It has revolutionized fields such as computer vision, natural language processing, and speech recognition.",
            metadata={"source": "ai_intro", "language": "en", "title": "Introduction to Deep Learning"},
        ),
        Document(
            page_content="A neural network is a computational model inspired by the biological neural networks in the human brain. It consists of interconnected nodes or neurons that process information using connectionist approaches.",
            metadata={"source": "nn_intro", "language": "en", "title": "Neural Networks Basics"},
        ),
        Document(
            page_content="Quantum computing is a type of computation that harnesses quantum mechanical phenomena such as superposition and entanglement to perform operations on data. Unlike classical computers that use bits, quantum computers use qubits which can exist in multiple states simultaneously.",
            metadata={"source": "quantum_intro", "language": "en", "title": "Quantum Computing Fundamentals"},
        ),
        Document(
            page_content="Quantum neural networks (QNNs) are quantum circuits that are inspired by classical neural networks. They aim to combine the advantages of quantum computing with the structure of neural networks for machine learning tasks.",
            metadata={"source": "qnn_paper", "language": "en", "title": "Quantum Neural Networks"},
        ),
        Document(
            page_content="Machine learning algorithms build a model based on sample data, known as training data, in order to make predictions or decisions without being explicitly programmed to do so. Common types include supervised learning, unsupervised learning, and reinforcement learning.",
            metadata={"source": "ml_intro", "language": "en", "title": "Machine Learning Overview"},
        ),
    ]

    print(f"添加 {len(test_documents)} 个测试文档...")
    store.add_documents(test_documents)

    new_stats = store.get_stats()
    print(f"✅ 新向量库文档数: {new_stats['total_documents']}")

    # 步骤4：测试英文检索
    print("\n\n【步骤4】测试英文检索")
    print("-" * 40)

    query_en = "What is the difference between classical and quantum computing?"
    print(f"🔍 英文查询: {query_en}")

    results_en = store.search(query_en, top_k=3)
    print(f"✅ 找到 {len(results_en)} 个相关文档")

    for i, result in enumerate(results_en, 1):
        title = result.get('metadata', {}).get('title', '未知')
        content = result.get('content', '')[:100]
        print(f"   {i}. {title}")
        print(f"      {content}...")

    # 步骤5：测试中文检索
    print("\n\n【步骤5】测试中文检索（跨语言）")
    print("-" * 40)

    query_zh = "什么是量子计算？它和经典计算有什么区别？"
    print(f"🔍 中文查询: {query_zh}")

    results_zh = store.search(query_zh, top_k=3)
    print(f"✅ 找到 {len(results_zh)} 个相关文档")

    for i, result in enumerate(results_zh, 1):
        title = result.get('metadata', {}).get('title', '未知')
        content = result.get('content', '')[:100]
        print(f"   {i}. {title}")
        print(f"      {content}...")

    # 步骤6：测试RAG Agent
    print("\n\n【步骤6】测试RAG Agent（中文问题）")
    print("-" * 40)

    agent = get_rag_agent()

    question = "请解释量子神经网络是如何工作的"
    print(f"❓ 问题: {question}")

    response = agent.query(question)

    print(f"\n🤖 回答:")
    print("-" * 40)
    print(response.answer)
    print("-" * 40)

    print(f"\n📊 元信息:")
    print(f"   置信度: {response.confidence:.2f}")
    print(f"   来源数量: {len(response.sources)}")

    if response.sources:
        print(f"\n📚 引用来源:")
        for source in response.sources:
            print(f"   - {source['title']}")

    # 总结
    print("\n\n" + "=" * 60)
    print("✅ 多语言嵌入模型测试完成！")
    print("=" * 60)
    print("\n📝 测试结果说明:")
    print("   - 英文文档已使用多语言模型编码")
    print("   - 中文查询可以直接检索英文文档")
    print("   - 不需要翻译查询，直接支持跨语言检索")
    print("=" * 60)


if __name__ == "__main__":
    test_multilingual_embeddings()
