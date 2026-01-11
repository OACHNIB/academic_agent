"""
测试统一检索器
验证所有模式是否正常工作
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

from modules.rag.unified_retriever import get_retriever
from modules.rag.vector_store import get_vector_store


def test_unified_retriever_modes():
    """测试统一检索器的所有模式"""

    print("=" * 60)
    print("🧪 统一检索器测试")
    print("=" * 60)

    # 确保有向量数据
    store = get_vector_store()
    stats = store.get_stats()
    print(f"\n📊 向量库状态: {stats['total_documents']} 个文档")

    if stats['total_documents'] == 0:
        print("⚠️ 向量库为空，请先运行: python tests/test_multilingual.py")
        return

    query = "What is quantum computing?"

    # 测试所有模式
    modes = ["vector", "agentic", "hybrid", "full"]

    for mode in modes:
        print(f"\n{'='*60}")
        print(f"🔍 测试模式: {mode}")
        print(f"{'='*60}")

        retriever = get_retriever(mode=mode)

        # 获取检索器配置
        print(f"配置:")
        print(f"  - enable_agentic: {retriever.enable_agentic}")
        print(f"  - enable_graph: {retriever.enable_graph}")

        # 执行检索
        results = retriever.retrieve(query, top_k=3, reflect=True)

        print(f"\n结果:")
        print(f"  - 查询: {results['query']}")
        print(f"  - 向量结果数: {len(results['vector_results'])}")
        print(f"  - 图谱结果数: {len(results['graph_results'])}")
        print(f"  - 融合结果数: {len(results['sources'])}")

        if results.get('reflection'):
            print(f"  - 自反检索:")
            reflection = results['reflection']
            print(f"    - 原始查询: {reflection.get('original_query', 'N/A')}")
            print(f"    - 优化查询: {reflection.get('refined_query', 'N/A')}")
            print(f"    - 迭代次数: {reflection.get('iterations', 0)}")

        print(f"\n  前3个结果:")
        for i, source in enumerate(results['sources'][:3], 1):
            print(f"    {i}. {source.get('metadata', {}).get('title', 'N/A')[:50]}...")
            print(f"       分数: {source['score']:.2f}, 来源: {source['source']}")

    print(f"\n{'='*60}")
    print("✅ 所有模式测试完成！")
    print(f"{'='*60}")


def test_chinese_query():
    """测试中文查询"""
    print(f"\n{'='*60}")
    print("🔍 测试中文查询")
    print(f"{'='*60}")

    retriever = get_retriever(mode="full")
    query = "什么是量子神经网络？"

    print(f"查询: {query}")

    results = retriever.retrieve(query, top_k=3, reflect=True)

    print(f"\n结果:")
    print(f"  - 向量结果数: {len(results['vector_results'])}")
    print(f"  - 融合结果数: {len(results['sources'])}")

    if results.get('reflection'):
        print(f"  - 自反检索:")
        reflection = results['reflection']
        print(f"    - 原始查询: {reflection.get('original_query', 'N/A')}")
        print(f"    - 优化查询: {reflection.get('refined_query', 'N/A')}")

    print(f"\n  前3个结果:")
    for i, source in enumerate(results['sources'][:3], 1):
        print(f"    {i}. {source.get('metadata', {}).get('title', 'N/A')[:50]}...")
        print(f"       分数: {source['score']:.2f}")


if __name__ == "__main__":
    test_unified_retriever_modes()
    test_chinese_query()
