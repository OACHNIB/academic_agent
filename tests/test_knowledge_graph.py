"""
测试知识图谱功能
验证Neo4j连接、实体抽取、图谱构建和查询
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

from modules.kg.graph import get_knowledge_graph
from modules.kg.builder import get_graph_builder
from modules.kg.query import get_graph_query


def test_neo4j_connection():
    """测试Neo4j连接"""
    print("=" * 60)
    print("🧪 测试1: Neo4j连接")
    print("=" * 60)

    kg = get_knowledge_graph()

    if kg.driver:
        print("✅ Neo4j连接成功")

        # 获取统计信息
        stats = kg.get_statistics()
        print(f"\n📊 当前图谱统计:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
    else:
        print("❌ Neo4j连接失败")
        return False

    return True


def test_entity_extraction():
    """测试实体抽取"""
    print("\n\n" + "=" * 60)
    print("🧪 测试2: 实体抽取")
    print("=" * 60)

    from modules.kg.extractor import get_graph_extractor

    extractor = get_graph_extractor()

    # 测试数据
    test_paper = {
        "paper_id": "test_001",
        "title": "Attention Is All You Need",
        "content": """
        This paper introduces the Transformer model, a new neural network architecture.
        Authors: Ashish Vaswani, Noam Shazeer, Niki Parmar, et al.
        Affiliation: Google Brain
        The model uses self-attention mechanisms and achieves state-of-the-art results.
        Dataset: WMT 2014 English-German translation task.
        Conference: NeurIPS 2017
        """
    }

    print(f"\n测试论文: {test_paper['title']}")

    graph_data = extractor.extract_from_paper(
        paper_id=test_paper["paper_id"],
        title=test_paper["title"],
        content=test_paper["content"],
    )

    print(f"\n✅ 抽取结果:")
    print(f"   实体数量: {len(graph_data.entities)}")
    print(f"   关系数量: {len(graph_data.relations)}")

    print(f"\n📦 实体列表:")
    for entity in graph_data.entities[:10]:
        print(f"   - {entity.entity_type}: {entity.name}")

    print(f"\n🔗 关系列表:")
    for relation in graph_data.relations[:10]:
        print(f"   - {relation.from_entity} --[{relation.relation_type}]--> {relation.to_entity}")

    return len(graph_data.entities) > 0


def test_graph_builder():
    """测试图谱构建"""
    print("\n\n" + "=" * 60)
    print("🧪 测试3: 图谱构建")
    print("=" * 60)

    builder = get_graph_builder()

    # 测试论文
    test_papers = [
        {
            "paper_id": "kg_test_001",
            "title": "Attention Is All You Need",
            "content": "This paper introduces the Transformer model for sequence transduction tasks. Authors: Ashish Vaswani, Noam Shazeer. Affiliation: Google Brain.",
        },
        {
            "paper_id": "kg_test_002",
            "title": "BERT: Pre-training of Deep Bidirectional Transformers",
            "content": "This paper introduces BERT, a new language representation model. Authors: Jacob Devlin, Ming-Wei Chang. Affiliation: Google AI Language.",
        },
    ]

    print(f"\n添加 {len(test_papers)} 篇测试论文...")

    stats = builder.batch_add_papers(test_papers)

    print(f"\n✅ 构建结果:")
    print(f"   成功: {stats['success']}")
    print(f"   失败: {stats['failed']}")

    # 获取图谱摘要
    summary = builder.get_graph_summary()
    print(f"\n📊 图谱摘要:")
    print(f"   统计: {summary['statistics']}")
    if summary['top_authors']:
        print(f"   热门作者: {summary['top_authors'][:3]}")
    if summary['top_methods']:
        print(f"   热门方法: {summary['top_methods'][:3]}")

    return stats['success'] > 0


def test_graph_query():
    """测试图谱查询"""
    print("\n\n" + "=" * 60)
    print("🧪 测试4: 图谱查询")
    print("=" * 60)

    query = get_graph_query()

    # 测试作者查询
    print("\n【查询作者信息】")
    author_info = query.get_author_info("Ashish Vaswani")
    if author_info:
        print(f"✅ 找到作者: {author_info}")
    else:
        print("⚠ 未找到作者信息")

    # 测试论文查询
    print("\n【查询论文】")
    paper = query.get_paper_by_id("kg_test_001")
    if paper:
        print(f"✅ 找到论文: {paper.get('title', 'Unknown')}")
    else:
        print("⚠ 未找到论文")

    # 测试图谱分析
    print("\n【图谱分析】")
    analytics = query.get_graph_analytics()
    print(f"   总论文数: {analytics.get('total_papers', 0)}")
    print(f"   总作者数: {analytics.get('total_authors', 0)}")
    print(f"   总机构数: {analytics.get('total_institutions', 0)}")
    print(f"   总方法数: {analytics.get('total_methods', 0)}")

    return analytics.get('total_papers', 0) > 0


def test_workflow_integration():
    """测试工作流集成"""
    print("\n\n" + "=" * 60)
    print("🧪 测试5: 工作流集成")
    print("=" * 60)

    from modules.workflow.graph import get_research_workflow

    workflow = get_research_workflow(topic="knowledge graph test", force_new=True)

    # 添加测试论文
    workflow.add_paper(
        paper_id="workflow_test_001",
        title="Graph Neural Networks",
        abstract="This paper introduces graph neural networks for learning on graph-structured data.",
        metadata={"title": "Graph Neural Networks"}
    )

    print(f"\n✅ 添加了测试论文到工作流")

    # 添加到知识图谱
    print("\n【添加到知识图谱】")
    stats = workflow.add_papers_to_knowledge_graph()

    print(f"✅ 添加结果: 成功 {stats['success']}, 失败 {stats['failed']}")

    # 获取图谱摘要
    print("\n【获取图谱摘要】")
    summary = workflow.get_knowledge_graph_summary()
    if summary:
        print(f"✅ 图谱统计: {summary['statistics']}")
    else:
        print("⚠ 无法获取图谱摘要")

    return stats['success'] > 0


if __name__ == "__main__":
    print("🧪 知识图谱功能测试\n")

    results = {}

    # 测试1: Neo4j连接
    try:
        results['connection'] = test_neo4j_connection()
    except Exception as e:
        print(f"\n❌ 连接测试失败: {e}")
        results['connection'] = False

    if not results.get('connection'):
        print("\n⚠ Neo4j连接失败，跳过后续测试")
        print("   请检查Neo4j是否运行: docker-compose up -d neo4j")
    else:
        # 测试2: 实体抽取
        try:
            results['extraction'] = test_entity_extraction()
        except Exception as e:
            print(f"\n❌ 实体抽取测试失败: {e}")
            results['extraction'] = False

        # 测试3: 图谱构建
        try:
            results['builder'] = test_graph_builder()
        except Exception as e:
            print(f"\n❌ 图谱构建测试失败: {e}")
            results['builder'] = False

        # 测试4: 图谱查询
        try:
            results['query'] = test_graph_query()
        except Exception as e:
            print(f"\n❌ 图谱查询测试失败: {e}")
            results['query'] = False

        # 测试5: 工作流集成
        try:
            results['workflow'] = test_workflow_integration()
        except Exception as e:
            print(f"\n❌ 工作流集成测试失败: {e}")
            results['workflow'] = False

    # 总结
    print("\n\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)

    for feature, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {feature}: {status}")

    all_passed = all(results.values())
    print("\n" + ("=" * 60))
    if all_passed:
        print("✅ 所有测试通过！")
    else:
        print("⚠️ 部分测试失败，请检查")
    print("=" * 60)
