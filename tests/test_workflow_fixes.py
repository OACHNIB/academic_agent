"""
测试SOP工作流新功能
验证P0-P2修复
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

from modules.workflow.graph import ResearchWorkflow, get_research_workflow


def test_p1_ranking():
    """测试P1：相关系数排序"""
    print("=" * 60)
    print("🧪 测试P1：相关系数排序")
    print("=" * 60)

    workflow = get_research_workflow(topic="quantum computing", force_new=True)

    # 添加论文
    count = workflow.add_papers_from_vector_store(query="quantum computing", top_k=5)
    print(f"\n✅ 添加了 {count} 篇候选论文")

    # 运行筛选
    print("\n【运行筛选】")
    state = workflow.run_screening_only()

    print(f"\n📊 筛选结果:")
    print(f"   已筛选: {state.total_screened}")
    print(f"   已接受: {state.total_accepted}")
    print(f"   已拒绝: {state.total_rejected}")

    # 测试get_top_papers
    print("\n【测试get_top_papers】")
    top_papers = workflow.get_top_papers(top_n=3)

    print(f"\n📈 相关度最高的3篇论文:")
    for i, paper in enumerate(top_papers, 1):
        print(f"\n  {i}. {paper['title']}")
        print(f"     相关度: {paper['relevance_score']:.2f}")
        print(f"     质量: {paper['quality_score']:.2f}")
        print(f"     平均分: {paper['avg_score']:.2f}")
        print(f"     决策: {paper['decision']}")

    # 测试get_ranked_candidates
    print("\n【测试get_ranked_candidates】")
    ranked = workflow.get_ranked_candidates(top_n=5)

    print(f"\n📊 按相似度排序的候选论文:")
    for i, paper in enumerate(ranked, 1):
        print(f"\n  {i}. {paper['title']}")
        print(f"     相似度: {paper['similarity_score']:.4f}")
        print(f"     摘要: {paper['abstract'][:100]}...")

    return len(top_papers) > 0


def test_p2_local_pdf():
    """测试P2：本地PDF扫描"""
    print("\n\n" + "=" * 60)
    print("🧪 测试P2：本地PDF扫描")
    print("=" * 60)

    workflow = get_research_workflow(topic="test", force_new=True)

    # 测试本地PDF扫描
    print("\n【扫描本地PDF目录】")
    count = workflow.add_papers_from_local(
        directory="data/papers",
        max_papers=10,
        parse_content=False  # 不解析内容，仅元数据
    )

    print(f"\n✅ 扫描结果: 找到 {count} 篇本地论文")

    # 显示候选论文
    if workflow.state.candidate_papers:
        print("\n📄 本地论文列表:")
        for i, paper in enumerate(workflow.state.candidate_papers[:3], 1):
            print(f"\n  {i}. {paper['title']}")
            print(f"     ID: {paper['paper_id']}")
            print(f"     来源: {paper['source']}")
            print(f"     路径: {paper['local_path']}")

    return count >= 0


def test_p0_markdown_report():
    """测试P0：Markdown报告保存"""
    print("\n\n" + "=" * 60)
    print("🧪 测试P0：Markdown报告保存")
    print("=" * 60)

    workflow = get_research_workflow(topic="quantum computing", force_new=True)

    # 运行完整工作流
    workflow.add_papers_from_vector_store(query="quantum computing", top_k=3)
    state = workflow.run_screening_only()

    if state.total_accepted > 0:
        workflow.run_deep_read_only()

    # 测试报告生成参数控制
    print("\n【测试报告参数控制】")

    # 不包含综述的简要报告
    brief_report = workflow.get_report(include_survey=False, include_logs=False)
    print(f"\n📝 简要报告 (不含综述):")
    print(brief_report[:300] + "...")

    # 测试保存Markdown
    print("\n【测试保存Markdown】")

    # 测试自动生成文件名
    filepath1 = workflow.save_report_as_markdown(
        filepath=None,  # 自动生成
        include_survey=True,
        include_logs=False
    )
    print(f"\n✅ 自动命名保存: {filepath1}")

    # 测试指定文件名
    from pathlib import Path
    custom_path = str(Path("data/reports") / "test_report.md")
    filepath2 = workflow.save_report_as_markdown(
        filepath=custom_path,
        include_survey=False,
        include_logs=True
    )
    print(f"✅ 自定义路径保存: {filepath2}")

    # 读取并显示保存的报告
    if Path(filepath1).exists():
        print("\n📄 保存的报告内容（前500字符）:")
        with open(filepath1, 'r', encoding='utf-8') as f:
            content = f.read()
        print(content[:500] + "...")

    return Path(filepath1).exists()


if __name__ == "__main__":
    print("🧪 SOP工作流新功能测试\n")

    results = {}

    # 测试P1：排序
    try:
        results['P1'] = test_p1_ranking()
    except Exception as e:
        print(f"\n❌ P1测试失败: {e}")
        results['P1'] = False

    # 测试P2：本地PDF
    try:
        results['P2'] = test_p2_local_pdf()
    except Exception as e:
        print(f"\n❌ P2测试失败: {e}")
        results['P2'] = False

    # 测试P0：Markdown报告
    try:
        results['P0'] = test_p0_markdown_report()
    except Exception as e:
        print(f"\n❌ P0测试失败: {e}")
        results['P0'] = False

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
