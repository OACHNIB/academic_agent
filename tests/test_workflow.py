"""
SOP工作流测试
测试 Screening → Deep Read → Survey 完整流程
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

# 直接从子模块导入，避免修改__init__.py
from modules.workflow.graph import ResearchWorkflow, get_research_workflow
from modules.workflow.states import WorkflowStage


def test_workflow_from_vector_store():
    """测试从向量库论文运行工作流"""

    print("=" * 60)
    print("🧪 SOP工作流测试")
    print("=" * 60)

    # 步骤1：创建工作流
    print("\n【步骤1】创建研究工作流")
    print("-" * 40)

    topic = "quantum computing"
    print(f"📚 研究主题: {topic}")

    workflow = get_research_workflow(
        topic=topic,
        max_papers=5,
        force_new=True,
    )

    print(f"✅ 工作流ID: {workflow.state.workflow_id}")

    # 步骤2：从向量库添加论文
    print("\n【步骤2】从向量库添加论文")
    print("-" * 40)

    count = workflow.add_papers_from_vector_store(query=topic, top_k=5)
    print(f"✅ 添加了 {count} 篇候选论文")

    # 步骤3：运行筛选阶段
    print("\n【步骤3】运行筛选阶段")
    print("-" * 40)

    # run_screening_only 返回 WorkflowState，但我们需要保留 workflow 对象
    state = workflow.run_screening_only()

    print(f"\n📊 筛选结果:")
    print(f"   已筛选: {state.total_screened} 篇")
    print(f"   已接受: {state.total_accepted} 篇")
    print(f"   已拒绝: {state.total_rejected} 篇")

    if state.accepted_paper_ids:
        print(f"\n✅ 接受的论文:")
        for paper_id in state.accepted_paper_ids:
            print(f"   - {paper_id}")

    # 步骤4：运行深读阶段（如果有接受的论文）
    if state.total_accepted > 0:
        print("\n【步骤4】运行深读阶段")
        print("-" * 40)

        state = workflow.run_deep_read_only()
        print(f"✅ 深读完成: {len(state.deep_read_results)} 篇论文")

        # 显示第一篇的摘要
        if state.deep_read_results:
            first = state.deep_read_results[0]
            print(f"\n📝 论文摘要 ({first.paper_id}):")
            print(f"   {first.summary[:200]}...")

    # 步骤5：运行综述阶段（如果有足够的深读结果）
    if len(state.deep_read_results) >= 2:
        print("\n【步骤5】运行综述阶段")
        print("-" * 40)

        state = workflow.run_survey_only()
        print(f"✅ 综述生成完成")

        if state.survey_state:
            print(f"\n📄 综述摘要:")
            print(f"   {state.survey_state.introduction[:200]}...")
    else:
        print("\n【步骤5】跳过综述阶段（深读论文不足2篇）")
        print("-" * 40)

    # 步骤6：生成报告
    print("\n【步骤6】生成工作报告")
    print("-" * 40)

    report = workflow.get_report()
    print(report)

    # 保存状态
    print("\n【步骤7】保存工作流状态")
    print("-" * 40)

    import json
    output_dir = Path(__file__).parent.parent / "data" / "workflows"
    output_dir.mkdir(parents=True, exist_ok=True)

    state_file = output_dir / f"{workflow.state.workflow_id}.json"
    workflow.save_state(str(state_file))
    print(f"✅ 状态已保存到: {state_file}")

    print("\n" + "=" * 60)
    print("✅ SOP工作流测试完成！")
    print("=" * 60)


def test_workflow_manual_papers():
    """测试手动添加论文运行工作流"""

    print("\n\n" + "=" * 60)
    print("🧪 手动添加论文测试")
    print("=" * 60)

    workflow = get_research_workflow(
        topic="graph neural networks",
        force_new=True,
    )

    # 手动添加论文
    print("\n【添加测试论文】")
    print("-" * 40)

    workflow.add_paper(
        paper_id="test_001",
        title="Graph Neural Networks for Node Classification",
        abstract="This paper presents a novel approach to node classification using graph convolutional networks. The proposed method achieves state-of-the-art results on several benchmark datasets.",
        metadata={"authors": ["Author A", "Author B"], "year": 2023},
    )

    workflow.add_paper(
        paper_id="test_002",
        title="Attention-based Graph Neural Networks",
        abstract="We introduce an attention mechanism for graph neural networks that allows the model to focus on important parts of the graph neighborhood.",
        metadata={"authors": ["Author C"], "year": 2024},
    )

    print(f"✅ 添加了 2 篇测试论文")

    # 运行完整工作流
    print("\n【运行完整工作流】")
    print("-" * 40)

    final_state = workflow.run()

    print(f"\n📊 最终状态:")
    print(f"   阶段: {final_state.current_stage.value}")
    print(f"   已接受: {final_state.total_accepted} 篇")
    print(f"   深读: {len(final_state.deep_read_results)} 篇")


def test_prompt_templates():
    """测试提示词模板"""

    print("\n\n" + "=" * 60)
    print("🧪 提示词模板测试")
    print("=" * 60)

    from modules.workflow.prompts import (
        get_screening_prompt,
        get_deep_read_prompt,
        get_survey_prompt,
    )

    print("\n【筛选提示词】")
    print("-" * 40)
    screening_prompt = get_screening_prompt(
        topic="quantum computing",
        title="Quantum Neural Networks",
        abstract="This paper explores the intersection of quantum computing and neural networks...",
    )
    print(screening_prompt[:300] + "...")

    print("\n\n【深读提示词】")
    print("-" * 40)
    deep_read_prompt = get_deep_read_prompt(
        topic="quantum computing",
        title="Quantum Neural Networks",
        content="Full paper content here...",
    )
    print(deep_read_prompt[:300] + "...")

    print("\n\n✅ 提示词模板测试完成")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SOP工作流测试")
    parser.add_argument(
        "--test",
        type=str,
        default="all",
        choices=["all", "vector", "manual", "prompts"],
        help="测试类型",
    )

    args = parser.parse_args()

    if args.test in ["all", "vector"]:
        test_workflow_from_vector_store()

    if args.test in ["all", "manual"]:
        test_workflow_manual_papers()

    if args.test in ["all", "prompts"]:
        test_prompt_templates()
