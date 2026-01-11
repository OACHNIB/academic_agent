"""
CLI交互框架示例
展示如何在CLI层实现用户确认机制（推荐方案）
"""
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

from modules.workflow.graph import ResearchWorkflow, get_research_workflow
from modules.search.paper_downloader import get_paper_downloader


class CLIInteraction:
    """
    CLI交互类
    处理用户确认、选择等交互逻辑
    """

    @staticmethod
    def confirm(message: str, default: bool = False) -> bool:
        """
        询问用户是/否

        Args:
            message: 提示消息
            default: 默认值（用户直接回车时使用）

        Returns:
            用户选择
        """
        suffix = " [Y/n]" if default else " [y/N]"
        while True:
            response = input(f"{message}{suffix}: ").strip().lower()
            if not response:
                return default
            if response in ('y', 'yes', '是', 'ok'):
                return True
            if response in ('n', 'no', '否', 'cancel'):
                return False
            print("请输入 y/n 或 yes/no")

    @staticmethod
    def select_option(message: str, options: List[str], default: int = 0) -> int:
        """
        让用户从选项中选择

        Args:
            message: 提示消息
            options: 选项列表
            default: 默认选项索引

        Returns:
            选择的索引
        """
        print(f"\n{message}")
        for i, option in enumerate(options):
            marker = ">" if i == default else " "
            print(f"  {marker} {i + 1}. {option}")

        while True:
            try:
                response = input(f"请选择 [1-{len(options)}，默认{default + 1}]: ").strip()
                if not response:
                    return default
                choice = int(response) - 1
                if 0 <= choice < len(options):
                    return choice
                print(f"请输入 1-{len(options)} 之间的数字")
            except ValueError:
                print("请输入有效的数字")

    @staticmethod
    def select_papers(message: str, papers: List[Dict[str, Any]], max_select: int = 5) -> List[str]:
        """
        让用户选择论文

        Args:
            message: 提示消息
            papers: 论文列表
            max_select: 最多选择数量

        Returns:
            选择的paper_id列表
        """
        print(f"\n{message} (最多选择{max_select}篇)")
        print("-" * 60)

        selected = []

        for i, paper in enumerate(papers[:max_select * 2]):  # 显示更多选项
            paper_id = paper.get("paper_id", "")
            title = paper.get("title", "未知")
            score = paper.get("avg_score", paper.get("similarity_score", 0))
            source = paper.get("metadata", {}).get("source", "arxiv")

            print(f"\n[{i + 1}] {title}")
            print(f"    ID: {paper_id}")
            print(f"    来源: {source}")
            print(f"    评分: {score:.2f}")

            # 询问是否选择
            if len(selected) >= max_select:
                print(f"    (已达到最大选择数 {max_select})")
                continue

            if CLIInteraction.confirm(f"    是否选择这篇论文?", default=False):
                selected.append(paper_id)

        return selected


def interactive_workflow_example():
    """
    交互式工作流示例
    展示完整的用户确认流程
    """
    print("=" * 60)
    print("🎓 学术助手 - 交互式研究工作流")
    print("=" * 60)

    # 步骤1：输入研究主题
    topic = input("\n请输入研究主题: ").strip() or "quantum computing"
    print(f"✅ 研究主题: {topic}")

    # 创建工作流
    workflow = get_research_workflow(topic=topic, force_new=True)

    # 步骤2：选择论文来源
    source_choice = CLIInteraction.select_option(
        "选择论文来源",
        ["仅从ArXiv搜索", "仅从本地PDF", "ArXiv + 本地PDF（推荐）", "从向量库已有论文"],
        default=2
    )

    # 步骤3：搜索论文
    print("\n" + "=" * 60)
    print("【步骤3】搜索论文")
    print("=" * 60)

    if source_choice == 0:  # 仅ArXiv
        query = input(f"搜索关键词 [默认: {topic}]: ").strip() or topic
        count = workflow.add_papers_from_arxiv(query=query, max_results=10)
        print(f"✅ 从ArXiv找到 {count} 篇论文")

    elif source_choice == 1:  # 仅本地
        directory = input("PDF目录 [默认: data/papers]: ").strip() or None
        count = workflow.add_papers_from_local(directory=directory, max_papers=10)
        print(f"✅ 从本地找到 {count} 篇论文")

    elif source_choice == 2:  # ArXiv + 本地
        # 先本地
        local_count = workflow.add_papers_from_local(max_papers=5)
        print(f"✅ 从本地找到 {local_count} 篇论文")

        # 再ArXiv
        if CLIInteraction.confirm("是否从ArXiv搜索更多论文?", default=True):
            query = input(f"搜索关键词 [默认: {topic}]: ").strip() or topic
            arxiv_count = workflow.add_papers_from_arxiv(query=query, max_results=10)
            print(f"✅ 从ArXiv找到 {arxiv_count} 篇论文")

    else:  # 向量库
        count = workflow.add_papers_from_vector_store(query=topic, top_k=10)
        print(f"✅ 从向量库找到 {count} 篇论文")

    # 步骤4：排序并选择论文
    print("\n" + "=" * 60)
    print("【步骤4】排序和选择论文")
    print("=" * 60)

    # 获取排序后的候选论文
    ranked_papers = workflow.get_ranked_candidates(top_n=10)

    if not ranked_papers:
        print("❌ 没有找到候选论文，请调整搜索条件后重试")
        return

    print(f"\n共有 {len(ranked_papers)} 篇候选论文")

    # 让用户选择论文
    selected_ids = CLIInteraction.select_papers(
        "请选择要下载/处理的论文",
        ranked_papers,
        max_select=5
    )

    if not selected_ids:
        print("❌ 未选择任何论文")
        return

    print(f"\n✅ 已选择 {len(selected_ids)} 篇论文")

    # 步骤5：下载确认（对于ArXiv论文）
    print("\n" + "=" * 60)
    print("【步骤5】下载论文")
    print("=" * 60)

    downloader = get_paper_downloader()

    for paper_id in selected_ids:
        # 查找对应的论文
        paper = next((p for p in ranked_papers if p.get("paper_id") == paper_id), None)
        if not paper:
            continue

        source = paper.get("metadata", {}).get("source", "unknown")

        if source == "local":
            print(f"✓ {paper['title']} (本地已有)")
            continue

        if source == "arxiv":
            title = paper.get("title", "")
            print(f"\n论文: {title}")
            print(f"ID: {paper_id}")

            if CLIInteraction.confirm("是否下载这篇论文?", default=True):
                try:
                    # 这里需要调用实际的下载函数
                    # success = downloader.download_by_id(paper_id)
                    print(f"✅ 已添加到下载队列")
                except Exception as e:
                    print(f"❌ 下载失败: {e}")
            else:
                print(f"⊗ 跳过下载")

    # 步骤6：运行工作流
    print("\n" + "=" * 60)
    print("【步骤6】运行分析工作流")
    print("=" * 60)

    if not CLIInteraction.confirm("是否开始运行筛选和分析工作流?", default=True):
        print("用户取消")
        return

    print("\n正在运行...")
    final_state = workflow.run()

    # 步骤7：生成报告
    print("\n" + "=" * 60)
    print("【步骤7】生成报告")
    print("=" * 60)

    # 显示摘要
    print(f"\n📊 工作流完成:")
    print(f"   候选: {final_state.total_screened} 篇")
    print(f"   接受: {final_state.total_accepted} 篇")
    print(f"   深读: {len(final_state.deep_read_results)} 篇")

    # 询问是否保存报告
    if CLIInteraction.confirm("是否生成并保存Markdown报告?", default=True):
        filepath = workflow.save_report_as_markdown(
            include_survey=True,
            include_logs=False
        )
        print(f"✅ 报告已保存到: {filepath}")

        # 询问是否打开报告
        if CLIInteraction.confirm("是否打开报告文件?", default=False):
            import os
            os.startfile(filepath)  # Windows

    # 显示综述
    if final_state.survey_state:
        if CLIInteraction.confirm("是否显示生成的综述?", default=False):
            print("\n" + "=" * 60)
            print("学术综述")
            print("=" * 60)
            survey = workflow.get_survey()
            if survey:
                print(survey)

    print("\n" + "=" * 60)
    print("✅ 工作流完成！")
    print("=" * 60)


def simple_cli_example():
    """
    简化的CLI示例
    展示最小化实现
    """
    # 创建工作流
    workflow = get_research_workflow(topic="machine learning", force_new=True)

    # 搜索
    workflow.add_papers_from_arxiv(query="neural networks", max_results=5)

    # 获取排序结果
    papers = workflow.get_ranked_candidates(top_n=5)

    # 显示并选择
    print("找到以下论文:")
    for i, p in enumerate(papers):
        print(f"{i+1}. {p['title']}")

    # 用户选择
    selected = input("请输入要处理的论文编号 (用逗号分隔): ")
    indices = [int(x.strip()) - 1 for x in selected.split(',') if x.strip().isdigit()]

    # 过滤候选列表
    workflow.state.candidate_papers = [papers[i] for i in indices if 0 <= i < len(papers)]

    # 运行工作流
    if input("是否开始运行? (y/n): ").lower() == 'y':
        final_state = workflow.run()

        # 保存报告
        if input("是否保存报告? (y/n): ").lower() == 'y':
            filepath = workflow.save_report_as_markdown()
            print(f"报告已保存: {filepath}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="交互式工作流CLI示例")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["full", "simple"],
        default="full",
        help="交互模式"
    )

    args = parser.parse_args()

    if args.mode == "full":
        interactive_workflow_example()
    else:
        simple_cli_example()
