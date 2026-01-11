"""
工作流节点函数
实现SOP各阶段的处理节点
"""
from typing import List, Dict, Any, Optional
from modules.workflow.states import (
    WorkflowState,
    ScreeningState,
    DeepReadState,
    SurveyState,
    WorkflowStage,
    ScreeningDecision,
    create_screening_state,
    create_deep_read_state,
)
from modules.workflow.prompts import (
    SCREENING_SYSTEM_PROMPT,
    DEEP_READ_SYSTEM_PROMPT,
    get_screening_prompt,
    get_deep_read_prompt,
    parse_screening_response,
    parse_deep_read_response,
)
from core.llm import get_llm
from modules.rag.reader import PDFReader, get_pdf_reader
from modules.rag.vector_store import VectorStore, get_vector_store


# ==================== 筛选节点 ====================

def screening_node(state: WorkflowState) -> WorkflowState:
    """
    筛选节点：评估候选论文，决定是否接受进入深读阶段

    Args:
        state: 当前工作流状态

    Returns:
        更新后的工作流状态
    """
    from modules.rag.reader import get_pdf_reader

    state.add_log("=== 开始筛选阶段 ===")
    state.current_stage = WorkflowStage.SCREENING

    llm = get_llm(temperature=0.3)
    pdf_reader = get_pdf_reader()

    # 如果没有候选论文，从向量库搜索相关论文
    if not state.candidate_papers and state.topic:
        state.add_log(f"从向量库搜索与 '{state.topic}' 相关的论文")
        vector_store = get_vector_store()
        search_results = vector_store.search(state.topic, top_k=10)
        state.candidate_papers = search_results
        state.add_log(f"找到 {len(search_results)} 篇候选论文")

    # 遍历候选论文进行筛选
    for paper in state.candidate_papers:
        paper_id = paper.get("metadata", {}).get("paper_id", "")
        title = paper.get("metadata", {}).get("title", "未知")
        content = paper.get("content", "")

        # 如果已在接受/拒绝列表中，跳过
        if paper_id in state.accepted_paper_ids or paper_id in state.rejected_paper_ids:
            continue

        state.add_log(f"正在评估论文: {title}")

        # 创建筛选状态
        screening = create_screening_state(
            paper_id=paper_id,
            title=title,
            abstract=content[:1000],  # 使用前1000字符作为摘要
            metadata=paper.get("metadata", {}),
        )

        # 调用LLM进行评估
        prompt = get_screening_prompt(
            topic=state.topic,
            title=title,
            abstract=content[:1000],
            metadata=paper.get("metadata", {}),
        )

        try:
            response = llm.invoke(
                message=prompt,
                system_prompt=SCREENING_SYSTEM_PROMPT,
            )

            # 解析响应
            parsed = parse_screening_response(response)

            # 更新筛选状态
            screening.relevance_score = parsed["relevance_score"]
            screening.quality_score = parsed["quality_score"]
            screening.decision_reason = parsed["decision_reason"]

            # 根据评分做出决策
            avg_score = (screening.relevance_score + screening.quality_score) / 2

            # 调整阈值：更宽松的接受标准，更严格的拒绝标准
            if avg_score >= 0.3 or parsed["decision"] == "accept":
                screening.decision = ScreeningDecision.ACCEPT
                state.accepted_paper_ids.append(paper_id)
                state.total_accepted += 1
                state.add_log(f"  ✓ 接受论文: {title} (相关度: {screening.relevance_score:.2f}, 质量: {screening.quality_score:.2f})")
            elif avg_score < 0.15 or parsed["decision"] == "reject":
                screening.decision = ScreeningDecision.REJECT
                state.rejected_paper_ids.append(paper_id)
                state.total_rejected += 1
                state.add_log(f"  ✗ 拒绝论文: {title} (相关度: {screening.relevance_score:.2f}, 质量: {screening.quality_score:.2f})")
            else:
                screening.decision = ScreeningDecision.NEED_MORE_INFO
                state.add_log(f"  ? 需要更多信息: {title} (平均分: {avg_score:.2f})")

            state.screening_results.append(screening)
            state.total_screened += 1

        except Exception as e:
            state.add_log(f"  ⚠ 评估失败: {e}")
            continue

    state.add_log(f"筛选完成: 接受 {state.total_accepted}/{state.total_screened} 篇")

    return state


# ==================== 深读节点 ====================

def deep_read_node(state: WorkflowState) -> WorkflowState:
    """
    深读节点：深入分析已接受的论文

    Args:
        state: 当前工作流状态

    Returns:
        更新后的工作流状态
    """
    state.add_log("=== 开始深读阶段 ===")
    state.current_stage = WorkflowStage.DEEP_READ

    llm = get_llm(temperature=0.5)
    vector_store = get_vector_store()

    # 获取已接受的论文
    accepted_ids = state.accepted_paper_ids

    if not accepted_ids:
        state.add_log("没有需要深读的论文")
        return state

    state.add_log(f"准备深读 {len(accepted_ids)} 篇论文")

    # 为每篇接受的论文进行深读分析
    for paper_id in accepted_ids:
        state.add_log(f"正在深读: {paper_id}")

        # 从向量库获取完整内容
        # 注意：这里简化处理，实际应该从原始PDF或向量库获取完整内容
        # 为了演示，我们使用向量搜索获取相关内容片段

        # 创建深读状态
        deep_read = create_deep_read_state(paper_id=paper_id)

        # 搜索该论文的相关内容
        search_results = vector_store.search(paper_id, top_k=10)

        if not search_results:
            state.add_log(f"  ⚠ 未找到论文 {paper_id} 的内容")
            continue

        # 聚合内容
        full_content = "\n\n".join([
            result.get("content", "") for result in search_results
        ])

        # 调用LLM进行深读分析
        title = search_results[0].get("metadata", {}).get("title", paper_id)

        prompt = get_deep_read_prompt(
            topic=state.topic,
            title=title,
            content=full_content[:5000],  # 限制长度
        )

        try:
            response = llm.invoke(
                message=prompt,
                system_prompt=DEEP_READ_SYSTEM_PROMPT,
            )

            # 解析响应
            parsed = parse_deep_read_response(response)

            # 更新深读状态
            deep_read.summary = parsed["summary"]
            deep_read.methodology = parsed["methodology"]
            deep_read.results = parsed["results"]
            deep_read.limitations = parsed["limitations"]

            state.deep_read_results.append(deep_read)
            state.add_log(f"  ✓ 深读完成: {paper_id}")

        except Exception as e:
            state.add_log(f"  ⚠ 深读失败: {e}")
            continue

    state.add_log(f"深读完成: {len(state.deep_read_results)} 篇论文")

    return state


# ==================== 综述节点 ====================

def survey_node(state: WorkflowState) -> WorkflowState:
    """
    综述节点：综合多篇深读结果生成领域综述

    Args:
        state: 当前工作流状态

    Returns:
        更新后的工作流状态
    """
    state.add_log("=== 开始综述阶段 ===")
    state.current_stage = WorkflowStage.SURVEY

    if not state.deep_read_results:
        state.add_log("没有深读结果，无法生成综述")
        state.current_stage = WorkflowStage.COMPLETED
        return state

    llm = get_llm(temperature=0.7)

    # 准备深读结果汇总
    summaries = [dr.to_dict() for dr in state.deep_read_results]

    # 创建综述状态
    from modules.workflow.states import create_survey_state
    survey = create_survey_state(
        topic=state.topic,
        paper_ids=state.accepted_paper_ids,
        deep_read_results=state.deep_read_results,
    )

    state.add_log(f"生成综述: 基于 {len(summaries)} 篇论文")

    # 调用LLM生成综述
    from modules.workflow.prompts import get_survey_prompt

    prompt = get_survey_prompt(
        topic=state.topic,
        deep_read_summaries=summaries,
    )

    try:
        response = llm.invoke(
            message=prompt,
            system_prompt="你是一位领域专家，负责综合多篇论文生成学术综述。",
        )

        # 简单解析综述内容（实际可以用更复杂的解析）
        survey.introduction = response[:1000]
        survey.background = ""
        survey.methodology_comparison = ""
        survey.results_summary = ""
        survey.discussion = ""
        survey.future_work = ""
        survey.conclusion = response[-500:] if len(response) > 500 else response

        state.survey_state = survey
        state.add_log("✓ 综述生成完成")

    except Exception as e:
        state.add_log(f"⚠ 综述生成失败: {e}")

    state.current_stage = WorkflowStage.COMPLETED
    state.add_log("=== 工作流完成 ===")

    return state


# ==================== 辅助函数 ====================

def should_continue_screening(state: WorkflowState) -> bool:
    """判断是否继续筛选"""
    # 如果有足够的已接受论文，停止筛选
    if state.total_accepted >= 5:
        return False
    # 如果已经筛选了所有候选论文，停止
    if state.total_screened >= len(state.candidate_papers):
        return False
    return True


def should_deep_read(state: WorkflowState) -> bool:
    """判断是否进入深读阶段"""
    return state.total_accepted > 0


def should_generate_survey(state: WorkflowState) -> bool:
    """判断是否生成综述"""
    return len(state.deep_read_results) >= 2
