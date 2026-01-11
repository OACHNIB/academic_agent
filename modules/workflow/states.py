"""
工作流状态定义
定义SOP工作流中各阶段的状态和数据结构
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum


class WorkflowStage(Enum):
    """工作流阶段枚举"""
    SCREENING = "screening"      # 筛选阶段
    DEEP_READ = "deep_read"      # 深读阶段
    SURVEY = "survey"            # 综述阶段
    COMPLETED = "completed"      # 完成


class ScreeningDecision(Enum):
    """筛选决策枚举"""
    ACCEPT = "accept"            # 接受，进入深读
    REJECT = "reject"            # 拒绝，跳过
    NEED_MORE_INFO = "need_more_info"  # 需要更多信息


@dataclass
class ScreeningState:
    """
    筛选阶段状态
    评估论文是否值得深入阅读
    """
    # 输入
    paper_id: str
    paper_title: str
    paper_abstract: str
    paper_metadata: Dict[str, Any] = field(default_factory=dict)

    # 处理结果
    decision: Optional[ScreeningDecision] = None
    decision_reason: str = ""
    relevance_score: float = 0.0  # 相关性评分 0-1
    quality_score: float = 0.0    # 质量评分 0-1

    # 关键信息提取
    key_contributions: List[str] = field(default_factory=list)
    key_methods: List[str] = field(default_factory=list)
    research_questions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "paper_id": self.paper_id,
            "decision": self.decision.value if self.decision else None,
            "decision_reason": self.decision_reason,
            "relevance_score": self.relevance_score,
            "quality_score": self.quality_score,
            "key_contributions": self.key_contributions,
            "key_methods": self.key_methods,
            "research_questions": self.research_questions,
        }


@dataclass
class DeepReadState:
    """
    深读阶段状态
    深入分析论文内容
    """
    # 输入
    paper_id: str
    paper_content: str = ""
    paper_sections: Dict[str, str] = field(default_factory=dict)

    # 分析结果
    summary: str = ""
    methodology: str = ""
    results: str = ""
    limitations: str = ""

    # 提取的结构化信息
    authors: List[str] = field(default_factory=list)
    institutions: List[str] = field(default_factory=list)
    datasets: List[str] = field(default_factory=list)
    metrics: List[str] = field(default_factory=list)

    # 创新点评估
    novelty_score: float = 0.0
    technical_quality: float = 0.0
    reproducibility: float = 0.0

    # 关联论文
    related_works: List[str] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "paper_id": self.paper_id,
            "summary": self.summary,
            "methodology": self.methodology,
            "results": self.results,
            "limitations": self.limitations,
            "authors": self.authors,
            "institutions": self.institutions,
            "datasets": self.datasets,
            "metrics": self.metrics,
            "novelty_score": self.novelty_score,
            "technical_quality": self.technical_quality,
            "reproducibility": self.reproducibility,
            "related_works": self.related_works,
            "citations": self.citations,
        }


@dataclass
class SurveyState:
    """
    综述阶段状态
    综合多篇论文生成领域综述
    """
    # 输入
    topic: str
    paper_ids: List[str] = field(default_factory=list)
    deep_read_results: List[DeepReadState] = field(default_factory=list)

    # 综述内容
    introduction: str = ""
    background: str = ""
    methodology_comparison: str = ""
    results_summary: str = ""
    discussion: str = ""
    future_work: str = ""
    conclusion: str = ""

    # 结构化信息
    common_methods: List[str] = field(default_factory=list)
    key_datasets: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)
    research_gaps: List[str] = field(default_factory=list)

    # 元信息
    total_papers: int = 0
    accepted_papers: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "topic": self.topic,
            "total_papers": self.total_papers,
            "accepted_papers": self.accepted_papers,
            "introduction": self.introduction,
            "background": self.background,
            "methodology_comparison": self.methodology_comparison,
            "results_summary": self.results_summary,
            "discussion": self.discussion,
            "future_work": self.future_work,
            "conclusion": self.conclusion,
            "common_methods": self.common_methods,
            "key_datasets": self.key_datasets,
            "open_questions": self.open_questions,
            "research_gaps": self.research_gaps,
        }


@dataclass
class WorkflowState:
    """
    工作流全局状态
    跟踪整个研究流程的状态
    """
    # 工作流信息
    workflow_id: str = ""
    current_stage: WorkflowStage = WorkflowStage.SCREENING
    topic: str = ""

    # 各阶段状态
    screening_results: List[ScreeningState] = field(default_factory=list)
    deep_read_results: List[DeepReadState] = field(default_factory=list)
    survey_state: Optional[SurveyState] = None

    # 候选论文列表
    candidate_papers: List[Dict[str, Any]] = field(default_factory=list)
    accepted_paper_ids: List[str] = field(default_factory=list)
    rejected_paper_ids: List[str] = field(default_factory=list)

    # 统计信息
    total_screened: int = 0
    total_accepted: int = 0
    total_rejected: int = 0

    # 日志
    logs: List[str] = field(default_factory=list)

    def add_log(self, message: str) -> None:
        """添加日志"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.logs.append(f"[{timestamp}] {message}")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "workflow_id": self.workflow_id,
            "current_stage": self.current_stage.value,
            "topic": self.topic,
            "candidate_papers": len(self.candidate_papers),
            "accepted_paper_ids": self.accepted_paper_ids,
            "rejected_paper_ids": self.rejected_paper_ids,
            "total_screened": self.total_screened,
            "total_accepted": self.total_accepted,
            "total_rejected": self.total_rejected,
            "screening_count": len(self.screening_results),
            "deep_read_count": len(self.deep_read_results),
            "survey_state": self.survey_state.to_dict() if self.survey_state else None,
        }


# ==================== 便捷函数 ====================

def create_screening_state(
    paper_id: str,
    title: str,
    abstract: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> ScreeningState:
    """创建筛选状态"""
    return ScreeningState(
        paper_id=paper_id,
        paper_title=title,
        paper_abstract=abstract,
        paper_metadata=metadata or {},
    )


def create_deep_read_state(
    paper_id: str,
    content: str = "",
    sections: Optional[Dict[str, str]] = None,
) -> DeepReadState:
    """创建深读状态"""
    return DeepReadState(
        paper_id=paper_id,
        paper_content=content,
        paper_sections=sections or {},
    )


def create_survey_state(
    topic: str,
    paper_ids: List[str],
    deep_read_results: List[DeepReadState],
) -> SurveyState:
    """创建综述状态"""
    return SurveyState(
        topic=topic,
        paper_ids=paper_ids,
        deep_read_results=deep_read_results,
        total_papers=len(paper_ids),
        accepted_papers=len(deep_read_results),
    )


def create_workflow_state(topic: str, workflow_id: str = "") -> WorkflowState:
    """创建工作流状态"""
    import uuid
    if not workflow_id:
        workflow_id = str(uuid.uuid4())[:8]

    return WorkflowState(
        workflow_id=workflow_id,
        topic=topic,
        current_stage=WorkflowStage.SCREENING,
    )
