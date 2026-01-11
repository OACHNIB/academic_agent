"""
工作流状态机
使用简化的状态机实现SOP工作流
"""
from typing import List, Dict, Any, Optional
from modules.workflow.states import (
    WorkflowState,
    WorkflowStage,
    create_workflow_state,
)
from modules.workflow.nodes import (
    screening_node,
    deep_read_node,
    survey_node,
    should_continue_screening,
    should_deep_read,
    should_generate_survey,
)
from modules.search.arxiv import ArxivSearcher, search_papers
from modules.search.paper_downloader import get_paper_downloader
from modules.rag.vector_store import get_vector_store
from modules.rag.reader import get_pdf_reader


class ResearchWorkflow:
    """
    学术研究工作流
    实现 Screening → Deep Read → Survey 标准化流程
    """

    def __init__(
        self,
        topic: str,
        max_papers: int = 10,
        workflow_id: str = "",
    ):
        """
        初始化工作流

        Args:
            topic: 研究主题
            max_papers: 最大处理论文数
            workflow_id: 工作流ID
        """
        self.topic = topic
        self.max_papers = max_papers

        # 创建工作流状态
        self.state = create_workflow_state(topic=topic, workflow_id=workflow_id)

        # 初始化组件
        self.vector_store = get_vector_store()
        self.pdf_reader = get_pdf_reader()
        self.paper_downloader = get_paper_downloader()
        self.graph_builder = None  # 延迟初始化，仅在需要时加载

    def add_papers_from_arxiv(
        self,
        query: Optional[str] = None,
        max_results: int = 10,
        categories: Optional[List[str]] = None,
        auto_download: bool = False,
    ) -> int:
        """
        从ArXiv搜索并添加论文

        Args:
            query: 搜索关键词（默认使用研究主题）
            max_results: 最大结果数
            categories: ArXiv分类
            auto_download: 是否自动下载PDF并添加到向量库

        Returns:
            添加的论文数量
        """
        query = query or self.topic
        self.state.add_log(f"从ArXiv搜索论文: {query}")

        searcher = ArxivSearcher(max_results=max_results)
        papers = searcher.search(query, categories=categories)

        self.state.add_log(f"找到 {len(papers)} 篇论文")

        added_count = 0

        # 添加到候选列表
        for paper in papers:
            paper_info = {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "abstract": paper.summary,
                "authors": paper.authors,
                "pdf_url": paper.pdf_url,
                "source": "arxiv",
                "metadata": {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "authors": paper.authors,
                    "summary": paper.summary,
                    "source": "arxiv",
                },
            }

            # 如果需要自动下载
            if auto_download and paper.pdf_url:
                try:
                    self.state.add_log(f"  正在下载: {paper.title}")

                    # 下载PDF
                    from pathlib import Path
                    from config.settings import settings

                    download_path = Path(settings.PAPERS_DOWNLOAD_DIR)
                    download_path.mkdir(parents=True, exist_ok=True)

                    local_path = str(download_path / f"{paper.paper_id}.pdf")

                    # 使用downloader下载
                    success = self.paper_downloader.download_pdf(
                        paper.pdf_url,
                        local_path
                    )

                    if success and Path(local_path).exists():
                        # 解析PDF内容
                        paper_content = self.pdf_reader.read_pdf(local_path)

                        # 添加到向量库
                        self.vector_store.add_paper(
                            paper_id=paper.paper_id,
                            title=paper.title,
                            content=paper_content.text,
                            metadata={
                                **paper_info["metadata"],
                                "local_path": local_path,
                            }
                        )

                        paper_info["local_path"] = local_path
                        paper_info["content"] = paper_content.text
                        paper_info["score"] = 1.0

                        self.state.add_log(f"  ✓ 已下载并添加到向量库: {paper.title}")

                    else:
                        # 下载失败，仅添加摘要
                        self.vector_store.add_paper(
                            paper_id=paper.paper_id,
                            title=paper.title,
                            content=paper.summary,
                            metadata=paper_info["metadata"]
                        )
                        paper_info["content"] = paper.summary
                        paper_info["score"] = 0.6
                        self.state.add_log(f"  ⚠ 下载失败，仅添加摘要: {paper.title}")

                except Exception as e:
                    self.state.add_log(f"  ⚠ 处理失败 {paper.title}: {e}")
                    # 即使失败也添加基本信息
                    paper_info["content"] = paper.summary
                    paper_info["score"] = 0.5
            else:
                # 不下载，仅添加摘要到向量库
                try:
                    self.vector_store.add_paper(
                        paper_id=paper.paper_id,
                        title=paper.title,
                        content=paper.summary,
                        metadata=paper_info["metadata"]
                    )
                    paper_info["content"] = paper.summary
                    paper_info["score"] = 0.6
                except Exception as e:
                    self.state.add_log(f"  ⚠ 添加向量库失败 {paper.title}: {e}")
                    paper_info["content"] = paper.summary
                    paper_info["score"] = 0.5

            self.state.candidate_papers.append(paper_info)
            added_count += 1

        return added_count

    def add_papers_from_vector_store(
        self,
        query: Optional[str] = None,
        top_k: int = 10,
    ) -> int:
        """
        从向量库搜索并添加论文

        Args:
            query: 搜索关键词（默认使用研究主题）
            top_k: 返回结果数

        Returns:
            添加的论文数量
        """
        query = query or self.topic
        self.state.add_log(f"从向量库搜索论文: {query}")

        results = self.vector_store.search(query, top_k=top_k)

        self.state.add_log(f"找到 {len(results)} 篇论文")

        # 添加到候选列表
        added_count = 0
        for i, result in enumerate(results):
            # 获取或生成 paper_id
            metadata = result.get("metadata", {})
            paper_id = metadata.get("paper_id", "")

            # 如果没有 paper_id，生成一个
            if not paper_id:
                # 使用标题或内容生成简短ID
                title = metadata.get("title", "")
                if title:
                    # 使用标题前10个字符的hash
                    import hashlib
                    paper_id = f"doc_{hashlib.md5(title.encode()).hexdigest()[:8]}"
                else:
                    # 使用索引
                    paper_id = f"doc_{i:03d}"

                # 更新 result 的 metadata
                result["metadata"]["paper_id"] = paper_id

            # 检查是否已存在
            existing_ids = [p.get("metadata", {}).get("paper_id", "") for p in self.state.candidate_papers]
            if paper_id not in existing_ids:
                self.state.candidate_papers.append(result)
                added_count += 1

        self.state.add_log(f"实际添加 {added_count} 篇候选论文")
        return added_count

    def add_paper(
        self,
        paper_id: str,
        title: str,
        abstract: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        手动添加单篇论文

        Args:
            paper_id: 论文ID
            title: 标题
            abstract: 摘要
            metadata: 元数据
        """
        self.state.candidate_papers.append({
            "paper_id": paper_id,
            "title": title,
            "abstract": abstract,
            "metadata": metadata or {
                "paper_id": paper_id,
                "title": title,
            },
        })

    def add_papers_from_local(
        self,
        directory: Optional[str] = None,
        max_papers: int = 10,
        parse_content: bool = True,
    ) -> int:
        """
        扫描本地PDF目录，解析元数据，添加到候选列表和向量库

        Args:
            directory: PDF目录路径，None则使用配置的PAPERS_DOWNLOAD_DIR
            max_papers: 最大添加论文数
            parse_content: 是否解析PDF内容并添加到向量库（默认True）

        Returns:
            添加的论文数量
        """
        from pathlib import Path
        from config.settings import settings
        import hashlib

        directory = directory or settings.PAPERS_DOWNLOAD_DIR
        pdf_dir = Path(directory)

        if not pdf_dir.exists():
            print(f"❌ 本地PDF目录不存在: {directory}")
            self.state.add_log(f"本地PDF目录不存在: {directory}")
            return 0

        print(f"📂 扫描目录: {directory}")
        self.state.add_log(f"扫描本地PDF目录: {directory}")

        # 查找所有PDF文件
        pdf_files = list(pdf_dir.glob("*.pdf"))
        print(f"📄 找到 {len(pdf_files)} 个PDF文件")
        self.state.add_log(f"找到 {len(pdf_files)} 个PDF文件")

        if not pdf_files:
            return 0

        # 限制数量
        pdf_files = pdf_files[:max_papers]

        added_count = 0
        reader = get_pdf_reader()

        for pdf_path in pdf_files:
            print(f"\n📖 正在解析: {pdf_path.name}")
            try:
                # 生成paper_id（基于文件名的hash）
                paper_id = f"local_{hashlib.md5(pdf_path.stem.encode()).hexdigest()[:8]}"

                # 检查是否已存在
                existing_ids = [p.get("metadata", {}).get("paper_id", "") for p in self.state.candidate_papers]
                if paper_id in existing_ids:
                    print(f"   ⊙ 已存在，跳过")
                    continue

                # 解析PDF获取元数据和内容
                paper_content = reader.read_pdf(str(pdf_path))

                # 提取元数据
                title = paper_content.metadata.get("title", pdf_path.stem)
                authors = paper_content.metadata.get("authors", [])
                content = paper_content.text

                # 构建候选论文数据结构
                paper_info = {
                    "paper_id": paper_id,
                    "title": title,
                    "abstract": content[:500] if content else "",
                    "authors": authors,
                    "local_path": str(pdf_path),
                    "source": "local",
                    "metadata": {
                        "paper_id": paper_id,
                        "title": title,
                        "authors": authors,
                        "pages": paper_content.metadata.get("pages", 0),
                        "local_path": str(pdf_path),
                        "source": "local",
                    },
                }

                # 如果解析内容，添加到向量库
                if parse_content and content:
                    print(f"   📦 正在添加到向量库...")
                    self.vector_store.add_paper(
                        paper_id=paper_id,
                        title=title,
                        content=content,
                        metadata=paper_info["metadata"]
                    )
                    print(f"   ✅ 已添加: {title}")
                    self.state.add_log(f"  ✓ 已添加到向量库: {title}")
                    # 使用向量库搜索返回的格式
                    paper_info["content"] = content
                    paper_info["score"] = 1.0  # 本地论文默认高分
                else:
                    # 仅添加元数据
                    print(f"   ⚠️ 内容为空，仅添加元数据")
                    paper_info["content"] = content[:2000] if content else ""
                    paper_info["score"] = 0.5

                self.state.candidate_papers.append(paper_info)
                added_count += 1

            except Exception as e:
                print(f"   ❌ 解析失败: {e}")
                self.state.add_log(f"  ⚠ 解析PDF失败 {pdf_path.name}: {e}")
                continue

        print(f"\n📊 扫描完成，添加 {added_count}/{len(pdf_files)} 篇论文")
        self.state.add_log(f"实际添加 {added_count} 篇本地论文")
        return added_count

    def run(
        self,
        auto_download: bool = False,
    ) -> WorkflowState:
        """
        运行完整工作流

        Args:
            auto_download: 是否自动下载PDF（需要向量库有内容时关闭）

        Returns:
            最终工作流状态
        """
        self.state.add_log("=== 启动工作流 ===")
        self.state.add_log(f"研究主题: {self.topic}")
        self.state.add_log(f"候选论文: {len(self.state.candidate_papers)} 篇")

        # 阶段1: 筛选
        self.state = screening_node(self.state)

        # 如果没有接受的论文，提前结束
        if self.state.total_accepted == 0:
            self.state.add_log("没有论文被接受，工作流结束")
            self.state.current_stage = WorkflowStage.COMPLETED
            return self.state

        # 阶段2: 深读
        if should_deep_read(self.state):
            self.state = deep_read_node(self.state)

        # 阶段3: 综述
        if should_generate_survey(self.state):
            self.state = survey_node(self.state)

        return self.state

    def run_screening_only(self) -> WorkflowState:
        """只运行筛选阶段"""
        self.state.add_log("=== 运行筛选阶段 ===")
        return screening_node(self.state)

    def run_deep_read_only(self) -> WorkflowState:
        """只运行深读阶段（需要先完成筛选）"""
        if self.state.total_accepted == 0:
            self.state.add_log("错误: 没有已接受的论文，请先运行筛选")
            return self.state
        self.state.add_log("=== 运行深读阶段 ===")
        return deep_read_node(self.state)

    def run_survey_only(self) -> WorkflowState:
        """只运行综述阶段（需要先完成深读）"""
        if not self.state.deep_read_results:
            self.state.add_log("错误: 没有深读结果，请先运行深读")
            return self.state
        self.state.add_log("=== 运行综述阶段 ===")
        return survey_node(self.state)

    # ==================== 新增功能：排序和筛选 ====================

    def get_top_papers(self, top_n: int = 5) -> List[Dict[str, Any]]:
        """
        获取相关度最高的前N篇论文

        Args:
            top_n: 返回前N篇论文

        Returns:
            按相关度排序的论文列表，每篇包含：
            - paper_id: 论文ID
            - title: 标题
            - relevance_score: 相关性评分
            - quality_score: 质量评分
            - avg_score: 平均评分
            - decision: 筛选决策
        """
        if not self.state.screening_results:
            return []

        # 按平均评分排序
        sorted_results = sorted(
            self.state.screening_results,
            key=lambda x: (x.relevance_score + x.quality_score) / 2,
            reverse=True
        )

        # 转换为字典列表
        result = []
        for screening in sorted_results[:top_n]:
            result.append({
                "paper_id": screening.paper_id,
                "title": screening.paper_title,
                "relevance_score": screening.relevance_score,
                "quality_score": screening.quality_score,
                "avg_score": (screening.relevance_score + screening.quality_score) / 2,
                "decision": screening.decision.value if screening.decision else None,
                "decision_reason": screening.decision_reason,
            })

        return result

    def get_ranked_candidates(self, top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        获取所有候选论文（含未筛选的），按向量相似度排序

        Args:
            top_n: 返回前N篇，None表示返回全部

        Returns:
            排序后的候选论文列表
        """
        # 使用向量库的相似度分数排序
        candidates_with_scores = []
        for paper in self.state.candidate_papers:
            # 提取向量分数（如果有）
            metadata = paper.get("metadata", {})
            score = paper.get("score", 0.0)  # ChromaDB返回的相似度分数

            candidates_with_scores.append({
                "paper_id": metadata.get("paper_id", ""),
                "title": metadata.get("title", "未知"),
                "abstract": metadata.get("summary", "")[:200],
                "similarity_score": score,
                "metadata": metadata,
            })

        # 按相似度分数排序
        sorted_candidates = sorted(
            candidates_with_scores,
            key=lambda x: x["similarity_score"],
            reverse=True
        )

        if top_n:
            return sorted_candidates[:top_n]
        return sorted_candidates

    # ==================== 报告生成 ====================

    def get_report(self, include_survey: bool = True, include_logs: bool = True) -> str:
        """
        生成工作报告

        Args:
            include_survey: 是否包含综述内容
            include_logs: 是否包含日志

        Returns:
            报告文本
        """
        lines = [
            "=" * 60,
            f"研究工作流报告 - {self.topic}",
            "=" * 60,
            "",
            f"工作流ID: {self.state.workflow_id}",
            f"当前阶段: {self.state.current_stage.value}",
            "",
            "## 统计信息",
            f"  候选论文: {len(self.state.candidate_papers)} 篇",
            f"  已筛选: {self.state.total_screened} 篇",
            f"  已接受: {self.state.total_accepted} 篇",
            f"  已拒绝: {self.state.total_rejected} 篇",
            "",
            "## 已接受论文",
        ]

        for paper_id in self.state.accepted_paper_ids:
            lines.append(f"  - {paper_id}")

        if include_survey and self.state.survey_state:
            lines.extend([
                "",
                "## 综述摘要",
                self.state.survey_state.introduction[:500] + "..." if len(self.state.survey_state.introduction) > 500 else self.state.survey_state.introduction,
            ])

        if include_logs:
            lines.extend([
                "",
                "## 日志",
            ])

            for log in self.state.logs[-10:]:  # 显示最后10条日志
                lines.append(f"  {log}")

        lines.append("=" * 60)

        return "\n".join(lines)

    def get_survey(self) -> Optional[str]:
        """
        获取生成的综述

        Returns:
            综述文本，如果未生成则返回None
        """
        if not self.state.survey_state:
            return None

        survey = self.state.survey_state
        lines = [
            "=" * 60,
            f"学术综述 - {self.topic}",
            "=" * 60,
            "",
            f"基于 {survey.total_papers} 篇论文，接受 {survey.accepted_papers} 篇",
            "",
            "## 引言",
            survey.introduction,
            "",
            "## 结论",
            survey.conclusion,
            "",
            "=" * 60,
        ]

        return "\n".join(lines)

    def save_report_as_markdown(
        self,
        filepath: Optional[str] = None,
        include_survey: bool = True,
        include_logs: bool = False,
    ) -> str:
        """
        保存工作流报告为Markdown格式

        Args:
            filepath: 保存路径，None则自动生成
            include_survey: 是否包含完整综述内容
            include_logs: 是否包含日志

        Returns:
            保存的文件路径
        """
        from pathlib import Path
        from datetime import datetime
        from config.settings import settings

        # 生成文件名
        if not filepath:
            # 清理主题名称，移除特殊字符
            safe_topic = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in self.topic)
            safe_topic = safe_topic[:30]  # 限制长度
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{safe_topic}_{timestamp}.md"
            filepath = str(Path(settings.REPORTS_DIR) / filename)

        # 确保目录存在
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        # 生成Markdown内容
        lines = [
            f"# {self.topic} - 研究工作流报告",
            "",
            f"**工作流ID**: {self.state.workflow_id}",
            f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**当前阶段**: {self.state.current_stage.value}",
            "",
            "---",
            "",
            "## 统计信息",
            "",
            f"- **候选论文**: {len(self.state.candidate_papers)} 篇",
            f"- **已筛选**: {self.state.total_screened} 篇",
            f"- **已接受**: {self.state.total_accepted} 篇",
            f"- **已拒绝**: {self.state.total_rejected} 篇",
            "",
            "## 已接受论文",
            "",
        ]

        # 添加已接受论文列表
        for paper_id in self.state.accepted_paper_ids:
            lines.append(f"- {paper_id}")

        # 添加深读结果摘要
        if self.state.deep_read_results:
            lines.extend([
                "",
                "## 深读结果摘要",
                "",
            ])
            for i, deep_read in enumerate(self.state.deep_read_results, 1):
                lines.extend([
                    f"### {i}. {deep_read.paper_id}",
                    "",
                    f"**摘要**: {deep_read.summary[:300]}...",
                    "",
                ])

        # 添加完整综述
        if include_survey and self.state.survey_state:
            survey = self.state.survey_state
            lines.extend([
                "",
                "## 学术综述",
                "",
                f"基于 {survey.total_papers} 篇论文，接受 {survey.accepted_papers} 篇",
                "",
                "### 引言",
                "",
                survey.introduction,
                "",
                "### 研究背景",
                "",
                survey.background or "暂无",
                "",
                "### 方法论对比",
                "",
                survey.methodology_comparison or "暂无",
                "",
                "### 研究结果汇总",
                "",
                survey.results_summary or "暂无",
                "",
                "### 讨论",
                "",
                survey.discussion or "暂无",
                "",
                "### 未来工作",
                "",
                survey.future_work or "暂无",
                "",
                "### 结论",
                "",
                survey.conclusion,
                "",
            ])

            # 添加结构化信息
            if survey.common_methods or survey.key_datasets or survey.open_questions:
                lines.extend([
                    "## 结构化信息",
                    "",
                ])
                if survey.common_methods:
                    lines.extend(["**常用方法**:", ""] + [f"- {m}" for m in survey.common_methods] + [""])
                if survey.key_datasets:
                    lines.extend(["**关键数据集**:", ""] + [f"- {d}" for d in survey.key_datasets] + [""])
                if survey.open_questions:
                    lines.extend(["**开放问题**:", ""] + [f"- {q}" for q in survey.open_questions] + [""])
                if survey.research_gaps:
                    lines.extend(["**研究空白**:", ""] + [f"- {g}" for g in survey.research_gaps] + [""])

        # 添加日志
        if include_logs and self.state.logs:
            lines.extend([
                "",
                "## 日志",
                "",
            ])
            for log in self.state.logs:
                lines.append(f"- {log}")

        lines.extend([
            "",
            "---",
            "",
            f"*本报告由 Academic Agent 自动生成*",
        ])

        # 写入文件
        content = "\n".join(lines)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        self.state.add_log(f"报告已保存到: {filepath}")

        return filepath

    def save_survey_as_markdown(
        self,
        filepath: Optional[str] = None,
        include_metadata: bool = True,
    ) -> Optional[str]:
        """
        保存综述为Markdown格式

        Args:
            filepath: 保存路径，None则自动生成到data/survey/
            include_metadata: 是否包含元数据（论文数量、来源等）

        Returns:
            保存的文件路径，如果没有生成综述则返回None
        """
        if not self.state.survey_state:
            self.state.add_log("⚠ 没有可保存的综述")
            return None

        from pathlib import Path
        from datetime import datetime
        from config.settings import settings

        # 生成文件名和路径
        if not filepath:
            # 清理主题名称
            safe_topic = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in self.topic)
            safe_topic = safe_topic[:30]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{safe_topic}_survey_{timestamp}.md"

            # 保存到data/survey/目录
            survey_dir = Path(settings.BASE_DIR) / "data" / "survey"
            survey_dir.mkdir(parents=True, exist_ok=True)
            filepath = str(survey_dir / filename)

        # 确保目录存在
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        # 生成Markdown内容
        survey = self.state.survey_state
        lines = [
            f"# {self.topic} - 学术综述",
            "",
            f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "---",
            "",
        ]

        # 添加元数据
        if include_metadata:
            lines.extend([
                "## 元数据",
                "",
                f"- **研究主题**: {self.topic}",
                f"- **总论文数**: {survey.total_papers}",
                f"- **接受论文数**: {survey.accepted_papers}",
                f"- **深读论文数**: {len(self.state.deep_read_results)}",
                "",
                "---",
                "",
            ])

        # 综述内容
        lines.extend([
            "## 引言",
            "",
            survey.introduction,
            "",
            "## 研究背景",
            "",
            survey.background or "暂无",
            "",
            "## 方法论对比",
            "",
            survey.methodology_comparison or "暂无",
            "",
            "## 研究结果汇总",
            "",
            survey.results_summary or "暂无",
            "",
            "## 讨论",
            "",
            survey.discussion or "暂无",
            "",
            "## 研究空白",
            "",
            survey.research_gaps or "暂无" if isinstance(survey.research_gaps, str) else "\n".join(f"- {g}" for g in survey.research_gaps) if survey.research_gaps else "暂无",
            "",
            "## 未来工作",
            "",
            survey.future_work or "暂无",
            "",
            "## 结论",
            "",
            survey.conclusion,
            "",
            "---",
            "",
        ])

        # 结构化信息
        if any([survey.common_methods, survey.key_datasets, survey.open_questions]):
            lines.extend([
                "## 附录：结构化信息",
                "",
            ])

            if survey.common_methods:
                lines.extend([
                    "### 常用方法",
                    "",
                ])
                lines.extend(f"- {m}" for m in survey.common_methods)
                lines.append("")

            if survey.key_datasets:
                lines.extend([
                    "### 关键数据集",
                    "",
                ])
                lines.extend(f"- {d}" for d in survey.key_datasets)
                lines.append("")

            if survey.open_questions:
                lines.extend([
                    "### 开放问题",
                    "",
                ])
                lines.extend(f"- {q}" for q in survey.open_questions)
                lines.append("")

            lines.append("---")
            lines.append("")

        # 引用的论文
        if self.state.accepted_paper_ids:
            lines.extend([
                "## 参考文献",
                "",
            ])
            for i, paper_id in enumerate(self.state.accepted_paper_ids, 1):
                # 尝试获取论文标题
                title = paper_id
                for paper in self.state.candidate_papers:
                    if paper.get("metadata", {}).get("paper_id") == paper_id:
                        title = paper.get("metadata", {}).get("title", paper_id)
                        break
                lines.append(f"{i}. {title}")
            lines.append("")
            lines.append("---")
            lines.append("")

        lines.extend([
            "",
            f"*本综述由 Academic Agent 自动生成*",
        ])

        # 写入文件
        content = "\n".join(lines)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        self.state.add_log(f"综述已保存到: {filepath}")

        return filepath

    # ==================== 知识图谱集成 ====================

    def _get_graph_builder(self):
        """延迟加载知识图谱构建器"""
        if self.graph_builder is None:
            try:
                from modules.kg.builder import get_graph_builder
                self.graph_builder = get_graph_builder()
            except Exception as e:
                self.state.add_log(f"⚠ 知识图谱初始化失败: {e}")
        return self.graph_builder

    def add_papers_to_knowledge_graph(
        self,
        paper_ids: Optional[List[str]] = None,
    ) -> Dict[str, int]:
        """
        将论文添加到知识图谱

        Args:
            paper_ids: 要添加的论文ID列表，None表示添加所有候选论文

        Returns:
            统计信息
        """
        graph_builder = self._get_graph_builder()
        if not graph_builder:
            return {"success": 0, "failed": 0}

        # 确定要添加的论文
        if paper_ids is None:
            # 添加所有有内容的候选论文
            papers_to_add = [
                p for p in self.state.candidate_papers
                if p.get("content") or p.get("abstract")
            ]
        else:
            # 添加指定论文
            papers_to_add = [
                p for p in self.state.candidate_papers
                if p.get("metadata", {}).get("paper_id") in paper_ids
            ]

        if not papers_to_add:
            self.state.add_log("没有可添加到知识图谱的论文")
            return {"success": 0, "failed": 0}

        # 准备论文数据
        papers_data = []
        for paper in papers_to_add:
            paper_id = paper.get("metadata", {}).get("paper_id", "")
            title = paper.get("metadata", {}).get("title", "")
            content = paper.get("content", paper.get("abstract", ""))

            if paper_id and title and content:
                papers_data.append({
                    "paper_id": paper_id,
                    "title": title,
                    "content": content,
                })

        # 批量添加
        self.state.add_log(f"正在添加 {len(papers_data)} 篇论文到知识图谱...")
        stats = graph_builder.batch_add_papers(papers_data)

        self.state.add_log(
            f"知识图谱添加完成: 成功 {stats['success']}, 失败 {stats['failed']}"
        )

        return stats

    def get_knowledge_graph_summary(self) -> Optional[Dict[str, Any]]:
        """
        获取知识图谱摘要

        Returns:
            图谱统计信息
        """
        graph_builder = self._get_graph_builder()
        if not graph_builder:
            return None

        return graph_builder.get_graph_summary()

    def save_state(self, filepath: str) -> None:
        """
        保存工作流状态到文件

        Args:
            filepath: 保存路径
        """
        import json

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.state.to_dict(), f, ensure_ascii=False, indent=2)

        self.state.add_log(f"状态已保存到: {filepath}")


# ==================== 便捷函数 ====================

_research_workflow_cache: Optional[ResearchWorkflow] = None


def get_research_workflow(
    topic: str,
    max_papers: int = 10,
    workflow_id: str = "",
    force_new: bool = False,
) -> ResearchWorkflow:
    """
    获取研究工作流实例

    Args:
        topic: 研究主题
        max_papers: 最大处理论文数
        workflow_id: 工作流ID
        force_new: 是否强制创建新实例

    Returns:
        工作流实例
    """
    global _research_workflow_cache

    if force_new or _research_workflow_cache is None:
        _research_workflow_cache = ResearchWorkflow(
            topic=topic,
            max_papers=max_papers,
            workflow_id=workflow_id,
        )

    return _research_workflow_cache
