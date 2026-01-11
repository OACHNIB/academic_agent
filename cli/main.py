"""
学术研究助手 CLI
简洁的命令式接口，复用已有模块
"""
import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

from core.llm import get_llm
from modules.search.arxiv import get_arxiv_searcher, PaperInfo
from modules.search.paper_downloader import get_paper_downloader
from modules.rag.reader import get_pdf_reader
from modules.rag.rag_agent import get_rag_agent
from modules.workflow.graph import get_research_workflow
from modules.kg.builder import get_graph_builder


class AcademicCLI:
    """学术研究助手CLI"""

    def __init__(self):
        # 按需初始化，延迟加载
        self._llm = None
        self._arxiv_searcher = None
        self._downloader = None
        self._pdf_reader = None
        self._rag_agent = None
        self._workflow = None
        self._kg_builder = None

        # 当前论文列表（从ArXiv搜索或本地扫描获得）
        self.papers = {}  # {paper_id: PaperInfo}

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm(temperature=0.3)
        return self._llm

    @property
    def arxiv_searcher(self):
        if self._arxiv_searcher is None:
            self._arxiv_searcher = get_arxiv_searcher()
        return self._arxiv_searcher

    @property
    def downloader(self):
        if self._downloader is None:
            self._downloader = get_paper_downloader()
        return self._downloader

    @property
    def pdf_reader(self):
        if self._pdf_reader is None:
            self._pdf_reader = get_pdf_reader()
        return self._pdf_reader

    @property
    def rag_agent(self):
        if self._rag_agent is None:
            self._rag_agent = get_rag_agent()
        return self._rag_agent

    @property
    def kg_builder(self):
        if self._kg_builder is None:
            self._kg_builder = get_graph_builder()
        return self._kg_builder

    def _is_chinese(self, text: str) -> bool:
        """检测是否包含中文"""
        return bool(re.search(r'[\u4e00-\u9fff]', text))

    def _translate(self, text: str, to_english: bool = True) -> str:
        """翻译查询"""
        target = "英文" if to_english else "中文"
        prompt = f"将以下查询翻译为{target}（学术术语），只返回翻译结果：\n{text}"
        try:
            return self.llm.invoke(message=prompt).strip()
        except:
            return text

    def _confirm(self, prompt: str) -> bool:
        """获取用户确认"""
        response = input(f"\n{prompt} (y/n): ").strip().lower()
        return response in ['y', 'yes', '是']

    # ==================== 命令处理 ====================

    def cmd_search(self, args: str):
        """搜索论文: search <query> [num]"""
        parts = args.strip().split()
        if not parts:
            print("❌ 用法: search <查询词> [数量]")
            return

        query = parts[0]
        num = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 5

        # 中文翻译
        search_query = query
        if self._is_chinese(query):
            print(f"🌐 翻译中...")
            search_query = self._translate(query, to_english=True)
            print(f"   → {search_query}")

        print(f"\n🔍 搜索ArXiv: {search_query} (最多{num}篇)")
        papers = self.arxiv_searcher.search(search_query, max_results=num)

        if not papers:
            print("❌ 未找到相关论文")
            return

        print(f"\n✅ 找到 {len(papers)} 篇论文:")
        for i, p in enumerate(papers, 1):
            self.papers[p.paper_id] = p
            print(f"\n{i}. [{p.paper_id}] {p.title}")
            print(f"   作者: {', '.join(p.authors[:3])}{'...' if len(p.authors) > 3 else ''}")
            print(f"   摘要: {p.summary[:100]}...")

    def cmd_download(self, args: str):
        """下载PDF: download [id1,id2...]"""
        if not self.papers:
            print("❌ 请先搜索论文 (search 命令)")
            return

        # 如果指定了ID，只下载指定的
        if args.strip():
            paper_ids = [id.strip() for id in args.split(',')]
            papers_to_download = [self.papers[id] for id in paper_ids if id in self.papers]
        else:
            # 下载所有
            papers_to_download = list(self.papers.values())

        if not papers_to_download:
            print("❌ 没有可下载的论文")
            return

        print(f"\n📥 准备下载 {len(papers_to_download)} 篇论文")

        # 先询问是否需要筛选
        if len(papers_to_download) > 3:
            if not self._confirm(f"确认下载全部 {len(papers_to_download)} 篇？"):
                print("💡 提示: 可以指定ID，如: download 2301.07041,2301.07042")
                return

        stats = self.downloader.download_papers(papers_to_download)
        print(f"\n✅ 下载完成: 成功 {stats['success']}, 失败 {stats['failed']}")

        # 自动解析并添加到向量库
        if stats['success'] > 0:
            print(f"\n📖 正在解析并添加到向量库...")
            for p in papers_to_download:
                if p.downloaded and p.local_path:
                    try:
                        content = self.pdf_reader.read_pdf(p.local_path)
                        from modules.rag.vector_store import get_vector_store
                        vs = get_vector_store()
                        vs.add_paper(
                            paper_id=p.paper_id,
                            title=p.title,
                            content=content.text,
                            metadata={
                                "paper_id": p.paper_id,
                                "title": p.title,
                                "authors": ", ".join(p.authors),
                                "local_path": p.local_path,
                            }
                        )
                        print(f"   ✅ {p.title[:40]}...")
                    except Exception as e:
                        print(f"   ⚠️ {p.paper_id}: {e}")

    def cmd_scan(self, args: str):
        """扫描本地PDF: scan [num]"""
        num = int(args) if args.strip().isdigit() else 10

        from config.settings import settings
        from pathlib import Path
        import hashlib

        pdf_dir = Path(settings.PAPERS_DOWNLOAD_DIR)
        if not pdf_dir.exists():
            print(f"❌ 目录不存在: {pdf_dir}")
            return

        pdf_files = list(pdf_dir.glob("*.pdf"))[:num]
        if not pdf_files:
            print(f"❌ 未找到PDF文件: {pdf_dir}")
            return

        print(f"\n📂 扫描 {len(pdf_files)} 个PDF文件...")

        for pdf_path in pdf_files:
            print(f"\n📖 {pdf_path.name}")
            try:
                paper_id = f"local_{hashlib.md5(pdf_path.stem.encode()).hexdigest()[:8]}"
                content = self.pdf_reader.read_pdf(str(pdf_path))

                # 添加到papers列表
                from modules.search.arxiv import PaperInfo
                paper = PaperInfo(
                    paper_id=paper_id,
                    title=content.metadata.get("title", pdf_path.stem),
                    authors=content.metadata.get("authors", []),
                    summary=content.text[:500],
                    published="",
                    categories=[],
                    pdf_url=str(pdf_path),
                    entry_id=str(pdf_path),
                )
                paper.local_path = str(pdf_path)
                paper.downloaded = True
                self.papers[paper_id] = paper

                # 添加到向量库
                from modules.rag.vector_store import get_vector_store
                vs = get_vector_store()
                vs.add_paper(
                    paper_id=paper_id,
                    title=paper.title,
                    content=content.text,
                    metadata={
                        "paper_id": paper_id,
                        "title": paper.title,
                        "local_path": str(pdf_path),
                    }
                )
                print(f"   ✅ 已添加: {paper.title[:50]}")

            except Exception as e:
                print(f"   ❌ 失败: {e}")

    def cmd_list(self, args: str):
        """列出论文: list"""
        if not self.papers:
            print("📭 暂无论文，请先搜索 (search) 或扫描 (scan)")
            return

        print(f"\n📚 论文列表 ({len(self.papers)} 篇):")
        for i, (pid, p) in enumerate(self.papers.items(), 1):
            downloaded = "✅" if p.downloaded else "⊙"
            print(f"{i}. [{downloaded}] [{pid}] {p.title[:60]}")

    def cmd_ask(self, args: str):
        """知识问答: ask <问题>"""
        if not args.strip():
            print("❌ 用法: ask <问题>")
            return

        print(f"\n🤔 {args}")
        response = self.rag_agent.query(args)

        print(f"\n📝 回答:")
        print("-" * 50)
        print(response.answer)
        print("-" * 50)

        if response.sources:
            print(f"\n📚 引用:")
            for s in response.sources[:3]:
                print(f"   - {s.get('title', 'Unknown')[:50]}...")

    def cmd_explain(self, args: str):
        """讲解论文: explain <paper_id>"""
        if not args.strip():
            print("❌ 用法: explain <论文ID>")
            return

        paper_id = args.strip()

        if paper_id not in self.papers:
            print(f"❌ 论文不存在: {paper_id}")
            print(f"💡 使用 list 查看可用论文")
            return

        paper = self.papers[paper_id]
        print(f"\n📖 讲解论文: {paper.title}")
        print(f"   作者: {', '.join(paper.authors[:3])}")

        # 如果有本地PDF，解析内容
        content = None
        if paper.downloaded and paper.local_path:
            try:
                paper_content = self.pdf_reader.read_pdf(paper.local_path)
                content = paper_content.text
                print(f"   页数: {paper_content.metadata.get('pages', 0)}")
            except Exception as e:
                print(f"   ⚠️ 解析失败: {e}")

        # 生成讲解
        print(f"\n🤖 正在生成讲解...")

        if content:
            prompt = f"""请详细讲解这篇论文，包括：
1. 研究背景和动机
2. 核心方法和技术
3. 主要贡献和创新点
4. 实验结果和结论
5. 局限性和未来工作

论文标题：{paper.title}
论文摘要：{paper.summary}
论文内容：{content[:5000]}"""
        else:
            prompt = f"""请根据以下信息讲解这篇论文：
标题：{paper.title}
摘要：{paper.summary}

请分析：研究背景、核心方法、主要贡献"""

        try:
            explanation = self.llm.invoke(
                message=prompt,
                system_prompt="你是一位学术研究导师，擅长用通俗易懂的语言讲解学术论文。"
            )
            print(f"\n📄 论文讲解:")
            print("=" * 60)
            print(explanation)
            print("=" * 60)
        except Exception as e:
            print(f"❌ 生成失败: {e}")

    def cmd_analyze(self, args: str):
        """分析论文（筛选+深读）: analyze"""
        if not self.papers:
            print("❌ 请先添加论文 (search/scan)")
            return

        if not self._workflow:
            self._workflow = get_research_workflow(topic="general")

        print(f"\n🔬 开始分析 {len(self.papers)} 篇论文...")

        # 1. 筛选
        print(f"\n📋 第1步：筛选论文")
        state = self._workflow.run_screening_only()
        passed = sum(1 for s in state.screening_results if s.relevance_score >= 0.3)
        print(f"   通过筛选: {passed}/{len(state.screening_results)}")

        # 显示高分论文
        top = sorted(state.screening_results, key=lambda x: x.relevance_score, reverse=True)[:3]
        if top:
            print(f"\n   🏆 高分论文:")
            for s in top:
                print(f"      [{s.relevance_score:.2f}] {s.paper_title}")

        # 2. 深读
        if passed > 0:
            print(f"\n📖 第2步：深度阅读")
            if not self._confirm("继续深度阅读？"):
                return

            state = self._workflow.run_deep_read_only()
            print(f"   已处理: {len(state.deep_read_results)} 篇")

            print(f"\n✅ 分析完成")
            print(f"💡 使用 survey 生成综述，或 explain <id> 查看单篇讲解")
        else:
            print(f"\n⚠️ 无论文通过筛选")

    def cmd_survey(self, args: str):
        """生成综述: survey"""
        if not self._workflow or not self._workflow.state.deep_read_results:
            print("❌ 请先执行分析 (analyze)")
            return

        print(f"\n📝 正在生成综述...")

        state = self._workflow.run_survey_only()

        if state.survey_state and state.survey_state.introduction:
            survey = state.survey_state
            content = f"""# {self._workflow.topic} 综述

## 引言
{survey.introduction}

## 背景
{survey.background}

## 方法对比
{survey.methodology_comparison}

## 结果总结
{survey.results_summary}

## 讨论
{survey.discussion}

## 结论
{survey.conclusion}

## 未来工作
{survey.future_work}
"""
            print(f"\n📄 综述预览:")
            print("=" * 60)
            print(content[:800] + "..." if len(content) > 800 else content)
            print("=" * 60)

            if self._confirm("是否保存综述？"):
                filepath = self._workflow.save_survey_as_markdown()
                print(f"✅ 已保存: {filepath}")
        else:
            print("❌ 综述生成失败")

    def cmd_report(self, args: str):
        """生成完整报告: report"""
        if not self._workflow:
            print("❌ 请先执行分析 (analyze)")
            return

        print(f"\n📄 正在生成完整报告...")
        report = self._workflow.get_report(include_survey=True, include_logs=False)

        print(f"\n📊 报告预览:")
        print("=" * 60)
        print(report[:800] + "..." if len(report) > 800 else report)
        print("=" * 60)

        if self._confirm("是否保存报告？"):
            filepath = self._workflow.save_report_as_markdown()
            print(f"✅ 已保存: {filepath}")

    def cmd_kg(self, args: str):
        """知识图谱操作: kg build|stats"""
        if not args.strip():
            print("❌ 用法: kg build|stats")
            return

        if args.strip() == "build":
            if not self.papers:
                print("❌ 请先添加论文")
                return

            print(f"\n🕸️ 构建知识图谱...")
            count = 0
            for pid, p in self.papers.items():
                if p.downloaded and p.local_path:
                    try:
                        content = self.pdf_reader.read_pdf(p.local_path)
                        self.kg_builder.build_from_paper(p, content.text)
                        count += 1
                    except:
                        pass
            print(f"✅ 已处理 {count} 篇论文")

        elif args.strip() == "stats":
            from modules.kg.query import get_graph_query
            gq = get_graph_query()
            analytics = gq.get_graph_analytics()
            stats = analytics.get('statistics', {})
            print(f"\n📊 知识图谱统计:")
            print(f"   节点数: {stats.get('node_count', 0)}")
            print(f"   关系数: {stats.get('relationship_count', 0)}")

    def cmd_status(self, args: str):
        """显示状态: status"""
        print(f"\n📊 系统状态:")
        print(f"   论文数: {len(self.papers)}")
        print(f"   已下载: {sum(1 for p in self.papers.values() if p.downloaded)}")

        from modules.rag.vector_store import get_vector_store
        vs = get_vector_store()
        vs_stats = vs.get_stats()
        print(f"   向量库: {vs_stats.get('total_documents', 0)} 个文档")

        if self._workflow:
            ws = self._workflow.state
            print(f"   工作流:")
            print(f"      筛选: {len(ws.screening_results)}")
            print(f"      深读: {len(ws.deep_read_results)}")
            print(f"      综述: {'已生成' if ws.survey_state else '未生成'}")

    def cmd_help(self, args: str):
        """显示帮助: help"""
        print(f"""
🎓 学术研究助手 - 命令帮助

📚 论文管理:
  search <query> [num]  搜索ArXiv论文 (默认5篇)
  download [id1,id2...]  下载PDF (不指定则全部)
  scan [num]            扫描本地PDF
  list                  列出所有论文

💬 知识问答:
  ask <问题>            提问（基于已下载论文）
  explain <id>          讲解单篇论文

🔬 分析工具:
  analyze               分析论文（筛选+深读）
  survey                生成综述
  report                生成完整报告

🕸️ 知识图谱:
  kg build              构建知识图谱
  kg stats              统计信息

📊 其他:
  status                显示系统状态
  help                  显示帮助
  quit/exit             退出

💡 示例:
  search transformer 5
  download 2301.07041
  explain 2301.07041
  ask 什么是注意力机制？
""")

    def run(self):
        """运行主循环"""
        print("\n" + "=" * 60)
        print("🎓 学术研究助手 CLI")
        print("=" * 60)
        print("💡 输入 help 查看命令，quit 退出")
        print("=" * 60)

        while True:
            try:
                user_input = input("\n> ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 再见！")
                    break

                # 解析命令
                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                # 执行命令
                method = getattr(self, f"cmd_{cmd}", None)
                if method:
                    method(args)
                else:
                    print(f"❌ 未知命令: {cmd} (输入 help 查看帮助)")

            except KeyboardInterrupt:
                print("\n\n👋 再见！")
                break
            except Exception as e:
                print(f"\n❌ 出错: {e}")


def main():
    cli = AcademicCLI()
    cli.run()


if __name__ == "__main__":
    main()
