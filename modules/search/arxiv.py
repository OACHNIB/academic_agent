"""
ArXiv论文搜索模块
提供ArXiv API搜索功能，返回结构化的论文信息
"""
import os
import time
import arxiv
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

from config.settings import settings


@dataclass
class PaperInfo:
    """
    论文信息数据类
    标准化论文元数据结构
    """
    # 基本信息
    paper_id: str
    title: str
    authors: List[str]
    summary: str
    published: str
    categories: List[str]

    # PDF链接
    pdf_url: str
    entry_id: str

    # 额外信息
    primary_category: str = ""
    comment: str = ""
    journal_ref: str = ""
    doi: str = ""

    # 本地存储信息（下载后填充）
    local_path: Optional[str] = None
    downloaded: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "summary": self.summary,
            "published": self.published,
            "categories": self.categories,
            "pdf_url": self.pdf_url,
            "entry_id": self.entry_id,
            "primary_category": self.primary_category,
            "comment": self.comment,
            "journal_ref": self.journal_ref,
            "doi": self.doi,
            "local_path": self.local_path,
            "downloaded": self.downloaded,
        }

    def __repr__(self) -> str:
        return f"PaperInfo(id={self.paper_id}, title={self.title[:50]}...)"


class ArxivSearcher:
    """
    ArXiv论文搜索器
    提供论文搜索和元数据提取功能
    """

    def __init__(
        self,
        max_results: Optional[int] = None,
        sort_by: arxiv.SortCriterion = arxiv.SortCriterion.SubmittedDate,
        sort_order: arxiv.SortOrder = arxiv.SortOrder.Descending,
    ):
        """
        初始化ArXiv搜索器

        Args:
            max_results: 最大返回结果数，默认从配置读取
            sort_by: 排序方式（提交日期、相关性等）
            sort_order: 排序顺序（升序/降序）
        """
        self.max_results = max_results or settings.ARXIV_MAX_RESULTS
        self.sort_by = sort_by
        self.sort_order = sort_order

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        categories: Optional[List[str]] = None,
    ) -> List[PaperInfo]:
        """
        搜索ArXiv论文

        Args:
            query: 搜索查询词（支持ArXiv查询语法）
            max_results: 最大返回结果数
            categories: 限定搜索的分类（如cs.AI, cs.LG）

        Returns:
            论文信息列表

        Examples:
            >>> searcher = ArxivSearcher()
            >>> papers = searcher.search("machine learning")
            >>> papers = searcher.search("transformer", categories=["cs.AI", "cs.LG"])
        """
        max_results = max_results or self.max_results

        # 构建查询
        search_query = self._build_query(query, categories)

        # 创建搜索
        search = arxiv.Search(
            query=search_query,
            max_results=max_results,
            sort_by=self.sort_by,
            sort_order=self.sort_order,
        )

        # 使用新的Client API
        papers = []
        try:
            client = arxiv.Client()
            for result in client.results(search):
                paper = self._result_to_paper_info(result)
                papers.append(paper)
        except Exception as e:
            print(f"⚠️ ArXiv搜索出错: {e}")

        return papers

    def get_paper_by_id(self, paper_id: str) -> Optional[PaperInfo]:
        """
        根据论文ID获取论文信息

        Args:
            paper_id: ArXiv论文ID（如"2301.07041"）

        Returns:
            论文信息，如果未找到返回None
        """
        try:
            search = arxiv.Search(id_list=[paper_id])
            client = arxiv.Client()
            result = next(client.results(search))
            return self._result_to_paper_info(result)
        except StopIteration:
            print(f"⚠️ 未找到论文: {paper_id}")
            return None
        except Exception as e:
            print(f"⚠️ 获取论文信息出错: {e}")
            return None

    def _build_query(self, query: str, categories: Optional[List[str]] = None) -> str:
        """
        构建ArXiv查询字符串

        Args:
            query: 用户查询词
            categories: 分类限制

        Returns:
            ArXiv查询字符串
        """
        # 如果指定了分类，添加分类过滤
        if categories:
            cat_filter = " OR ".join([f"cat:{cat}" for cat in categories])
            return f"({query}) AND ({cat_filter})"
        return query

    def _result_to_paper_info(self, result: arxiv.Result) -> PaperInfo:
        """
        将arxiv.Result转换为PaperInfo

        Args:
            result: arxiv库返回的结果对象

        Returns:
            标准化的论文信息
        """
        # 提取作者名
        authors = [author.name for author in result.authors]

        # 处理论文ID（移除版本号v1, v2等）
        paper_id = result.entry_id.split("/")[-1].split("v")[0]

        return PaperInfo(
            paper_id=paper_id,
            title=result.title,
            authors=authors,
            summary=result.summary.replace("\n", " "),  # 移除换行符
            published=result.published.strftime("%Y-%m-%d"),
            categories=list(result.categories),
            pdf_url=result.pdf_url,
            entry_id=result.entry_id,
            primary_category=result.primary_category,
            comment=result.comment or "",
            journal_ref=result.journal_ref or "",
            doi=result.doi or "",
        )


# ==================== 便捷函数 ====================

_searcher_cache: Optional[ArxivSearcher] = None


def get_arxiv_searcher(
    max_results: Optional[int] = None,
    force_new: bool = False,
) -> ArxivSearcher:
    """
    获取ArXiv搜索器单例

    Args:
        max_results: 最大返回结果数
        force_new: 是否强制创建新实例

    Returns:
        ArXiv搜索器实例
    """
    global _searcher_cache

    if force_new or _searcher_cache is None:
        _searcher_cache = ArxivSearcher(max_results=max_results)

    return _searcher_cache


def search_papers(
    query: str,
    max_results: Optional[int] = None,
    categories: Optional[List[str]] = None,
) -> List[PaperInfo]:
    """
    搜索论文的便捷函数

    Args:
        query: 搜索查询
        max_results: 最大结果数
        categories: 分类限制

    Returns:
        论文信息列表
    """
    searcher = get_arxiv_searcher()
    return searcher.search(query, max_results, categories)


def get_paper(paper_id: str) -> Optional[PaperInfo]:
    """
    根据ID获取论文信息的便捷函数

    Args:
        paper_id: ArXiv论文ID

    Returns:
        论文信息
    """
    searcher = get_arxiv_searcher()
    return searcher.get_paper_by_id(paper_id)


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from utils.encoding import fix_encoding
    fix_encoding()

    print("🧪 测试ArXiv搜索模块...")

    # 测试1：基础搜索
    print("\n📝 测试1: 搜索'large language model'")
    searcher = ArxivSearcher(max_results=3)
    papers = searcher.search("large language model")

    print(f"找到 {len(papers)} 篇论文:")
    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title}")
        print(f"   作者: {', '.join(paper.authors[:3])}{'...' if len(paper.authors) > 3 else ''}")
        print(f"   摘要: {paper.summary[:100]}...")
        print(f"   分类: {', '.join(paper.categories)}")

    # 测试2：按分类搜索
    print("\n\n📝 测试2: 在cs.AI分类中搜索'reinforcement learning'")
    papers = searcher.search("reinforcement learning", categories=["cs.AI"])
    print(f"找到 {len(papers)} 篇论文")
    for paper in papers[:2]:
        print(f"  - {paper.title}")

    # 测试3：根据ID获取
    print("\n\n📝 测试3: 根据ID获取论文 (2301.07041)")
    paper = searcher.get_paper_by_id("2301.07041")
    if paper:
        print(f"标题: {paper.title}")
        print(f"作者: {', '.join(paper.authors[:3])}")

    print("\n✅ ArXiv搜索模块测试完成！")
