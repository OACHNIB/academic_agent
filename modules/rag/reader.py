"""
PDF文档解析器
提供PDF文本提取和结构化分析功能
"""
import os
import re
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass

import fitz  # PyMuPDF


@dataclass
class PaperContent:
    """
    论文内容数据类
    存储解析后的论文内容
    """
    # 基本信息
    file_path: str
    title: str = ""
    authors: List[str] = None
    abstract: str = ""

    # 正文内容
    full_text: str = ""
    pages: List[str] = None

    # 提取的元数据
    metadata: Dict[str, Any] = None

    # 结构化分析结果（由LLM提取）
    analysis: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.authors is None:
            self.authors = []
        if self.pages is None:
            self.pages = []
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "file_path": self.file_path,
            "title": self.title,
            "authors": self.authors,
            "abstract": self.abstract,
            "full_text": self.full_text,
            "page_count": len(self.pages),
            "metadata": self.metadata,
        }


class PDFReader:
    """
    PDF文档阅读器
    使用PyMuPDF提取PDF内容
    """

    def __init__(self):
        """初始化PDF阅读器"""
        pass

    def read_pdf(
        self,
        file_path: str,
        extract_images: bool = False,
    ) -> PaperContent:
        """
        读取PDF文件

        Args:
            file_path: PDF文件路径
            extract_images: 是否提取图片（暂未实现）

        Returns:
            论文内容对象
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        doc = fitz.open(file_path)

        try:
            # 提取基本信息
            content = PaperContent(file_path=file_path)

            # 提取元数据
            content.metadata = self._extract_metadata(doc)

            # 提取文本（按页）
            all_text = []
            for page_num, page in enumerate(doc, 1):
                text = page.get_text()
                content.pages.append(text)
                all_text.append(text)

            content.full_text = "\n\n".join(all_text)

            # 尝试提取结构化信息
            self._extract_structured_info(content)

            return content

        finally:
            doc.close()

    def _extract_metadata(self, doc: fitz.Document) -> Dict[str, Any]:
        """
        提取PDF元数据

        Args:
            doc: PyMuPDF文档对象

        Returns:
            元数据字典
        """
        metadata = {
            "page_count": doc.page_count,
            "pdf_metadata": doc.metadata,
        }

        # 提取常用字段
        pdf_meta = doc.metadata
        if pdf_meta.get("title"):
            metadata["title_from_pdf"] = pdf_meta["title"]
        if pdf_meta.get("author"):
            metadata["authors_from_pdf"] = pdf_meta["author"]
        if pdf_meta.get("subject"):
            metadata["subject"] = pdf_meta["subject"]

        return metadata

    def _extract_structured_info(self, content: PaperContent):
        """
        从文本中提取结构化信息

        Args:
            content: 论文内容对象
        """
        text = content.full_text

        # 尝试提取标题（通常在开头，全大写或特殊格式）
        title = self._extract_title(text, content.pages[0] if content.pages else "")
        content.title = title

        # 尝试提取摘要
        abstract = self._extract_abstract(text)
        content.abstract = abstract

        # 尝试提取作者
        authors = self._extract_authors(text, content.pages[0] if content.pages else "")
        content.authors = authors

    def _extract_title(self, full_text: str, first_page: str) -> str:
        """
        提取论文标题

        Args:
            full_text: 完整文本
            first_page: 第一页文本

        Returns:
            标题
        """
        # 简单策略：取第一页的前几行，过滤掉太短的行
        lines = first_page.split("\n")

        for i, line in enumerate(lines[:20]):  # 只看前20行
            line = line.strip()
            # 跳过太短或太长的行
            if 10 < len(line) < 200:
                # 检查是否像标题（通常特殊字符较少）
                if not re.search(r'\d{4}', line):  # 不包含年份
                    return line

        # 如果没找到，返回元数据中的标题
        return ""

    def _extract_abstract(self, text: str) -> str:
        """
        提取摘要

        Args:
            text: 完整文本

        Returns:
            摘要文本
        """
        # 查找Abstract标记
        abstract_pattern = r"(?i)abstract\s*\n?(.*?)(?=\n\s*(?:introduction|1\.|keywords|\u5173\u952e\u8bcd|$))"
        match = re.search(abstract_pattern, text, re.DOTALL)

        if match:
            abstract = match.group(1).strip()
            # 清理多余的空格和换行
            abstract = re.sub(r"\s+", " ", abstract)
            return abstract[:2000]  # 限制长度

        return ""

    def _extract_authors(self, full_text: str, first_page: str) -> List[str]:
        """
        提取作者列表

        Args:
            full_text: 完整文本
            first_page: 第一页文本

        Returns:
            作者列表
        """
        authors = []

        # 尝试从第一页提取（通常在标题下方）
        lines = first_page.split("\n")

        # 查找包含@符号的行（邮箱）或"Author"关键词
        for i, line in enumerate(lines):
            if "@" in line or "author" in line.lower():
                # 可能是作者信息行，尝试提取
                # 简化处理：跳过复杂提取
                pass

        return authors

    def extract_text_by_pages(
        self,
        file_path: str,
        page_range: Optional[Tuple[int, int]] = None,
    ) -> List[str]:
        """
        按页提取文本

        Args:
            file_path: PDF文件路径
            page_range: 页码范围 (start, end)，None表示全部

        Returns:
            文本列表（按页）
        """
        doc = fitz.open(file_path)

        try:
            texts = []
            start, end = page_range if page_range else (1, doc.page_count)

            for page_num in range(start - 1, min(end, doc.page_count)):
                page = doc[page_num]
                text = page.get_text()
                texts.append(text)

            return texts

        finally:
            doc.close()


class LLMAnalyzer:
    """
    使用LLM进行论文深度分析
    """

    def __init__(self):
        """初始化分析器"""
        from core.llm import get_llm
        self.llm = get_llm(temperature=0.3)

    def extract_paper_info(self, content: PaperContent) -> Dict[str, Any]:
        """
        使用LLM提取论文的结构化信息

        Args:
            content: 论文内容

        Returns:
            结构化信息字典（包含method, dataset, metrics等）
        """
        from config.prompts import get_prompt_template

        prompt_template = get_prompt_template("paper_deep_read")

        prompt = f"""请仔细阅读以下论文内容，提取关键信息。

论文标题：{content.title}

摘要：{content.abstract[:1000]}

请提取并结构化以下信息（JSON格式）：
1. Method（方法）: 使用的核心方法、算法、架构
2. Dataset（数据集）: 使用的数据集名称、规模、来源
3. Metrics（评估指标）: 使用的评估指标
4. Key Contributions（主要贡献）: 论文的核心创新点

如果某项信息不明确，请标注为"未明确提及"。
"""

        response = self.llm.invoke(
            message=prompt,
            system_prompt="你是一个学术阅读专家，擅长从论文中提取结构化信息。",
        )

        # 尝试解析JSON响应
        try:
            import json
            # 尝试提取JSON部分
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass

        # 如果JSON解析失败，返回原始文本
        return {"raw_response": response}


# ==================== 便捷函数 ====================

_reader_cache: Optional[PDFReader] = None
_analyzer_cache: Optional[LLMAnalyzer] = None


def get_pdf_reader() -> PDFReader:
    """获取PDF阅读器单例"""
    global _reader_cache
    if _reader_cache is None:
        _reader_cache = PDFReader()
    return _reader_cache


def get_llm_analyzer() -> LLMAnalyzer:
    """获取LLM分析器单例"""
    global _analyzer_cache
    if _analyzer_cache is None:
        _analyzer_cache = LLMAnalyzer()
    return _analyzer_cache


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from utils.encoding import fix_encoding
    fix_encoding()

    print("🧪 测试PDF解析器...")

    # 查找已下载的PDF
    papers_dir = Path("data/papers")
    pdf_files = list(papers_dir.glob("*.pdf"))

    if not pdf_files:
        print("❌ 未找到已下载的PDF文件")
        print("请先运行: python -m modules.search.paper_downloader")
        exit(1)

    # 读取第一个PDF
    pdf_path = str(pdf_files[0])
    print(f"\n📄 读取文件: {Path(pdf_path).name}")

    reader = get_pdf_reader()
    content = reader.read_pdf(pdf_path)

    print(f"\n📊 解析结果:")
    print(f"   页数: {content.metadata.get('page_count', 0)}")
    print(f"   标题: {content.title[:80]}...")
    print(f"   摘要: {content.abstract[:200]}...")

    # 使用LLM分析
    print(f"\n🤖 使用LLM分析...")
    analyzer = get_llm_analyzer()
    analysis = analyzer.extract_paper_info(content)

    print(f"\n📝 分析结果:")
    for key, value in analysis.items():
        print(f"   {key}: {value}")

    print("\n✅ PDF解析器测试完成！")
