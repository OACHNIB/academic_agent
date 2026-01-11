"""
阶段2：论文搜索与下载 - 完整流程测试
整合ArXiv搜索、下载、解析、向量存储的完整流程
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.encoding import fix_encoding
fix_encoding()

from modules.search.arxiv import ArxivSearcher, search_papers
from modules.search.paper_downloader import PaperDownloader, get_paper_downloader
from modules.rag.reader import PDFReader, get_pdf_reader
from modules.rag.vector_store import VectorStore, get_vector_store


def test_complete_workflow():
    """测试完整的论文工作流程"""

    print("=" * 60)
    print("🧪 阶段2：论文搜索与下载 - 完整流程测试")
    print("=" * 60)

    # ========== 步骤1：搜索论文 ==========
    print("\n【步骤1】搜索ArXiv论文")
    print("-" * 40)

    query = "graph neural network"
    max_results = 3

    print(f"🔍 搜索关键词: {query}")
    print(f"📊 最大结果数: {max_results}")

    searcher = ArxivSearcher(max_results=max_results)
    papers = searcher.search(query)

    print(f"\n✅ 找到 {len(papers)} 篇论文:")
    for i, paper in enumerate(papers, 1):
        print(f"\n  {i}. {paper.title}")
        print(f"     ID: {paper.paper_id}")
        print(f"     作者: {', '.join(paper.authors[:2])}{'...' if len(paper.authors) > 2 else ''}")
        print(f"     摘要: {paper.summary[:100]}...")

    # ========== 步骤2：下载论文 ==========
    print("\n\n【步骤2】下载论文PDF")
    print("-" * 40)

    downloader = get_paper_downloader()

    # 选择第一篇论文进行下载
    test_paper = papers[0]
    print(f"📥 下载论文: {test_paper.paper_id}")

    success = downloader.download_paper(test_paper)

    if success:
        print(f"✅ 下载成功: {test_paper.local_path}")
    else:
        print("❌ 下载失败")
        return

    # ========== 步骤3：解析PDF ==========
    print("\n\n【步骤3】解析PDF内容")
    print("-" * 40)

    reader = get_pdf_reader()

    print(f"📄 解析文件: {test_paper.local_path}")
    content = reader.read_pdf(test_paper.local_path)

    print(f"\n📊 解析结果:")
    print(f"   页数: {content.metadata.get('page_count', 0)}")
    print(f"   标题: {content.title[:80]}")
    if content.abstract:
        print(f"   摘要: {content.abstract[:150]}...")

    # ========== 步骤4：存储到向量库 ==========
    print("\n\n【步骤4】存储到向量库")
    print("-" * 40)

    vector_store = get_vector_store()

    print(f"💾 添加论文到向量库: {test_paper.paper_id}")
    vector_store.add_paper(content, test_paper.paper_id)

    # 获取统计信息
    stats = vector_store.get_stats()
    print(f"\n📊 向量库统计:")
    print(f"   集合名称: {stats['collection_name']}")
    print(f"   文档总数: {stats['total_documents']}")

    # ========== 步骤5：向量搜索测试 ==========
    print("\n\n【步骤5】向量相似度搜索")
    print("-" * 40)

    # 基于论文摘要进行搜索
    search_query = "神经网络表示学习"
    print(f"🔍 搜索查询: {search_query}")

    results = vector_store.search(search_query, top_k=3)

    print(f"\n✅ 找到 {len(results)} 个相关片段:")
    for i, result in enumerate(results, 1):
        print(f"\n  {i}. 相似度: {result.get('distance', 'N/A')}")
        print(f"     内容: {result['content'][:100]}...")
        if result.get('metadata', {}).get('title'):
            print(f"     来源: {result['metadata']['title'][:50]}...")

    # ========== 总结 ==========
    print("\n\n" + "=" * 60)
    print("📋 阶段2模块接口总结")
    print("=" * 60)

    print("""
【modules/search/arxiv.py】
  - ArxivSearcher: 搜索器类
    .search(query, max_results, categories) -> List[PaperInfo]
    .get_paper_by_id(paper_id) -> Optional[PaperInfo]
  - PaperInfo: 论文信息数据类
    .to_dict() -> Dict
  - search_papers(query, max_results, categories) -> List[PaperInfo]
  - get_arxiv_searcher() -> ArxivSearcher

【modules/search/paper_downloader.py】
  - PaperDownloader: 下载器类
    .download_paper(paper, force, filename) -> bool
    .download_papers(papers, force) -> Dict
    .download_by_id(paper_id, force) -> Optional[PaperInfo]
    .list_downloaded() -> List[str]
  - get_paper_downloader() -> PaperDownloader

【modules/rag/reader.py】
  - PDFReader: PDF阅读器类
    .read_pdf(file_path, extract_images) -> PaperContent
    .extract_text_by_pages(file_path, page_range) -> List[str]
  - LLMAnalyzer: LLM分析器类
    .extract_paper_info(content) -> Dict
  - get_pdf_reader() -> PDFReader
  - get_llm_analyzer() -> LLMAnalyzer

【modules/rag/vector_store.py】
  - VectorStore: 向量存储类
    .add_paper(paper_content, paper_id, metadata) -> bool
    .add_documents(documents, ids) -> bool
    .search(query, top_k, filter_metadata) -> List[Dict]
    .delete_paper(paper_id) -> bool
    .get_stats() -> Dict
    .clear()
  - get_vector_store() -> VectorStore
    """)

    print("=" * 60)
    print("✅ 阶段2测试完成！所有模块正常工作")
    print("=" * 60)


if __name__ == "__main__":
    test_complete_workflow()
