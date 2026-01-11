"""
论文下载器模块
负责从ArXiv下载PDF文件到本地
"""
import os
import hashlib
import requests
from pathlib import Path
from typing import List, Optional, Dict, Any
from urllib.parse import urlparse

from config.settings import settings
from modules.search.arxiv import PaperInfo, get_arxiv_searcher


class PaperDownloader:
    """
    论文下载器
    下载ArXiv论文PDF到本地
    """

    def __init__(
        self,
        download_dir: Optional[str] = None,
        timeout: int = 60,
    ):
        """
        初始化论文下载器

        Args:
            download_dir: 下载目录，默认从配置读取
            timeout: 下载超时时间（秒）
        """
        self.download_dir = Path(download_dir or settings.PAPERS_DOWNLOAD_DIR)
        self.timeout = timeout
        self._ensure_download_dir()

    def _ensure_download_dir(self):
        """确保下载目录存在"""
        self.download_dir.mkdir(parents=True, exist_ok=True)

    def download_paper(
        self,
        paper: PaperInfo,
        force: bool = False,
        filename: Optional[str] = None,
    ) -> bool:
        """
        下载单篇论文

        Args:
            paper: 论文信息
            force: 是否强制重新下载（即使已存在）
            filename: 自定义文件名（不含扩展名）

        Returns:
            是否下载成功
        """
        # 如果已下载且不强制，跳过
        if paper.downloaded and paper.local_path and not force:
            if os.path.exists(paper.local_path):
                print(f"⊙ 已存在: {paper.paper_id}")
                return True

        # 生成文件名
        if filename is None:
            filename = self._generate_filename(paper)
        filepath = self.download_dir / f"{filename}.pdf"

        # 检查是否已存在
        if filepath.exists() and not force:
            paper.local_path = str(filepath)
            paper.downloaded = True
            print(f"⊙ 已存在: {filepath.name}")
            return True

        # 下载PDF
        try:
            print(f"⬇️  下载中: {paper.title[:50]}...")
            response = requests.get(
                paper.pdf_url,
                stream=True,
                timeout=self.timeout,
            )
            response.raise_for_status()

            # 写入文件
            with open(filepath, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            # 更新论文信息
            paper.local_path = str(filepath)
            paper.downloaded = True

            print(f"✅ 下载成功: {filepath.name}")
            return True

        except requests.exceptions.Timeout:
            print(f"❌ 下载超时: {paper.paper_id}")
            return False
        except requests.exceptions.RequestException as e:
            print(f"❌ 下载失败: {paper.paper_id} - {e}")
            return False
        except Exception as e:
            print(f"❌ 保存失败: {paper.paper_id} - {e}")
            return False

    def download_papers(
        self,
        papers: List[PaperInfo],
        force: bool = False,
        max_concurrent: int = 3,
    ) -> Dict[str, Any]:
        """
        批量下载论文

        Args:
            papers: 论文列表
            force: 是否强制重新下载
            max_concurrent: 最大并发下载数（暂未实现，串行下载）

        Returns:
            下载统计信息
        """
        stats = {
            "total": len(papers),
            "success": 0,
            "skipped": 0,
            "failed": 0,
        }

        print(f"\n📥 开始下载 {len(papers)} 篇论文...")

        for i, paper in enumerate(papers, 1):
            print(f"\n[{i}/{len(papers)}] ", end="")

            # 检查是否已下载
            if paper.downloaded and paper.local_path and not force:
                if os.path.exists(paper.local_path):
                    stats["skipped"] += 1
                    continue

            # 下载
            success = self.download_paper(paper, force=force)
            if success:
                stats["success"] += 1
            else:
                stats["failed"] += 1

        # 打印统计
        print(f"\n\n📊 下载统计:")
        print(f"   总计: {stats['total']}")
        print(f"   ✅ 成功: {stats['success']}")
        print(f"   ⊙ 跳过: {stats['skipped']}")
        print(f"   ❌ 失败: {stats['failed']}")

        return stats

    def download_by_id(
        self,
        paper_id: str,
        force: bool = False,
    ) -> Optional[PaperInfo]:
        """
        根据论文ID下载

        Args:
            paper_id: ArXiv论文ID
            force: 是否强制重新下载

        Returns:
            下载后的论文信息，失败返回None
        """
        searcher = get_arxiv_searcher()
        paper = searcher.get_paper_by_id(paper_id)

        if not paper:
            return None

        success = self.download_paper(paper, force=force)
        return paper if success else None

    def _generate_filename(self, paper: PaperInfo) -> str:
        """
        生成文件名

        格式: {paper_id}_{简短标题}

        Args:
            paper: 论文信息

        Returns:
            文件名（不含扩展名）
        """
        # 清理标题中的非法字符
        safe_title = self._sanitize_title(paper.title, max_length=50)

        return f"{paper.paper_id}_{safe_title}"

    def _sanitize_title(self, title: str, max_length: int = 50) -> str:
        """
        清理标题，使其适合作为文件名

        Args:
            title: 原始标题
            max_length: 最大长度

        Returns:
            清理后的标题
        """
        # 移除或替换非法字符
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            title = title.replace(char, "_")

        # 移除多余空格
        title = " ".join(title.split())

        # 截断
        if len(title) > max_length:
            title = title[:max_length].rsplit(" ", 1)[0]

        return title

    def list_downloaded(self) -> List[str]:
        """
        列出已下载的论文文件

        Returns:
            文件路径列表
        """
        if not self.download_dir.exists():
            return []

        pdf_files = list(self.download_dir.glob("*.pdf"))
        return [str(f) for f in pdf_files]

    def clear_cache(self):
        """清空下载目录"""
        if self.download_dir.exists():
            pdf_files = list(self.download_dir.glob("*.pdf"))
            for f in pdf_files:
                f.unlink()
            print(f"🗑️  已清空 {len(pdf_files)} 个PDF文件")
        else:
            print("📭 下载目录为空")


# ==================== 便捷函数 ====================

_downloader_cache: Optional[PaperDownloader] = None


def get_paper_downloader(
    download_dir: Optional[str] = None,
    force_new: bool = False,
) -> PaperDownloader:
    """
    获取论文下载器单例

    Args:
        download_dir: 下载目录
        force_new: 是否强制创建新实例

    Returns:
        论文下载器实例
    """
    global _downloader_cache

    if force_new or _downloader_cache is None:
        _downloader_cache = PaperDownloader(download_dir=download_dir)

    return _downloader_cache


# ==================== 测试代码 ====================
if __name__ == "__main__":
    from utils.encoding import fix_encoding
    fix_encoding()

    print("🧪 测试论文下载器...")

    # 创建下载器
    downloader = PaperDownloader()
    print(f"下载目录: {downloader.download_dir}")

    # 测试1：根据ID下载
    print("\n📝 测试1: 根据ID下载论文 (2301.07041)")
    paper = downloader.download_by_id("2301.07041")
    if paper:
        print(f"✅ 下载成功: {paper.local_path}")

    # 测试2：搜索并下载
    print("\n\n📝 测试2: 搜索并下载1篇论文")
    searcher = get_arxiv_searcher()
    papers = searcher.search("quantum computing", max_results=1)
    if papers:
        downloader.download_papers(papers)

    # 测试3：列出已下载
    print("\n\n📝 测试3: 列出已下载的论文")
    downloaded = downloader.list_downloaded()
    print(f"已下载 {len(downloaded)} 篇论文:")
    for f in downloaded:
        print(f"  - {Path(f).name}")

    print("\n✅ 论文下载器测试完成！")
