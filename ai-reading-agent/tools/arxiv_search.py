"""ArXiv 论文检索与下载"""
from typing import List, Dict, Optional
import arxiv
import httpx
import os
import tempfile


class ArxivSearcher:
    """ArXiv API 封装：搜索 + 下载"""

    def __init__(self, download_dir: str = "./data/papers"):
        self.download_dir = download_dir
        os.makedirs(download_dir, exist_ok=True)

    def search(
        self,
        query: str,
        max_results: int = 10,
        sort_by: str = "relevance",
    ) -> List[Dict]:
        """搜索 ArXiv 论文"""
        sort = arxiv.SortCriterion.Relevance if sort_by == "relevance" else arxiv.SortCriterion.SubmittedDate
        client = arxiv.Client()

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=sort,
        )

        results = []
        for paper in client.results(search):
            results.append({
                "arxiv_id": paper.get_short_id(),
                "title": paper.title,
                "authors": [a.name for a in paper.authors],
                "abstract": paper.summary,
                "published": paper.published.isoformat() if paper.published else "",
                "updated": paper.updated.isoformat() if paper.updated else "",
                "pdf_url": paper.pdf_url,
                "categories": paper.categories,
                "primary_category": paper.primary_category,
                "comment": paper.comment or "",
            })

        return results

    def search_by_keywords(
        self,
        keywords: List[str],
        max_results: int = 10,
        year_from: int = 2022,
    ) -> List[Dict]:
        """多关键词组合检索（限定顶会来源）"""
        query_parts = []
        for kw in keywords:
            query_parts.append(f'"{kw}"')

        venue_filter = " OR ".join([
            '"ACL"', '"EMNLP"', '"NAACL"', '"AAAI"',
            '"NeurIPS"', '"ICLR"', '"ICML"',
        ])
        query = f"({' AND '.join(query_parts)}) AND ({venue_filter})"
        return self.search(query, max_results=max_results)

    def download_pdf(self, arxiv_id: str) -> Optional[str]:
        """下载论文 PDF，返回本地路径"""
        pdf_path = os.path.join(self.download_dir, f"{arxiv_id}.pdf")
        if os.path.exists(pdf_path):
            return pdf_path

        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        try:
            response = httpx.get(url, timeout=60, follow_redirects=True)
            response.raise_for_status()
            with open(pdf_path, "wb") as f:
                f.write(response.content)
            return pdf_path
        except Exception as e:
            print(f"Download failed for {arxiv_id}: {e}")
            return None

    def get_paper_info(self, arxiv_id: str) -> Optional[Dict]:
        """获取单篇论文的详细信息"""
        client = arxiv.Client()
        search = arxiv.Search(id_list=[arxiv_id])
        paper = next(client.results(search), None)
        if not paper:
            return None
        return {
            "arxiv_id": paper.get_short_id(),
            "title": paper.title,
            "authors": [a.name for a in paper.authors],
            "abstract": paper.summary,
            "published": paper.published.isoformat() if paper.published else "",
            "pdf_url": paper.pdf_url,
            "categories": paper.categories,
        }
