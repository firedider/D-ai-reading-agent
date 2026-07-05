"""Semantic Scholar API 客户端 — 引用网络、推荐、影响力指标"""
from typing import List, Dict, Optional
import httpx
import time


class SemanticScholarClient:
    """Semantic Scholar Academic Graph API"""

    BASE_URL = "https://api.semanticscholar.org/graph/v1"
    RATE_LIMIT_INTERVAL = 1.0  # 1 req/s for free tier

    def __init__(self):
        self._last_request = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < self.RATE_LIMIT_INTERVAL:
            time.sleep(self.RATE_LIMIT_INTERVAL - elapsed)
        self._last_request = time.time()

    def search(
        self,
        query: str,
        limit: int = 10,
        fields: Optional[List[str]] = None,
    ) -> List[Dict]:
        """搜索论文"""
        if fields is None:
            fields = [
                "paperId",
                "title",
                "abstract",
                "authors",
                "year",
                "citationCount",
                "influentialCitationCount",
                "publicationVenue",
                "externalIds",
                "url",
                "openAccessPdf",
            ]

        self._rate_limit()
        params = {
            "query": query,
            "limit": limit,
            "fields": ",".join(fields),
        }
        response = httpx.get(
            f"{self.BASE_URL}/paper/search",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("data", [])

    def get_paper(self, paper_id: str, fields: Optional[List[str]] = None) -> Optional[Dict]:
        """获取单篇论文详情"""
        if fields is None:
            fields = [
                "paperId", "title", "abstract", "authors", "year",
                "citationCount", "influentialCitationCount",
                "publicationVenue", "externalIds", "url",
                "tldr", "openAccessPdf",
            ]

        self._rate_limit()
        params = {"fields": ",".join(fields)}
        response = httpx.get(
            f"{self.BASE_URL}/paper/{paper_id}",
            params=params,
            timeout=30,
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    def get_citations(self, paper_id: str, limit: int = 20) -> List[Dict]:
        """获取引用该论文的论文列表"""
        fields = ["paperId", "title", "year", "citationCount", "authors"]
        self._rate_limit()
        params = {"fields": ",".join(fields), "limit": limit}
        response = httpx.get(
            f"{self.BASE_URL}/paper/{paper_id}/citations",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("data", [])

    def get_references(self, paper_id: str, limit: int = 20) -> List[Dict]:
        """获取该论文引用的参考文献"""
        fields = ["paperId", "title", "year", "citationCount", "authors"]
        self._rate_limit()
        params = {"fields": ",".join(fields), "limit": limit}
        response = httpx.get(
            f"{self.BASE_URL}/paper/{paper_id}/references",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("data", [])

    def search_by_venue(
        self,
        query: str,
        venue: str = "ACL",
        limit: int = 10,
        year: Optional[str] = None,
    ) -> List[Dict]:
        """按会议/期刊检索"""
        full_query = query
        venue_map = {
            "ACL": "ACL",
            "EMNLP": "EMNLP",
            "NAACL": "NAACL",
            "AAAI": "AAAI",
            "NeurIPS": "NeurIPS",
            "ICLR": "ICLR",
            "ICML": "ICML",
        }
        venue_name = venue_map.get(venue, venue)
        if year:
            full_query = f"{full_query} {year}"

        results = self.search(full_query, limit=limit)
        # 客户端过滤（API 不完全支持 venue 过滤）
        filtered = [
            r for r in results
            if r.get("publicationVenue") and venue_name.lower() in str(r.get("publicationVenue", "")).lower()
        ]
        return filtered if filtered else results[:limit]

    def batch_get_papers_by_arxiv_id(
        self, arxiv_ids: List[str]
    ) -> Dict[str, Dict]:
        """批量获取 ArXiv ID 对应的 S2 论文信息"""
        results = {}
        for aid in arxiv_ids:
            paper = self.get_paper(f"ArXiv:{aid}")
            if paper:
                results[aid] = paper
        return results
