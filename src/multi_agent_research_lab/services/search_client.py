"""
Search client — Tavily với mock fallback khi không có API key.
"""

import os
import logging
import time
from typing import Optional
from dotenv import load_dotenv  # ← THÊM

load_dotenv() 
logger = logging.getLogger(__name__)


class SearchResult:
    def __init__(self, title: str, url: str, content: str, score: float = 0.0):
        self.title = title
        self.url = url
        self.content = content
        self.score = score

    def __repr__(self):
        return f"SearchResult(title={self.title!r}, score={self.score})"


class MockSearchClient:
    """Fallback khi không có Tavily key — trả hardcoded data để dev offline."""

    MOCK_DATA = {
        "default": [
            SearchResult(
                title="Overview of the topic",
                url="https://example.com/article-1",
                content=(
                    "This is a comprehensive overview of the requested topic. "
                    "Key findings include multiple dimensions of analysis, "
                    "historical context, and current developments in the field. "
                    "Experts suggest that a nuanced approach is required."
                ),
                score=0.9,
            ),
            SearchResult(
                title="Recent developments and analysis",
                url="https://example.com/article-2",
                content=(
                    "Recent studies indicate significant changes in the landscape. "
                    "Data from 2024-2025 shows evolving trends. "
                    "Key stakeholders have responded with varied strategies. "
                    "The implications for practitioners are substantial."
                ),
                score=0.85,
            ),
            SearchResult(
                title="Expert perspectives and debate",
                url="https://example.com/article-3",
                content=(
                    "Academic and industry experts hold diverse views on this subject. "
                    "The main debate centers around methodology, evidence quality, "
                    "and practical applicability. Consensus is emerging on core points "
                    "while nuanced disagreements persist on edge cases."
                ),
                score=0.8,
            ),
        ]
    }

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        logger.warning("MockSearchClient: Tavily key không có — trả mock data.")
        results = self.MOCK_DATA.get("default", [])
        return results[:max_results]


class TavilySearchClient:
    """Tavily search wrapper thực sự."""

    def __init__(self, api_key: str):
        try:
            from tavily import TavilyClient
            self._client = TavilyClient(api_key=api_key)
            self._available = True
        except ImportError:
            logger.warning("tavily-python chưa được cài. Dùng mock fallback.")
            self._available = False

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if not self._available:
            return MockSearchClient().search(query, max_results)

        try:
            start = time.perf_counter()
            response = self._client.search(
                query=query,
                max_results=max_results,
                search_depth="advanced",
            )
            elapsed = (time.perf_counter() - start) * 1000
            logger.info(f"Tavily search xong trong {elapsed:.0f}ms — {len(response.get('results', []))} kết quả")

            results = []
            for r in response.get("results", []):
                results.append(SearchResult(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    content=r.get("content", ""),
                    score=r.get("score", 0.0),
                ))
            return results

        except Exception as e:
            logger.error(f"Tavily search lỗi: {e} — fallback sang mock.")
            return MockSearchClient().search(query, max_results)


def get_search_client() -> TavilySearchClient | MockSearchClient:
    """Factory — tự động chọn client phù hợp."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if api_key:
        return TavilySearchClient(api_key=api_key)
    return MockSearchClient()