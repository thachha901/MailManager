"""Fetcher for fresh ArXiv papers from Deep Learning Monitor (https://deeplearn.org)."""

from __future__ import annotations

import logging
import re
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from mac_ai_mail_digest.article_scraper import extract_arxiv_id
from mac_ai_mail_digest.config import Settings, get_settings

logger = logging.getLogger(__name__)

_DEEPLEARN_BASE_URL = "https://deeplearn.org"
_DEEPLEARN_FETCH_URL = "https://deeplearn.org/fetch"
_ARXIV_URL_RE = re.compile(r"https?://arxiv\.org/(?:pdf|abs)/[^\s'\"<>]+", re.IGNORECASE)


class DeepLearnFetchError(RuntimeError):
    """Raised when querying https://deeplearn.org fails."""


class DeepLearnPaper(BaseModel):
    """Normalized ArXiv paper entry scraped from https://deeplearn.org."""

    topic: str = Field(..., description="Query keyword used on deeplearn.org (e.g. SLAM, robotics).")
    title: str
    authors: str = Field(default="")
    published_date: str = Field(default="")
    arxiv_id: str
    arxiv_url: str
    pdf_url: str
    deeplearn_url: str = Field(default="")


class DeepLearnFetcher:
    """Queries https://deeplearn.org/fetch for fresh ArXiv papers matching configured topics."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(self.settings.http_timeout_seconds),
            headers={
                "User-Agent": self.settings.http_user_agent,
                "Referer": _DEEPLEARN_BASE_URL,
                "X-Requested-With": "XMLHttpRequest",
            },
            cookies={"datetoken": self.settings.deeplearn_date_range},
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> DeepLearnFetcher:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fetch_topic(self, keyword: str, start: int = 0) -> list[DeepLearnPaper]:
        """Fetch ArXiv papers for a single topic keyword from deeplearn.org."""
        logger.info(
            "Fetching deeplearn.org ArXiv papers for topic='%s' (range=%s)...",
            keyword,
            self.settings.deeplearn_date_range,
        )
        try:
            response = self._client.post(
                _DEEPLEARN_FETCH_URL,
                data={"src": "arxiv", "start": str(start), "keyword": keyword},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise DeepLearnFetchError(
                f"Failed to fetch deeplearn.org topic '{keyword}': {exc}"
            ) from exc

        soup = BeautifulSoup(response.text, "html.parser")
        papers: list[DeepLearnPaper] = []
        seen_ids: set[str] = set()

        for post in soup.select("div.post"):
            title_tag = post.select_one(".title a") or post.select_one(".title")
            if not title_tag:
                continue
            title = " ".join(title_tag.get_text(" ", strip=True).split())
            if not title:
                continue

            href = str(title_tag.get("href") or "").strip() if title_tag.name == "a" else ""
            deeplearn_url = urljoin(_DEEPLEARN_BASE_URL, href) if href else _DEEPLEARN_BASE_URL

            author_tag = post.select_one(".author")
            authors = " ".join(author_tag.get_text(" ", strip=True).split()) if author_tag else ""

            date_tag = post.select_one(".label")
            published_date = date_tag.get_text(" ", strip=True) if date_tag else ""

            arxiv_match = _ARXIV_URL_RE.search(str(post))
            if not arxiv_match:
                continue
            raw_arxiv_url = arxiv_match.group(0)
            arxiv_id = extract_arxiv_id(raw_arxiv_url)
            if not arxiv_id:
                continue

            # Deduplicate by base ArXiv ID (strip version suffix like v2 for uniqueness)
            base_id = re.sub(r"v\d+$", "", arxiv_id)
            if base_id in seen_ids:
                continue
            seen_ids.add(base_id)

            papers.append(
                DeepLearnPaper(
                    topic=keyword,
                    title=title,
                    authors=authors,
                    published_date=published_date,
                    arxiv_id=arxiv_id,
                    arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
                    pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    deeplearn_url=deeplearn_url,
                )
            )

        # Sort newest published date first while preserving deeplearn.org relevance order on ties
        papers.sort(key=lambda p: p.published_date, reverse=True)
        logger.info("Found %d ArXiv paper(s) on deeplearn.org for '%s'.", len(papers), keyword)
        return papers

    def fetch_all_topics(self, keywords: list[str] | None = None) -> list[DeepLearnPaper]:
        """Fetch and deduplicate papers across all configured deeplearn.org keywords."""
        topics = keywords or self.settings.deeplearn_keywords
        all_papers: list[DeepLearnPaper] = []
        seen_base_ids: set[str] = set()

        for topic in topics:
            try:
                topic_papers = self.fetch_topic(topic)
            except DeepLearnFetchError as exc:
                logger.warning("%s", exc)
                continue

            for paper in topic_papers:
                base_id = re.sub(r"v\d+$", "", paper.arxiv_id)
                if base_id in seen_base_ids:
                    continue
                seen_base_ids.add(base_id)
                all_papers.append(paper)

        logger.info(
            "Fetched %d unique paper(s) total across %d deeplearn.org topic(s).",
            len(all_papers),
            len(topics),
        )
        return all_papers
