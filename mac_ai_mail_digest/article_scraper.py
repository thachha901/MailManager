"""Article scraper with redirect resolution, Trafilatura Markdown extraction, and ArXiv/PDF fallback."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
import pymupdf
import trafilatura
from pydantic import BaseModel, Field

from mac_ai_mail_digest.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Matches modern (e.g. 2405.12345v2) and legacy (e.g. cs/0102003) ArXiv URLs.
_ARXIV_ID_PATTERN = re.compile(
    r"arxiv\.org/(?:abs|pdf|html)/(?P<id>(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)",
    re.IGNORECASE,
)

# Common marketing/tracking query parameters removed after redirect resolution.
_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "utm_id",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_src",
        "source",
    }
)


class ArticleScrapeError(RuntimeError):
    """Raised when an article cannot be fetched or extracted."""


class ScrapedArticle(BaseModel):
    """Cleaned article or scientific paper ready for Local LLM deep reading."""

    original_url: str
    final_url: str
    pdf_url: str | None = Field(default=None, description="Direct PDF link when available (ArXiv / Open Access).")
    title: str
    content_markdown: str
    source_type: Literal["web", "arxiv_pdf", "arxiv_abstract", "openalex_abstract", "pdf"] = "web"
    word_count: int = Field(default=0, ge=0)
    scraped_at: datetime = Field(default_factory=datetime.now)


def _title_similarity(title_a: str, title_b: str) -> float:
    """Compute simple token Jaccard similarity between two paper titles."""
    tokens_a = set(re.findall(r"[a-z0-9]+", title_a.lower()))
    tokens_b = set(re.findall(r"[a-z0-9]+", title_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def normalize_url(url: str) -> str:
    """Strip common tracking query parameters while keeping functional URL parameters."""
    parsed = urlparse(url)
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_QUERY_PARAMS
    ]
    cleaned_query = urlencode(filtered_params, doseq=True)
    return urlunparse(parsed._replace(query=cleaned_query, fragment=""))


def extract_arxiv_id(url: str) -> str | None:
    """Extract canonical ArXiv paper ID from an ArXiv URL, or None if not an ArXiv link."""
    match = _ARXIV_ID_PATTERN.search(url)
    if not match:
        return None
    arxiv_id = match.group("id")
    return arxiv_id.removesuffix(".pdf")


class ArticleScraper:
    """Resolves newsletter redirects and extracts full-text Markdown from web articles & ArXiv papers."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(self.settings.http_timeout_seconds),
            headers={
                "User-Agent": self.settings.http_user_agent,
                "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> ArticleScraper:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _extract_pdf_bytes(self, pdf_bytes: bytes, max_pages: int | None = None) -> str:
        """Extract plain/markdown-friendly text from PDF bytes using PyMuPDF (`fitz`)."""
        page_limit = max_pages or self.settings.max_pdf_pages
        text_blocks: list[str] = []

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            total_pages = len(doc)
            pages_to_read = min(total_pages, page_limit)
            logger.debug("Extracting text from %d/%d PDF page(s)...", pages_to_read, total_pages)

            for idx in range(pages_to_read):
                page_text = doc[idx].get_text("text").strip()
                if page_text:
                    text_blocks.append(f"## Page {idx + 1}\n\n{page_text}")

            if total_pages > pages_to_read:
                text_blocks.append(
                    f"\n*[Truncated: extracted first {pages_to_read} of {total_pages} pages]*"
                )

        return "\n\n".join(text_blocks).strip()

    def _fetch_arxiv_metadata(self, arxiv_id: str) -> tuple[str, list[str], str]:
        """Fetch (title, authors, abstract) from the official ArXiv Atom API."""
        api_url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
        response = self._client.get(api_url)
        response.raise_for_status()

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(response.text)
        entry = root.find("atom:entry", ns)
        if entry is None:
            raise ArticleScrapeError(f"No ArXiv Atom entry found for ID {arxiv_id}.")

        title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
        abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=ns) or "").split())
        authors = [
            " ".join((author.findtext("atom:name", default="", namespaces=ns) or "").split())
            for author in entry.findall("atom:author", ns)
        ]
        return title or f"ArXiv:{arxiv_id}", [a for a in authors if a], abstract

    def _scrape_arxiv(
        self,
        original_url: str,
        final_url: str,
        arxiv_id: str,
        fallback_title: str | None = None,
    ) -> ScrapedArticle:
        """Scrape an ArXiv paper: try full PDF via PyMuPDF, fallback cleanly to Atom abstract."""
        logger.info("Detected ArXiv paper %s — fetching metadata & PDF...", arxiv_id)

        title = (fallback_title or "").strip() or f"ArXiv Paper {arxiv_id}"
        authors: list[str] = []
        abstract = ""
        try:
            api_title, authors, abstract = self._fetch_arxiv_metadata(arxiv_id)
            if api_title and not api_title.startswith("ArXiv:"):
                title = api_title
        except Exception as exc:
            logger.warning("ArXiv Atom metadata fetch failed for %s: %s", arxiv_id, exc)

        header_lines = [f"# {title}"]
        if authors:
            author_preview = ", ".join(authors[:8]) + (" et al." if len(authors) > 8 else "")
            header_lines.append(f"**Authors:** {author_preview}")
        if abstract:
            header_lines.append(f"\n## Abstract\n\n{abstract}")
        header_md = "\n\n".join(header_lines)

        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        try:
            pdf_resp = self._client.get(pdf_url)
            pdf_resp.raise_for_status()
            pdf_text = self._extract_pdf_bytes(pdf_resp.content)
            if pdf_text:
                full_md = f"{header_md}\n\n---\n\n{pdf_text}"
                return ScrapedArticle(
                    original_url=original_url,
                    final_url=f"https://arxiv.org/abs/{arxiv_id}",
                    pdf_url=pdf_url,
                    title=title,
                    content_markdown=full_md,
                    source_type="arxiv_pdf",
                    word_count=len(full_md.split()),
                )
        except Exception as exc:
            logger.warning(
                "PDF extraction failed for ArXiv %s (%s). Falling back to abstract.",
                arxiv_id,
                exc,
            )

        if not abstract:
            raise ArticleScrapeError(
                f"Both PDF and abstract retrieval failed for ArXiv paper {arxiv_id}."
            )

        return ScrapedArticle(
            original_url=original_url,
            final_url=f"https://arxiv.org/abs/{arxiv_id}",
            pdf_url=pdf_url,
            title=title,
            content_markdown=header_md,
            source_type="arxiv_abstract",
            word_count=len(header_md.split()),
        )

    def _fallback_academic_lookup(
        self,
        original_url: str,
        fallback_title: str,
        block_reason: str,
    ) -> ScrapedArticle | None:
        """Fallback for 403/paywalled publishers via legal public APIs (ArXiv title search -> OpenAlex)."""
        clean_title = " ".join(fallback_title.split()).strip()
        if len(clean_title) < 12:
            return None

        # 1. Try finding a matching public ArXiv preprint by title
        try:
            arxiv_resp = self._client.get(
                "https://export.arxiv.org/api/query",
                params={"search_query": f'ti:"{clean_title}"', "max_results": 3},
            )
            if arxiv_resp.status_code == 200:
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                root = ET.fromstring(arxiv_resp.text)
                for entry in root.findall("atom:entry", ns):
                    cand_title = " ".join(
                        (entry.findtext("atom:title", default="", namespaces=ns) or "").split()
                    )
                    cand_id_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
                    if _title_similarity(clean_title, cand_title) >= 0.72:
                        arxiv_id = extract_arxiv_id(cand_id_url)
                        if arxiv_id:
                            logger.info(
                                "Found matching public ArXiv preprint %s for paywalled paper '%s'.",
                                arxiv_id,
                                clean_title,
                            )
                            return self._scrape_arxiv(
                                original_url=original_url,
                                final_url=f"https://arxiv.org/abs/{arxiv_id}",
                                arxiv_id=arxiv_id,
                            )
        except Exception as exc:
            logger.debug("ArXiv title fallback failed for '%s': %s", clean_title, exc)

        # 2. Fallback to OpenAlex public API (metadata + official abstract)
        try:
            oa_resp = self._client.get(
                "https://api.openalex.org/works",
                params={"search": clean_title, "per-page": 3},
            )
            if oa_resp.status_code != 200:
                return None
            results = oa_resp.json().get("results") or []
            for work in results:
                cand_title = (work.get("title") or "").strip()
                if _title_similarity(clean_title, cand_title) < 0.72:
                    continue
                inv = work.get("abstract_inverted_index")
                if not inv:
                    continue
                words = {pos: word for word, positions in inv.items() for pos in positions}
                abstract = " ".join(words[i] for i in sorted(words)).strip()
                if not abstract:
                    continue

                authors = [
                    a["author"]["display_name"]
                    for a in (work.get("authorships") or [])[:8]
                    if (a.get("author") or {}).get("display_name")
                ]
                venue = ((work.get("primary_location") or {}).get("source") or {}).get(
                    "display_name", "Unknown Venue"
                )
                year = work.get("publication_year") or ""
                doi = work.get("doi") or ""
                canonical_url = doi or normalize_url(original_url)
                best_oa = work.get("best_oa_location") or {}
                oa_pdf_url = best_oa.get("pdf_url") or None

                md_parts = [f"# {cand_title}"]
                if authors:
                    md_parts.append(f"**Authors:** {', '.join(authors)}")
                if venue or year:
                    md_parts.append(f"**Venue:** {venue} ({year})".strip())
                if doi:
                    md_parts.append(f"**DOI:** {doi}")
                md_parts.append(
                    f"> Source Note: Publisher blocked direct HTML scraping ({block_reason}); "
                    f"the content below is official metadata and the full public Abstract from OpenAlex API."
                )
                md_parts.append(f"## Abstract\n\n{abstract}")
                content_md = "\n\n".join(md_parts)

                logger.info(
                    "Retrieved official OpenAlex abstract (%d chars) for '%s'.",
                    len(abstract),
                    cand_title,
                )
                return ScrapedArticle(
                    original_url=original_url,
                    final_url=canonical_url,
                    pdf_url=oa_pdf_url,
                    title=cand_title,
                    content_markdown=content_md,
                    source_type="openalex_abstract",
                    word_count=len(content_md.split()),
                )
        except Exception as exc:
            logger.debug("OpenAlex fallback failed for '%s': %s", clean_title, exc)

        return None

    def scrape(self, url: str, fallback_title: str | None = None) -> ScrapedArticle:
        """Resolve redirects and extract full article/paper content into Markdown."""
        logger.info("Scraping URL: %s", url)

        # Fast path if the URL is already a direct ArXiv link (avoid unnecessary HTML download).
        direct_arxiv_id = extract_arxiv_id(url)
        if direct_arxiv_id:
            return self._scrape_arxiv(
                original_url=url,
                final_url=normalize_url(url),
                arxiv_id=direct_arxiv_id,
                fallback_title=fallback_title,
            )

        try:
            response = self._client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            if fallback_title:
                logger.warning(
                    "Direct scrape failed for '%s' (%s). Trying ArXiv/OpenAlex fallback...",
                    url,
                    exc,
                )
                fallback_article = self._fallback_academic_lookup(
                    original_url=url,
                    fallback_title=fallback_title,
                    block_reason=str(exc),
                )
                if fallback_article:
                    return fallback_article
            raise ArticleScrapeError(f"HTTP error fetching '{url}': {exc}") from exc

        final_url = normalize_url(str(response.url))
        content_type = response.headers.get("content-type", "").lower()

        # Re-check ArXiv after redirect resolution (newsletters wrap arxiv.org in tracking redirects).
        resolved_arxiv_id = extract_arxiv_id(final_url)
        if resolved_arxiv_id:
            return self._scrape_arxiv(
                original_url=url,
                final_url=final_url,
                arxiv_id=resolved_arxiv_id,
                fallback_title=fallback_title,
            )

        # Handle generic direct PDF links.
        if "application/pdf" in content_type or urlparse(final_url).path.lower().endswith(".pdf"):
            pdf_text = self._extract_pdf_bytes(response.content)
            if not pdf_text:
                raise ArticleScrapeError(f"Extracted empty text from PDF at '{final_url}'.")
            fallback_title_pdf = urlparse(final_url).path.rsplit("/", 1)[-1] or "PDF Document"
            return ScrapedArticle(
                original_url=url,
                final_url=final_url,
                pdf_url=final_url,
                title=fallback_title_pdf,
                content_markdown=pdf_text,
                source_type="pdf",
                word_count=len(pdf_text.split()),
            )

        html_text = response.text
        extracted_md = trafilatura.extract(
            html_text,
            url=final_url,
            output_format="markdown",
            include_tables=True,
            include_links=False,
            include_comments=False,
            deduplicate=True,
        )

        if not extracted_md or len(extracted_md.strip()) < 120:
            if fallback_title:
                fallback_article = self._fallback_academic_lookup(
                    original_url=url,
                    fallback_title=fallback_title,
                    block_reason="paywall or JS-rendered page",
                )
                if fallback_article:
                    return fallback_article
            raise ArticleScrapeError(
                f"Trafilatura could not extract meaningful content from '{final_url}'."
            )

        metadata = trafilatura.extract_metadata(html_text, default_url=final_url)
        title = (metadata.title if metadata and metadata.title else "").strip()
        if not title:
            title = urlparse(final_url).netloc

        cleaned_md = extracted_md.strip()
        return ScrapedArticle(
            original_url=url,
            final_url=final_url,
            title=title,
            content_markdown=cleaned_md,
            source_type="web",
            word_count=len(cleaned_md.split()),
        )
