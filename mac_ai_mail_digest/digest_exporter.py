"""Daily Markdown report exporter and SQLite persistence layer for AI digests."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from mac_ai_mail_digest.article_scraper import ScrapedArticle
from mac_ai_mail_digest.config import Settings, get_settings
from mac_ai_mail_digest.llm_pipeline import ArticleAnalysis

logger = logging.getLogger(__name__)


class DigestEntry(BaseModel):
    """Complete processed record combining Stage 1 triage, scraped article, and Stage 2 Markdown."""

    email_id: str
    email_subject: str
    email_sender: str
    email_category: str = Field(default="AI_RESEARCH")
    email_brief_summary: str = Field(default="")
    priority_reason: str = Field(default="")
    relevance_score: int = Field(..., ge=1, le=10)
    article: ScrapedArticle
    analysis: ArticleAnalysis


class DigestDatabase:
    """SQLite storage for deduplication and searchable history of AI digests."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS processed_emails (
                    email_id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    is_relevant INTEGER NOT NULL,
                    relevance_score INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    email_brief_summary TEXT NOT NULL,
                    processed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS article_digests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    digest_date TEXT NOT NULL,
                    email_id TEXT NOT NULL,
                    email_subject TEXT NOT NULL,
                    email_category TEXT NOT NULL,
                    priority_reason TEXT NOT NULL,
                    final_url TEXT NOT NULL UNIQUE,
                    source_type TEXT NOT NULL,
                    original_title TEXT NOT NULL,
                    title_vi TEXT NOT NULL,
                    relevance_score INTEGER NOT NULL,
                    tldr_vi TEXT NOT NULL,
                    markdown_report TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_article_digests_date
                    ON article_digests(digest_date);
                CREATE INDEX IF NOT EXISTS idx_article_digests_category
                    ON article_digests(email_category);
                """
            )

    def is_email_processed(self, email_id: str) -> bool:
        """Return True if an email ID has already been triaged in a previous run."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM processed_emails WHERE email_id = ?",
                (email_id,),
            ).fetchone()
            return row is not None

    def is_url_processed(self, final_url: str) -> bool:
        """Return True if a normalized article URL has already been analyzed and stored."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM article_digests WHERE final_url = ?",
                (final_url,),
            ).fetchone()
            return row is not None

    def record_processed_email(
        self,
        email_id: str,
        subject: str,
        sender: str,
        is_relevant: bool,
        relevance_score: int,
        category: str = "OTHER",
        email_brief_summary: str = "",
    ) -> None:
        """Record an email triage result so future runs skip re-processing it."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO processed_emails (
                    email_id, subject, sender, is_relevant, relevance_score,
                    category, email_brief_summary, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    email_id,
                    subject,
                    sender,
                    int(is_relevant),
                    relevance_score,
                    category,
                    email_brief_summary,
                    datetime.now().isoformat(),
                ),
            )

    def save_digest_entry(self, entry: DigestEntry, digest_date: date | None = None) -> None:
        """Persist a single analyzed article into SQLite (idempotent on `final_url`)."""
        run_date = (digest_date or date.today()).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO article_digests (
                    digest_date, email_id, email_subject, email_category, priority_reason,
                    final_url, source_type, original_title, title_vi,
                    relevance_score, tldr_vi, markdown_report, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_date,
                    entry.email_id,
                    entry.email_subject,
                    entry.email_category,
                    entry.priority_reason,
                    entry.article.final_url,
                    entry.article.source_type,
                    entry.article.title,
                    entry.analysis.title_vi,
                    entry.relevance_score,
                    entry.analysis.tldr_vi,
                    entry.analysis.markdown_report,
                    datetime.now().isoformat(),
                ),
            )

    def search_digests(self, keyword: str, limit: int = 10) -> list[dict[str, str | int]]:
        """Full-text LIKE search across stored Vietnamese titles, TL;DRs, and Markdown reports."""
        pattern = f"%{keyword}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT digest_date, title_vi, email_category, relevance_score, final_url, tldr_vi
                FROM article_digests
                WHERE title_vi LIKE ? OR original_title LIKE ? OR tldr_vi LIKE ? OR markdown_report LIKE ?
                ORDER BY digest_date DESC, relevance_score DESC
                LIMIT ?
                """,
                (pattern, pattern, pattern, pattern, limit),
            ).fetchall()
            return [dict(row) for row in rows]


class DigestExporter:
    """Exports daily AI digest entries to formatted Markdown reports and SQLite."""

    def __init__(
        self,
        settings: Settings | None = None,
        database: DigestDatabase | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.database = database or DigestDatabase(self.settings.sqlite_db_path)

    def export_markdown(
        self,
        entries: list[DigestEntry],
        digest_date: date | None = None,
    ) -> Path:
        """Render all daily entries into `daily_ai_digest_YYYY_MM_DD.md`."""
        run_date = digest_date or date.today()
        self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"daily_ai_digest_{run_date.strftime('%Y_%m_%d')}.md"
        output_path = self.settings.output_dir / filename

        sorted_entries = sorted(entries, key=lambda e: e.relevance_score, reverse=True)
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines: list[str] = [
            f"# AI & Research Daily Digest — {run_date.isoformat()}",
            "",
            f"- **Generated at:** `{generated_at}`",
            f"- **Total articles analyzed:** `{len(sorted_entries)}`",
            f"- **Local LLM:** `{self.settings.triage_model}` (Stage 1) · `{self.settings.deep_read_model}` (Stage 2)",
            "",
        ]

        if not sorted_entries:
            lines.extend(
                [
                    "> No new high-signal AI papers or news items exceeded the threshold today.",
                    "",
                ]
            )
            output_path.write_text("\n".join(lines), encoding="utf-8")
            logger.info("Wrote empty daily digest to %s", output_path)
            return output_path

        # Executive Summary Table
        lines.extend(
            [
                "## Quick Index",
                "",
                "| # | Score | Category | Source | Title | Direct Link |",
                "| :-: | :-: | :-: | :-: | :--- | :--- |",
            ]
        )
        for idx, entry in enumerate(sorted_entries, start=1):
            safe_title = (
                entry.analysis.title.replace("|", "\\|")
                .replace("[", "\\[")
                .replace("]", "\\]")
            )
            link_cell = f"[Open Paper]({entry.article.final_url})"
            if entry.article.pdf_url and entry.article.pdf_url != entry.article.final_url:
                link_cell += f" · [PDF]({entry.article.pdf_url})"
            lines.append(
                f"| {idx} | **{entry.relevance_score}/10** | `{entry.email_category}` "
                f"| `{entry.article.source_type}` | [{safe_title}](#paper-{idx}) "
                f"| {link_cell} |"
            )

        lines.extend(["", "---", ""])

        # Stage 2 Condensed Mini-Paper Sections
        for idx, entry in enumerate(sorted_entries, start=1):
            direct_links = f"[Open Paper]({entry.article.final_url})"
            if entry.article.pdf_url and entry.article.pdf_url != entry.article.final_url:
                direct_links += f" · [Direct PDF]({entry.article.pdf_url})"
            meta_lines = [
                f'<a id="paper-{idx}"></a>',
                f"> **Direct Links:** {direct_links}  ",
                f"> **Source Email:** {entry.email_subject} (`{entry.email_sender}`) · "
                f"**Category:** `{entry.email_category}` · **Score:** `{entry.relevance_score}/10` · "
                f"**Retrieved via:** `{entry.article.source_type}`",
            ]
            if entry.priority_reason:
                meta_lines.append(f"> **Why It Matters:** {entry.priority_reason}")

            lines.extend(
                [
                    *meta_lines,
                    "",
                    entry.analysis.markdown_report.strip(),
                    "",
                    "---",
                    "",
                ]
            )

        output_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Exported Markdown digest (%d articles) to %s", len(sorted_entries), output_path)
        return output_path

    def export_all(
        self,
        entries: list[DigestEntry],
        digest_date: date | None = None,
        save_to_db: bool = True,
    ) -> Path:
        """Persist entries to SQLite (optional) and write the daily Markdown digest."""
        if save_to_db:
            for entry in entries:
                self.database.save_digest_entry(entry, digest_date=digest_date)
        return self.export_markdown(entries, digest_date=digest_date)
