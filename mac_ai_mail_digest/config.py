"""Application configuration and logging setup for mac_ai_mail_digest."""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from defaults, .env, or env vars."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Local LLM (Ollama) ---
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL of the local Ollama server.",
    )
    ollama_timeout_seconds: float = Field(
        default=180.0,
        ge=10.0,
        description="HTTP timeout for Ollama inference requests.",
    )
    ollama_num_ctx: int = Field(
        default=8192,
        ge=2048,
        le=65536,
        description="Context window size (`num_ctx`) passed to Ollama to keep RAM usage predictable.",
    )
    ollama_num_predict: int = Field(
        default=3072,
        ge=512,
        le=8192,
        description="Max output tokens (`num_predict`) for detailed Stage 2 paper walkthroughs.",
    )
    triage_model: str = Field(
        default="qwen2.5:3b",
        description="Fast local model for email triage and link selection.",
    )
    deep_read_model: str = Field(
        default="qwen2.5:3b",
        description="Local model for deep technical reading & Vietnamese synthesis.",
    )

    # --- macOS Mail.app Scanning ---
    lookback_hours: int = Field(
        default=24,
        ge=1,
        le=720,
        description="Number of past hours to scan emails from Mail.app.",
    )
    only_unread: bool = Field(
        default=False,
        description="If True, only fetch unread messages within the lookback window.",
    )
    mail_sync_wait_seconds: int = Field(
        default=5,
        ge=0,
        le=60,
        description="Seconds to wait after triggering Mail.app 'check for new mail'.",
    )
    mail_account_filter: str | None = Field(
        default=None,
        description="Optional Mail.app account name filter (None scans all inboxes).",
    )
    auto_trash_promos: bool = Field(
        default=False,
        description=(
            "If True, move confirmed promotional/advertising emails to Mail.app Trash. "
            "Disabled by default for safety; protected personal/financial/security emails are never trashed."
        ),
    )
    auto_trash_job_alerts: bool = Field(
        default=False,
        description="If True (along with auto_trash_promos), also move automated job-alert emails to Trash.",
    )

    # --- Topic Filtering & Reading Limits ---
    priority_topics: list[str] = Field(
        default_factory=lambda: [
            "AI",
            "LLM",
            "Large Language Models",
            "AI Agents",
            "Computer Vision",
            "Robotics",
            "Embodied AI",
            "SLAM",
            "Visual Odometry",
            "3D Reconstruction",
            "Graph Neural Networks",
            "Graph Learning",
            "ArXiv",
            "Multimodal",
            "Machine Learning",
        ],
        description="Priority research & technology topics used during LLM triage.",
    )
    min_relevance_score: int = Field(
        default=6,
        ge=1,
        le=10,
        validation_alias=AliasChoices("min_relevance_score", "min_importance_score"),
        description="Minimum Stage 1 triage relevance_score (1-10) required to scrape & analyze links.",
    )
    max_articles_per_email: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of links selected per email for deep reading.",
    )
    max_article_chars: int = Field(
        default=24_000,
        ge=2_000,
        description="Maximum characters of article text passed to the deep-read LLM.",
    )

    # --- HTTP Scraper ---
    http_timeout_seconds: float = Field(
        default=25.0,
        ge=5.0,
        description="Timeout for resolving redirects and downloading articles/PDFs.",
    )
    http_user_agent: str = Field(
        default=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        description="User-Agent header sent by the article scraper.",
    )
    max_pdf_pages: int = Field(
        default=15,
        ge=1,
        le=100,
        description="Maximum number of pages extracted from ArXiv/PDF documents.",
    )

    # --- Obsidian Vault Integration ---
    obsidian_vault_path: Path | None = Field(
        default=None,
        description="Absolute path to the user's Obsidian Vault root directory (None disables sync).",
    )
    obsidian_subfolder: str = Field(
        default="AI_Digest",
        description="Subfolder inside the Obsidian Vault where Hub, Realms, Papers, Concepts, and Daily live.",
    )
    obsidian_realms: list[str] = Field(
        default_factory=lambda: [
            "AI News",
            "LLM & Agents",
            "Computer Vision",
            "Robotics & Embodied AI",
            "Graph & ML Theory",
            "SLAM",
        ],
        description="Canonical topic Realms (MOCs) used to cluster papers in Obsidian Graph View.",
    )
    ai_news_realm_name: str = Field(
        default="AI News",
        description="Ephemeral daily Realm that resets/overwrites every new day.",
    )
    ai_news_sources: list[str] = Field(
        default_factory=lambda: [
            "latent space",
            "latent.space",
            "latentspace",
            "[ainews]",
            "smol.ai",
            "ai fire",
            "aifire",
            "aifire.co",
        ],
        description="Priority AI news senders/domains automatically routed to the ephemeral AI News Realm.",
    )
    obsidian_create_concept_notes: bool = Field(
        default=True,
        description="If True, create lightweight concept stub notes in Concepts/ for cross-realm graph edges.",
    )

    # --- DeepLearn.org ArXiv Monitor ---
    deeplearn_enabled: bool = Field(
        default=True,
        description="If True, also fetch fresh ArXiv papers from https://deeplearn.org.",
    )
    deeplearn_keywords: list[str] = Field(
        default_factory=lambda: ["SLAM", "robotics", "Autonomous Vehicle"],
        description="Topic keywords queried on https://deeplearn.org/fetch.",
    )
    deeplearn_date_range: str = Field(
        default="1-week",
        description="Date window cookie for deeplearn.org ('1-week', '2-week', or '1-month').",
    )
    deeplearn_max_papers_per_topic: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Maximum new papers to deep-read per deeplearn.org topic in a single run.",
    )

    # --- Storage & Logging ---
    output_dir: Path = Field(
        default=Path("output/digests"),
        description="Directory where daily Markdown digest files are written.",
    )
    sqlite_db_path: Path = Field(
        default=Path("output/digest.db"),
        description="Path to the SQLite database storing digest history.",
    )
    log_level: str = Field(
        default="INFO",
        description="Root logging level (DEBUG, INFO, WARNING, ERROR).",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()


def setup_logging(level: str | None = None) -> None:
    """Configure structured console logging for the application."""
    resolved_level = (level or get_settings().log_level).upper()
    logging.basicConfig(
        level=getattr(logging, resolved_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    # Silence overly verbose third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("trafilatura").setLevel(logging.WARNING)
