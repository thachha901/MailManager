"""Entrypoint orchestrating the end-to-end mac_ai_mail_digest pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

from mac_ai_mail_digest.article_scraper import (
    ArticleScrapeError,
    ArticleScraper,
    ScrapedArticle,
    normalize_url,
)
from mac_ai_mail_digest.config import Settings, get_settings, setup_logging
from mac_ai_mail_digest.deeplearn_fetcher import DeepLearnFetcher, DeepLearnPaper
from mac_ai_mail_digest.digest_exporter import DigestDatabase, DigestEntry, DigestExporter
from mac_ai_mail_digest.llm_pipeline import (
    ArticleAnalysis,
    LLMPipelineError,
    LocalLLMPipeline,
    TargetArticle,
    TriageResult,
    parse_stage2_markdown,
)
from mac_ai_mail_digest.mail_fetcher import (
    EmailItem,
    MacMailFetcher,
    MailFetchError,
    classify_email_prefilter,
    extract_clean_links,
    is_safe_to_trash,
)
from mac_ai_mail_digest.obsidian_exporter import ObsidianExporter

logger = logging.getLogger("mac_ai_mail_digest.main")


def build_mock_emails() -> list[EmailItem]:
    """Create realistic mock emails (AI newsletter + irrelevant promo) for dry-run testing."""
    now = datetime.now()

    ai_newsletter_html = """
    <html>
      <body>
        <h1>The Batch & ArXiv Daily — AI Research Highlights</h1>
        <p>Top picks in LLMs and Embodied AI today:</p>
        <ul>
          <li>
            <a href="https://arxiv.org/abs/1706.03762">
              Attention Is All You Need (Transformer Architecture Paper)
            </a>
            — Foundational sequence transduction model based solely on attention mechanisms.
          </li>
          <li>
            <a href="https://lilianweng.github.io/posts/2023-06-23-agent/">
              LLM Powered Autonomous Agents — Lil'Log
            </a>
            — Deep dive into planning, memory, and tool-use architectures for LLM agents.
          </li>
        </ul>
        <footer>
          <a href="https://newsletter.example.com/unsubscribe?id=123">Unsubscribe</a> |
          <a href="https://newsletter.example.com/manage-preferences">Manage preferences</a> |
          <a href="https://x.com/example_ai">Follow us</a> |
          <a href="mailto:hello@example.com">Contact</a>
        </footer>
      </body>
    </html>
    """
    ai_newsletter_plain = (
        "Top picks in LLMs and Embodied AI today:\n"
        "1. Attention Is All You Need — https://arxiv.org/abs/1706.03762\n"
        "2. LLM Powered Autonomous Agents — https://lilianweng.github.io/posts/2023-06-23-agent/\n"
    )

    promo_html = """
    <html>
      <body>
        <h2>Flash Sale: 50% Off Ergonomic Chairs!</h2>
        <p>Upgrade your home office today. <a href="https://shop.example.com/chairs">Shop Now</a></p>
        <a href="https://shop.example.com/unsubscribe">Unsubscribe</a>
      </body>
    </html>
    """

    ai_links = extract_clean_links(ai_newsletter_html, ai_newsletter_plain)
    promo_links = extract_clean_links(promo_html)

    return [
        EmailItem(
            id="mock-email-001",
            subject="[AI Research Digest] Transformer Foundations & LLM Autonomous Agents",
            sender="digest@ai-research-weekly.example",
            date_received=now - timedelta(hours=2),
            plain_content=ai_newsletter_plain,
            html_source=ai_newsletter_html,
            extracted_urls=[link.url for link in ai_links],
            extracted_anchor_links=ai_links,
        ),
        EmailItem(
            id="mock-email-002",
            subject="Weekend Flash Sale: 50% off office furniture",
            sender="deals@shop.example.com",
            date_received=now - timedelta(hours=5),
            plain_content="Flash Sale: 50% off ergonomic chairs!",
            html_source=promo_html,
            extracted_urls=[link.url for link in promo_links],
            extracted_anchor_links=promo_links,
        ),
    ]


def _mock_triage(email: EmailItem) -> TriageResult:
    """Offline deterministic triage used only when `--mock-llm` is enabled."""
    if "AI Research" in email.subject:
        return TriageResult(
            is_relevant=True,
            relevance_score=9,
            category="AI_RESEARCH",
            email_brief_summary="Bản tin tổng hợp bài báo nền tảng về Transformer và kiến trúc LLM Autonomous Agents.",
            target_articles=[
                TargetArticle(
                    headline=(
                        "Attention Is All You Need"
                        if "arxiv.org" in u
                        else "LLM Powered Autonomous Agents"
                    ),
                    url=u,
                    short_context_from_email=(
                        "Bài báo gốc đề xuất kiến trúc Transformer dựa hoàn toàn vào cơ chế attention."
                        if "arxiv.org" in u
                        else "Bài phân tích chuyên sâu về lập kế hoạch, bộ nhớ và sử dụng công cụ cho LLM Agents."
                    ),
                    priority_reason="Tài liệu nền tảng có giá trị kỹ thuật cao trong nghiên cứu LLM và Agent.",
                )
                for u in email.extracted_urls[:2]
            ],
        )
    return TriageResult(
        is_relevant=False,
        relevance_score=1,
        category="OTHER",
        email_brief_summary="Email quảng cáo giảm giá nội thất văn phòng, không liên quan đến AI/công nghệ.",
        target_articles=[],
    )


def _mock_scrape(url: str) -> ScrapedArticle:
    """Offline mock scraper used only when `--mock-llm` is enabled."""
    is_arxiv = "arxiv.org" in url
    return ScrapedArticle(
        original_url=url,
        final_url=normalize_url(url),
        title="Attention Is All You Need" if is_arxiv else "LLM Powered Autonomous Agents",
        content_markdown=(
            "# Mock Article Content\n\n"
            "This is simulated Markdown content generated in `--dry-run --mock-llm` mode "
            "to validate the end-to-end pipeline skeleton without network or Ollama calls."
        ),
        source_type="arxiv_pdf" if is_arxiv else "web",
        word_count=26,
    )


def _mock_analyze(article: ScrapedArticle) -> ArticleAnalysis:
    """Offline mock Stage 2 English mini-paper analysis used only when `--mock-llm` is enabled."""
    mock_md = f"""\
## 📌 [Dry-Run] {article.title}
- **Original Paper / Link:** [Open Source Paper]({article.final_url})
- **TL;DR:** Simulated condensed English mini-paper generated in `--dry-run --mock-llm` mode to verify the end-to-end Obsidian Hub -> Realm -> Subtopic -> Paper pipeline.
- **Coverage Note:** Mock dry-run content (no network or Ollama call).

### 1. Motivation & Problem Statement
- Prior recurrent architectures suffer from sequential bottlenecks and poor long-range credit assignment.
- This work targets fully parallelizable sequence modeling and modular autonomous reasoning.

### 2. Method & Architecture
- Uses stacked multi-head self-attention layers paired with residual connections and feed-forward sublayers.

### 3. Mathematical Formulation & Key Equations
$$\\text{{Attention}}(Q, K, V) = \\text{{softmax}}\\left(\\frac{{Q K^\\top}}{{\\sqrt{{d_k}}}}\\right) V$$

### 4. Experimental Setup & Main Results
- Dry-run mode placeholder; real runs extract exact benchmark numbers from the scraped paper.

### 5. Ablation Studies & Analysis
- Dry-run mode placeholder; real runs summarize component-wise ablations and limitations.

### 6. Practical Takeaways & Artifacts
- Ready for automated daily syncing into Obsidian with MathJax equation rendering."""

    return parse_stage2_markdown(
        markdown_text=mock_md,
        fallback_title=article.title,
        source_url=article.final_url,
    )


def _is_priority_ai_news_email(email_item: EmailItem, settings: Settings) -> bool:
    """Return True if an email comes from a priority AI News newsletter (Latent Space, [AINews], AI Fire)."""
    haystack = f"{email_item.sender} {email_item.subject}".lower()
    return any(src.lower() in haystack for src in settings.ai_news_sources if src.strip())


def run_pipeline(
    settings: Settings,
    *,
    dry_run: bool = False,
    mock_llm: bool = False,
    lookback_hours: int | None = None,
    only_unread: bool | None = None,
    no_sync: bool = False,
    limit_emails: int | None = None,
    inspect_only: bool = False,
    trash_promos: bool | None = None,
    sources: str = "all",
    deeplearn_max_per_topic: int | None = None,
) -> Path | None:
    """Execute Steps 1 -> 5 of the mac_ai_mail_digest pipeline (Mail.app + deeplearn.org)."""
    run_mail = sources in {"all", "mail"}
    run_deeplearn = (
        sources in {"all", "deeplearn"}
        and settings.deeplearn_enabled
        and not dry_run
    )
    should_trash_promos = (
        settings.auto_trash_promos if trash_promos is None else trash_promos
    )
    db_path = (
        settings.sqlite_db_path.with_name("digest_dry_run.db")
        if dry_run
        else settings.sqlite_db_path
    )
    database = DigestDatabase(db_path)
    exporter = DigestExporter(settings=settings, database=database)
    llm_pipeline = LocalLLMPipeline(settings=settings)

    if not mock_llm:
        llm_pipeline.health_check()

    fetcher: MacMailFetcher | None = None
    emails: list[EmailItem] = []

    # --- STEP 1A: Fetch Emails from Mail.app ---
    if run_mail:
        if dry_run:
            logger.info("[DRY-RUN] Using mock email dataset (skipping macOS Mail.app).")
            emails = build_mock_emails()
        else:
            fetcher = MacMailFetcher(settings=settings)
            emails = fetcher.fetch_recent_emails(
                lookback_hours=lookback_hours,
                only_unread=only_unread,
                trigger_sync=not no_sync,
                max_emails=limit_emails,
            )

        if limit_emails is not None and limit_emails > 0:
            logger.info("Limiting scan to the %d most recent email(s).", limit_emails)
            emails = emails[:limit_emails]

    # --- STEP 1B: Fetch Fresh ArXiv Papers from https://deeplearn.org ---
    deeplearn_papers: list[DeepLearnPaper] = []
    if run_deeplearn:
        per_topic_cap = (
            deeplearn_max_per_topic
            if deeplearn_max_per_topic is not None
            else settings.deeplearn_max_papers_per_topic
        )
        with DeepLearnFetcher(settings=settings) as dl_fetcher:
            raw_dl_papers = dl_fetcher.fetch_all_topics()

        topic_counts: dict[str, int] = {}
        for paper in raw_dl_papers:
            if not inspect_only and database.is_url_processed(paper.arxiv_url):
                logger.debug("Skipping already-digested deeplearn.org paper: %s", paper.arxiv_url)
                continue
            current = topic_counts.get(paper.topic, 0)
            if current >= per_topic_cap:
                continue
            topic_counts[paper.topic] = current + 1
            deeplearn_papers.append(paper)

        logger.info(
            "Selected %d new deeplearn.org paper(s) across topics %s (cap=%d/topic).",
            len(deeplearn_papers),
            dict(topic_counts),
            per_topic_cap,
        )

    if not emails and not deeplearn_papers:
        logger.info("No new emails or deeplearn.org papers to process.")
        if inspect_only:
            return None
        return exporter.export_all([], save_to_db=not dry_run)

    digest_entries: list[DigestEntry] = []
    seen_urls_this_run: set[str] = set()

    # --- STEP 2 (Batch): Fast Rule Pre-Filter + Stage 1 Triage across ALL emails ---
    approved_jobs: list[tuple[EmailItem, TriageResult]] = []
    priority_self_contained_news: list[tuple[EmailItem, TriageResult]] = []
    trash_candidates: list[EmailItem] = []
    prefiltered_count = 0
    for email_item in emails:
        if not dry_run and not inspect_only and database.is_email_processed(email_item.id):
            logger.debug("Skipping already-processed email id=%s", email_item.id)
            continue

        is_priority_news = _is_priority_ai_news_email(email_item, settings)
        prefilter_kind, skip_reason = classify_email_prefilter(email_item)
        if prefilter_kind is not None and not is_priority_news:
            prefiltered_count += 1
            logger.info(
                "Pre-filtered out email '%s' [%s] (%s).",
                email_item.subject,
                prefilter_kind,
                skip_reason,
            )
            if should_trash_promos and is_safe_to_trash(
                email_item,
                prefilter_kind,
                include_job_alerts=settings.auto_trash_job_alerts,
            ):
                trash_candidates.append(email_item)
            if not inspect_only:
                database.record_processed_email(
                    email_id=email_item.id,
                    subject=email_item.subject,
                    sender=email_item.sender,
                    is_relevant=False,
                    relevance_score=1,
                    category="OTHER",
                    email_brief_summary=f"Auto-skipped ({prefilter_kind}): {skip_reason}",
                )
            continue

        try:
            triage = (
                _mock_triage(email_item)
                if mock_llm
                else llm_pipeline.triage_and_extract_links(email_item)
            )
        except LLMPipelineError as exc:
            logger.error("Skipping email id=%s due to triage error: %s", email_item.id, exc)
            continue

        # Never drop priority AI News newsletters (Latent Space / [AINews] / AI Fire) even if 3B triage missed links.
        if is_priority_news and (not triage.is_relevant or not triage.target_articles):
            logger.info(
                "Priority AI News source detected ('%s') — routing email body directly to '%s'.",
                email_item.subject,
                settings.ai_news_realm_name,
            )
            triage.is_relevant = True
            triage.relevance_score = max(triage.relevance_score, 9)
            triage.category = "TECH_NEWS"
            priority_self_contained_news.append((email_item, triage))
            continue

        if (
            not triage.is_relevant
            or triage.relevance_score < settings.min_relevance_score
            or not triage.target_articles
        ):
            logger.info(
                "Filtered out email '%s' (relevant=%s, score=%d, target_articles=%d).",
                email_item.subject,
                triage.is_relevant,
                triage.relevance_score,
                len(triage.target_articles),
            )
            if not inspect_only:
                database.record_processed_email(
                    email_id=email_item.id,
                    subject=email_item.subject,
                    sender=email_item.sender,
                    is_relevant=triage.is_relevant,
                    relevance_score=triage.relevance_score,
                    category=triage.category,
                    email_brief_summary=triage.email_brief_summary,
                )
            continue

        approved_jobs.append((email_item, triage))

    logger.info(
        "Stage 1 summary: %d fetched -> %d pre-filtered -> %d email(s) + %d direct AI News approved.",
        len(emails),
        prefiltered_count,
        len(approved_jobs),
        len(priority_self_contained_news),
    )

    if inspect_only:
        if trash_candidates:
            print(f"\n[WOULD TRASH] {len(trash_candidates)} promotional email(s):")
            for item in trash_candidates:
                print(f"  - ID={item.id} | {item.subject} ({item.sender})")
        for email_item, triage in priority_self_contained_news:
            print(f"\n[AI NEWS DIRECT] ({triage.relevance_score}/10) {email_item.subject}")
            print(f"  Summary: {triage.email_brief_summary}")
        for email_item, triage in approved_jobs:
            print(f"\n[APPROVED] ({triage.relevance_score}/10 | {triage.category}) {email_item.subject}")
            print(f"  Summary: {triage.email_brief_summary}")
            for target in triage.target_articles:
                print(f"  -> {target.headline} | {target.url}")
        if deeplearn_papers:
            print(f"\n[DEEPLEARN.ORG] {len(deeplearn_papers)} new ArXiv paper(s):")
            for paper in deeplearn_papers:
                print(f"  - [{paper.topic} | {paper.published_date}] {paper.title} -> {paper.arxiv_url}")
        return None

    # Move confirmed promotional emails to Mail.app Trash (only when enabled & not dry-run).
    if trash_candidates and not dry_run and fetcher is not None:
        for item in trash_candidates:
            logger.info("Moving promo email to Trash: ID=%s | '%s' (%s)", item.id, item.subject, item.sender)
        fetcher.trash_emails([item.id for item in trash_candidates])

    # Release Stage 1 model from RAM before loading the heavier Stage 2 model.
    if (
        (approved_jobs or priority_self_contained_news or deeplearn_papers)
        and not mock_llm
        and settings.triage_model != settings.deep_read_model
    ):
        llm_pipeline.unload_model(settings.triage_model)

    obsidian_exporter = (
        ObsidianExporter(settings=settings)
        if (settings.obsidian_vault_path is not None and not dry_run)
        else None
    )

    def _save_entry_incrementally(entry: DigestEntry) -> None:
        """Persist each completed article to SQLite and Obsidian immediately (crash-safe)."""
        digest_entries.append(entry)
        database.save_digest_entry(entry)
        if obsidian_exporter is not None:
            try:
                obsidian_exporter.sync_entries([entry])
            except Exception as exc:
                logger.error("Incremental Obsidian sync failed for '%s': %s", entry.article.title, exc)

    # --- STEP 3 & 4 (Batch): Scrape Selected URLs & Deep Read in English ---
    with ArticleScraper(settings=settings) as scraper:
        # 3A-Direct: Self-contained priority AI News digests (Latent Space / [AINews] / AI Fire)
        for email_item, triage in priority_self_contained_news:
            primary_url = (
                normalize_url(email_item.extracted_urls[0])
                if email_item.extracted_urls
                else f"https://news.smol.ai/issues/{email_item.id}"
            )
            if primary_url in seen_urls_this_run or (not dry_run and database.is_url_processed(primary_url)):
                continue
            seen_urls_this_run.add(primary_url)

            body_text = (email_item.plain_content or "").strip()
            if len(body_text) < 200:
                continue

            article = ScrapedArticle(
                original_url=primary_url,
                final_url=primary_url,
                title=email_item.subject,
                content_markdown=f"# {email_item.subject}\n\n**From:** {email_item.sender}\n\n{body_text}",
                source_type="web",
                word_count=len(body_text.split()),
            )
            try:
                analysis = (
                    _mock_analyze(article)
                    if mock_llm
                    else llm_pipeline.analyze_and_explain_article(
                        article_title=email_item.subject,
                        article_text=article.content_markdown,
                        source_url=primary_url,
                        short_context_from_email=triage.email_brief_summary,
                    )
                )
            except LLMPipelineError as exc:
                logger.error("Failed to analyze AI News email '%s': %s", email_item.subject, exc)
                continue

            _save_entry_incrementally(
                DigestEntry(
                    email_id=email_item.id,
                    email_subject=email_item.subject,
                    email_sender=email_item.sender,
                    email_category="TECH_NEWS",
                    email_brief_summary=triage.email_brief_summary,
                    priority_reason=f"Priority daily AI News briefing from {email_item.sender}.",
                    relevance_score=triage.relevance_score,
                    article=article,
                    analysis=analysis,
                )
            )
            database.record_processed_email(
                email_id=email_item.id,
                subject=email_item.subject,
                sender=email_item.sender,
                is_relevant=True,
                relevance_score=triage.relevance_score,
                category="TECH_NEWS",
                email_brief_summary=triage.email_brief_summary,
            )

        # 3A: Standard approved newsletter emails with extracted article/paper URLs
        for email_item, triage in approved_jobs:
            for target in triage.target_articles:
                normalized_candidate = normalize_url(target.url)
                if normalized_candidate in seen_urls_this_run:
                    logger.debug("Skipping duplicate URL in current run: %s", normalized_candidate)
                    continue
                if not dry_run and database.is_url_processed(normalized_candidate):
                    logger.debug("Skipping previously analyzed URL: %s", normalized_candidate)
                    continue

                try:
                    article = (
                        _mock_scrape(target.url)
                        if mock_llm
                        else scraper.scrape(target.url, fallback_title=target.headline)
                    )
                except ArticleScrapeError as exc:
                    logger.warning("Failed to scrape '%s': %s", target.url, exc)
                    continue

                if article.final_url in seen_urls_this_run or (
                    not dry_run and database.is_url_processed(article.final_url)
                ):
                    logger.debug("Skipping duplicate resolved URL: %s", article.final_url)
                    continue
                seen_urls_this_run.add(normalized_candidate)
                seen_urls_this_run.add(article.final_url)

                try:
                    analysis = (
                        _mock_analyze(article)
                        if mock_llm
                        else llm_pipeline.analyze_and_explain_article(
                            article_title=target.headline or article.title,
                            article_text=article.content_markdown,
                            source_url=article.final_url,
                            short_context_from_email=target.short_context_from_email,
                        )
                    )
                except LLMPipelineError as exc:
                    logger.error("Failed to analyze '%s': %s", article.final_url, exc)
                    continue

                _save_entry_incrementally(
                    DigestEntry(
                        email_id=email_item.id,
                        email_subject=email_item.subject,
                        email_sender=email_item.sender,
                        email_category=triage.category,
                        email_brief_summary=triage.email_brief_summary,
                        priority_reason=target.priority_reason,
                        relevance_score=triage.relevance_score,
                        article=article,
                        analysis=analysis,
                    )
                )

            # Record approved email as processed ONLY after its articles finish (crash-resumable).
            database.record_processed_email(
                email_id=email_item.id,
                subject=email_item.subject,
                sender=email_item.sender,
                is_relevant=triage.is_relevant,
                relevance_score=triage.relevance_score,
                category=triage.category,
                email_brief_summary=triage.email_brief_summary,
            )

        # 3B & 4B: Scrape Full ArXiv PDFs & Deep Read deeplearn.org Papers
        for paper in deeplearn_papers:
            normalized_arxiv = normalize_url(paper.arxiv_url)
            if normalized_arxiv in seen_urls_this_run or database.is_url_processed(normalized_arxiv):
                logger.debug("Skipping duplicate deeplearn.org paper: %s", normalized_arxiv)
                continue

            try:
                article = _mock_scrape(paper.arxiv_url) if mock_llm else scraper.scrape(
                    paper.arxiv_url,
                    fallback_title=paper.title,
                )
            except ArticleScrapeError as exc:
                logger.warning("Failed to scrape deeplearn.org paper '%s': %s", paper.title, exc)
                continue

            if article.final_url in seen_urls_this_run or database.is_url_processed(article.final_url):
                continue
            seen_urls_this_run.add(normalized_arxiv)
            seen_urls_this_run.add(article.final_url)

            email_ctx = (
                f"Featured on Deep Learning Monitor (deeplearn.org) under topic '{paper.topic}' "
                f"(published {paper.published_date}). Authors: {paper.authors}"
            )
            try:
                analysis = (
                    _mock_analyze(article)
                    if mock_llm
                    else llm_pipeline.analyze_and_explain_article(
                        article_title=article.title or paper.title,
                        article_text=article.content_markdown,
                        source_url=article.final_url,
                        short_context_from_email=email_ctx,
                    )
                )
            except LLMPipelineError as exc:
                logger.error("Failed to analyze deeplearn.org paper '%s': %s", paper.title, exc)
                continue

            _save_entry_incrementally(
                DigestEntry(
                    email_id=f"deeplearn:{paper.arxiv_id}",
                    email_subject=f"[DeepLearn.org / {paper.topic}] {paper.title}",
                    email_sender="Deep Learning Monitor <https://deeplearn.org>",
                    email_category="AI_RESEARCH",
                    email_brief_summary=email_ctx,
                    priority_reason=f"Fresh ArXiv paper tracked on deeplearn.org under '{paper.topic}'.",
                    relevance_score=9,
                    article=article,
                    analysis=analysis,
                )
            )

    # --- STEP 5: Finalize Daily Markdown Report & Obsidian Hub ---
    report_path = exporter.export_all(digest_entries, save_to_db=False)
    if obsidian_exporter is not None and not digest_entries:
        try:
            obsidian_exporter.sync_entries([])
        except Exception as exc:
            logger.error("Failed to refresh Obsidian Hub: %s", exc)

    logger.info(
        "Pipeline finished successfully: %d email(s) scanned -> %d article(s) digested -> %s",
        len(emails),
        len(digest_entries),
        report_path,
    )
    return report_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="mac_ai_mail_digest",
        description="Local macOS Mail.app AI newsletter & ArXiv digest agent powered by Ollama.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline with realistic mock emails instead of reading macOS Mail.app.",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Simulate scraping & Ollama responses offline (for instant skeleton smoke testing).",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Override number of past hours to scan in Mail.app (default from config).",
    )
    parser.add_argument(
        "--only-unread",
        action="store_true",
        default=None,
        help="Only fetch unread emails from Mail.app.",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip triggering Mail.app 'check for new mail' before fetching.",
    )
    parser.add_argument(
        "--limit-emails",
        type=int,
        default=None,
        help="Process only the N most recent fetched emails (handy for testing).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Run extraction, pre-filter, and Stage 1 triage only (read-only, no scraping or DB writes).",
    )
    parser.add_argument(
        "--trash-promos",
        action="store_true",
        default=None,
        help="Move confirmed promotional emails to Mail.app Trash (overrides AUTO_TRASH_PROMOS).",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="all",
        choices=["all", "mail", "deeplearn"],
        help="Select which sources to scan: 'all' (Mail.app + deeplearn.org), 'mail', or 'deeplearn'.",
    )
    parser.add_argument(
        "--deeplearn-max",
        type=int,
        default=None,
        help="Override max new papers per topic fetched from deeplearn.org.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging verbosity.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    settings = get_settings()
    setup_logging(args.log_level or settings.log_level)

    if args.mock_llm and not args.dry_run:
        logger.warning("`--mock-llm` is intended for testing; automatically enabling `--dry-run`.")
        args.dry_run = True

    try:
        report_path = run_pipeline(
            settings=settings,
            dry_run=args.dry_run,
            mock_llm=args.mock_llm,
            lookback_hours=args.hours,
            only_unread=args.only_unread,
            no_sync=args.no_sync,
            limit_emails=args.limit_emails,
            inspect_only=args.inspect_only,
            trash_promos=args.trash_promos,
            sources=args.sources,
            deeplearn_max_per_topic=args.deeplearn_max,
        )
        if report_path is not None:
            print(f"\nDigest report ready: {report_path.resolve()}")
        return 0
    except (MailFetchError, LLMPipelineError) as exc:
        logger.error("Fatal pipeline error: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
