"""Local LLM pipeline powered by Ollama (Stage 1 Structured JSON + Stage 2 English Mini-Paper)."""

from __future__ import annotations

import logging
import re
from typing import Literal

import ollama
from pydantic import BaseModel, Field, ValidationError

from mac_ai_mail_digest.config import Settings, get_settings
from mac_ai_mail_digest.mail_fetcher import EmailItem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Stage 1 Prompts: Email Triage & Link Extraction (Strict JSON Structured Output)
# ---------------------------------------------------------------------------
STAGE_1_SYSTEM_PROMPT = """\
You are an AI Research Assistant specializing in curating AI newsletters, scientific paper alerts, and deep-tech publications.
Your task is to inspect an incoming email (Subject, Sender, Body Text, and Raw Hyperlinks) and return a strict JSON object.

### Filtering Criteria:
1. ONLY set `is_relevant: true` if the email is a technical newsletter or research alert (AI Newsletter, ArXiv/Google Scholar Alert, Tech Digest — especially high-signal sources such as **Latent Space** and **AI Fire**) covering: Artificial Intelligence (AI), Machine Learning, Deep Learning, Large Language Models (LLM), AI Agents, Computer Vision, Robotics, Embodied AI, SLAM (Simultaneous Localization and Mapping, Visual Odometry, 3D Reconstruction, 3DGS/NeRF), Graph Learning / ML Theory, new scientific papers (ArXiv, IEEE, CVPR, NeurIPS, ICRA, IROS, ScienceDirect...), or major engineering breakthroughs.
2. STRICTLY set `is_relevant: false`, `relevance_score: 1`, `target_articles: []` for:
   - Commercial ads, book/course sales, discounts, Black Friday, Cyber Monday, Flash Sales, Save X%, Bundles (EVEN IF sent by AI/ML sites like Machine Learning Mastery, Coursera, Udemy).
   - 1-to-1 personal emails (`Re:`, `Fwd:`), Google Drive/Docs/Sheets shares, payroll, invoices, receipts, account/security alerts, job alerts, or chat/forum notifications.
3. From the provided Raw Hyperlinks list, select at most 5 links (`target_articles`) pointing directly to ORIGINAL PAPERS, TECHNICAL ARTICLES, or GITHUB REPOSITORIES worth deep reading.
4. STRICTLY EXCLUDE links for: unsubscribe, manage preferences, sponsored ads, Save/Quick-read UI buttons, social sharing links, or generic homepages.
5. Every `url` in `target_articles` MUST be copied verbatim from the input Raw Hyperlinks list. Never invent or alter URLs.
6. Write all JSON string values (`email_brief_summary`, `short_context_from_email`, `priority_reason`) in clear, concise ENGLISH.

### Required Strict JSON Schema:
Return ONLY a single valid JSON object with no text outside the JSON block:
{
  "is_relevant": true,
  "relevance_score": 9,
  "category": "AI_RESEARCH | TECH_NEWS | DEV_TOOLS | OTHER",
  "email_brief_summary": "One-sentence English summary of this email.",
  "target_articles": [
    {
      "headline": "Paper or article title",
      "url": "https://...",
      "short_context_from_email": "Concise context mentioned in the email about this item.",
      "priority_reason": "Why this paper/article is high-signal or technically important."
    }
  ]
}"""

STAGE_1_USER_PROMPT_TEMPLATE = """\
Analyze the email below and extract the high-signal article/paper links:

- Sender: {{sender}}
- Subject: {{subject}}
- Email Body:
{{plain_content}}

- Attached Hyperlinks (Anchor Text -> URL):
{{extracted_anchor_links}}"""

# ---------------------------------------------------------------------------
# Stage 2 Prompts: Detailed, Intuitive English Paper Walkthrough (Obsidian Note)
# ---------------------------------------------------------------------------
STAGE_2_SYSTEM_PROMPT = """\
You are a Principal AI Researcher and exceptional technical mentor. You have just read a research paper or deep-tech article, and now you are walking an AI/Robotics researcher through it in clear, thorough, easy-to-follow **ENGLISH**.

Your goal is to write a **detailed, self-contained, condensed walkthrough of the paper** — NOT a shallow 5-bullet summary. After reading your note in Obsidian, the reader should deeply understand:
- **Why** the problem matters and what concrete failure mode breaks prior methods,
- **How** the proposed method works step-by-step (with intuition FIRST, then exact technical details and a clean pipeline diagram),
- **What** the core math/objectives represent in plain English (using Obsidian LaTeX when equations appear in the paper),
- **How well** it performs quantitatively and **what the ablations actually prove**.

### Strict Quality & Honesty Rules:
1. Language & Tone: Write entirely in crisp, natural, pedagogical **English** — explain complex ideas intuitively as if teaching at a whiteboard, while keeping full technical precision.
2. Depth & Clarity (NO shallow bullets, NO repetition): Write full, informative explanations (not one-line buzzwords). Trace how data flows from raw input -> intermediate representations -> modules -> training objective -> final output. Never repeat the same paragraph or bullet list twice.
3. Visual Pipeline Diagram: Include a clean Mermaid `flowchart LR` (or `flowchart TD`) diagram in Section 2 illustrating the method's data flow so the reader grasps the architecture immediately in Obsidian. Use quoted labels like `A["Input Video"] --> B["Feature Extractor"]`.
4. Math & Faithfulness Guardrail:
   - When the source contains explicit equations, reproduce them accurately in Obsidian LaTeX (`$...$` inline, `$$...$$` display) AND explain every symbol and the intuition behind each term right below the equation.
   - NEVER fabricate equations, dataset numbers, ablation tables, or GitHub URLs that are NOT in the provided text. If only a public Abstract was retrieved (e.g., publisher returned 403/paywall), explicitly state that under **Coverage Note**, explain every mechanism/constraint/metric mentioned in the abstract in rich pedagogical detail, and explicitly note where exact closed-form equations or full ablation tables require opening the full PDF.
5. Exact Metric Polarity: Always double-check dataset-to-number matching and direction (e.g., *lower MAE = error reduction*, *higher BLEU/accuracy = improvement*).

### Mandatory Markdown Structure:
## 📌 {{headline}}
- **Original Paper / Link:** [Open Source Paper]({{url}})
- **TL;DR:** (3–4 clear sentences explaining the core problem, the key idea/intuition, and the headline quantitative result.)
- **Coverage Note:** (Explicitly state whether this walkthrough is based on the Full Paper PDF, Full Web Article, or Public Abstract only.)

### 1. Motivation & Intuition (Why Existing Methods Fail)
- Start with the big-picture intuition: what real-world task is being solved and why is it hard?
- Explain the specific bottlenecks or failure modes of prior state-of-the-art methods with concrete intuition.
- State the paper's core insight ("Aha!" moment) that unlocks the proposed solution.

### 2. Method & Step-by-Step Architecture Walkthrough
- Provide a clean `mermaid` architecture/pipeline diagram (`flowchart LR`) showing the end-to-end flow.
- Walk through the method stage by stage (Input → Representations → Core Modules → Training Strategy → Inference Pipeline).
- For every module, explain **both** *what it computes* and *why it is needed* (what breaks if you remove it).

### 3. Mathematical Formulation & Conceptual Objectives
- Present the core equations, loss functions, or probabilistic/geometric formulations from the paper in Obsidian LaTeX (`$...$` / `$$...$$`).
- Below each equation, explain every symbol and give plain-English intuition for what each term pushes the model to learn.
- *(If only an Abstract was retrieved without explicit equations, state clearly that exact formulas are not in the abstract, and explain the mathematical/physical constraints conceptually without inventing fake equations.)*

### 4. Experiments, Baselines & Main Results
- Describe the datasets, evaluation protocol/splits, key baselines, and metrics.
- Present the main quantitative results in a clean Markdown table (matching every dataset to its exact number from the source) and explain *what the numbers mean* in practice.

### 5. Ablation Studies, Generalization & Limitations
- Walk through what each ablation study proves (which component contributed the biggest gain, how modules interact).
- Summarize cross-dataset/out-of-distribution generalization, efficiency/compute cost, and limitations or failure cases noted by the authors.

### 6. Practical Takeaways & Engineer's Perspective
- **When to use this method / idea:** Concrete scenarios where this architecture or insight applies to real systems.
- **Key lessons to remember:** 2–3 reusable design principles from this paper.
- **Code / Checkpoints / Datasets:** List ONLY links explicitly mentioned in the text; otherwise write *"Not reported in the retrieved text."*"""

STAGE_2_USER_PROMPT_TEMPLATE = """\
Please read the scraped paper/article below and write a **detailed, clear, easy-to-understand English walkthrough** as if you are explaining the paper thoroughly to a fellow AI/Robotics researcher. Cover motivation, step-by-step method + Mermaid diagram, math/objectives explained intuitively, exact experimental results, ablations, and practical takeaways:

- Paper / Article Headline: {{headline}}
- Context from Email: {{short_context_from_email}}
- Direct Source URL: {{url}}

- SCRAPED CONTENT:
\"\"\"
{{scraped_article_markdown}}
\"\"\""""

_STAGE2_TITLE_RE = re.compile(r"^#{1,3}\s*(?:📌\s*)?(.+)$", re.MULTILINE)
_STAGE2_TLDR_RE = re.compile(
    r"^\s*-\s*\*\*TL;DR:\*\*\s*(.+)$",
    re.MULTILINE | re.IGNORECASE,
)


class LLMPipelineError(RuntimeError):
    """Raised when Ollama inference fails or returns invalid output."""


class TargetArticle(BaseModel):
    """A high-value article, repo, or scientific paper link extracted from an email."""

    headline: str = Field(..., description="Paper or article title.")
    url: str = Field(..., description="Exact URL copied verbatim from the email hyperlinks list.")
    short_context_from_email: str = Field(
        ...,
        description="Concise English context from the email about this paper/article.",
    )
    priority_reason: str = Field(
        ...,
        description="Why this paper/article is high-signal or worth deep reading.",
    )


class TriageResult(BaseModel):
    """Structured output of Stage 1: fast email triage and target article extraction."""

    is_relevant: bool = Field(
        ...,
        description="True if the email covers AI/ML/LLM/CV/Robotics/SLAM/Graph/Papers/Tech.",
    )
    relevance_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Relevance and technical signal score (1-10).",
    )
    category: Literal["AI_RESEARCH", "TECH_NEWS", "DEV_TOOLS", "OTHER"] = Field(
        default="OTHER",
        description="High-level email classification.",
    )
    email_brief_summary: str = Field(
        ...,
        description="One-sentence English summary of the email.",
    )
    target_articles: list[TargetArticle] = Field(
        default_factory=list,
        description="Up to 5 high-value article/paper/repo links from the email.",
    )


class ArticleAnalysis(BaseModel):
    """Output of Stage 2: condensed English mini-paper Markdown plus extracted metadata."""

    title: str = Field(..., description="Paper/article title extracted from the Stage 2 report.")
    tldr: str = Field(..., description="TL;DR extracted for hub/realm/SQLite indexing.")
    source_url: str = Field(..., description="Direct canonical URL to the original paper/article.")
    markdown_report: str = Field(
        ...,
        description="Full condensed English mini-paper Markdown (Sections 1-6).",
    )

    # Backward-compatible property aliases for any callers referencing old field names
    @property
    def title_vi(self) -> str:
        return self.title

    @property
    def tldr_vi(self) -> str:
        return self.tldr


_REFERENCES_HEADING_RE = re.compile(
    r"\n(?:#{1,3}\s*)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*\n",
)


def _strip_references_section(text: str) -> str:
    """Remove trailing bibliography/references from scientific PDFs to preserve Method/Ablation tokens."""
    if len(text) < 4_000:
        return text
    # Only strip if References appears in the second half of the document.
    search_start = len(text) // 2
    match = _REFERENCES_HEADING_RE.search(text, pos=search_start)
    if match:
        return text[: match.start()].rstrip()
    return text


def _truncate_article_smart(text: str, max_chars: int) -> str:
    """Strip References first, then preserve Abstract/Method/Results (head) and Conclusion/Ablations (tail)."""
    cleaned = _strip_references_section(text)
    if len(cleaned) <= max_chars:
        return cleaned
    head_len = int(max_chars * 0.80)
    tail_len = max_chars - head_len
    return (
        f"{cleaned[:head_len].rstrip()}\n\n"
        f"... [Middle section truncated to fit local LLM context window] ...\n\n"
        f"{cleaned[-tail_len:].lstrip()}"
    )


def format_anchor_links_for_prompt(email: EmailItem, max_links: int = 40) -> tuple[str, set[str]]:
    """Format `(Anchor Text -> URL)` lines for Stage 1 and return the allowed URL set."""
    if email.extracted_anchor_links:
        sliced = email.extracted_anchor_links[:max_links]
        lines = [f"- {item.anchor_text} -> {item.url}" for item in sliced]
        allowed = {item.url for item in sliced}
        return "\n".join(lines), allowed

    if email.extracted_urls:
        sliced_urls = email.extracted_urls[:max_links]
        lines = [f"- (Plain URL) -> {url}" for url in sliced_urls]
        return "\n".join(lines), set(sliced_urls)

    return "(No valid hyperlinks found in this email)", set()


def parse_stage2_markdown(
    markdown_text: str,
    fallback_title: str,
    source_url: str,
) -> ArticleAnalysis:
    """Extract `title` and `tldr` from Stage 2 Markdown while preserving full output."""
    cleaned_md = markdown_text.strip()
    if cleaned_md.startswith("```"):
        cleaned_md = re.sub(r"^```(?:markdown|md)?\s*\n?", "", cleaned_md)
        cleaned_md = re.sub(r"\n?```\s*$", "", cleaned_md).strip()

    title_match = _STAGE2_TITLE_RE.search(cleaned_md)
    if title_match:
        raw_title = title_match.group(1).strip().lstrip("#📌 ").strip()
        if raw_title.startswith("[") and raw_title.endswith("]") and raw_title.count("[") == 1:
            raw_title = raw_title[1:-1].strip()
        if "exact paper" in raw_title.lower() or "article title" in raw_title.lower() or len(raw_title) < 4:
            title = fallback_title
            cleaned_md = cleaned_md[: title_match.start()] + f"## 📌 {fallback_title}" + cleaned_md[title_match.end() :]
        else:
            title = raw_title
    else:
        title = fallback_title

    tldr_match = _STAGE2_TLDR_RE.search(cleaned_md)
    tldr = tldr_match.group(1).strip() if tldr_match else ""

    return ArticleAnalysis(
        title=title or fallback_title,
        tldr=tldr,
        source_url=source_url,
        markdown_report=cleaned_md,
    )


class LocalLLMPipeline:
    """Orchestrates Stage 1 fast JSON triage and Stage 2 condensed English mini-paper synthesis."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = ollama.Client(
            host=self.settings.ollama_base_url,
            timeout=self.settings.ollama_timeout_seconds,
        )

    def health_check(self) -> list[str]:
        """Verify Ollama is reachable and warn if configured models are not yet pulled."""
        try:
            response = self.client.list()
        except Exception as exc:
            raise LLMPipelineError(
                f"Cannot connect to Ollama at {self.settings.ollama_base_url}. "
                f"Ensure Ollama is running (`ollama serve`). Details: {exc}"
            ) from exc

        available_models = [m.model for m in response.models if getattr(m, "model", None)]
        required = {self.settings.triage_model, self.settings.deep_read_model}
        for model_name in required:
            if not any(m == model_name or m.startswith(f"{model_name}:") for m in available_models):
                logger.warning(
                    "Model '%s' not found locally in Ollama. Pull it with: `ollama pull %s`",
                    model_name,
                    model_name,
                )
        return available_models

    def unload_model(self, model_name: str) -> None:
        """Ask Ollama to unload a model from Unified Memory before switching stages."""
        try:
            self.client.generate(model=model_name, prompt="", keep_alive=0)
            logger.debug("Requested Ollama to unload model '%s' from memory.", model_name)
        except Exception as exc:
            logger.debug("Could not explicitly unload model '%s': %s", model_name, exc)

    def triage_and_extract_links(self, email: EmailItem) -> TriageResult:
        """Stage 1: Evaluate email relevance and extract up to 5 target article links (JSON)."""
        logger.info(
            "Stage 1 triaging email [%s] '%s' using %s...",
            email.id,
            email.subject,
            self.settings.triage_model,
        )

        anchor_links_block, allowed_urls = format_anchor_links_for_prompt(email, max_links=40)
        body_preview = (email.plain_content or "")[:6_000]

        user_prompt = (
            STAGE_1_USER_PROMPT_TEMPLATE.replace("{{sender}}", email.sender)
            .replace("{{subject}}", email.subject)
            .replace("{{plain_content}}", body_preview or "(No plain-text body)")
            .replace("{{extracted_anchor_links}}", anchor_links_block)
        )

        try:
            response = self.client.chat(
                model=self.settings.triage_model,
                messages=[
                    {"role": "system", "content": STAGE_1_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                format=TriageResult.model_json_schema(),
                options={
                    "temperature": 0.1,
                    "num_ctx": self.settings.ollama_num_ctx,
                },
            )
            raw_json = response.message.content
            result = TriageResult.model_validate_json(raw_json)
        except (ValidationError, Exception) as exc:
            raise LLMPipelineError(
                f"Stage 1 triage failed for email id={email.id} ('{email.subject}'): {exc}"
            ) from exc

        valid_articles: list[TargetArticle] = []
        seen_urls: set[str] = set()
        for article in result.target_articles:
            if article.url in allowed_urls and article.url not in seen_urls:
                seen_urls.add(article.url)
                valid_articles.append(article)
            if len(valid_articles) >= self.settings.max_articles_per_email:
                break

        result.target_articles = valid_articles
        logger.info(
            "Stage 1 done for '%s': relevant=%s, score=%d/10, category=%s, target_articles=%d",
            email.subject,
            result.is_relevant,
            result.relevance_score,
            result.category,
            len(result.target_articles),
        )
        return result

    def analyze_and_explain_article(
        self,
        article_title: str,
        article_text: str,
        source_url: str,
        short_context_from_email: str = "",
    ) -> ArticleAnalysis:
        """Stage 2: Read scraped paper/article text and write a condensed English mini-paper note."""
        logger.info(
            "Stage 2 deep-reading '%s' (%d chars) using %s...",
            article_title,
            len(article_text),
            self.settings.deep_read_model,
        )

        trimmed_text = _truncate_article_smart(article_text, self.settings.max_article_chars)
        system_prompt = (
            STAGE_2_SYSTEM_PROMPT.replace("{{url}}", source_url)
            .replace("{{headline}}", article_title)
        )
        user_prompt = (
            STAGE_2_USER_PROMPT_TEMPLATE.replace("{{headline}}", article_title)
            .replace(
                "{{short_context_from_email}}",
                short_context_from_email.strip() or "(No additional email context)",
            )
            .replace("{{url}}", source_url)
            .replace("{{scraped_article_markdown}}", trimmed_text)
        )

        try:
            response = self.client.chat(
                model=self.settings.deep_read_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "repeat_penalty": 1.15,
                    "repeat_last_n": 128,
                    "num_ctx": self.settings.ollama_num_ctx,
                    "num_predict": self.settings.ollama_num_predict,
                },
            )
            raw_markdown = (response.message.content or "").strip()
            if not raw_markdown:
                raise LLMPipelineError("Ollama returned empty Stage 2 Markdown response.")
            return parse_stage2_markdown(
                markdown_text=raw_markdown,
                fallback_title=article_title,
                source_url=source_url,
            )
        except LLMPipelineError:
            raise
        except Exception as exc:
            raise LLMPipelineError(
                f"Stage 2 article analysis failed for '{article_title}' ({source_url}): {exc}"
            ) from exc


def triage_and_extract_links(email: EmailItem, settings: Settings | None = None) -> TriageResult:
    """Module-level wrapper for `LocalLLMPipeline.triage_and_extract_links`."""
    return LocalLLMPipeline(settings=settings).triage_and_extract_links(email)


def analyze_and_explain_article(
    article_title: str,
    article_text: str,
    source_url: str,
    short_context_from_email: str = "",
    settings: Settings | None = None,
) -> ArticleAnalysis:
    """Module-level wrapper for `LocalLLMPipeline.analyze_and_explain_article`."""
    return LocalLLMPipeline(settings=settings).analyze_and_explain_article(
        article_title=article_title,
        article_text=article_text,
        source_url=source_url,
        short_context_from_email=short_context_from_email,
    )
