"""Obsidian Vault exporter organizing AI papers into Hub -> Realms -> Subtopics -> Papers/News <-> Concepts."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from mac_ai_mail_digest.config import Settings, get_settings
from mac_ai_mail_digest.digest_exporter import DigestEntry

logger = logging.getLogger(__name__)

_FALLBACK_REALM = "General AI & Tech"

# Canonical keyword taxonomy for the user's configured Realms (title hits=3x, body hits=1x).
_REALM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "SLAM": (
        "slam",
        "simultaneous localization",
        "visual odometry",
        "visual-inertial",
        "vio",
        "lidar odometry",
        "loop closure",
        "pose graph",
        "bundle adjustment",
        "3d reconstruction",
        "gaussian splatting",
        "3dgs",
        "nerf",
        "neural radiance",
        "point cloud",
        "localization and mapping",
        "odometry",
        "icp",
        "factor graph",
        "dense mapping",
        "monocular depth",
    ),
    "Robotics & Embodied AI": (
        "robotics",
        "robot",
        "embodied",
        "manipulation",
        "locomotion",
        "humanoid",
        "autonomous system",
        "autonomous vehicle",
        "autonomous driving",
        "adas",
        "ego-vehicle",
        "driving video",
        "closed-loop",
        "uav",
        "vision-language-action",
        "vla",
        "sim-to-real",
        "sim2real",
        "dexterous",
        "motion planning",
        "trajectory",
        "navigation",
        "control policy",
        "diffusion policy",
        "icra",
        "iros",
        "corl",
        "ros2",
        "quadruped",
        "teleoperation",
    ),
    "Computer Vision": (
        "computer vision",
        "object detection",
        "segmentation",
        "image generation",
        "video generation",
        "rppg",
        "photoplethysmography",
        "facial video",
        "depth estimation",
        "optical flow",
        "multi-object tracking",
        "ocr",
        "vision-language",
        "vlm",
        "cvpr",
        "iccv",
        "eccv",
        "image restoration",
        "super-resolution",
        "occlusion",
        "visual representation",
        "diffusion-transformer",
        "video understanding",
    ),
    "Graph & ML Theory": (
        "graph neural",
        "gnn",
        "spatio-temporal graph",
        "stgl",
        "graph learning",
        "knowledge graph",
        "graph transformer",
        "message passing",
        "benchmark validity",
        "model selection",
        "uncertainty quantification",
        "reference uncertainty",
        "generalization bound",
        "convergence",
        "optimization theory",
        "causal inference",
        "bayesian",
        "statistical learning",
        "information theory",
        "icml",
        "neurips",
        "iclr",
        "regularization",
    ),
    "LLM & Agents": (
        "llm",
        "large language model",
        "autonomous agent",
        "ai agent",
        "agentic",
        "rag",
        "retrieval-augmented",
        "chain of thought",
        "tree of thoughts",
        "tool use",
        "function calling",
        "reasoning model",
        "transformer",
        "self-attention",
        "multi-head attention",
        "kv cache",
        "quantization",
        "fine-tuning",
        "lora",
        "rlhf",
        "grpo",
        "dpo",
        "mcp",
        "context window",
        "vllm",
        "ollama",
        "coding agent",
        "prompt engineering",
    ),
}

# Fine-grained Subtopics inside each Realm (first entry in each realm is its clean default fallback).
_REALM_SUBTOPICS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "LLM & Agents": [
        (
            "Autonomous Agents & Tool Use",
            ("agent", "agentic", "tool use", "function calling", "mcp", "coding agent", "planning", "memory", "react", "reflexion"),
        ),
        (
            "Reasoning, Alignment & Post-Training",
            ("reasoning", "chain of thought", "tree of thoughts", "rlhf", "grpo", "dpo", "alignment", "fine-tuning", "post-training", "lora", "test-time compute"),
        ),
        (
            "Efficient Inference & Quantization",
            ("quantization", "kv cache", "vllm", "speculative decoding", "pruning", "distillation", "flashattention", "latency", "throughput", "gguf", "awq", "gptq"),
        ),
        (
            "Architectures, Attention & Long Context",
            ("transformer", "attention", "mamba", "state space", "moe", "mixture of experts", "long context", "context window", "rope", "positional encoding", "rag", "retrieval"),
        ),
    ],
    "Computer Vision": [
        (
            "rPPG & Biomedical Vision",
            ("rppg", "photoplethysmography", "heart rate", "hrv", "biomedical", "medical imaging", "clinical", "facial video", "physiological"),
        ),
        (
            "Generative Vision & Diffusion",
            ("diffusion", "flow matching", "image generation", "video generation", "dit", "diffusion-transformer", "inpainting", "editing", "super-resolution", "restoration"),
        ),
        (
            "Detection, Segmentation & Tracking",
            ("detection", "segmentation", "tracking", "optical flow", "depth estimation", "pose estimation", "occlusion", "yolo", "sam"),
        ),
        (
            "Multimodal & Vision-Language Models",
            ("vlm", "vision-language", "multimodal", "ocr", "visual representation", "clip", "video understanding"),
        ),
    ],
    "Robotics & Embodied AI": [
        (
            "Manipulation & VLA Policies",
            ("manipulation", "vla", "vision-language-action", "dexterous", "grasping", "diffusion policy", "imitation learning", "teleoperation", "bimanual"),
        ),
        (
            "Locomotion & Sim-to-Real",
            ("locomotion", "humanoid", "quadruped", "sim-to-real", "sim2real", "reinforcement learning", "control policy", "whole-body"),
        ),
        (
            "Autonomous Navigation & Planning",
            ("navigation", "motion planning", "trajectory", "autonomous driving", "autonomous vehicle", "adas", "ego-vehicle", "driving", "closed-loop", "uav", "path planning", "obstacle"),
        ),
    ],
    "Graph & ML Theory": [
        (
            "Spatio-Temporal & Graph Neural Networks",
            ("spatio-temporal graph", "stgl", "graph neural", "gnn", "graph learning", "graph transformer", "message passing", "knowledge graph"),
        ),
        (
            "Evaluation, Benchmarks & Uncertainty",
            ("benchmark validity", "evaluation reliability", "uncertainty", "model selection", "calibration", "ablation", "reproducibility"),
        ),
        (
            "Optimization & Learning Theory",
            ("convergence", "generalization", "optimization", "causal", "bayesian", "statistical learning", "information theory", "regularization"),
        ),
    ],
    "SLAM": [
        (
            "Visual & Visual-Inertial SLAM",
            ("visual slam", "visual odometry", "visual-inertial", "vio", "bundle adjustment", "loop closure", "pose graph", "keyframe", "feature matching"),
        ),
        (
            "3DGS & Neural Mapping",
            ("gaussian splatting", "3dgs", "nerf", "neural radiance", "dense mapping", "implicit mapping", "3d reconstruction", "monocular depth"),
        ),
        (
            "LiDAR & Point Cloud SLAM",
            ("lidar", "point cloud", "icp", "scan matching", "factor graph", "lidar odometry", "loam"),
        ),
    ],
    "AI News": [
        ("Daily AI News Highlights", ("latent space", "ai fire", "release", "launch", "news")),
    ],
    _FALLBACK_REALM: [
        ("General Research & Systems", ()),
    ],
}

# Canonical cross-realm technical concepts that create cross-links in Obsidian Graph View.
_CONCEPT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Transformer", r"\btransformers?\b"),
    ("Attention", r"\b(?:self-)?attention\b"),
    ("Diffusion", r"\bdiffusion\b"),
    ("Autonomous Agents", r"\b(?:autonomous\s+agents?|ai\s+agents?|agentic)\b"),
    ("Reinforcement Learning", r"\b(?:reinforcement\s+learning|rlhf|grpo|ppo|dpo)\b"),
    ("SLAM", r"\b(?:slam|simultaneous\s+localization)\b"),
    ("Visual Odometry", r"\b(?:visual\s+odometry|visual-inertial|vio|lidar\s+odometry)\b"),
    ("3D Gaussian Splatting", r"\b(?:gaussian\s+splatting|3dgs)\b"),
    ("NeRF", r"\b(?:nerf|neural\s+radiance\s+fields?)\b"),
    ("Point Cloud", r"\bpoint\s+clouds?\b"),
    ("Graph Neural Networks", r"\b(?:graph\s+neural|gnns?|spatio-temporal\s+graph|graph\s+learning)\b"),
    ("Embodied AI", r"\b(?:embodied\s+ai|vision-language-action|\bvla\b)\b"),
    ("Autonomous Vehicles", r"\b(?:autonomous\s+(?:driving|vehicles?)|\badas\b|ego-vehicle)\b"),
    ("Sim-to-Real", r"\b(?:sim-to-real|sim2real)\b"),
    ("rPPG", r"\b(?:rppg|photoplethysmography)\b"),
    ("Multimodal", r"\b(?:multimodal|vision-language|\bvlms?\b)\b"),
    ("Quantization", r"\b(?:quantization|gguf|awq|gptq)\b"),
    ("Fine-Tuning", r"\b(?:fine-tuning|finetuning|\blora\b|qlora)\b"),
    ("RAG", r"\b(?:retrieval-augmented|\brag\b)\b"),
    ("Chain of Thought", r"\b(?:chain\s+of\s+thought|tree\s+of\s+thoughts|\bcot\b)\b"),
    ("Benchmarking", r"\b(?:benchmark(?:s|ing)?|benchmark\s+validity|ablation)\b"),
)

_INVALID_FILENAME_CHARS_RE = re.compile(r'[\\/:*?"<>|#^\[\]]+')
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


class RealmClassification(BaseModel):
    """Topic Realm, Subtopic, and cross-linking technical concepts for an article."""

    primary_realm: str
    subtopic: str
    related_realms: list[str] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    is_ephemeral_news: bool = Field(default=False)


def _slug_tag(label: str) -> str:
    """Convert a Realm, Subtopic, or Concept name into a clean Obsidian hashtag."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", label.lower()).strip("-")
    return cleaned or "ai"


def _sanitize_note_title(title: str, max_len: int = 76) -> str:
    """Sanitize a title into a safe macOS + Obsidian note stem (without `.md`)."""
    cleaned = _INVALID_FILENAME_CHARS_RE.sub(" ", title)
    cleaned = " ".join(cleaned.split()).strip(" .-_")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rsplit(" ", 1)[0].strip(" .-_") or cleaned[:max_len]
    return cleaned or "Untitled Paper"


def _count_keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    hits = 0
    for kw in keywords:
        if len(kw) <= 4 and kw.isalpha():
            if re.search(rf"\b{re.escape(kw)}\b", text):
                hits += 1
        elif kw in text:
            hits += 1
    return hits


def _is_ai_news_source(entry: DigestEntry, ai_news_sources: list[str]) -> bool:
    """Return True if the email/article originates from priority AI News sources (Latent Space, AI Fire)."""
    haystack = " ".join(
        [
            entry.email_sender,
            entry.email_subject,
            entry.article.original_url,
            entry.article.final_url,
        ]
    ).lower()
    return any(src.lower() in haystack for src in ai_news_sources if src.strip())


def _pick_subtopic(realm: str, title_text: str, body_text: str) -> str:
    """Select the best matching fine-grained Subtopic within a given Realm."""
    candidates = _REALM_SUBTOPICS.get(realm)
    if not candidates:
        return f"General {realm}"

    best_name = candidates[0][0]
    best_score = -1
    for sub_name, kws in candidates:
        if not kws:
            continue
        score = (_count_keyword_hits(title_text, kws) * 3) + _count_keyword_hits(body_text, kws)
        if score > best_score:
            best_score = score
            best_name = sub_name

    return best_name


def classify_realm_and_concepts(
    entry: DigestEntry,
    configured_realms: list[str],
    *,
    ai_news_realm_name: str = "AI News",
    ai_news_sources: list[str] | None = None,
) -> RealmClassification:
    """Deterministically assign Primary Realm, Subtopic, Related Realms, and Technical Concepts."""
    title_text = f"{entry.article.title} {entry.analysis.title} {entry.email_subject}".lower()
    body_text = (
        f"{entry.analysis.tldr} {entry.priority_reason} "
        f"{entry.analysis.markdown_report[:4000]}"
    ).lower()

    active_realms = [r for r in configured_realms if r in _REALM_KEYWORDS]
    scores: dict[str, int] = {}
    for realm in active_realms:
        kws = _REALM_KEYWORDS[realm]
        scores[realm] = (_count_keyword_hits(title_text, kws) * 3) + _count_keyword_hits(body_text, kws)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    combined_for_concepts = f"{title_text}\n{body_text}"
    concepts: list[str] = []
    for concept_name, pattern in _CONCEPT_PATTERNS:
        if re.search(pattern, combined_for_concepts, re.IGNORECASE):
            concepts.append(concept_name)
        if len(concepts) >= 6:
            break

    news_sources = ai_news_sources or []
    is_priority_news = ai_news_realm_name in configured_realms and _is_ai_news_source(
        entry, news_sources
    )
    is_general_tech_news = (
        ai_news_realm_name in configured_realms
        and entry.email_category == "TECH_NEWS"
        and entry.article.source_type == "web"
        and (not ranked or ranked[0][1] < 4)
    )

    if is_priority_news or is_general_tech_news:
        related_realms = [realm for realm, score in ranked if score >= 3][:2]
        return RealmClassification(
            primary_realm=ai_news_realm_name,
            subtopic="Daily AI News Highlights",
            related_realms=related_realms,
            concepts=concepts,
            is_ephemeral_news=True,
        )

    if ranked and ranked[0][1] > 0:
        primary_realm = ranked[0][0]
        related_realms = [
            realm for realm, score in ranked[1:] if score >= 3 and score >= (ranked[0][1] * 0.45)
        ][:2]
    else:
        primary_realm = _FALLBACK_REALM
        related_realms = []

    subtopic = _pick_subtopic(primary_realm, title_text, body_text)
    return RealmClassification(
        primary_realm=primary_realm,
        subtopic=subtopic,
        related_realms=related_realms,
        concepts=concepts,
        is_ephemeral_news=False,
    )


def _read_frontmatter(note_path: Path) -> dict[str, Any]:
    """Parse YAML frontmatter from an existing Obsidian Markdown note."""
    try:
        text = note_path.read_text(encoding="utf-8")
    except OSError:
        return {}
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}
    try:
        data = yaml.safe_load(match.group(1))
        return data if isinstance(data, dict) else {}
    except yaml.YAMLError:
        return {}


def _format_external_links(source_url: str, pdf_url: str | None = None, original_url: str | None = None) -> str:
    """Format direct clickable Markdown links to Paper, PDF, and original email URL."""
    parts: list[str] = []
    if source_url:
        parts.append(f"[Open Paper]({source_url})")
    if pdf_url and pdf_url != source_url:
        parts.append(f"[Direct PDF]({pdf_url})")
    if original_url and original_url not in {source_url, pdf_url}:
        parts.append(f"[Publisher Link]({original_url})")
    return " · ".join(parts) or "N/A"


class ObsidianExporter:
    """Syncs AI digest entries into Obsidian with Hub -> Realms -> Subtopics -> Papers/News <-> Concepts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if self.settings.obsidian_vault_path is None:
            raise ValueError("`obsidian_vault_path` is not configured.")

        self.vault_root = self.settings.obsidian_vault_path.expanduser()
        self.base_dir = self.vault_root / self.settings.obsidian_subfolder
        self.realms_dir = self.base_dir / "Realms"
        self.subtopics_dir = self.base_dir / "Subtopics"
        self.papers_dir = self.base_dir / "Papers"
        self.news_dir = self.base_dir / "News"
        self.concepts_dir = self.base_dir / "Concepts"
        self.daily_dir = self.base_dir / "Daily"
        self.hub_path = self.base_dir / "00_AI_Knowledge_Hub.md"

    def _ensure_dirs(self) -> None:
        for directory in (
            self.base_dir,
            self.realms_dir,
            self.subtopics_dir,
            self.papers_dir,
            self.news_dir,
            self.daily_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        if self.settings.obsidian_create_concept_notes:
            self.concepts_dir.mkdir(parents=True, exist_ok=True)

    def _prune_stale_ai_news(self, run_date: date) -> int:
        """Delete ephemeral AI News notes from previous days so `AI News` only holds today's news."""
        today_str = run_date.isoformat()
        removed = 0
        for note_path in list(self.news_dir.glob("*.md")):
            fm = _read_frontmatter(note_path)
            note_date = str(fm.get("date") or "")
            if note_date != today_str:
                try:
                    note_path.unlink()
                    removed += 1
                    logger.info("Removed expired AI News note from previous day: %s", note_path.name)
                except OSError as exc:
                    logger.warning("Could not delete stale AI News note %s: %s", note_path, exc)
        return removed

    def _find_existing_note_by_url(self, target_dir: Path, source_url: str) -> Path | None:
        """Locate an existing atomic note with matching `source_url` inside `target_dir`."""
        for note_path in target_dir.glob("*.md"):
            fm = _read_frontmatter(note_path)
            if fm.get("source_url") == source_url:
                return note_path
        return None

    def _ensure_concept_note(self, concept: str) -> None:
        """Create a lightweight English concept stub note if missing (never overwrites user edits)."""
        if not self.settings.obsidian_create_concept_notes:
            return
        safe_name = _sanitize_note_title(concept, max_len=60)
        concept_path = self.concepts_dir / f"{safe_name}.md"
        if concept_path.exists():
            return

        fm_str = yaml.safe_dump(
            {
                "type": "concept",
                "concept": concept,
                "tags": ["ai-digest", "concept", f"concept/{_slug_tag(concept)}"],
            },
            sort_keys=False,
            allow_unicode=True,
        ).strip()

        content = (
            f"---\n{fm_str}\n---\n\n"
            f"# Concept — {concept}\n\n"
            f"> Cross-realm technical concept node linking papers across Realms in Obsidian Graph View.\n"
            f"> Hub: [[00_AI_Knowledge_Hub]]\n\n"
            f"*(Open the **Backlinks** pane in Obsidian to inspect every paper referencing `{concept}`.)*\n"
        )
        concept_path.write_text(content, encoding="utf-8")

    def _write_paper_note(
        self,
        entry: DigestEntry,
        classification: RealmClassification,
        run_date: date,
    ) -> Path:
        """Create or update an atomic English Paper/News Note with direct links & Subtopic wikilink."""
        target_dir = self.news_dir if classification.is_ephemeral_news else self.papers_dir
        note_type = "ai-news" if classification.is_ephemeral_news else "paper"
        existing = self._find_existing_note_by_url(target_dir, entry.article.final_url)
        daily_stem = f"{run_date.isoformat()} - Daily AI Digest"

        if existing is not None:
            note_path = existing
        else:
            short_title = _sanitize_note_title(entry.article.title or entry.analysis.title)
            note_path = target_dir / f"{run_date.isoformat()} - {short_title}.md"

        tags = [
            "ai-digest",
            note_type,
            f"realm/{_slug_tag(classification.primary_realm)}",
            f"subtopic/{_slug_tag(classification.subtopic)}",
            *[f"realm/{_slug_tag(r)}" for r in classification.related_realms],
            *[f"concept/{_slug_tag(c)}" for c in classification.concepts],
        ]

        frontmatter = {
            "type": note_type,
            "title": entry.analysis.title,
            "original_title": entry.article.title,
            "date": run_date.isoformat(),
            "realm": classification.primary_realm,
            "subtopic": classification.subtopic,
            "ephemeral_daily": classification.is_ephemeral_news,
            "related_realms": classification.related_realms,
            "concepts": classification.concepts,
            "email_category": entry.email_category,
            "relevance_score": entry.relevance_score,
            "source_type": entry.article.source_type,
            "source_url": entry.article.final_url,
            "pdf_url": entry.article.pdf_url or "",
            "original_url": entry.article.original_url,
            "email_subject": entry.email_subject,
            "email_sender": entry.email_sender,
            "tldr": entry.analysis.tldr,
            "tags": tags,
        }
        fm_str = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).strip()

        subtopic_link = f"[[Subtopic - {classification.subtopic}]]"
        realm_links = [f"[[Realm - {classification.primary_realm}]]"] + [
            f"[[Realm - {r}]]" for r in classification.related_realms
        ]
        concept_links = [f"[[{_sanitize_note_title(c, max_len=60)}]]" for c in classification.concepts]
        direct_links = _format_external_links(
            source_url=entry.article.final_url,
            pdf_url=entry.article.pdf_url,
            original_url=entry.article.original_url,
        )

        for concept in classification.concepts:
            self._ensure_concept_note(concept)

        header_lines = [
            "---",
            fm_str,
            "---",
            "",
            f"> **Direct Links:** {direct_links}  ",
            f"> **Realm:** {' · '.join(realm_links)} · **Subtopic:** {subtopic_link}  ",
            f"> **Daily Digest:** [[{daily_stem}]] · **Score:** `{entry.relevance_score}/10` · **Retrieved via:** `{entry.article.source_type}`  ",
        ]
        if classification.is_ephemeral_news:
            header_lines.append(
                f"> **Ephemeral News Mode:** Daily AI News for `{run_date.isoformat()}` *(auto-pruned on the next day)*  "
            )
        if concept_links:
            header_lines.append(f"> **Concepts:** {' · '.join(concept_links)}  ")
        if entry.priority_reason:
            header_lines.append(f"> **Why It Matters:** {entry.priority_reason}")

        body = "\n".join(header_lines) + "\n\n" + entry.analysis.markdown_report.strip() + "\n"
        note_path.write_text(body, encoding="utf-8")
        return note_path

    def _collect_notes_from_dir(self, target_dir: Path) -> list[dict[str, Any]]:
        """Read frontmatter metadata of all atomic notes in `target_dir`."""
        records: list[dict[str, Any]] = []
        for note_path in sorted(target_dir.glob("*.md"), reverse=True):
            fm = _read_frontmatter(note_path)
            if not fm:
                continue
            realm = str(fm.get("realm") or _FALLBACK_REALM)
            subtopic = str(fm.get("subtopic") or _REALM_SUBTOPICS.get(realm, [(f"General {realm}", ())])[0][0])
            records.append(
                {
                    "stem": note_path.stem,
                    "type": str(fm.get("type") or "paper"),
                    "title": str(fm.get("title") or note_path.stem),
                    "original_title": str(fm.get("original_title") or ""),
                    "date": str(fm.get("date") or ""),
                    "realm": realm,
                    "subtopic": subtopic,
                    "related_realms": list(fm.get("related_realms") or []),
                    "concepts": list(fm.get("concepts") or []),
                    "relevance_score": int(fm.get("relevance_score") or 0),
                    "source_type": str(fm.get("source_type") or "web"),
                    "source_url": str(fm.get("source_url") or ""),
                    "pdf_url": str(fm.get("pdf_url") or ""),
                    "original_url": str(fm.get("original_url") or ""),
                    "email_sender": str(fm.get("email_sender") or ""),
                    "tldr": str(fm.get("tldr") or ""),
                }
            )
        records.sort(key=lambda r: (r["date"], r["relevance_score"]), reverse=True)
        return records

    def _rebuild_subtopic_mocs(
        self,
        all_papers: list[dict[str, Any]],
        today_news: list[dict[str, Any]],
    ) -> dict[str, dict[str, int]]:
        """Rebuild Subtopic MOCs (`Subtopics/Subtopic - <Name>.md`) for all active subtopics."""
        updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for item in all_papers + today_news:
            grouped.setdefault((item["realm"], item["subtopic"]), []).append(item)

        # Remove stale subtopic MOCs that no longer have any items (e.g. yesterday's ephemeral news).
        active_stems = {f"Subtopic - {sub}" for (_, sub) in grouped}
        for existing_file in list(self.subtopics_dir.glob("Subtopic - *.md")):
            if existing_file.stem not in active_stems:
                try:
                    existing_file.unlink()
                except OSError:
                    pass

        realm_to_subtopics: dict[str, dict[str, int]] = {}
        for (realm, subtopic), items in sorted(grouped.items()):
            realm_to_subtopics.setdefault(realm, {})[subtopic] = len(items)
            fm_str = yaml.safe_dump(
                {
                    "type": "subtopic",
                    "realm": realm,
                    "subtopic": subtopic,
                    "paper_count": len(items),
                    "updated_at": updated_at,
                    "tags": [
                        "ai-digest",
                        "subtopic",
                        f"realm/{_slug_tag(realm)}",
                        f"subtopic/{_slug_tag(subtopic)}",
                    ],
                },
                sort_keys=False,
                allow_unicode=True,
            ).strip()

            lines = [
                "---",
                fm_str,
                "---",
                "",
                f"# Subtopic — {subtopic}",
                "",
                f"- **Parent Realm:** [[Realm - {realm}]] · **Hub:** [[00_AI_Knowledge_Hub]]",
                f"- **Total Papers / Notes:** `{len(items)}` *(updated: `{updated_at}`)*",
                "",
                "## Papers in This Subtopic",
                "",
                "| Date | Score | Note | Concepts | Direct Links |",
                "| :---: | :---: | :--- | :--- | :--- |",
            ]
            for p in items:
                concept_str = " ".join(
                    f"[[{_sanitize_note_title(c, max_len=60)}]]" for c in p["concepts"][:4]
                )
                safe_label = p["title"].replace("|", "\\|")
                ext_links = _format_external_links(
                    source_url=p["source_url"],
                    pdf_url=p["pdf_url"] or None,
                    original_url=p["original_url"] or None,
                )
                lines.append(
                    f"| `{p['date']}` | **{p['relevance_score']}/10** "
                    f"| [[{p['stem']}\\|{safe_label}]] "
                    f"| {concept_str} "
                    f"| {ext_links} |"
                )

            lines.extend(["", "## Quick TL;DR Feed", ""])
            for p in items:
                lines.append(f"### [[{p['stem']}|{p['title']}]]")
                lines.append(
                    f"- **Links:** {_format_external_links(p['source_url'], p['pdf_url'] or None, p['original_url'] or None)}"
                )
                if p["tldr"]:
                    lines.append(f"- **TL;DR:** {p['tldr']}")
                lines.append("")

            sub_path = self.subtopics_dir / f"Subtopic - {subtopic}.md"
            sub_path.write_text("\n".join(lines), encoding="utf-8")

        return realm_to_subtopics

    def _rebuild_realm_mocs(
        self,
        all_papers: list[dict[str, Any]],
        today_news: list[dict[str, Any]],
        realm_to_subtopics: dict[str, dict[str, int]],
        run_date: date,
    ) -> dict[str, int]:
        """Rebuild every Realm MOC (`Realms/Realm - <Name>.md`), linking down to Subtopics."""
        news_realm = self.settings.ai_news_realm_name
        realm_names = list(self.settings.obsidian_realms)
        if any(p["realm"] == _FALLBACK_REALM for p in all_papers) and _FALLBACK_REALM not in realm_names:
            realm_names.append(_FALLBACK_REALM)

        combined_items = all_papers + today_news
        counts: dict[str, int] = {}
        updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

        for realm in realm_names:
            is_ephemeral = realm == news_realm
            if is_ephemeral:
                primary_items = [n for n in today_news if n["date"] == run_date.isoformat()]
                cross_items = []
            else:
                primary_items = [p for p in all_papers if p["realm"] == realm]
                cross_items = [
                    item
                    for item in combined_items
                    if item["realm"] != realm and realm in item["related_realms"]
                ]
            counts[realm] = len(primary_items)
            active_subs = realm_to_subtopics.get(realm, {})

            fm_str = yaml.safe_dump(
                {
                    "type": "realm",
                    "realm": realm,
                    "ephemeral_daily": is_ephemeral,
                    "paper_count": len(primary_items),
                    "subtopic_count": len(active_subs),
                    "updated_at": updated_at,
                    "tags": ["ai-digest", "realm", f"realm/{_slug_tag(realm)}"],
                },
                sort_keys=False,
                allow_unicode=True,
            ).strip()

            lines = [
                "---",
                fm_str,
                "---",
                "",
                f"# Realm — {realm}",
                "",
                "- **Knowledge Hub:** [[00_AI_Knowledge_Hub]]",
            ]
            if is_ephemeral:
                lines.extend(
                    [
                        f"- **Retention Mode:** Daily ephemeral (`{run_date.isoformat()}`) — auto-pruned next day *(priority sources: Latent Space, AI Fire)*",
                        f"- **Today's AI News Items:** `{len(primary_items)}` *(updated: `{updated_at}`)*",
                        "",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"- **Retention Mode:** Permanent research archive",
                        f"- **Total Papers:** `{len(primary_items)}` across `{len(active_subs)}` active subtopic(s) *(updated: `{updated_at}`)*",
                        "",
                    ]
                )

            if active_subs and not is_ephemeral:
                lines.extend(
                    [
                        "## Subtopics in This Realm",
                        "",
                        "| Subtopic | Papers |",
                        "| :--- | :---: |",
                    ]
                )
                for sub_name, sub_count in sorted(active_subs.items()):
                    lines.append(f"| [[Subtopic - {sub_name}]] | `{sub_count}` |")
                lines.append("")

            if not primary_items:
                if is_ephemeral:
                    lines.append(
                        f"> No new AI News items from Latent Space / AI Fire yet for `{run_date.isoformat()}`."
                    )
                else:
                    planned = [name for name, _ in _REALM_SUBTOPICS.get(realm, [])]
                    planned_str = ", ".join(f"`{s}`" for s in planned)
                    lines.append(
                        f"> No papers indexed in this Realm yet. Configured subtopics: {planned_str}."
                    )
                lines.append("")
            else:
                # Group papers cleanly under each Subtopic heading
                by_sub: dict[str, list[dict[str, Any]]] = {}
                for item in primary_items:
                    by_sub.setdefault(item["subtopic"], []).append(item)

                for sub_name, sub_items in by_sub.items():
                    heading = (
                        f"## Today's Headlines ({run_date.isoformat()})"
                        if is_ephemeral
                        else f"## [[Subtopic - {sub_name}]]"
                    )
                    lines.extend(
                        [
                            heading,
                            "",
                            "| Date | Score | Paper / Note | Concepts | Direct Links |",
                            "| :---: | :---: | :--- | :--- | :--- |",
                        ]
                    )
                    for p in sub_items:
                        concept_str = " ".join(
                            f"[[{_sanitize_note_title(c, max_len=60)}]]" for c in p["concepts"][:4]
                        )
                        safe_label = p["title"].replace("|", "\\|")
                        ext_links = _format_external_links(
                            source_url=p["source_url"],
                            pdf_url=p["pdf_url"] or None,
                            original_url=p["original_url"] or None,
                        )
                        lines.append(
                            f"| `{p['date']}` | **{p['relevance_score']}/10** "
                            f"| [[{p['stem']}\\|{safe_label}]] "
                            f"| {concept_str} "
                            f"| {ext_links} |"
                        )
                    lines.append("")

            if cross_items:
                lines.extend(["## Cross-Realm Related Papers", ""])
                for p in cross_items:
                    lines.append(
                        f"- `{p['date']}` · [[{p['stem']}|{p['title']}]] "
                        f"*(from [[Realm - {p['realm']}]])* — [Open Paper]({p['source_url']})"
                    )
                lines.append("")

            realm_path = self.realms_dir / f"Realm - {realm}.md"
            realm_path.write_text("\n".join(lines), encoding="utf-8")

        return counts

    def _write_daily_note(
        self,
        all_papers: list[dict[str, Any]],
        today_news: list[dict[str, Any]],
        run_date: date,
    ) -> Path:
        """Rebuild `Daily/YYYY-MM-DD - Daily AI Digest.md` from all vault items dated today (idempotent)."""
        today_str = run_date.isoformat()
        daily_path = self.daily_dir / f"{today_str} - Daily AI Digest.md"
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

        today_items = [
            item for item in (today_news + all_papers) if item["date"] == today_str
        ]
        today_items.sort(key=lambda r: (r["type"] != "ai-news", -r["relevance_score"]))

        fm_str = yaml.safe_dump(
            {
                "type": "daily-digest",
                "date": today_str,
                "article_count": len(today_items),
                "tags": ["ai-digest", "daily-digest"],
            },
            sort_keys=False,
            allow_unicode=True,
        ).strip()

        lines = [
            "---",
            fm_str,
            "---",
            "",
            f"# Daily AI Digest — {today_str}",
            "",
            "- **Hub:** [[00_AI_Knowledge_Hub]]",
            f"- **Updated:** `{generated_at}` · **Today's Items:** `{len(today_items)}`",
            "",
        ]

        if not today_items:
            lines.append("> No new high-signal AI papers or news items exceeded the threshold today.")
            lines.append("")
        else:
            grouped: dict[str, list[dict[str, Any]]] = {}
            for item in today_items:
                grouped.setdefault(item["realm"], []).append(item)

            for realm, items in grouped.items():
                lines.append(f"## [[Realm - {realm}]]")
                lines.append("")
                for item in items:
                    concepts_md = " ".join(
                        f"[[{_sanitize_note_title(c, max_len=60)}]]"
                        for c in item["concepts"][:4]
                    )
                    ext_links = _format_external_links(
                        source_url=item["source_url"],
                        pdf_url=item["pdf_url"] or None,
                        original_url=item["original_url"] or None,
                    )
                    lines.append(
                        f"- **({item['relevance_score']}/10)** [[{item['stem']}|{item['title']}]] "
                        f"· [[Subtopic - {item['subtopic']}]] — {ext_links}"
                    )
                    if item["tldr"]:
                        lines.append(f"  - *TL;DR:* {item['tldr']}")
                    if concepts_md:
                        lines.append(f"  - *Concepts:* {concepts_md}")
                lines.append("")

        daily_path.write_text("\n".join(lines), encoding="utf-8")
        return daily_path

    def _rebuild_knowledge_hub(
        self,
        realm_counts: dict[str, int],
        realm_to_subtopics: dict[str, dict[str, int]],
        all_papers: list[dict[str, Any]],
        today_news: list[dict[str, Any]],
    ) -> Path:
        """Rebuild the root Hub (`00_AI_Knowledge_Hub.md`) in English anchoring Obsidian Graph View."""
        updated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        recent_dailies = sorted(self.daily_dir.glob("*.md"), reverse=True)[:10]
        news_realm = self.settings.ai_news_realm_name

        fm_str = yaml.safe_dump(
            {
                "type": "hub",
                "title": "AI Research Knowledge Hub",
                "total_papers": len(all_papers),
                "today_news_count": len(today_news),
                "updated_at": updated_at,
                "tags": ["ai-digest", "hub", "moc"],
            },
            sort_keys=False,
            allow_unicode=True,
        ).strip()

        lines = [
            "---",
            fm_str,
            "---",
            "",
            "# AI Research Knowledge Hub",
            "",
            f"- **Permanent Research Papers (`Papers/`):** `{len(all_papers)}`",
            f"- **Today's AI News (`News/` — daily reset):** `{len(today_news)}`",
            f"- **Last Updated:** `{updated_at}`",
            "",
            "## Tracked Realms & Subtopics",
            "",
            "| Realm | Mode | Active Subtopics | Items |",
            "| :--- | :--- | :--- | :---: |",
        ]

        for realm, count in realm_counts.items():
            mode = "Daily reset (Latent Space, AI Fire)" if realm == news_realm else "Permanent archive"
            sub_links = (
                " · ".join(f"[[Subtopic - {s}]]" for s in sorted(realm_to_subtopics.get(realm, {})))
                or "—"
            )
            lines.append(f"| [[Realm - {realm}]] | {mode} | {sub_links} | `{count}` |")

        if today_news:
            lines.extend(["", "## Today's AI News", ""])
            for n in today_news:
                lines.append(
                    f"- **({n['relevance_score']}/10)** [[{n['stem']}|{n['title']}]] — "
                    f"[[Realm - {news_realm}]] · [Open Link]({n['source_url']})"
                )

        lines.extend(["", "## Latest Condensed Research Papers", ""])
        if not all_papers:
            lines.append("- *(No papers archived yet)*")
        else:
            for p in all_papers[:15]:
                ext_links = _format_external_links(
                    source_url=p["source_url"],
                    pdf_url=p["pdf_url"] or None,
                    original_url=p["original_url"] or None,
                )
                lines.append(
                    f"- `{p['date']}` · **({p['relevance_score']}/10)** "
                    f"[[{p['stem']}|{p['title']}]] — [[Realm - {p['realm']}]] / [[Subtopic - {p['subtopic']}]] "
                    f"({ext_links})"
                )

        if recent_dailies:
            lines.extend(["", "## Recent Daily Digests", ""])
            for daily_file in recent_dailies:
                lines.append(f"- [[{daily_file.stem}]]")

        lines.extend(
            [
                "",
                "---",
                "",
                "### Recommended Obsidian Graph View Color Groups",
                "Open **Graph View → Filters → Groups** and add these 6 rules:",
                "- `path:AI_Digest/Realms` → **Orange** (Top-level Realms)",
                "- `path:AI_Digest/Subtopics` → **Yellow / Gold** (Fine-grained Subtopics)",
                "- `path:AI_Digest/Papers` → **Blue** (Condensed Research Papers)",
                "- `path:AI_Digest/News` → **Bright Green** (Ephemeral Today's AI News)",
                "- `path:AI_Digest/Concepts` → **Purple** (Cross-Realm Concepts)",
                "- `path:AI_Digest/Daily` → **Light Gray** (Daily Index Notes)",
                "",
            ]
        )

        self.hub_path.write_text("\n".join(lines), encoding="utf-8")
        return self.hub_path

    def sync_entries(
        self,
        entries: list[DigestEntry],
        digest_date: date | None = None,
    ) -> Path:
        """Write atomic notes, prune stale AI News, and rebuild Subtopics, Realms, Daily, and Hub."""
        run_date = digest_date or date.today()
        self._ensure_dirs()
        self._prune_stale_ai_news(run_date)

        day_records: list[tuple[DigestEntry, RealmClassification, Path]] = []
        for entry in entries:
            classification = classify_realm_and_concepts(
                entry,
                configured_realms=self.settings.obsidian_realms,
                ai_news_realm_name=self.settings.ai_news_realm_name,
                ai_news_sources=self.settings.ai_news_sources,
            )
            note_path = self._write_paper_note(entry, classification, run_date)
            day_records.append((entry, classification, note_path))
            logger.info(
                "Synced %s to Obsidian [%s / %s]: %s (concepts=%s)",
                "AI News" if classification.is_ephemeral_news else "paper",
                classification.primary_realm,
                classification.subtopic,
                note_path.name,
                classification.concepts,
            )

        all_papers = self._collect_notes_from_dir(self.papers_dir)
        today_news = self._collect_notes_from_dir(self.news_dir)
        self._write_daily_note(all_papers, today_news, run_date)
        realm_to_subtopics = self._rebuild_subtopic_mocs(all_papers, today_news)
        realm_counts = self._rebuild_realm_mocs(all_papers, today_news, realm_to_subtopics, run_date)
        hub_path = self._rebuild_knowledge_hub(realm_counts, realm_to_subtopics, all_papers, today_news)
        logger.info(
            "Obsidian Vault synced at %s (%d new item(s), %d permanent paper(s), %d today's AI News across %d realm(s)).",
            self.base_dir,
            len(day_records),
            len(all_papers),
            len(today_news),
            len(realm_counts),
        )
        return hub_path
