"""macOS Mail.app integration via AppleScript (osascript) and email URL extraction."""

from __future__ import annotations

import email
import logging
import re
import subprocess
import time
from datetime import datetime
from email import policy
from email.message import EmailMessage
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from mac_ai_mail_digest.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Unique sentinel markers to safely serialize arbitrary MIME/HTML content from AppleScript.
_FIELD_SEP = "<<<MAC_AI_FIELD_SEP_9F3A>>>"
_RECORD_SEP = "<<<MAC_AI_RECORD_SEP_7C2E>>>"

# Regex fallback for extracting raw URLs from plain-text bodies.
_URL_REGEX = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)

# Substrings in URL path/query or anchor text that strongly indicate non-article noise links.
_JUNK_URL_KEYWORDS: tuple[str, ...] = (
    "unsubscribe",
    "optout",
    "opt-out",
    "manage-preferences",
    "manage_preferences",
    "email-preferences",
    "preferences",
    "privacy-policy",
    "privacy_policy",
    "terms-of-service",
    "terms_of_service",
    "view-in-browser",
    "webview",
    "forward-to-a-friend",
    "mailto:",
    "/wf/open",
    "/track/open",
    "list-manage.com/unsubscribe",
    "list-manage.com/profile",
    "advertise",
    "sponsor",
    "referral",
    "refer-a-friend",
    "update_op=email_library_add",
    "output=sharereader",
    "scholar.google.com/citations",
    "scholar.google.com/scholar?q=info:",
    "drive.google.com/abuse",
    "drive.google.com/drive/blockuser",
)

_JUNK_ANCHOR_TEXT_KEYWORDS: tuple[str, ...] = (
    "unsubscribe",
    "manage preferences",
    "update preferences",
    "opt out",
    "privacy policy",
    "terms of service",
    "view in browser",
    "view online",
    "advertise with us",
    "become a sponsor",
    "follow us",
    "share this",
    "lưu",
    "bản đọc nhanh",
    "hủy đăng ký",
    "chỉnh sửa thông báo",
    "báo cáo",
    "chặn người gửi",
    "ngừng theo dõi",
)

# Exact short anchor labels that indicate UI buttons rather than article titles.
_EXACT_JUNK_ANCHORS: frozenset[str] = frozenset(
    {
        "mở",
        "open",
        "save",
        "lưu",
        "share",
        "chia sẻ",
        "click here",
        "click me",
        "shop now",
        "buy now",
    }
)

# --- Rule-based Email Pre-Filter (runs BEFORE Stage 1 LLM) ---
_PERSONAL_SUBJECT_PREFIXES: tuple[str, ...] = (
    "re:",
    "fwd:",
    "fw:",
    "trả lời:",
    "chuyển tiếp:",
)

_PROMO_SUBJECT_REGEX = re.compile(
    r"("
    r"\bsave\s+\d+\s*%"
    r"|\b\d+\s*%\s*off\b"
    r"|\bblack\s+friday\b"
    r"|\bcyber\s+monday\b"
    r"|\bflash\s+sale\b"
    r"|\bhours?\s+left\b"
    r"|\bfinal\s+hours?\b"
    r"|\blast\s+chance\b"
    r"|\bsuper\s+bundle\b"
    r"|\bsale\s+ends\b"
    r"|\bpromo\s*code\b"
    r"|\bcoupon\b"
    r"|\bdiscount\b"
    r"|\bspecial\s+offer\b"
    r"|\blimited[\s-]time\s+offer\b"
    r"|giảm\s+giá|khuyến\s+mãi|ưu\s+đãi\s+đặc\s+biệt"
    r")",
    re.IGNORECASE,
)

_NON_AI_SYSTEM_SUBJECT_REGEX = re.compile(
    r"("
    r"bảng tính được chia sẻ"
    r"|tài liệu được chia sẻ"
    r"|shared\s+with\s+you"
    r"|phiếu\s+lương"
    r"|mã\s+xác\s+minh|verification\s+code|\botp\b"
    r"|password\s+reset|đặt\s+lại\s+mật\s+khẩu"
    r"|security\s+alert|cảnh\s+báo\s+bảo\s+mật"
    r"|bạn đã chia sẻ một số dữ liệu trong tài khoản google"
    r"|has\s+sent\s+you\s+money"
    r"|new\s+message\s+from"
    r"|order\s+confirmation|hóa\s+đơn|\binvoice\b|\breceipt\b"
    r")",
    re.IGNORECASE,
)

_JOB_ALERT_SUBJECT_REGEX = re.compile(
    r"("
    r"việc\s+làm\s+mới\s+nhất"
    r"|việc\s+làm\s+phù\s+hợp"
    r"|cơ\s+hội\s+ứng\s+tuyển"
    r"|\bjob\s+alert\b|\bnew\s+jobs?\s+for\s+you\b"
    r")",
    re.IGNORECASE,
)

# Hard-coded safety guardrail: emails matching any of these are NEVER auto-trashed.
_PROTECTED_NEVER_TRASH_REGEX = re.compile(
    r"("
    r"phiếu\s+lương|bảng\s+tính|has\s+sent\s+you\s+money|payment|transfer|salary"
    r"|hóa\s+đơn|\binvoice\b|\breceipt\b|\bbank\b|chuyển\s+khoản"
    r"|mã\s+xác\s+minh|verification|\botp\b|password|bảo\s+mật|security"
    r"|phd|m\.s\.|admission|interview|phỏng\s+vấn|offer\s+letter"
    r")",
    re.IGNORECASE,
)

_TRUSTED_NEWSLETTER_SENDERS: tuple[str, ...] = (
    "scholaralerts",
    "arxiv",
    "latent space",
    "latent.space",
    "latentspace",
    "[ainews]",
    "smol.ai",
    "ai fire",
    "aifire",
)

_IGNORED_SENDER_PATTERNS: tuple[str, ...] = (
    "drive-shares-dm-noreply@google.com",
    "calendar-notification@google.com",
    "no-reply@accounts.google.com",
    "discoursemail.com",
    "noreply@github.com",
    "billing@",
    "invoices@",
    "receipts@",
    "orders@",
    "shipping@",
)

_SOCIAL_NOISE_DOMAINS: tuple[str, ...] = (
    "facebook.com",
    "fb.com",
    "instagram.com",
    "tiktok.com",
    "pinterest.com",
    "snapchat.com",
    "discord.gg",
    "linkedin.com/share",
    "twitter.com/intent",
    "x.com/intent",
)

_STATIC_ASSET_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
    ".woff",
    ".woff2",
    ".mp4",
    ".mp3",
)


class MailFetchError(RuntimeError):
    """Raised when communicating with macOS Mail.app via osascript fails."""


class ExtractedLink(BaseModel):
    """A cleaned hyperlink paired with its visible anchor text from an email."""

    anchor_text: str = Field(default="(Link)")
    url: str


class EmailItem(BaseModel):
    """Normalized representation of an email retrieved from macOS Mail.app."""

    id: str = Field(..., description="Unique identifier of the email in Mail.app.")
    subject: str = Field(default="(No Subject)")
    sender: str = Field(default="Unknown")
    date_received: datetime
    plain_content: str = Field(default="")
    html_source: str = Field(default="")
    extracted_urls: list[str] = Field(default_factory=list)
    extracted_anchor_links: list[ExtractedLink] = Field(
        default_factory=list,
        description="Cleaned (Anchor Text -> URL) pairs extracted from HTML/plain body.",
    )


def extract_html_and_text_from_mime(raw_source: str, fallback_plain: str = "") -> tuple[str, str]:
    """Decode raw RFC 2822 MIME source from Mail.app into (html_body, plain_body).

    Mail.app's `source of msg` returns raw MIME (often quoted-printable or base64 encoded).
    Parsing via Python's `email` stdlib reliably decodes `text/html` and `text/plain` parts.
    """
    if not raw_source.strip():
        return "", fallback_plain

    # If the caller already passed raw HTML (e.g., from tests/mocks), return directly.
    stripped = raw_source.lstrip().lower()
    if stripped.startswith("<!doctype html") or stripped.startswith("<html"):
        return raw_source, fallback_plain

    html_parts: list[str] = []
    plain_parts: list[str] = []

    try:
        parsed: EmailMessage = email.message_from_string(raw_source, policy=policy.default)
        if parsed.is_multipart():
            for part in parsed.walk():
                content_type = part.get_content_type()
                disposition = str(part.get_content_disposition() or "").lower()
                if disposition == "attachment":
                    continue
                try:
                    payload = part.get_content()
                except Exception:
                    continue
                if not isinstance(payload, str):
                    continue
                if content_type == "text/html":
                    html_parts.append(payload)
                elif content_type == "text/plain":
                    plain_parts.append(payload)
        else:
            content_type = parsed.get_content_type()
            try:
                payload = parsed.get_content()
            except Exception:
                payload = ""
            if isinstance(payload, str):
                if content_type == "text/html":
                    html_parts.append(payload)
                else:
                    plain_parts.append(payload)
    except Exception as exc:
        logger.warning("Failed to parse MIME source cleanly (%s); falling back to raw text.", exc)
        return raw_source, fallback_plain

    decoded_html = "\n".join(html_parts).strip()
    decoded_plain = "\n".join(plain_parts).strip() or fallback_plain
    return decoded_html, decoded_plain


def unwrap_known_redirect_url(url: str) -> str:
    """Unwrap deterministic wrapper URLs (e.g., Google Scholar `/scholar_url?url=...`)."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()

    if host.startswith("scholar.google.") and parsed.path.startswith("/scholar_url"):
        target_list = parse_qs(parsed.query).get("url")
        if target_list and target_list[0].startswith(("http://", "https://")):
            return target_list[0].strip()

    return cleaned


def classify_email_prefilter(email_item: EmailItem) -> tuple[str | None, str]:
    """Classify obvious non-AI emails before Stage 1 LLM.

    Returns `(kind, reason)` where `kind` is one of:
    - `"personal"`, `"system"`, `"promo"`, `"job_alert"`, `"no_links"`
    - or `None` if the email should proceed to Stage 1 LLM triage.
    """
    subject = email_item.subject.strip()
    lower_subject = subject.lower()
    lower_sender = email_item.sender.lower()

    if any(lower_subject.startswith(prefix) for prefix in _PERSONAL_SUBJECT_PREFIXES):
        return "personal", "personal reply/forward thread (Re:/Fwd:)"

    if any(pat in lower_sender for pat in _IGNORED_SENDER_PATTERNS):
        return "system", f"ignored non-newsletter sender ({email_item.sender})"

    if _NON_AI_SYSTEM_SUBJECT_REGEX.search(subject):
        return "system", "non-AI system/personal/financial notification subject"

    if _JOB_ALERT_SUBJECT_REGEX.search(subject):
        return "job_alert", "automated job-alert email"

    if _PROMO_SUBJECT_REGEX.search(subject):
        return "promo", "promotional/discount subject"

    body_head = (email_item.plain_content or "")[:400]
    is_trusted_source = any(
        src in lower_sender or src in lower_subject for src in _TRUSTED_NEWSLETTER_SENDERS
    )
    if _PROMO_SUBJECT_REGEX.search(body_head) and not is_trusted_source:
        return "promo", "promotional/discount body opening"

    if not email_item.extracted_urls and not email_item.extracted_anchor_links:
        return "no_links", "no valid article links found"

    return None, ""


def should_skip_email_prefilter(email_item: EmailItem) -> tuple[bool, str]:
    """Fast deterministic pre-filter returning `(should_skip, reason)`."""
    kind, reason = classify_email_prefilter(email_item)
    return (kind is not None), reason


def is_safe_to_trash(
    email_item: EmailItem,
    prefilter_kind: str | None,
    *,
    include_job_alerts: bool = False,
) -> bool:
    """Strict safety check before moving any email to Mail.app Trash.

    Only confirmed promotional emails (and optionally job alerts) may be trashed.
    Personal replies, .edu senders, financial/security/payroll notices are ALWAYS protected.
    """
    allowed_kinds = {"promo"}
    if include_job_alerts:
        allowed_kinds.add("job_alert")

    if prefilter_kind not in allowed_kinds:
        return False

    lower_subject = email_item.subject.strip().lower()
    lower_sender = email_item.sender.strip().lower()
    if any(lower_subject.startswith(prefix) for prefix in _PERSONAL_SUBJECT_PREFIXES):
        return False
    if ".edu" in lower_sender:
        return False
    if _PROTECTED_NEVER_TRASH_REGEX.search(email_item.subject):
        return False

    return True


def _is_junk_url(url: str, anchor_text: str = "") -> bool:
    """Heuristically detect junk, tracking, unsubscribe, or static asset URLs."""
    cleaned_url = url.strip()
    if not cleaned_url:
        return True

    parsed = urlparse(cleaned_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return True

    lower_url = cleaned_url.lower()
    lower_path = parsed.path.lower()
    lower_host_path = f"{parsed.netloc.lower()}{lower_path}"
    lower_anchor = " ".join(anchor_text.strip().lower().split())

    if any(lower_path.endswith(ext) for ext in _STATIC_ASSET_EXTENSIONS):
        return True

    if any(kw in lower_url for kw in _JUNK_URL_KEYWORDS):
        return True

    if lower_anchor in _EXACT_JUNK_ANCHORS:
        return True

    if lower_anchor and any(kw in lower_anchor for kw in _JUNK_ANCHOR_TEXT_KEYWORDS):
        return True

    if any(domain in lower_host_path for domain in _SOCIAL_NOISE_DOMAINS):
        return True

    # Filter bare root social profile links like https://x.com/newsletter_handle
    host = parsed.netloc.lower().removeprefix("www.")
    if host in {"twitter.com", "x.com", "linkedin.com"}:
        path_segments = [seg for seg in lower_path.split("/") if seg]
        if len(path_segments) <= 1:
            return True

    return False


def extract_clean_links(html_source: str, plain_content: str = "") -> list[ExtractedLink]:
    """Extract and deduplicate candidate `(anchor_text, url)` pairs from HTML and plain text."""
    candidates: list[ExtractedLink] = []
    seen: set[str] = set()

    def _add_if_valid(raw_url: str, anchor_text: str = "") -> None:
        cleaned = raw_url.strip().rstrip(".,;)>]}")
        if _is_junk_url(cleaned, anchor_text=anchor_text):
            return
        unwrapped = unwrap_known_redirect_url(cleaned)
        if _is_junk_url(unwrapped, anchor_text=anchor_text):
            return
        if unwrapped in seen:
            return
        seen.add(unwrapped)
        clean_anchor = " ".join(anchor_text.split())[:180] or "(Plain URL)"
        candidates.append(ExtractedLink(anchor_text=clean_anchor, url=unwrapped))

    if html_source:
        try:
            soup = BeautifulSoup(html_source, "html.parser")
            for tag in soup.find_all("a", href=True):
                href = str(tag["href"]).strip()
                anchor_text = tag.get_text(" ", strip=True)
                _add_if_valid(href, anchor_text=anchor_text)
        except Exception as exc:
            logger.warning("BeautifulSoup failed while parsing HTML links: %s", exc)

    if plain_content:
        for match in _URL_REGEX.findall(plain_content):
            _add_if_valid(match)

    return candidates


def extract_clean_urls(html_source: str, plain_content: str = "") -> list[str]:
    """Extract and deduplicate candidate article URLs from email HTML and plain text."""
    return [link.url for link in extract_clean_links(html_source, plain_content)]


class MacMailFetcher:
    """Interacts with macOS Mail.app through AppleScript (`osascript`)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @staticmethod
    def _run_osascript(script: str, timeout: float = 60.0) -> str:
        """Execute an AppleScript string via subprocess and return stdout."""
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise MailFetchError(
                "`osascript` was not found. This fetcher only runs on macOS."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise MailFetchError(
                f"AppleScript execution timed out after {timeout:.0f}s."
            ) from exc

        if result.returncode != 0:
            stderr = result.stderr.strip()
            if "-1743" in stderr or "Not authorized" in stderr:
                raise MailFetchError(
                    "macOS denied Automation permission for Mail.app (-1743). "
                    "Grant permission in System Settings > Privacy & Security > Automation."
                )
            raise MailFetchError(f"osascript failed (code {result.returncode}): {stderr}")

        return result.stdout

    def sync_mail(self, wait_seconds: int | None = None) -> None:
        """Trigger Mail.app to check for new mail and wait briefly for inbox sync."""
        delay = self.settings.mail_sync_wait_seconds if wait_seconds is None else wait_seconds
        logger.info("Triggering Mail.app to check for new mail...")

        script = """
        tell application "Mail"
            check for new mail
        end tell
        """
        self._run_osascript(script, timeout=30.0)

        if delay > 0:
            logger.debug("Waiting %ds for Mail.app inbox sync to settle...", delay)
            time.sleep(delay)

    def trash_emails(self, email_ids: list[str]) -> int:
        """Move specific Mail.app inbox messages to Trash (recoverable, NOT permanently erased)."""
        numeric_ids: list[int] = []
        for raw_id in email_ids:
            try:
                numeric_ids.append(int(raw_id))
            except ValueError:
                logger.debug("Skipping non-numeric email id=%s for Mail.app trash.", raw_id)

        if not numeric_ids:
            return 0

        account_filter = (self.settings.mail_account_filter or "").replace('"', '\\"')
        id_list_applescript = ", ".join(str(i) for i in numeric_ids)

        script = f"""
        set targetIds to {{{id_list_applescript}}}
        set targetAccount to "{account_filter}"
        set trashedCount to 0

        tell application "Mail"
            if targetAccount is not "" then
                set targetMailboxes to {{mailbox "INBOX" of account targetAccount}}
            else
                set targetMailboxes to {{inbox}}
            end if

            repeat with mb in targetMailboxes
                repeat with tid in targetIds
                    try
                        set matchedMsgs to (every message of mb whose id is (tid as integer))
                        repeat with m in matchedMsgs
                            delete m
                            set trashedCount to trashedCount + 1
                        end repeat
                    end try
                end repeat
            end repeat
        end tell

        return trashedCount as string
        """

        output = self._run_osascript(script, timeout=60.0).strip()
        try:
            count = int(output)
        except ValueError:
            count = 0
        logger.info("Moved %d promotional email(s) to Mail.app Trash.", count)
        return count

    def fetch_recent_emails(
        self,
        lookback_hours: int | None = None,
        only_unread: bool | None = None,
        trigger_sync: bool = True,
        max_emails: int | None = None,
    ) -> list[EmailItem]:
        """Fetch emails received within the past N hours (or unread) from Mail.app."""
        hours = lookback_hours if lookback_hours is not None else self.settings.lookback_hours
        unread_flag = only_unread if only_unread is not None else self.settings.only_unread

        if trigger_sync:
            self.sync_mail()

        account_filter = (self.settings.mail_account_filter or "").replace('"', '\\"')
        unread_applescript = "true" if unread_flag else "false"
        max_emails_applescript = max_emails if (max_emails is not None and max_emails > 0) else 0

        logger.info(
            "Querying Mail.app (lookback=%dh, only_unread=%s, max_emails=%s, account=%s)...",
            hours,
            unread_flag,
            max_emails or "ALL",
            self.settings.mail_account_filter or "ALL",
        )

        # Locale-independent date formatting inside AppleScript prevents parsing bugs
        # across different macOS region settings.
        script = f"""
        on pad2(n)
            if n < 10 then
                return "0" & (n as string)
            else
                return (n as string)
            end if
        end pad2

        on formatISO(d)
            set y to year of d as string
            set m to my pad2(month of d as integer)
            set dy to my pad2(day of d)
            set hr to my pad2(hours of d)
            set mn to my pad2(minutes of d)
            set sc to my pad2(seconds of d)
            return y & "-" & m & "-" & dy & " " & hr & ":" & mn & ":" & sc
        end formatISO

        set cutoffDate to (current date) - ({hours} * hours)
        set onlyUnread to {unread_applescript}
        set maxEmails to {max_emails_applescript}
        set targetAccount to "{account_filter}"
        set fieldSep to "{_FIELD_SEP}"
        set recordSep to "{_RECORD_SEP}"
        set outputBlocks to {{}}

        tell application "Mail"
            if targetAccount is not "" then
                set targetMailboxes to {{mailbox "INBOX" of account targetAccount}}
            else
                set targetMailboxes to {{inbox}}
            end if

            repeat with mb in targetMailboxes
                set totalCount to count of messages of mb
                set scanLimit to 200
                if totalCount < scanLimit then
                    set scanLimit to totalCount
                end if

                set consecutiveOld to 0
                repeat with idx from 1 to scanLimit
                    if maxEmails > 0 and (count of outputBlocks) >= maxEmails then
                        exit repeat
                    end if
                    try
                        set msg to message idx of mb
                        set msgDate to date received of msg
                        if msgDate < cutoffDate then
                            set consecutiveOld to consecutiveOld + 1
                            if consecutiveOld >= 15 then
                                exit repeat
                            end if
                        else
                            set consecutiveOld to 0
                            set shouldInclude to true
                            if onlyUnread then
                                if read status of msg is true then
                                    set shouldInclude to false
                                end if
                            end if

                            if shouldInclude then
                                set msgId to (id of msg as string)
                                set msgSubj to (subject of msg as string)
                                set msgSender to (sender of msg as string)
                                set msgDateStr to my formatISO(msgDate)
                                set msgContent to ""
                                try
                                    set msgContent to (content of msg as string)
                                end try
                                set msgSource to ""
                                try
                                    -- Skip fetching raw MIME source for huge messages (>500KB, typically attachments)
                                    set msgSize to (message size of msg)
                                    if msgSize <= 524288 then
                                        set msgSource to (source of msg as string)
                                    end if
                                end try

                                set rowText to msgId & fieldSep & msgSubj & fieldSep & msgSender & fieldSep & msgDateStr & fieldSep & msgContent & fieldSep & msgSource
                                set end of outputBlocks to rowText
                            end if
                        end if
                    end try
                end repeat
            end repeat
        end tell

        set AppleScript's text item delimiters to recordSep
        set joinedOutput to outputBlocks as string
        set AppleScript's text item delimiters to ""
        return joinedOutput
        """

        raw_output = self._run_osascript(script, timeout=180.0).strip()
        if not raw_output:
            logger.info("No matching emails found in Mail.app.")
            return []

        emails: list[EmailItem] = []
        for raw_record in raw_output.split(_RECORD_SEP):
            if not raw_record.strip():
                continue
            parts = raw_record.split(_FIELD_SEP)
            if len(parts) < 6:
                logger.warning("Skipping malformed AppleScript record (expected 6 fields, got %d).", len(parts))
                continue

            msg_id, subject, sender, date_str, plain_fallback, raw_mime = parts[:6]
            try:
                date_received = datetime.strptime(date_str.strip(), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                logger.warning("Could not parse date '%s' for email id=%s; using current time.", date_str, msg_id)
                date_received = datetime.now()

            html_source, plain_content = extract_html_and_text_from_mime(
                raw_source=raw_mime,
                fallback_plain=plain_fallback,
            )
            anchor_links = extract_clean_links(
                html_source=html_source,
                plain_content=plain_content,
            )

            emails.append(
                EmailItem(
                    id=msg_id.strip(),
                    subject=subject.strip() or "(No Subject)",
                    sender=sender.strip() or "Unknown",
                    date_received=date_received,
                    plain_content=plain_content.strip(),
                    html_source=html_source,
                    extracted_urls=[link.url for link in anchor_links],
                    extracted_anchor_links=anchor_links,
                )
            )

        emails.sort(key=lambda item: item.date_received, reverse=True)
        logger.info("Fetched %d email(s) from Mail.app.", len(emails))
        return emails
