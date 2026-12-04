# mac_ai_mail_digest

A fully local, privacy-first macOS AI Research Digest agent powered by **Apple Mail (`Mail.app`)**, **[Deep Learning Monitor (`deeplearn.org`)](https://deeplearn.org)**, **Ollama (Local LLM)**, and **Obsidian Knowledge Graph**.

## What It Does
1. **macOS Mail.app Ingestion (`mail_fetcher.py`):** Syncs & reads recent emails via AppleScript (`osascript`), decodes RFC 2822 MIME HTML, unwraps Google Scholar links, strips tracking/junk links, pre-filters ads & personal threads, and optionally moves confirmed promotional emails to Mail.app Trash.
2. **DeepLearn.org ArXiv Monitor (`deeplearn_fetcher.py`):** Automatically fetches fresh ArXiv papers for configured research keywords (e.g., `SLAM`, `robotics`, `Autonomous Vehicle`).
3. **Two-Stage Local LLM Pipeline (`llm_pipeline.py`):**
   - **Stage 1 (Fast Triage):** Strict JSON structured output via Ollama to score relevance and select up to 5 high-signal article/paper links per email (with guaranteed priority handling for `Latent Space` / `[AINews]` / `AI Fire`).
   - **Stage 2 (Detailed Walkthrough):** Reads full ArXiv PDFs (`PyMuPDF`), web articles (`trafilatura`), or public OpenAlex abstracts (fallback for 403/paywalled publishers) and writes a condensed English research walkthrough with Mermaid pipeline diagrams, LaTeX equations, experimental tables, and ablations.
4. **Obsidian Vault Knowledge Graph (`obsidian_exporter.py`):**
   - Organizes notes into `00_AI_Knowledge_Hub.md` → `Realms/` → `Subtopics/` → `Papers/` & `News/` ↔ `Concepts/` + `Daily/`.
   - Keeps permanent research papers in topic Realms (`LLM & Agents`, `Computer Vision`, `Robotics & Embodied AI`, `Graph & ML Theory`, `SLAM`) while resetting ephemeral daily `AI News` every morning.
5. **Background Automation (`launchd`):** Runs automatically every morning on macOS with `caffeinate -i`, incremental SQLite/Obsidian persistence, and native macOS notifications.

## Project Structure

```text
MailManager/
├── main.py                              # End-to-end CLI orchestrator
├── requirements.txt                     # Python 3.11+ dependencies
├── .env.example                         # Environment configuration template
├── mac_ai_mail_digest/
│   ├── config.py                        # Pydantic settings & logging
│   ├── mail_fetcher.py                  # AppleScript Mail.app fetcher + pre-filter + safe trash
│   ├── deeplearn_fetcher.py             # deeplearn.org ArXiv paper monitor
│   ├── article_scraper.py               # Redirect resolver, Trafilatura, PyMuPDF, OpenAlex fallback
│   ├── llm_pipeline.py                  # Ollama Stage 1 (JSON) & Stage 2 (Mini-Paper Markdown)
│   ├── digest_exporter.py               # Daily Markdown report & SQLite history
│   └── obsidian_exporter.py             # Obsidian Hub -> Realms -> Subtopics -> Papers/News sync
├── scripts/
│   └── run_daily_digest.sh              # Daily runner with caffeinate & macOS notification
└── launchd/
    └── com.local.mac-ai-mail-digest.plist
```

## Quick Start (macOS / Apple Silicon)

### 1. Install Ollama & Pull a Local Model
```bash
brew install ollama
brew services start ollama

# Recommended for 8GB Unified Memory (Apple M1/M2/M3):
ollama pull qwen2.5:3b

# Optional for 16GB+ RAM Macs:
# ollama pull qwen2.5:7b
```

### 2. Setup Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` to set `OBSIDIAN_VAULT_PATH` and adjust `TRIAGE_MODEL`, `DEEP_READ_MODEL`, `DEEPLEARN_KEYWORDS`, and `AUTO_TRASH_PROMOS`.

### 3. Run
```bash
# Instant offline smoke test (mock emails + mock LLM):
python main.py --dry-run --mock-llm

# Preview Mail.app + deeplearn.org filtering without scraping or writing DB:
python main.py --hours 24 --limit-emails 10 --inspect-only

# Run only deeplearn.org ArXiv monitor:
python main.py --sources deeplearn --deeplearn-max 3

# Run full pipeline (Mail.app + deeplearn.org -> SQLite + Obsidian):
python main.py --hours 24
```

### 4. Schedule Daily Background Runs (`launchd`)
From the repository root, substitute your actual project path and load the LaunchAgent:
```bash
mkdir -p ~/Library/LaunchAgents output/logs
sed "s|/path/to/MailManager|${PWD}|g" launchd/com.local.mac-ai-mail-digest.plist \
  > ~/Library/LaunchAgents/com.local.mac-ai-mail-digest.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.mac-ai-mail-digest.plist
```
