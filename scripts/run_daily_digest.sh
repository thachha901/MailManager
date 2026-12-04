#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${PROJECT_DIR}/output/logs"
mkdir -p "${LOG_DIR}"

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
cd "${PROJECT_DIR}"

# Ensure Ollama daemon is reachable before starting (with Flash Attention + Q8 KV cache for M1 8GB)
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  if command -v ollama >/dev/null 2>&1; then
    OLLAMA_FLASH_ATTENTION="1" OLLAMA_KV_CACHE_TYPE="q8_0" nohup ollama serve >>"${LOG_DIR}/ollama.log" 2>&1 &
    sleep 3
  fi
fi

TODAY_FILE="${PROJECT_DIR}/output/digests/daily_ai_digest_$(date +%Y_%m_%d).md"

# Use `caffeinate -i` to prevent macOS idle sleep while Local LLM finishes deep reading.
if caffeinate -i "${PROJECT_DIR}/.venv/bin/python" "${PROJECT_DIR}/main.py" --hours 24; then
  osascript -e "display notification \"Báo cáo AI Digest hôm nay đã sẵn sàng: $(basename "${TODAY_FILE}")\" with title \"mac_ai_mail_digest\""
else
  osascript -e 'display notification "Quá trình tạo AI Digest gặp lỗi. Hãy kiểm tra output/logs/." with title "mac_ai_mail_digest"'
  exit 1
fi
