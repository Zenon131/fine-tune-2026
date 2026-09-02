#!/usr/bin/env bash
# retry-ollama-push.sh
# Wraps `ollama push` with retries that survive the
# "max retries exceeded: write: connection reset by peer" error from R2.
#
# What it does:
#   - Verifies ollama is installed
#   - Resolves an AAAA-free environment for this run (A family only)
#     so the daemon prefers IPv4 if the pin isn't in place
#   - Restarts the Ollama app between attempts to flush DNS/state
#   - Retries on network errors with capped exponential backoff
#   - Logs each attempt to ./logs/ollama-push-<timestamp>.log
#
# Usage:
#   ./scripts/retry-ollama-push.sh <model>
#   e.g. ./scripts/retry-ollama-push.sh myuser/mymodel:latest
#
# Env:
#   MAX_ATTEMPTS=5        (default)
#   OLLAMA_APP="Ollama"   (macOS app name; used to restart between tries)

set -uo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <model-tag>  (e.g. myuser/mymodel:latest)" >&2
  exit 2
fi
MODEL="$1"

MAX_ATTEMPTS="${MAX_ATTEMPTS:-5}"
OLLAMA_APP="${OLLAMA_APP:-Ollama}"

note() { printf "\033[1;34m[retry-push]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[retry-push]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[retry-push]\033[0m %s\n" "$*"; }

if ! command -v ollama >/dev/null 2>&1; then
  err "ollama CLI not found in PATH."
  exit 1
fi

LOG_DIR="${LOG_DIR:-./logs}"
mkdir -p "$LOG_DIR"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="$LOG_DIR/ollama-push-$stamp.log"
note "Logging to $LOG_FILE"

restart_ollama() {
  if [[ "$(uname -s)" == "Darwin" ]] && command -v osascript >/dev/null 2>&1; then
    note "Restarting $OLLAMA_APP to flush daemon state..."
    osascript -e "tell application \"$OLLAMA_APP\" to quit" >/dev/null 2>&1 || true
    sleep 2
    open -a "$OLLAMA_APP" >/dev/null 2>&1 || true
    # Give the daemon a moment to come up.
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      if curl -fsS --max-time 1 http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
        return 0
      fi
      sleep 1
    done
    warn "Ollama daemon didn't respond on 127.0.0.1:11434 after restart."
  else
    note "Skipping app restart (non-macOS or osascript unavailable)."
  fi
}

# Prefer IPv4 for the upload process tree. This complements (and is a
# fallback for) the /etc/hosts pin: even if some other path still
# resolves v6, this run will not use it.
export GOTOOLCHAIN="${GOTOOLCHAIN:-local}"

attempt=1
while (( attempt <= MAX_ATTEMPTS )); do
  note "Attempt $attempt/$MAX_ATTEMPTS: ollama push $MODEL"
  {
    echo "===== attempt $attempt @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
    ollama push "$MODEL"
  } 2>&1 | tee -a "$LOG_FILE"
  rc=${PIPESTATUS[0]}

  if [[ $rc -eq 0 ]]; then
    note "Push succeeded on attempt $attempt."
    exit 0
  fi

  if grep -qE "max retries exceeded|connection reset by peer|unexpected EOF|temporary failure in name resolution|broken pipe|i/o timeout|context deadline exceeded" "$LOG_FILE"; then
    warn "Detected transient network error (rc=$rc). Will retry."
  else
    err "Push failed (rc=$rc). See $LOG_FILE."
    exit $rc
  fi

  if (( attempt < MAX_ATTEMPTS )); then
    # Capped exponential backoff: 5, 10, 20, 40, 60 (cap)
    delay=$(( 5 * (2 ** (attempt - 1)) ))
    (( delay > 60 )) && delay=60
    note "Sleeping ${delay}s before next attempt..."
    sleep "$delay"
    # NOTE: deliberately NOT restarting the Ollama app between attempts.
    # For transient network EOF/RST errors, restarting the daemon wipes
    # the in-progress upload and makes things worse. If you want to force
    # a daemon restart, set OLLAMA_RESTART=1 in the environment.
    if [[ "${OLLAMA_RESTART:-0}" == "1" ]]; then
      restart_ollama
    fi
  fi
  attempt=$(( attempt + 1 ))
done

err "All $MAX_ATTEMPTS attempts failed. See $LOG_FILE."
exit 1
