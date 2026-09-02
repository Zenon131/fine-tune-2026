#!/bin/bash
# Retry pushing ines-1.6 to the Ollama registry until it succeeds.
# Cloudflare R2 has been flaky — this will keep trying with backoff.

MODEL="${1:-zenon51/ines-1.6}"
MAX_ATTEMPTS=20
LOG="push_$(echo "$MODEL" | tr '/' '_').log"

echo "🔄 Pushing $MODEL (max $MAX_ATTEMPTS attempts)"
echo "📋 Log: $LOG"

for i in $(seq 1 $MAX_ATTEMPTS); do
    echo "--- attempt $i/$MAX_ATTEMPTS at $(date +%H:%M:%S) ---" >> "$LOG"
    ollama push "$MODEL" >> "$LOG" 2>&1
    if [ $? -eq 0 ]; then
        echo "✅ SUCCESS on attempt $i"
        echo "🎉 $MODEL is live at https://ollama.com/$MODEL"
        exit 0
    fi
    # Backoff: 60s, 90s, 120s, 150s, ... capped at 5 min
    WAIT=$((60 + i * 30))
    if [ $WAIT -gt 300 ]; then WAIT=300; fi
    echo "  retrying in ${WAIT}s..."
    sleep "$WAIT"
done

echo "❌ FAILED after $MAX_ATTEMPTS attempts. Check $LOG"
exit 1
