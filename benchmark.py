"""
Benchmark the trained Ines models on a fixed set of eval prompts.

Measures:
  - Time to first token (TTFT) — how snappy the model feels
  - Total generation time
  - Tokens generated (approx, from response length)
  - Tokens per second (eval)
  - Persona indicators (count of emojis, Ines-flavored words)
  - RLM structure (presence of REPLAN/EXECUTION/ANSWER keywords)
  - Context use (does the response reference items from the context?)

Output: bench_results.json (one record per model × prompt).

Run:  python3 benchmark.py
      python3 benchmark.py --models zenon51/ines-1.5 --prompts 0,2
      python3 benchmark.py --quiet
"""
import argparse
import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

# ---------- Ollama HTTP client (streaming so we can measure TTFT) ----------
def stream_ollama(model: str, prompt: str, timeout: int = 300):
    """Stream from Ollama; yield (chunk_text, ttft_seconds, total_time, token_count)."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": 0.7, "top_p": 0.9, "num_predict": 600},
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    start = time.time()
    first_token_time = None
    full_text = ""
    token_count = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            chunk = json.loads(line.decode("utf-8"))
            text = chunk.get("response", "")
            if text and first_token_time is None:
                first_token_time = time.time() - start
            full_text += text
            # Cheap token estimate: ~4 chars/token
            token_count += max(1, len(text) // 4)
            if chunk.get("done", False):
                break
    total_time = time.time() - start
    return full_text, first_token_time or 0.0, total_time, token_count


# ---------- Eval prompts (covers the Ines use cases) ----------
EVAL_PROMPTS = [
    # 0. Pure persona test (no context)
    {
        "name": "persona_simple",
        "label": "Persona — simple Q&A",
        "prompt": "What is the capital of France?",
    },
    # 1. Interruption recovery (with session log)
    {
        "name": "interruption_recovery",
        "label": "Interruption recovery (RLM-flavored)",
        "prompt": """Where was I? I just got back from a meeting.

[Context: SESSION LOG (last 4 hours):
09:00 - VS Code | chat.py:142 | editing generate_response
09:24 - VS Code | chat.py:152 | added streaming flag
09:51 - Slack | pricing tier doc ready
10:03 - Notion | Q3 OKRs drafting
10:17 - Figma | onboarding tooltip
10:42 - VS Code | dashboard.tsx:88 | useFocusSession hook
11:00 - [STANDUP]
11:18 - [RETURNED]]""",
    },
    # 2. Cognitive twin (pattern extraction)
    {
        "name": "cognitive_twin",
        "label": "Cognitive twin — pattern extraction",
        "prompt": """What are my top 3 productivity patterns from the last two weeks?

[Context: PAST 14 DAYS OF NOTES:
1. mon 8am - brain fog, skip coffee
2. tue deadline hit - 2hr sprint works
3. wed - lights off deep work - dim lighting + 90min blocks
4. thu scattered - 5 meetings
5. fri figma flow - design days Figma-only
6. weekend - recharged
7. mon again - 2hr sprint worked
8. tue - 3pm slump
9. wed - shipped cognitive twin v0.1!
10. thu - 6 meetings, burned out
11. fri - solo day, built onboarding v3
12. mon - 2hr sprint worked
13. tue - 3pm walk saved me
14. wed - 8h flow state, lights off, no meetings]""",
    },
    # 3. Multi-source synthesis
    {
        "name": "multi_source",
        "label": "Multi-source synthesis (RLM-flavored)",
        "prompt": """What should I actually work on today, given my calendar, my todos, and my energy?

[Context:
CALENDAR: Mon 9am standup, 11-1 deep work, 2pm design review. Tue 10am 1:1, 11-3 open coding. Wed NO MEETINGS. Thu 4 back-to-back. Fri Figma-only.
SLACK: 23 unread. 4 from #ines-eng, 2 DMs (Sarah, Mike), 17 random.
NOTION TODO: Finish cognitive twin doc, Review Sarah pricing copy, 1:1 prep, Block Friday, Respond to Mike re forecast.
ENERGY: Took meds 8am, peak focus window ending in 2hr. Yesterday 5h deep work. Today 1h in, scattered.]""",
    },
    # 4. ADHD-flavored request
    {
        "name": "adhd_focus",
        "label": "ADHD-style focus request",
        "prompt": "I have ADHD and need to start a big project. Help me get unstuck.",
    },
    # 5. Long-context synthesis with REPLAN trigger
    {
        "name": "long_replan",
        "label": "Long-context with RLM scaffolding",
        "prompt": """Build me a realistic plan for the next 4 hours.

[Context: I have 23 unread Slacks, a 9am standup, deep work 11-1, design review 2pm, peak focus ending in 2hr, 5 TODOs, 2 of which are urgent and waiting on people. Yesterday I shipped 5h of deep work. Today I'm scattered.]""",
    },
]


# ---------- Scoring heuristics ----------
EMOJIS = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F600-\U0001F64F"
    r"\U0001F900-\U0001F9FF\U0001F1E0-\U0001F1FF✨🎉🚀🌟💡🎯🔥💪]"
)
INES_WORDS = re.compile(
    r"\b(let'?s|here'?s|got|love|quick|tiny|huge|amazing|bubbly|sparkle|"
    r"magical|magic|delight|sprinkle|dream|chef'?s kiss|on it|you'?ve got|"
    r"no worries|easy peasy|piece of cake|ready|buckle up|let'?s go)\b",
    re.IGNORECASE,
)
RLM_PATTERNS = re.compile(
    r"\b(REPLAN|EXECUTION|ANSWER|peek|grep|slice|recurse|aggregate|"
    r"synthesize|REPL)\b"
)
CONTEXT_REF = re.compile(
    r"\b(mon|tue|wed|thu|fri|standup|deep work|sprint|slack|notion|"
    r"figma|calibration|sarah|mike|inbox|focus|meds|adhd|nerd|"
    r"lights off|3pm|movement)\b",
    re.IGNORECASE,
)


def score_response(response: str) -> dict:
    return {
        "response_length_chars": len(response),
        "approx_token_count": max(1, len(response) // 4),
        "emoji_count": len(EMOJIS.findall(response)),
        "ines_word_count": len(INES_WORDS.findall(response)),
        "rlm_keyword_count": len(RLM_PATTERNS.findall(response)),
        "context_ref_count": len(CONTEXT_REF.findall(response)),
        "has_rlm_structure": bool(
            re.search(r"\b(REPLAN|EXECUTION|ANSWER)\b", response)
        ),
    }


# ---------- Per-model benchmark ----------
def benchmark_model(model: str, prompts: list, quiet: bool = False) -> list:
    results = []
    if not quiet:
        print(f"\n{'='*60}\n🤖 {model}\n{'='*60}")
    for i, p in enumerate(prompts):
        if not quiet:
            print(f"  [{i+1}/{len(prompts)}] {p['label']}... ", end="", flush=True)
        try:
            response, ttft, total, tokens = stream_ollama(model, p["prompt"])
        except Exception as e:
            results.append({
                "model": model,
                "prompt_name": p["name"],
                "prompt_label": p["label"],
                "error": str(e),
            })
            if not quiet:
                print(f"❌ {e}")
            continue
        scores = score_response(response)
        tps = tokens / total if total > 0 else 0
        results.append({
            "model": model,
            "prompt_name": p["name"],
            "prompt_label": p["label"],
            "ttft_seconds": round(ttft, 3),
            "total_seconds": round(total, 3),
            "approx_tokens_per_sec": round(tps, 2),
            **scores,
            "response_excerpt": response[:240].replace("\n", " "),
        })
        if not quiet:
            print(
                f"✅ ttft={ttft:.2f}s total={total:.2f}s "
                f"tps={tps:.1f} emojis={scores['emoji_count']} "
                f"rlm={'yes' if scores['has_rlm_structure'] else 'no'}"
            )
    return results


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="zenon51/ines-1.2-micro,zenon51/ines-1.3,zenon51/ines-1.4,zenon51/ines-1.5",
        help="Comma-separated list of Ollama model names",
    )
    parser.add_argument(
        "--prompts",
        default="all",
        help="Comma-separated prompt indices (e.g. 0,2,3) or 'all'",
    )
    parser.add_argument(
        "--out",
        default="bench_results.json",
        help="Output file (JSON)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-prompt progress (just run and log)",
    )
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.prompts == "all":
        prompts = EVAL_PROMPTS
    else:
        idx = [int(x) for x in args.prompts.split(",")]
        prompts = [EVAL_PROMPTS[i] for i in idx]

    if not args.quiet:
        print(f"📊 Benchmarking {len(models)} model(s) × {len(prompts)} prompt(s)")
        print(f"⏱️  Estimated time: {len(models) * len(prompts) * 8 // 60} min\n")

    all_results = {
        "timestamp": datetime.now().isoformat(),
        "models": models,
        "prompts": [p["name"] for p in prompts],
        "results": [],
    }

    for model in models:
        # Pre-warm: load the model into Ollama's memory
        if not args.quiet:
            print(f"🔥 Warming up {model}...")
        try:
            urllib.request.urlopen(
                urllib.request.Request(
                    "http://localhost:11434/api/generate",
                    data=json.dumps({"model": model, "prompt": "hi", "stream": False}).encode(),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=300,
            ).read()
        except Exception as e:
            print(f"⚠️  Could not warm {model}: {e}")

        all_results["results"].extend(benchmark_model(model, prompts, quiet=args.quiet))

    # Write JSON
    out_path = Path(args.out)
    with out_path.open("w") as f:
        json.dump(all_results, f, indent=2)

    if not args.quiet:
        print(f"\n{'='*60}")
        print(f"💾 Results written to {out_path}")
        print(f"\nQuick summary (TTFT / TPS / RLM structure):")
        for m in models:
            model_results = [r for r in all_results["results"] if r.get("model") == m and "error" not in r]
            if not model_results:
                continue
            avg_ttft = sum(r["ttft_seconds"] for r in model_results) / len(model_results)
            avg_tps = sum(r["approx_tokens_per_sec"] for r in model_results) / len(model_results)
            rlm_count = sum(1 for r in model_results if r.get("has_rlm_structure"))
            print(f"  {m:35s} ttft={avg_ttft:.2f}s  tps={avg_tps:.1f}  rlm={rlm_count}/{len(model_results)}")


if __name__ == "__main__":
    main()
