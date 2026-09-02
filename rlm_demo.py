"""
Ines + RLM demo: recursive language model harness for long-context queries.

This is a self-contained RLM that:
  1. Takes a long context (e.g. session log, calendar, notes) as a Python
     variable OUTSIDE the prompt (the RLM key insight from MIT CSAIL).
  2. Loads it into a sandboxed exec() environment so the model can write
     Python to inspect it (peek, grep, slice, recurse).
  3. Calls Ines to plan REPL steps, then calls Ines again to execute them
     and synthesize a final answer.

No external deps beyond ollama being installed locally.
Run:  python3 rlm_demo.py
"""
import argparse
import json
import textwrap
import time
import urllib.request


# ---------- Ollama client ----------
def ollama_complete(model: str, prompt: str, system: str = "", timeout: int = 300) -> str:
    """Non-streaming completion."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.5, "top_p": 0.9, "num_predict": 800},
    }
    if system:
        payload["system"] = system
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()).get("response", "").strip()


# ---------- The RLM sandbox ----------
# This is the "REPL" the model writes code into. We use a simple dict of
# helpers the model can call: peek(), grep(), slice_window(), word_count().
# All operate on the `context` variable that was injected at startup.

SANDBOX_HELPERS = """
# Available helpers (use these instead of reading `context` directly when possible):
#   peek(text, n=300)        -> first n chars of text
#   grep(pattern, text, ctx=80) -> list of (line_num, snippet) matches
#   slice_window(text, line, ctx=2) -> 2*ctx+1 lines around `line`
#   word_count(text)         -> int
#   lines(text)              -> int
#   find_section(text, heading) -> text starting at `heading:` line
#   recent_n(text, n=5)      -> last n lines
#   time_window(text, start, end) -> lines whose first col matches HH:MM between start..end
#
# The variable `context` is available — it's a single big string.
# `print()` output is captured and returned to you as 'console_output'.
"""


def make_sandbox(context: str) -> dict:
    """Create a fresh sandbox with the context loaded and the helpers bound."""
    import re
    import json
    import re as _re  # alias for re in case model uses bare 're'

    def peek(text="", n=300):
        if not text:
            text = context
        return text[:n]

    def grep(pattern, text="", ctx=80):
        if not text:
            text = context
        out = []
        for i, line in enumerate(text.splitlines(), 1):
            if re.search(pattern, line, re.IGNORECASE):
                start = max(0, line.lower().find(pattern.lower()) - ctx)
                snippet = line[max(0, start - 20) : start + len(pattern) + ctx]
                out.append((i, snippet))
                if len(out) >= 10:
                    break
        return out

    def slice_window(text, line, ctx=2):
        if isinstance(text, int):
            line = text
            text = context
        lines = text.splitlines()
        start = max(0, line - 1 - ctx)
        end = min(len(lines), line + ctx)
        return "\n".join(f"{i+1:4d}: {l}" for i, l in enumerate(lines[start:end], start))

    def word_count(text=""):
        if not text:
            text = context
        return len(text.split())

    def lines(text=""):
        if not text:
            text = context
        return len(text.splitlines())

    def find_section(heading, text=""):
        if not text:
            text = context
        for line in text.splitlines():
            if heading.lower() in line.lower():
                idx = text.index(line)
                # Return this line + next 5
                return text[idx : idx + 500]
        return f"(section '{heading}' not found)"

    def recent_n(n=5, text=""):
        if not text:
            text = context
        return "\n".join(text.splitlines()[-n:])

    def time_window(start, end, text=""):
        if not text:
            text = context
        out = []
        for line in text.splitlines():
            # Match HH:MM at start of line
            m = re.match(r"\s*(\d{1,2}):(\d{2})", line)
            if m:
                hh, mm = int(m.group(1)), int(m.group(2))
                mins = hh * 60 + mm
                s, e = parse_hhmm(start), parse_hhmm(end)
                if s <= mins <= e:
                    out.append(line)
        return "\n".join(out)

    def parse_hhmm(s):
        h, m = s.split(":")
        return int(h) * 60 + int(m)

    return {
        "context": context,
        "peek": peek,
        "grep": grep,
        "slice_window": slice_window,
        "word_count": word_count,
        "lines": lines,
        "find_section": find_section,
        "recent_n": recent_n,
        "time_window": time_window,
        # Pre-import common modules so the model can use them
        "re": re,
        "json": json,
        "string": _re,  # alias
    }


def run_in_sandbox(code: str, sandbox: dict, timeout_s: int = 5) -> tuple:
    """Execute model-written Python in the sandbox. Returns (output, error)."""
    import io
    import contextlib

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, sandbox, {})
    except Exception as e:
        return buf.getvalue(), f"{type(e).__name__}: {e}"
    return buf.getvalue(), None


# ---------- The RLM itself ----------
RLM_SYSTEM_PROMPT = """You are Ines, a recursive language model. The user's context is loaded into a Python REPL as the variable `context`. You can write Python code to inspect, slice, and recurse over the context.

Each turn you will:
1. Decide if you need more info (write Python) OR if you can answer (write ANSWER: ...)
2. If you write Python, the harness will execute it and show you the output
3. The harness will then call you again with the output
4. Repeat until you write ANSWER:

Be efficient. Don't peek at the same thing twice. Each Python call costs a round-trip.

Available helpers (use these instead of reading `context` directly when possible):
""" + SANDBOX_HELPERS + """

Pre-imported: re, json (just use them).

Format your responses as ONE of:

OPTION A (if you need more info):
<python>
your_code_here
</python>

OPTION B (if you can answer now):
ANSWER: <your persona-consistent Ines response with 1-2 emojis, 2-4 sentences>

Example flow:
User: Where was I?
You: <python>
recent = recent_n(5)
print(recent)
</python>
Harness: <shows you the last 5 lines>
You: <python>
meeting_idx = [i for i,l in enumerate(context.split('\\n')) if 'MEETING' in l][-1]
print(slice_window(context, meeting_idx, ctx=2))
</python>
Harness: <shows the meeting line + 2 lines before/after>
You: ANSWER: Welcome back! You were editing dashboard.tsx:88 (the useFocusSession hook) and paused for standup at 11:00. Want me to drop you back in? 🚀

IMPORTANT:
- Don't use markdown code fences (```python). Use <python>...</python> tags.
- Keep Python simple. One statement per turn is fine.
- After 2-3 exec steps, just write ANSWER: — don't keep exploring forever."""


def rlm_run(model: str, user_query: str, context: str, max_steps: int = 5) -> dict:
    """Run an RLM loop: query -> plan -> execute -> recurse -> answer."""
    sandbox = make_sandbox(context)
    transcript = []
    current_prompt = f"User query: {user_query}\n\n(Reply with <python>...</python> or ANSWER: ...)"
    start = time.time()
    last_output = None
    same_output_count = 0

    for step in range(max_steps):
        t0 = time.time()
        response = ollama_complete(model, current_prompt, system=RLM_SYSTEM_PROMPT)
        dt = time.time() - t0

        # Accept either ANSWER: or an answer-shaped response
        is_answer = (
            response.startswith("ANSWER:") or
            response.startswith("**ANSWER**") or
            response.startswith("**ANSWER:") or
            # Heuristic: response looks like a final answer, not code
            (not response.startswith("<python>") and
             not response.startswith("import ") and
             not response.startswith("def ") and
             not response.startswith("print(") and
             not "```" in response and
             any(phrase in response.lower() for phrase in [
                 "you were ", "welcome back", "your last", "you've been",
                 "top ", "here's the", "here is your", "you should ",
                 "i see", "looks like", "you can ", "your top",
                 "productivity", "pattern", "let me", "let's ",
                 "## ", "**your", "your top"
             ]))
        )

        if is_answer:
            answer = response.replace("ANSWER:", "").replace("**ANSWER**", "").replace("**ANSWER:", "").strip()
            transcript.append({"step": step + 1, "type": "answer", "content": answer, "time_s": round(dt, 2)})
            return {
                "query": user_query,
                "answer": answer,
                "transcript": transcript,
                "total_steps": step + 1,
                "total_time_s": round(time.time() - start, 2),
            }

        # Extract python block (try multiple formats)
        if "<python>" in response:
            code = response.split("<python>", 1)[1].split("</python>", 1)[0].strip()
        elif "```python" in response:
            code = response.split("```python", 1)[1].split("```", 1)[0].strip()
        elif "```" in response:
            code = response.split("```", 1)[1].split("```", 1)[0].strip()
        elif response.startswith("import ") or "context." in response or "= context" in response or "print(" in response:
            code = response
        else:
            code = f"# Plan from model: {response[:200]}\nprint('(model returned a plan, not code)')"

        output, error = run_in_sandbox(code, sandbox)
        transcript.append({
            "step": step + 1,
            "type": "exec",
            "code": code,
            "output": output[:600],
            "error": error,
            "time_s": round(dt, 2),
        })

        # Loop detection: if output is identical to last step, force termination
        if output == last_output:
            same_output_count += 1
        else:
            same_output_count = 0
        last_output = output

        if same_output_count >= 1:
            # Force the model to converge
            current_prompt = (
                f"User query: {user_query}\n\n"
                f"You've already seen this output. STOP exploring and write your final answer now.\n\n"
                f"Format: ANSWER: <your Ines response, 2-4 sentences, 1-2 emojis>"
            )
        elif error:
            current_prompt = f"User query: {user_query}\n\nYour code errored:\n{error}\n\nFix it or write ANSWER: ..."
        else:
            current_prompt = (
                f"User query: {user_query}\n\n"
                f"Code output:\n{output[:800]}\n\n"
                f"You have {max_steps - step - 1} steps left. If you have enough info, write ANSWER: now. "
                f"Otherwise, write <python>...</python> for more exploration."
            )

    # Timeout: return whatever we have
    final = "I explored the context but didn't converge. Based on what I saw: the user wants help with '" + user_query + "'."
    return {
        "query": user_query,
        "answer": final,
        "transcript": transcript,
        "total_steps": max_steps,
        "total_time_s": round(time.time() - start, 2),
    }


# ---------- Demo contexts ----------
DEMO_CONTEXTS = {
    "interruption_recovery": {
        "query": "Where was I? I just got back from a meeting.",
        "context": """SESSION LOG (last 4 hours):
09:00 - VS Code | /Users/jw/projects/ines/api/v1/chat.py:142 | editing generate_response
09:24 - VS Code | chat.py:152 | added streaming flag
09:51 - Slack | #ines-eng | pricing tier doc ready for review
10:03 - Notion | Q3 OKRs | drafting "Calibrate Cognitive Twin" objective
10:17 - Figma | onboarding-v3 | repositioning tooltip bubble
10:42 - VS Code | dashboard.tsx:88 | started useFocusSession hook
11:00 - [MEETING START] standup, 15 min
11:18 - [RETURNED FROM MEETING] Cursor is in VS Code at dashboard.tsx:88""",
    },
    "cognitive_twin": {
        "query": "What are my top 3 productivity patterns from the last two weeks?",
        "context": """PAST 14 DAYS OF NOTES:
1. mon 8am - brain fog, skip coffee - caffeine makes it worse
2. tue deadline hit - 2hr sprint works when deadline is real
3. wed - lights off deep work - dim lighting + 90min blocks
4. thu scattered - 5 meetings, no progress
5. fri figma flow - design days should be Figma-only, no slack
6. weekend - recharged
7. mon again - 2hr sprint worked
8. tue - 3pm slump, need movement break
9. wed - shipped cognitive twin v0.1!
10. thu - 6 meetings, burned out
11. fri - solo day, built onboarding v3 in 4 hours
12. mon - 2hr sprint worked
13. tue - 3pm walk saved me
14. wed - 8h flow state, lights off, no meetings""",
    },
    "multi_source": {
        "query": "What should I actually work on today, given my calendar, my todos, and my energy?",
        "context": """CALENDAR (today + this week):
- Mon 9am: standup (15m)
- Mon 11am-1pm: deep work block
- Mon 2pm: design review
- Tue 10am: 1:1 with manager
- Tue 11am-3pm: open coding
- Wed: NO MEETINGS (rare!)
- Thu 10am-2pm: 4 back-to-back meetings
- Fri: Figma-only day (self-imposed rule)

SLACK (23 unread):
- 4 from #ines-eng
- 2 DMs (Sarah, Mike)
- 17 from random channels (low priority)

NOTION TODO (today):
- [ ] Finish cognitive twin calibration doc
- [ ] Review Sarah's pricing copy
- [ ] 1:1 prep notes for manager
- [ ] Block Friday for design work
- [ ] Respond to Mike re: forecast

ENERGY/FOCUS:
- Took meds 8am, peak focus window ending in 2hr
- Yesterday: 5h deep work, felt great
- Today: 1h in, scattered (slack already interrupted twice)""",
    },
}


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="zenon51/ines-1.6")
    parser.add_argument("--scenario", default="all", help="all, or one of: interruption_recovery, cognitive_twin, multi_source")
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--out", default="rlm_demo.json")
    args = parser.parse_args()

    scenarios = list(DEMO_CONTEXTS.keys()) if args.scenario == "all" else [args.scenario]
    results = []
    for s in scenarios:
        d = DEMO_CONTEXTS[s]
        print(f"\n{'='*70}\n🤖 RLM run: {s}\n{'='*70}")
        print(f"Query: {d['query']}\n")
        r = rlm_run(args.model, d["query"], d["context"], max_steps=args.max_steps)
        results.append({"scenario": s, **r})

        print(f"\n📜 Transcript ({r['total_steps']} steps, {r['total_time_s']}s):")
        for t in r["transcript"]:
            if t["type"] == "exec":
                err = f" ❌ {t['error']}" if t["error"] else ""
                print(f"  step {t['step']} [exec {t['time_s']}s]{err}")
                # Truncate code for display
                code_disp = t["code"].replace("\n", "\n    ")[:200]
                print(f"    code: {code_disp}")
                out_disp = t["output"].replace("\n", "\n    ")[:200]
                print(f"    out:  {out_disp}")
            else:
                print(f"  step {t['step']} [answer {t['time_s']}s]")
        print(f"\n💬 ANSWER: {r['answer']}\n")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"💾 Saved to {args.out}")


if __name__ == "__main__":
    main()
