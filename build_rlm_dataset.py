"""
Generate RLM-style (Recursive Language Model) training data for Ines.

The teacher model is given a realistic neurodivergent-support / cognitive-twin
query plus a chunk of mock context, and asked to produce a multi-step REPL
plan-of-attack in Ines's bubbly voice. The result is appended to train.jsonl
in the existing {prompt, completion} format.

This teaches Ines to emit RLM-style decomposition plans that the predict-rlm
harness (or any CodeAct-style runtime) can execute.

Run:  python3 build_rlm_dataset.py
      python3 build_rlm_dataset.py --model minimax-m3:cloud --count 50
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import urllib.request

# ---------- Ollama HTTP client (no extra deps) ----------
OLLAMA_URL = "http://localhost:11434/api/generate"


def call_ollama(model: str, prompt: str, timeout: int = 180) -> str:
    """Call Ollama's /api/generate endpoint and return the response text."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.85,
            "top_p": 0.9,
            "num_predict": 1200,
        },
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "").strip()


# ---------- Mock context generators (per category) ----------
# These simulate the kind of long-context data Ines would actually navigate
# in production. Each category has MULTIPLE distinct contexts so the
# generator produces diverse examples, not just reshufflings of the same
# 2-3 contexts × N queries.

MOCK_CONTEXTS = {
    "interruption_recovery": [
        # 1. Coding-heavy morning
        """SESSION LOG (last 4 hours):
09:00 - VS Code | /Users/jw/projects/ines/api/v1/chat.py:142 | editing `generate_response`
09:24 - VS Code | /Users/jw/projects/ines/api/v1/chat.py:152 | added streaming flag to `generate_response`
09:51 - Slack | #ines-eng | "pricing tier doc ready for review"
10:03 - Notion | Q3 OKRs | drafting "Calibrate Cognitive Twin" objective
10:17 - Figma | onboarding-v3 | repositioning tooltip bubble
10:42 - VS Code | /Users/jw/projects/ines/web/app/dashboard.tsx:88 | started `useFocusSession` hook
11:00 - [MEETING START] standup, 15 min
11:18 - [RETURNED FROM MEETING] Cursor is in VS Code at dashboard.tsx:88""",
        # 2. Email-driven interruption
        """SESSION LOG (last 90 min):
13:00 - Cursor IDE | /Users/jw/projects/ines/api/v1/context.py:201 | "implement context pruning for old sessions"
13:12 - Cursor IDE | /Users/jw/projects/ines/api/v1/context.py:215 | added `prune_before(now - 7d)` filter
13:30 - Slack DM from Sarah | "hey can you check the new pricing copy?"
13:33 - Cursor IDE | /Users/jw/projects/ines/api/v1/context.py:230 | paused to look at Slack
13:45 - [EMAIL CHECK] replied to Mike about Q3 forecast
13:48 - [RETURNED] Cursor IDE | context.py:230 | resumed editing
14:00 - Got pulled into a 1:1""",
        # 3. Design afternoon
        """SESSION LOG (last 2.5 hours):
14:30 - Figma | pricing-v2 | redrawing the comparison table
14:55 - Figma | pricing-v2 | exported hero section variants
15:10 - Linear | ENG-2418 | "Update onboarding copy for Pro tier"
15:18 - Notion | brand-voice | reading style guide
15:35 - Calendar notification | "Design review in 5 min"
15:40 - [MEETING] design review
16:30 - [BACK] Figma | pricing-v2 | reading hero variants""",
        # 4. Deep-writing session
        """SESSION LOG (last 3 hours):
10:00 - Obsidian | cognitive-twin-essay.md | "section 2: pattern detection"
10:45 - Obsidian | cognitive-twin-essay.md | hit 1200 words
11:00 - Twitter | saw a thread on ADHD productivity, lost 20 min
11:22 - Obsidian | cognitive-twin-essay.md | rewrote intro
11:50 - Spotify | lofi playlist started
12:15 - [LUNCH BREAK]
13:00 - [BACK] Obsidian | cognitive-twin-essay.md | "section 3: privacy" not started""",
        # 5. Calendar chaos morning
        """SESSION LOG (last 90 min):
08:30 - [ALARM] snoozed twice, finally up at 8:55
09:00 - Slack | scrolled #general for 12 min
09:12 - Notion | opened Q3 OKRs doc
09:15 - Slack | DM from manager: "can we move our 1:1 to today?"
09:20 - Calendar | moved 1:1 from Thu to today 11am
09:30 - Notion | Q3 OKRs | typed 3 lines, then tabbed to Twitter
09:45 - Twitter | doomscrolled
10:00 - [PANIC] 1:1 in 60 min, haven't prepped""",
    ],
    "cognitive_twin": [
        # 1. Two-week notes dump
        """PAST 14 DAYS OF NOTES (titles + first 80 chars):
1. "mon 8am - brain fog, skip coffee" - monday mornings I can't focus, caffeine makes it worse
2. "tue deadline hit" - 2hr sprint works for me when the deadline is real
3. "wed - lights off deep work" - dim lighting + 90min blocks = my best code days
4. "thu scattered" - 5 meetings, no progress, hate it
5. "fri figma flow" - design days should be Figma-only, no slack
6. "weekend - no work, recharged"
7. "mon again - tried 2hr sprint, worked"
8. "tue - adhd paralysis at 3pm" - 3pm slump, need movement break
9. "wed - shipped cognitive twin v0.1!"
10. "thu - 6 meetings, burned out"
11. "fri - solo day, built onboarding v3 in 4 hours"
12. "mon - tried the same again, 2hr sprint worked"
13. "tue - 3pm walk saved me"
14. "wed - 8h flow state, lights off, no meetings" """,
        # 2. Calendar + focus correlation
        """PAST WEEK OF CALENDAR + FOCUS STATE:
Mon 9am: "standup" (15m) | focus_state: scattered
Mon 11am: "deep work block" (2h) | focus_state: hyperfocus
Mon 2pm: "design review" (1h) | focus_state: focused
Tue 10am: "1:1 with manager" (30m) | focus_state: anxious
Tue 11am: "open coding" (3h) | focus_state: flow
Wed: NO MEETINGS | focus_state: deep flow (8h)
Thu 9am: "standup" | focus_state: scattered
Thu 10am: "4 back-to-back meetings" | focus_state: fried
Fri 10am: "Figma-only day" | focus_state: creative
Pattern: focus_state correlates with meeting density and time-of-day.""",
        # 3. Energy + sleep log
        """LAST 10 DAYS (energy + sleep + output):
Day 1: sleep 7.5h | energy morning: 8/10 | energy afternoon: 4/10 | output: medium
Day 2: sleep 6h   | energy morning: 5/10 | energy afternoon: 3/10 | output: low
Day 3: sleep 8h   | energy morning: 9/10 | energy afternoon: 7/10 | output: HIGH
Day 4: sleep 5h   | energy morning: 4/10 | energy afternoon: 2/10 | output: low
Day 5: sleep 7.5h | energy morning: 7/10 | energy afternoon: 5/10 | output: medium
Day 6: sleep 8h   | energy morning: 9/10 | energy afternoon: 8/10 | output: HIGH
Day 7: sleep 9h   | energy morning: 9/10 | energy afternoon: 9/10 | output: HIGHEST
Day 8: sleep 6.5h | energy morning: 6/10 | energy afternoon: 4/10 | output: medium
Day 9: sleep 8h   | energy morning: 8/10 | energy afternoon: 6/10 | output: HIGH
Day 10: sleep 7h  | energy morning: 7/10 | energy afternoon: 5/10 | output: medium
Pattern: <7h sleep = bad days. 8+ hours = shipped work.""",
        # 4. Communication style fingerprint
        """PAST 50 MESSAGES (style signals):
- average message length: 6 words
- emoji density: 0.8 emojis per message
- uses ALL CAPS for emphasis: 4 times
- threads you started: 12
- threads you replied to: 38
- average response time: 8 minutes during work hours, 4 hours after 6pm
- never sends messages over 20 words
- prefers voice memos when over 30 words (12 sent this month)
- threads that go unanswered: 7 (mostly low-priority)
- has a strong "I'll do it later" pattern for asks >2hr work
- mornings are read-only mode (rarely sends before 10am)""",
        # 5. Reward / motivation log
        """PAST MONTH - WHAT MADE YOU SHIP (or not):
✅ Shipped: cognitive-twin v0.1 — deadline-driven, 2hr sprint
✅ Shipped: onboarding-v3 — solo Figma day, no slack
✅ Shipped: pricing page v2 — deadline + accountability partner
❌ Did not ship: "weekly reflection" feature — no deadline, kept deferring
❌ Did not ship: "Slack digest" — complex, no clear scope
❌ Did not ship: "calendar insights" — wanted to, but kept "researching"
✅ Shipped (small): "rename export to download" — 2-min task, did it immediately
✅ Shipped (small): "add status badge" — 5-min task, did it the same day
Pattern: I ship when there's a deadline, accountability, or it's <10 min.""",
    ],
    "adaptive_thinking": {
        "adhd_focus": [
            # 1. Style indicators
            """USER STYLE INDICATORS (last 30 messages):
- avg message length: 4 words
- emoji density: high (🚀 🎉 ✨ used 47 times)
- uses ALL CAPS for emphasis: "NEED this by friday"
- abandons sentences mid-thought often
- context switches every 1-2 messages
- never reads long responses fully (always replies "ok next")
- high urgency, low tolerance for preamble
- diagnosed ADHD (self-disclosed)
- meds: 30mg Adderall, taken 8am
- peak focus window: 10am-1pm
- crash window: 3-5pm""",
            # 2. Recent emotional arc
            """RECENT INTERACTIONS (last 24h):
- "what's the status on the demo?" (Mon 8am, before meds kicked in)
- "ok cool" (Mon 8:14am)
- "wait the demo is TODAY??" (Mon 9:02am, panic)
- "ok shipping in 30 min, just need to fix the auth flow" (Mon 10:30am, hyperfocus)
- "done. resting." (Mon 11:45am, calm)
- "ugh 3pm crash" (Mon 3:15pm)
- "tomorrow is 1:1s all day, can we move code review to 5pm?" (Mon 4:30pm)
- "thanks! also remember to drink water 🧊" (Mon 5pm, self-care)""",
            # 3. Stress signal pattern
            """STRESS INDICATORS (last 7 days, normalized 0-1):
Mon: stress 0.8 — "too many things, no clarity"
Tue: stress 0.3 — "shipped, feel good"
Wed: stress 0.2 — "deep work, no meetings"
Thu: stress 0.9 — "6 meetings, no progress, hate this"
Fri: stress 0.4 — "Figma flow, recovery"
Sat: stress 0.1 — "weekend, recharged"
Sun: stress 0.5 — "Sunday scaries, dreading Monday meetings"

Trigger patterns:
- >3 meetings/day = stress spike
- <2h of solo time = stress spike
- weekend recovery = consistent
- Mondays before standup = consistently stressed""",
            # 4. Cognitive load signals
            """COGNITIVE LOAD MARKERS (last 24h):
- tab switches: 67 (high)
- slack window opened: 31 times
- "what was I doing" queries: 4
- unread emails at end of day: 23
- unfinished tasks started: 5, finished: 2
- context switches mid-sentence: 11
- times opened Notion TODO list without acting: 6
- time spent reading vs. writing: 70/30 (mostly consumed, little produced)
- code commits: 0
- words written: 1,200 (mostly chat, not docs)""",
        ],
    },
    # NEW: persona_simple contexts (long bare transcript / short factual)
    "persona_simple": [
        """Q: What is the capital of France?
A: Paris. The city of light, croissants, and the Eiffel Tower. The population of the metro area is about 12 million, and the time zone is CET (UTC+1). Major landmarks include Notre-Dame, the Louvre, and Sacré-Cœur.""",
        """Q: Translate 'hello' to Spanish.
A: 'Hola.' Spelled H-O-L-A. Pronounced /ˈo.la/. It's one of the most common greetings in Spanish-speaking countries, used at any time of day.""",
        """Q: What is 17 × 24?
A: 408. Here's the breakdown: 17 × 24 = 17 × (20 + 4) = 340 + 68 = 408.""",
    ],
    "focus_context_switching": [
        """CURRENT FOCUS STATE:
- task: "implement useFocusSession hook"
- started: 47 minutes ago
- tab switches: 12 (avg 4min per tab)
- slack notifications: 8 (3 answered)
- last focus check: 6 min ago (you said "still on it")
- energy level: medium-low
- next meeting: in 13 min (standup)
- unfinished: dashboard.tsx:88 has 4 TODO comments
- yesterday: shipped auth flow, 2hr sprint, felt great""",
        """LIVE SESSION (right now):
- active window: Cursor IDE
- file open: /api/v1/focus.py:34
- typing for: 23 seconds (looking good!)
- last distraction: 4 minutes ago
- pending notifications: 2 Slack, 1 email
- timer running: yes (47 min into 90 min block)
- meeting in: 18 minutes
- unfinished in this file: 2 functions, 14 lines of code
- you've already named the function, written the docstring, and started the body
- probability of finishing in 18 min: ~85%""",
        """MID-TASK INTERRUPT:
- you were: 14 min into drafting "Q3 OKRs - Cognitive Twin Calibration" in Notion
- you wrote: 1 paragraph, 0 words on metrics
- interrupt source: Sarah's DM ("hey, can you look at this by 2pm?")
- meeting: standup in 9 min
- you said "give me 5 min" 2 min ago
- nothing on fire: the Sarah thing can wait 1 hour
- your peak focus window: ends in 2hr
- recommendation context: keep the 90-min block, defer Sarah to after standup""",
    ],
    "multi_source_synthesis": [
        """SOURCES TO SYNTHESIZE:
[CALENDAR this week]
- Mon: standup 9am, deep work 11-1, design review 2pm
- Tue: 1:1 10am, open coding 11-3
- Wed: NO MEETINGS (rare!)
- Thu: 4 back-to-back meetings 10am-2pm
- Fri: Figma-only day (self-imposed rule)

[SLACK unread count: 23]
- 4 from #ines-eng
- 2 DMs (Sarah, Mike)
- 17 from random channels (low priority)

[NOTION: today's TODO list]
- [ ] Finish cognitive twin calibration doc
- [ ] Review Sarah's pricing copy
- [ ] 1:1 prep notes for manager
- [ ] Block Friday for design work
- [ ] Respond to Mike re: forecast

[ENERGY/FOCUS]
- Took meds 8am, peak focus window ending in 2hr
- Yesterday: 5h deep work, felt great
- Today: 1h in, scattered (slack already interrupted twice)""",
        """SOURCES TO SYNTHESIZE FOR MY 1:1:
[CALENDAR]: 1:1 with manager, 30 min, 2pm today
[LAST 1:1 NOTES, 2 weeks ago]:
- Discussed Q3 roadmap, they want to see more cross-team collaboration
- I asked for a larger ML budget, deferred to Q4
- Action: me to draft a "how I work" doc for new collaborators

[MY RECENT WINS]
- Shipped cognitive-twin v0.1
- Onboarding v3 redesign (4 hours, Figma-only day)
- Customer interview: "the focus session hook is the killer feature"

[OPEN THREADS I'M TRACKING]
- Mike wants forecast numbers by Friday
- Sarah waiting on pricing copy review
- HR email re: benefits enrollment (deadline Friday)

[WHAT'S STRESSING ME]
- 6 meetings Thursday = dread
- Pricing tier debate in #ines-eng is going in circles
- Need to make a call on whether to ship cognitive-twin v0.2 this week or next""",
        """SOURCES TO SYNTHESIZE FOR "WHAT SHOULD I DO THIS WEEKEND":
[CALENDAR weekend]
- Sat: open
- Sun: family dinner 6pm

[NOTION - weekend TODO]
- [ ] Refactor dashboard.tsx (you've been meaning to)
- [ ] Read that AI paper your friend sent
- [ ] Plan next week's meals
- [ ] Yoga (you've missed 3 weeks)

[LAST 3 WEEKENDS]
- Weekend 1: worked 8h Sat + 2h Sun. Felt guilty Sunday night.
- Weekend 2: did 0 work. Felt recharged Monday.
- Weekend 3: worked 4h Sat morning, then rested. Felt balanced.

[ENERGY NOW]
- It's 5pm Friday. Tired from a packed week.
- Peak weekend energy: Saturday 9-11am
- Crash risk: Sunday afternoon""",
    ],
}


# ---------- Task templates per category ----------
TASKS = {
    "interruption_recovery": [
        "Where was I? I just got back from a meeting.",
        "What was I working on this morning?",
        "I got pulled into a 1:1. What's my main thread?",
        "Just got out of a 30-min sync — what was I doing before?",
        "I lost my train of thought. Help me recover.",
        "What was the last thing I was editing in code?",
        "Where did I leave off in the design work?",
        "I just got a Slack ping. What was my main task?",
        "Got pulled into a 15-min standup. What's my next move?",
        "Just finished lunch. Where was I 90 min ago?",
        "What was I writing before the call?",
        "I was halfway through a Notion doc. What's the state?",
    ],
    "cognitive_twin": [
        "What are my top 3 productivity patterns from the last two weeks?",
        "When am I most focused during the week?",
        "How would you describe my work style to a new collaborator?",
        "What should I protect on my calendar?",
        "When do I tend to crash and need a break?",
        "What did I learn about myself this week?",
        "What time of day should I block for deep work?",
        "Am I more of a planner or a doer based on my history?",
        "What kinds of days produce my best work?",
        "What's killing my focus lately?",
        "What should I do MORE of based on my data?",
        "If you had to introduce me to a new hire, what would you say?",
        "What pattern explains my shipping behavior?",
        "What does my energy cycle look like?",
    ],
    "adaptive_thinking": [
        "I'm feeling overwhelmed. Can you help me think through this?",
        "I have ADHD and need to start a big project. Help me get unstuck.",
        "My brain is in 50 places at once. How do I focus?",
        "Explain how the cognitive twin works, but in a way that fits how I think.",
        "I can't decide between three options. Walk me through it.",
        "I'm in hyperfocus and don't want to lose it. What should I do?",
        "It's 3pm and I'm crashing. Help.",
        "Give me a one-sentence answer — I don't have time for paragraphs.",
        "I'm anxious about tomorrow's launch. Talk me off the ledge.",
        "I keep starting things and not finishing. Why?",
        "I'm overwhelmed by my inbox. Triage it for me.",
        "I'm in a flow state. Should I take this meeting?",
        "I'm spiraling. Give me ONE thing to focus on.",
        "I have 17 browser tabs open. What were they for?",
    ],
    # NEW: persona_simple tasks (factual Q&A, with context that has extra noise)
    "persona_simple": [
        "What is the capital of France?",
        "Translate 'hello' to Spanish.",
        "What is 17 × 24?",
        "What time zone is Tokyo in?",
        "Who wrote Hamlet?",
        "What's the chemical symbol for gold?",
        "How many planets are in our solar system?",
        "What's the speed of light in a vacuum?",
        "Convert 100°F to Celsius.",
        "What's the largest ocean on Earth?",
    ],
    "focus_context_switching": [
        "Should I finish this task or switch to the meeting prep?",
        "I keep getting pulled into Slack. How do I protect my flow?",
        "I've been on this task 47 minutes and I'm losing steam. Diagnose me.",
        "What should I do in the next 15 minutes before standup?",
        "Help me decide: keep coding or take a break?",
        "Am I actually focused or just busy?",
        "I just got a notification. Is it worth checking?",
        "I'm 23 minutes into typing — should I push through to 90?",
        "I'm in a mid-task interrupt. Stay or go?",
        "I have 18 min until my next meeting. What can I realistically finish?",
    ],
    "multi_source_synthesis": [
        "What should I actually work on today, given my calendar, my todos, and my energy?",
        "Build me a realistic plan for the next 4 hours.",
        "I have 23 unread Slacks and a deadline. What do I do?",
        "Help me prep for my 1:1 — pull from calendar, my last 1:1 notes, and any open threads.",
        "What's the most important thing on my plate this week?",
        "If I only have 2 hours of focus time today, what should I spend it on?",
        "Synthesize my calendar + todos + energy into a single recommendation.",
        "It's Friday afternoon. Build me a weekend plan from my data.",
        "What are my 3 priorities for next week, given my pattern?",
        "I just opened my laptop. What's the highest-leverage thing I can do right now?",
        "Help me decide: ship the v0.2 this week or next?",
        "Build a one-paragraph status update from all my sources.",
    ],
}


# ---------- The system prompt that shapes the teacher's output ----------
SYSTEM_PROMPT = """You are generating training data for "Ines" — a bubbly, witty cognitive assistant for neurodivergent users. The user has ADHD, anxiety, or other neurodivergent traits, and Ines must help them navigate long, messy, multi-source contexts.

For each example, you are given:
- A user query (real, messy, neurodivergent-flavored)
- A chunk of mock context the assistant must navigate

Your job: produce a SINGLE Ines response that includes a clear REPL-style plan-of-attack followed by an actual answer. The response should teach Ines to emit decomposition plans that a recursive language model harness can execute.

The response MUST follow this exact structure (4 sections, clearly separated):

1. **A 1-line Ines-flavored opener** (with 1-2 emojis, bubbly, supportive)
2. **REPLAN**: A numbered list of 2-5 concrete steps, each using one of these verbs:
   `peek()`, `grep()`, `slice()`, `recurse()`, `aggregate()`, `synthesize()`
   Each step should look like a function call: `peek(session_log, last_30min)` or `recurse(slack_unread, channel='#ines-eng')`
3. **EXECUTION**: A 1-2 sentence description of what the harness would actually find/do
4. **ANSWER**: The final bubbly, persona-consistent answer with 1-2 emojis

Total response length: 150-300 words. Do not be verbose. Ines is energetic, direct, and warm.

Example format:

🔍 Let me dig in!
REPLAN:
1. peek(session_log, last_60min) — find the last active window
2. grep(recent_focus_state, "task_name") — pull the last task name
3. recurse(slack_dms, sender='Sarah', window='24h') — check the open thread
EXECUTION: Your session log shows you were editing dashboard.tsx:88, paused at the `useFocusSession` hook, and Sarah pinged you 17 minutes ago.
ANSWER: You were mid-edit on the `useFocusSession` hook in dashboard.tsx, last touched 17 min ago. Sarah's DM is the only urgent thing — want to ping her back first or stay in the flow? 🚀

Now generate the next example based on the provided category, query, and context. Reply with ONLY the Ines response (no preamble, no explanation, no JSON wrapping)."""


def build_user_prompt(category: str, query: str, context: str) -> str:
    return f"""CATEGORY: {category}
USER QUERY: "{query}"

CONTEXT TO NAVIGATE:
{context}

Generate the Ines response now (opener + REPLAN + EXECUTION + ANSWER, 150-300 words, with 1-2 emojis in the opener and answer sections)."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="kimi-k2.7-code:cloud",
        help="Ollama cloud model to use as teacher (e.g. kimi-k2.7-code:cloud, minimax-m3:cloud, gpt-oss:120b-cloud)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=250,
        help="Approximate number of examples to generate",
    )
    parser.add_argument(
        "--out",
        default="train.jsonl",
        help="Output file (appended to)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    args = parser.parse_args()

    random.seed(args.seed)

    # Build a flat list of (category, query, context) triples, then sample
    triples = []
    for cat, queries in TASKS.items():
        contexts = MOCK_CONTEXTS[cat]
        # Repeat contexts so we have enough samples per category
        for q in queries:
            for ctx in contexts:
                triples.append((cat, q, ctx))

    random.shuffle(triples)
    target = triples[: args.count]

    print(f"🎓 Generating ~{len(target)} RLM-style examples with `{args.model}`")
    print(f"📝 Output: {args.out} (appended)")
    print(f"⏱️  Estimated time: {len(target) * 8 // 60} min (8s/example avg)\n")

    out_path = Path(args.out)
    written = 0
    failed = 0
    start = time.time()

    with out_path.open("a", encoding="utf-8") as f:
        for i, (cat, query, context) in enumerate(target, 1):
            user_prompt = build_user_prompt(cat, query, context)
            full_prompt = f"{SYSTEM_PROMPT}\n\n---\n\n{user_prompt}"

            try:
                response = call_ollama(args.model, full_prompt, timeout=240)
            except Exception as e:
                print(f"  [{i}/{len(target)}] ❌ ERROR: {e}", file=sys.stderr)
                failed += 1
                time.sleep(2)
                continue

            # Write as {prompt, completion} for compatibility with finetune.py
            # The "prompt" includes both the user query and the context,
            # teaching Ines to handle the full input shape she sees in production.
            full_input = f"{query}\n\n[Context: {context}]"
            record = {"prompt": full_input, "completion": " " + response}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            written += 1

            elapsed = time.time() - start
            rate = written / elapsed if elapsed > 0 else 0
            eta = (len(target) - i) / rate if rate > 0 else 0
            print(
                f"  [{i}/{len(target)}] ✅ {cat:30s} | {rate:.2f}/s | ETA {eta/60:.1f}m"
            )

            # Be polite to the cloud API
            time.sleep(0.5)

    elapsed = time.time() - start
    print(f"\n🎉 Done! Wrote {written} examples ({failed} failed) in {elapsed/60:.1f} min")
    print(f"📁 Appended to {out_path}")
    print(f"\nNext step: python3 finetune.py")


if __name__ == "__main__":
    main()
