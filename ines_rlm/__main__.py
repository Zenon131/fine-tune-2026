"""
CLI entry point for ines_rlm.

Usage:
  python -m ines_rlm                                  # run all demos
  python -m ines_rlm --scenario interruption_recovery
  python -m ines_rlm --model zenon51/ines-1.6 --max-steps 6
  python -m ines_rlm serve --port 8765               # launch the FastAPI server
"""
import argparse
import json
import sys
from pathlib import Path

from .runner import RLMRunner, TranscriptStep


DEMO_QUERIES = {
    "interruption_recovery": {
        "query": "Where was I? I just got back from a meeting.",
        "context": """SESSION LOG (last 4 hours):
09:00 - VS Code | chat.py:142 | editing generate_response
09:24 - VS Code | chat.py:152 | added streaming flag
09:51 - Slack | pricing tier doc ready
10:03 - Notion | Q3 OKRs drafting
10:17 - Figma | onboarding tooltip
10:42 - VS Code | dashboard.tsx:88 | useFocusSession hook
11:00 - [STANDUP]
11:18 - [RETURNED]""",
    },
    "cognitive_twin": {
        "query": "What are my top 3 productivity patterns from the last two weeks?",
        "context": """PAST 14 DAYS OF NOTES:
1. mon 8am - brain fog, skip coffee
2. tue deadline hit - 2hr sprint works when deadline is real
3. wed - lights off deep work - dim lighting + 90min blocks
4. thu scattered - 5 meetings, no progress
5. fri figma flow - design days should be Figma-only, no slack
6. weekend - recharged
7. mon again - 2hr sprint worked
8. tue - 3pm slump, need movement
9. wed - shipped cognitive twin v0.1!
10. thu - 6 meetings, burned out
11. fri - solo day, built onboarding v3
12. mon - 2hr sprint worked
13. tue - 3pm walk saved me
14. wed - 8h flow state, lights off, no meetings""",
    },
    "multi_source": {
        "query": "What should I actually work on today, given my calendar, todos, and energy?",
        "context": """CALENDAR (today + this week):
- Mon 9am: standup (15m)
- Mon 11am-1pm: deep work block
- Mon 2pm: design review
- Tue 10am: 1:1 with manager
- Tue 11am-3pm: open coding
- Wed: NO MEETINGS
- Thu 10am-2pm: 4 back-to-back meetings
- Fri: Figma-only day

SLACK (23 unread):
- 4 from #ines-eng
- 2 DMs (Sarah, Mike)
- 17 from random channels

NOTION TODO:
- [ ] Finish cognitive twin calibration doc
- [ ] Review Sarah's pricing copy
- [ ] 1:1 prep notes
- [ ] Block Friday for design work
- [ ] Respond to Mike re: forecast

ENERGY:
- Took meds 8am, peak focus ending in 2hr
- Yesterday: 5h deep work
- Today: 1h in, scattered""",
    },
}


def cmd_run(args):
    runner = RLMRunner(model=args.model, max_steps=args.max_steps)
    scenarios = list(DEMO_QUERIES.keys()) if args.scenario == "all" else [args.scenario]
    results = []
    for s in scenarios:
        d = DEMO_QUERIES[s]
        print(f"\n{'=' * 70}\n🤖 RLM run: {s}\n{'=' * 70}")
        print(f"Query: {d['query']}\n")

        def on_step(step: TranscriptStep):
            if step.type == "exec":
                err = f" ❌ {step.error}" if step.error else ""
                print(f"  step {step.step} [exec {step.time_s}s]{err}")
                print(f"    code: {step.code[:200].replace(chr(10), chr(10) + '    ')}")
                print(f"    out:  {step.output[:200].replace(chr(10), chr(10) + '    ')}")
            else:
                print(f"  step {step.step} [answer {step.time_s}s]")

        runner.on_step = on_step
        result = runner.run(d["query"], d["context"])
        results.append({"scenario": s, "answer": result.answer, "total_steps": result.total_steps, "total_time_s": result.total_time_s})
        print(f"\n💬 ANSWER: {result.answer}\n")

    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"💾 Saved to {out_path}")


def cmd_serve(args):
    import uvicorn
    uvicorn.run("ines_rlm.server:app", host=args.host, port=args.port, reload=False)


def main():
    parser = argparse.ArgumentParser(prog="ines_rlm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run an RLM on demo scenarios")
    p_run.add_argument("--model", default="zenon51/ines-1.6")
    p_run.add_argument("--scenario", default="all", help="all, or one of: " + ", ".join(DEMO_QUERIES.keys()))
    p_run.add_argument("--max-steps", type=int, default=5)
    p_run.add_argument("--out", default="rlm_results.json")
    p_run.set_defaults(func=cmd_run)

    p_serve = sub.add_parser("serve", help="Launch the FastAPI server")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
