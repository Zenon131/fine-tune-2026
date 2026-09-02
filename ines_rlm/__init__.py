"""
Ines RLM — Recursive Language Model harness for Ines.

A self-contained RLM that:
  1. Takes a long context as a Python variable OUTSIDE the prompt (the RLM key insight).
  2. Loads it into a sandboxed exec() environment so the model can write Python to inspect it.
  3. Calls Ines to plan REPL steps, then calls Ines again to execute them and synthesize a final answer.
  4. Streams progress to a callback (or prints) so you can watch the REPL unfold.

Usage:
    from ines_rlm import RLMRunner
    
    runner = RLMRunner(model="zenon51/ines-1.6")
    result = runner.run(
        query="Where was I? I just got back from a meeting.",
        context=open("session.log").read(),
    )
    print(result.answer)
    for step in result.transcript:
        print(step)
"""
__version__ = "0.1.0"
