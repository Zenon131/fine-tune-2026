"""
The RLM core: a recursive language model loop.

Each turn:
  1. Send the model the current state (query, transcript so far, last output).
  2. If the model emits "ANSWER:" or an answer-shaped response, return it.
  3. Otherwise, extract any Python code from the response, run it in the sandbox.
  4. Feed the output back into the model for the next turn.
  5. Repeat up to `max_steps` times.

Heuristics for "answer-shaped" response:
  - Starts with "ANSWER:" or "**ANSWER**"
  - Doesn't start with <python> / import / def / print( and doesn't contain ``` markers
  - Contains at least one of: "you were", "welcome back", "your last", "here's", "top ", etc.
"""
from __future__ import annotations
import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .ollama_client import complete
from .sandbox import HELPERS_DOC, make_sandbox, run_in_sandbox


SYSTEM_PROMPT = f"""You are Ines, a recursive language model. The user's context is loaded into a Python REPL as the variable `context`. You can write Python code to inspect, slice, and recurse over the context.

Each turn you will:
1. Decide if you need more info (write Python) OR if you can answer (write ANSWER: ...)
2. If you write Python, the harness will execute it and show you the output
3. The harness will then call you again with the output
4. Repeat until you write ANSWER:

Be efficient. Don't peek at the same thing twice. Each Python call costs a round-trip.
{HELPERS_DOC}
Pre-imported: re, json.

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
You: ANSWER: Welcome back! You were editing dashboard.tsx and paused for standup. Want me to drop you back in? 🚀

IMPORTANT:
- Don't use markdown code fences (```python). Use <python>...</python> tags.
- Keep Python simple. One statement per turn is fine.
- After 2-3 exec steps, just write ANSWER: — don't keep exploring forever."""


# Phrases that signal an answer rather than a plan
ANSWER_PHRASES = [
    "you were ", "welcome back", "your last", "you've been",
    "top ", "here's the", "here is your", "you should ",
    "i see", "looks like", "you can ", "your top",
    "productivity", "pattern", "let me", "let's ",
    "## ", "**your", "your top", "based on",
    "i recommend", "you've got", "the big", "your best",
    "your top", "your recent", "your schedule", "your energy",
]


def is_answer_shape(response: str) -> bool:
    """Heuristic: is this response a final answer, not a code block?"""
    r = response.strip()
    if r.startswith("ANSWER:") or r.startswith("**ANSWER**") or r.startswith("**ANSWER:"):
        return True
    code_signals = ["<python>", "import ", "def ", "print(", "```"]
    if any(s in r for s in code_signals):
        return False
    return any(phrase in r.lower() for phrase in ANSWER_PHRASES)


def extract_code(response: str) -> str:
    """Extract Python code from a model response, trying multiple formats."""
    if "<python>" in response:
        return response.split("<python>", 1)[1].split("</python>", 1)[0].strip()
    if "```python" in response:
        return response.split("```python", 1)[1].split("```", 1)[0].strip()
    if "```" in response:
        return response.split("```", 1)[1].split("```", 1)[0].strip()
    # Raw Python line(s) without fences
    r = response.strip()
    if r.startswith("import ") or "context." in r or "= context" in r or "print(" in r:
        return r
    # Treat as a plan; convert to a comment so exec returns cleanly
    return f"# Plan from model: {response[:300]}\nprint('(model returned a plan, not code)')"


@dataclass
class TranscriptStep:
    step: int
    type: str  # "exec" | "answer"
    code: str = ""
    output: str = ""
    error: Optional[str] = None
    content: str = ""
    time_s: float = 0.0


@dataclass
class RLMResult:
    query: str
    answer: str
    transcript: List[TranscriptStep] = field(default_factory=list)
    total_steps: int = 0
    total_time_s: float = 0.0


# Type for the streaming callback
StepCallback = Callable[[TranscriptStep], None]


class RLMRunner:
    """Run an RLM loop over a long context with Ines as the worker model."""

    def __init__(
        self,
        model: str = "zenon51/ines-1.6",
        max_steps: int = 5,
        on_step: Optional[StepCallback] = None,
        temperature: float = 0.5,
    ):
        self.model = model
        self.max_steps = max_steps
        self.on_step = on_step or (lambda s: None)
        self.temperature = temperature

    def run(self, query: str, context: str) -> RLMResult:
        """Run the RLM. Returns the answer and full transcript."""
        sandbox = make_sandbox(context)
        transcript: List[TranscriptStep] = []
        last_output = None
        same_count = 0
        start = time.time()
        current_prompt = f"User query: {query}\n\n(Reply with <python>...</python> or ANSWER: ...)"

        for step in range(1, self.max_steps + 1):
            t0 = time.time()
            response = complete(
                self.model,
                current_prompt,
                system=SYSTEM_PROMPT,
                temperature=self.temperature,
            )
            dt = time.time() - t0

            if is_answer_shape(response):
                answer = (
                    response.replace("ANSWER:", "")
                    .replace("**ANSWER**", "")
                    .replace("**ANSWER:", "")
                    .strip()
                )
                step_obj = TranscriptStep(
                    step=step, type="answer", content=answer, time_s=round(dt, 2)
                )
                transcript.append(step_obj)
                self.on_step(step_obj)
                return RLMResult(
                    query=query,
                    answer=answer,
                    transcript=transcript,
                    total_steps=step,
                    total_time_s=round(time.time() - start, 2),
                )

            code = extract_code(response)
            output, error = run_in_sandbox(code, sandbox)
            step_obj = TranscriptStep(
                step=step,
                type="exec",
                code=code,
                output=output[:600],
                error=error,
                time_s=round(dt, 2),
            )
            transcript.append(step_obj)
            self.on_step(step_obj)

            # Loop detection: same output twice in a row -> force convergence
            if output == last_output:
                same_count += 1
            else:
                same_count = 0
            last_output = output

            if same_count >= 1:
                current_prompt = (
                    f"User query: {query}\n\n"
                    f"You've already seen this output. STOP exploring and write your final answer now.\n\n"
                    f"Format: ANSWER: <your Ines response, 2-4 sentences, 1-2 emojis>"
                )
            elif error:
                current_prompt = (
                    f"User query: {query}\n\n"
                    f"Your code errored:\n{error}\n\n"
                    f"Fix it or write ANSWER: ..."
                )
            else:
                current_prompt = (
                    f"User query: {query}\n\n"
                    f"Code output:\n{output[:800]}\n\n"
                    f"You have {self.max_steps - step} steps left. "
                    f"If you have enough info, write ANSWER: now. "
                    f"Otherwise, write <python>...</python> for more exploration."
                )

        # Max steps reached
        final = (
            f"I explored the context but didn't converge within {self.max_steps} steps. "
            f"Based on what I saw: the user wants help with '{query}'."
        )
        return RLMResult(
            query=query,
            answer=final,
            transcript=transcript,
            total_steps=self.max_steps,
            total_time_s=round(time.time() - start, 2),
        )
