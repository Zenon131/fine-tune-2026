"""
The RLM sandbox: a Python exec() environment with helpers for inspecting
a long context without blowing up the prompt.

Helpers:
  peek(text, n=300)            -> first n chars of text
  grep(pattern, text, ctx=80)  -> list of (line_num, snippet) matches
  slice_window(text, line, ctx=2) -> 2*ctx+1 lines around `line`
  word_count(text)             -> int
  lines(text)                  -> int
  find_section(heading, text)  -> text starting at heading
  recent_n(text, n=5)         -> last n lines
  time_window(start, end, text) -> lines whose HH:MM is in [start, end]
  re, json                     -> pre-imported
"""
import re as _re
import json as _json
from typing import List, Tuple


HELPERS_DOC = """
# Available helpers (use these instead of reading `context` directly when possible):
#   peek(text, n=300)        -> first n chars of text
#   grep(pattern, text, ctx=80) -> list of (line_num, snippet) matches
#   slice_window(text, line, ctx=2) -> 2*ctx+1 lines around `line`
#   word_count(text)         -> int
#   lines(text)              -> int
#   find_section(text, heading) -> text starting at `heading:` line
#   recent_n(text, n=5)      -> last n lines
#   time_window(text, start, end) -> lines whose first col matches HH:MM between start..end
#   re, json (pre-imported)
#
# The variable `context` is available — it's a single big string.
# `print()` output is captured and returned to you as 'console_output'.
"""


def make_sandbox(context: str) -> dict:
    """Create a fresh sandbox with `context` loaded and helpers bound."""

    def peek(text: str = "", n: int = 300) -> str:
        if not text:
            text = context
        return text[:n]

    def grep(pattern: str, text: str = "", ctx: int = 80) -> List[Tuple[int, str]]:
        if not text:
            text = context
        out = []
        for i, line in enumerate(text.splitlines(), 1):
            if _re.search(pattern, line, _re.IGNORECASE):
                start = max(0, line.lower().find(pattern.lower()) - ctx)
                snippet = line[max(0, start - 20) : start + len(pattern) + ctx]
                out.append((i, snippet))
                if len(out) >= 10:
                    break
        return out

    def slice_window(text, line: int, ctx: int = 2) -> str:
        if isinstance(text, int):
            line = text
            text = context
        lines = text.splitlines()
        start = max(0, line - 1 - ctx)
        end = min(len(lines), line + ctx)
        return "\n".join(f"{i+1:4d}: {l}" for i, l in enumerate(lines[start:end], start))

    def word_count(text: str = "") -> int:
        if not text:
            text = context
        return len(text.split())

    def lines(text: str = "") -> int:
        if not text:
            text = context
        return len(text.splitlines())

    def find_section(heading: str, text: str = "") -> str:
        if not text:
            text = context
        for line in text.splitlines():
            if heading.lower() in line.lower():
                idx = text.index(line)
                return text[idx : idx + 500]
        return f"(section '{heading}' not found)"

    def recent_n(n: int = 5, text: str = "") -> str:
        if not text:
            text = context
        return "\n".join(text.splitlines()[-n:])

    def time_window(start: str, end: str, text: str = "") -> str:
        if not text:
            text = context
        out = []
        for line in text.splitlines():
            m = _re.match(r"\s*(\d{1,2}):(\d{2})", line)
            if m:
                hh, mm = int(m.group(1)), int(m.group(2))
                mins = hh * 60 + mm
                s, e = parse_hhmm(start), parse_hhmm(end)
                if s <= mins <= e:
                    out.append(line)
        return "\n".join(out)

    def parse_hhmm(s: str) -> int:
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
        "re": _re,
        "json": _json,
    }


def run_in_sandbox(code: str, sandbox: dict, timeout_s: int = 5) -> tuple:
    """Execute model-written Python in the sandbox. Returns (output, error)."""
    import contextlib
    import io

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, sandbox, {})
    except Exception as e:
        return buf.getvalue(), f"{type(e).__name__}: {e}"
    return buf.getvalue(), None
