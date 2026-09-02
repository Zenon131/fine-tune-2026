"""
FastAPI server for Ines RLM — exposes the RLM harness as an HTTP API.

Endpoints:
  GET  /             -> health check
  POST /rlm          -> run an RLM, return full transcript + answer
  POST /rlm/stream   -> run an RLM, stream transcript events as SSE
  GET  /demo         -> simple HTML page that calls /rlm/stream
"""
from __future__ import annotations
import asyncio
import json
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .ollama_client import is_available
from .runner import RLMRunner, TranscriptStep


app = FastAPI(title="Ines RLM", version="0.1.0")

DEFAULT_MODEL = "zenon51/ines-1.6"


class RLMRequest(BaseModel):
    query: str
    context: str
    model: str = DEFAULT_MODEL
    max_steps: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.5, ge=0.0, le=2.0)


@app.get("/")
def root():
    return {
        "name": "Ines RLM",
        "version": "0.1.0",
        "endpoints": ["/rlm", "/rlm/stream", "/demo", "/healthz"],
    }


@app.get("/healthz")
def healthz():
    return {
        "default_model": DEFAULT_MODEL,
        "default_available": is_available(DEFAULT_MODEL),
    }


def _run_rlm(req: RLMRequest) -> dict:
    """Synchronous RLM run. Used by both /rlm and /rlm/stream."""
    runner = RLMRunner(model=req.model, max_steps=req.max_steps, temperature=req.temperature)
    # Collect transcript into a list via the callback
    collected = []

    def on_step(s: TranscriptStep):
        collected.append(
            {
                "step": s.step,
                "type": s.type,
                "code": s.code,
                "output": s.output,
                "error": s.error,
                "content": s.content,
                "time_s": s.time_s,
            }
        )

    runner.on_step = on_step
    result = runner.run(req.query, req.context)
    return {
        "query": result.query,
        "answer": result.answer,
        "transcript": collected,
        "total_steps": result.total_steps,
        "total_time_s": result.total_time_s,
    }


@app.post("/rlm")
def run_rlm(req: RLMRequest):
    """Run an RLM and return the full transcript + answer."""
    return _run_rlm(req)


@app.post("/rlm/stream")
async def run_rlm_stream(req: RLMRequest) -> StreamingResponse:
    """Run an RLM and stream transcript events as Server-Sent Events."""
    async def event_gen() -> AsyncIterator[bytes]:
        # Run in a thread so we don't block the event loop
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def on_step(s: TranscriptStep):
            payload = {
                "step": s.step,
                "type": s.type,
                "code": s.code,
                "output": s.output,
                "error": s.error,
                "content": s.content,
                "time_s": s.time_s,
            }
            loop.call_soon_threadsafe(queue.put_nowait, payload)

        async def run_in_thread():
            runner = RLMRunner(
                model=req.model, max_steps=req.max_steps, temperature=req.temperature
            )
            runner.on_step = on_step
            result = runner.run(req.query, req.context)
            await queue.put({
                "type": "done",
                "answer": result.answer,
                "total_steps": result.total_steps,
                "total_time_s": result.total_time_s,
            })

        task = asyncio.create_task(run_in_thread())

        # Heartbeat keeps the SSE connection alive through long steps
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15)
                yield f"data: {json.dumps(event)}\n\n".encode()
                if event.get("type") == "done":
                    break
            except asyncio.TimeoutError:
                yield b": heartbeat\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


DEMO_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Ines RLM Demo</title>
  <style>
    body { font-family: -apple-system, sans-serif; max-width: 900px; margin: 2em auto; padding: 0 1em; }
    h1 { color: #5b21b6; }
    textarea { width: 100%; min-height: 120px; font-family: monospace; }
    pre { background: #f5f3ff; padding: 1em; border-radius: 6px; overflow-x: auto; }
    .step { margin: 0.5em 0; padding: 0.5em; border-left: 3px solid #a78bfa; background: #faf5ff; }
    .step.exec { border-color: #6366f1; }
    .step.answer { border-color: #10b981; background: #ecfdf5; }
    .err { color: #dc2626; }
    .btn { background: #5b21b6; color: white; border: none; padding: 0.6em 1.2em; border-radius: 6px; cursor: pointer; }
    .btn:disabled { background: #9ca3af; cursor: wait; }
  </style>
</head>
<body>
  <h1>🪞 Ines RLM Demo</h1>
  <p>Ask Ines a question with a long context. Watch the REPL steps unfold in real time.</p>

  <label><b>Question</b></label>
  <textarea id="query">Where was I? I just got back from a meeting.</textarea>

  <label><b>Context</b> (paste any long text — session log, calendar, notes, etc.)</label>
  <textarea id="context" style="min-height: 200px;">SESSION LOG (last 4 hours):
09:00 - VS Code | chat.py:142 | editing generate_response
09:24 - VS Code | chat.py:152 | added streaming flag
09:51 - Slack | pricing tier doc ready
10:03 - Notion | Q3 OKRs drafting
10:17 - Figma | onboarding tooltip
10:42 - VS Code | dashboard.tsx:88 | useFocusSession hook
11:00 - [STANDUP]
11:18 - [RETURNED]</textarea>

  <br><br>
  <button class="btn" id="run">Run RLM</button>

  <h2>Transcript</h2>
  <div id="output"></div>
  <h2>Final answer</h2>
  <pre id="answer"></pre>

  <script>
    const $ = (id) => document.getElementById(id);
    const out = $("output");
    const ans = $("answer");

    $("run").onclick = async () => {
      out.innerHTML = "";
      ans.textContent = "";
      $("run").disabled = true;
      $("run").textContent = "Running...";

      const resp = await fetch("/rlm/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: $("query").value,
          context: $("context").value,
          model: "zenon51/ines-1.6",
          max_steps: 5,
        }),
      });

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const events = buf.split("\\n\\n");
        buf = events.pop();
        for (const ev of events) {
          if (!ev.startsWith("data: ")) continue;
          try {
            const d = JSON.parse(ev.slice(6));
            renderStep(d);
          } catch (e) { /* ignore parse errors */ }
        }
      }
      $("run").disabled = false;
      $("run").textContent = "Run RLM";
    };

    function renderStep(d) {
      if (d.type === "done") {
        ans.textContent = d.answer;
        return;
      }
      const div = document.createElement("div");
      div.className = "step " + d.type;
      const tag = d.type === "answer" ? "ANSWER" : `exec step ${d.step} (${d.time_s}s)`;
      div.innerHTML = `<b>${tag}</b>`;
      if (d.code) {
        div.innerHTML += `<pre>${escapeHtml(d.code)}</pre>`;
      }
      if (d.output) {
        div.innerHTML += `<pre>${escapeHtml(d.output)}</pre>`;
      }
      if (d.error) {
        div.innerHTML += `<pre class="err">${escapeHtml(d.error)}</pre>`;
      }
      if (d.content) {
        div.innerHTML += `<pre>${escapeHtml(d.content)}</pre>`;
      }
      out.appendChild(div);
    }

    function escapeHtml(s) {
      return (s || "").replace(/[&<>"']/g, c => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[c]));
    }
  </script>
</body>
</html>
"""


@app.get("/demo", response_class=HTMLResponse)
def demo():
    return DEMO_HTML
