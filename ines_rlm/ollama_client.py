"""
Thin Ollama HTTP client. Streaming + non-streaming completions.
"""
import json
import urllib.request
from typing import Iterator, Optional


def complete(
    model: str,
    prompt: str,
    system: str = "",
    *,
    temperature: float = 0.5,
    top_p: float = 0.9,
    num_predict: int = 800,
    timeout: int = 300,
) -> str:
    """Non-streaming completion. Returns the full response text."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": num_predict,
        },
    }
    if system:
        payload["system"] = system
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data.get("response", "").strip()


def is_available(model: str) -> bool:
    """Check if a model is available locally via Ollama."""
    try:
        url = "http://localhost:11434/api/show"
        req = urllib.request.Request(
            url,
            data=json.dumps({"name": model}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False
