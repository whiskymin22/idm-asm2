"""Chat client for gpt-4o-mini with a disk cache.

The released config names gpt-4o-mini and leaves temperature unset. This client
defaults temperature to 0 so a rerun hits the disk cache and the cached
Extractor output stays stable for Vy. Set DELPHI_TEMPERATURE if you need the
API default. Responses are cached by model, temperature, and the exact
messages, under cache/llm/.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLM_CACHE = ROOT / "cache" / "llm"


class ChatClient:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_dir: Path | None = None,
        max_tokens: int = 2048,
        timeout: int = 120,
    ):
        self.model = model
        if temperature is None:
            temperature = float(os.environ.get("DELPHI_TEMPERATURE", "0"))
        self.temperature = temperature
        self.api_key = api_key if api_key is not None else _api_key()
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.cache_dir = cache_dir or LLM_CACHE
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.calls = 0
        self.cache_hits = 0

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        key = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.is_file():
            cached = json.loads(path.read_text(encoding="utf-8"))
            self.cache_hits += 1
            return cached["content"]
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it, or put it in config.local.json "
                'as {"openai_api_key": "..."} before running reproduce or handoff.'
            )
        content = self._post(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"content": content, "model": self.model}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.calls += 1
        return content

    def _post(self, payload: dict) -> str:
        encoded = json.dumps(payload).encode("utf-8")
        delay = 2.0
        last_error = None
        for _attempt in range(4):
            request = urllib.request.Request(
                self.base_url + "/chat/completions",
                data=encoded,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                return body["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = RuntimeError(f"LLM HTTP {exc.code}: {detail}")
                if exc.code not in {408, 409, 429, 500, 502, 503, 504}:
                    raise last_error from exc
            except urllib.error.URLError as exc:
                last_error = RuntimeError(f"LLM connection failed: {exc.reason}")
            time.sleep(delay)
            delay *= 2
        raise last_error


def _api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    for path in (ROOT / "config.local.json", ROOT / "huu" / "config.local.json"):
        if path.is_file() and path.stat().st_size > 0:
            data = json.loads(path.read_text(encoding="utf-8"))
            key = str(data.get("openai_api_key") or "").strip()
            if key:
                return key
    return ""


def reflect(client: ChatClient, summary_prompt: str, draft: str) -> str:
    """Second call matching AutoGen's reflection_with_llm summary step."""
    system = "You are a careful summarizer. Follow the requested JSON format exactly and add nothing else."
    user = f"{summary_prompt}\n\nText to summarize:\n{draft}"
    return client.complete(system, user)
