"""Talks to whichever AI provider has a key, and survives a model being retired.

Set ONE of these (more is fine, they become backups):
  GROQ_API_KEY       free tier, the default for the live demo
  OPENAI_API_KEY     optional OPENAI_MODEL
  ANTHROPIC_API_KEY  optional ANTHROPIC_MODEL
"""
from __future__ import annotations
import asyncio
import json
import os
import re
import time

import httpx

GROQ = ("https://api.groq.com/openai/v1", "GROQ_API_KEY")
OPENAI = ("https://api.openai.com/v1", "OPENAI_API_KEY")
CLAUDE = ("https://api.anthropic.com/v1", "ANTHROPIC_API_KEY")
_resting: dict[tuple[str, str], float] = {}   # (provider, model) -> do not use before this time


class Unavailable(Exception):
    """No provider could answer right now."""


def _candidates():
    out = []
    for (base, key), var, defaults in (
        (GROQ, "GROQ_MODEL", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]),
        (OPENAI, "OPENAI_MODEL", ["gpt-4o-mini"]),
        (CLAUDE, "ANTHROPIC_MODEL", ["claude-haiku-5-5"]),
    ):
        if os.getenv(key):
            for m in dict.fromkeys([os.getenv(var) or defaults[0], *defaults]):
                out.append((os.getenv("LLM_BASE_URL") or base, os.environ[key].strip(), m))
    return out


async def _discover(client, base, key):
    """Every known model failed: ask the provider what it serves today."""
    try:
        r = await client.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
        ids = [m["id"] for m in r.json().get("data", [])]
    except Exception:
        return []
    bad = re.compile(r"whisper|tts|guard|embed|orpheus|image|audio|moderation|realtime|compound|safeguard", re.I)
    ids = [i for i in ids if not bad.search(i)]
    return sorted(ids, key=lambda i: not re.search(r"gpt-oss|llama|qwen|mini|haiku", i))[:2]


def _seconds(value) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 99.0


async def stream(messages: list[dict], max_tokens: int = 1800):
    """Yields ("model", name) once, then ("text", piece) ..."""
    cands = _candidates()
    if not cands:
        raise Unavailable("no API key is set")
    reasons, tried, waited = [], set(), set()
    async with httpx.AsyncClient(timeout=httpx.Timeout(30, connect=6)) as client:
        queue, discovered = list(cands), False
        while queue:
            base, key, model = queue.pop(0)
            if model in tried or _resting.get((base, model), 0) > time.time():
                reasons.append(f"{model}: resting")
            else:
                tried.add(model)
                started = False
                try:
                    async for kind, val in _one(client, base, key, model, messages, max_tokens):
                        started = started or kind == "text"
                        yield kind, val
                    if started:
                        return
                    reasons.append(f"{model}: empty answer")
                except httpx.HTTPStatusError as e:
                    code = e.response.status_code
                    wait = _seconds(e.response.headers.get("retry-after"))
                    if code == 429 and wait <= 9 and model not in waited:
                        waited.add(model)          # a short wait beats a weaker model
                        tried.discard(model)
                        queue.insert(0, (base, key, model))
                        await asyncio.sleep(wait + 0.3)
                        continue
                    reasons.append(f"{model}: HTTP {code}")
                    rest = {429: min(max(wait, 5), 60), 404: 3600, 400: 600}.get(code, 10)
                    _resting[(base, model)] = time.time() + rest
                except httpx.HTTPError as e:
                    reasons.append(f"{model}: {type(e).__name__}")
                    if started:          # half an answer is already on screen
                        return
            if not queue and not discovered and any("HTTP 404" in r or "HTTP 400" in r for r in reasons):
                discovered = True
                queue = [(base, key, m) for m in await _discover(client, base, key) if m not in tried]
    print("LLM unavailable:", "; ".join(reasons), flush=True)
    raise Unavailable("; ".join(reasons))


async def _one(client, base, key, model, messages, max_tokens):
    body = {"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens, "temperature": 0.1}
    if "gpt-oss" in model:
        body |= {"reasoning_effort": "medium", "include_reasoning": False}
    if base == CLAUDE[0]:
        body.pop("temperature")
    async with client.stream("POST", f"{base}/chat/completions", json=body,
                             headers={"Authorization": f"Bearer {key}"}) as r:
        if r.status_code >= 400:
            await r.aread()
            r.raise_for_status()
        yield "model", model
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                piece = json.loads(data)["choices"][0]["delta"].get("content")
            except (ValueError, KeyError, IndexError):
                continue
            if piece:
                yield "text", piece
