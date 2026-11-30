"""Ollama chat client with a persistent on-disk response cache.

All calls use temperature 0, so a (model, messages) pair always maps to the
same answer. Caching it means the no-skill baseline and unchanged libraries
are never re-solved, which is what makes paired A/B edit tests affordable on a
laptop.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import threading
import time
from pathlib import Path

import requests


class LLMCache:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # timeout + WAL: many runs (processes) can share one cache file without "database is locked"
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=120)
        for attempt in range(10):  # two runs creating the same new file can race on this pragma
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError:
                if attempt == 9:
                    raise
                time.sleep(1 + attempt)
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, value))
            self._conn.commit()


class OllamaLLM:
    def __init__(self, model: str, host: str = "http://localhost:11434",
                 cache: LLMCache | None = None, num_ctx: int = 8192,
                 max_tokens: int = 1024, timeout: int = 600):
        self.model = model
        self.host = host.rstrip("/")
        self.cache = cache
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.calls = 0
        self.cache_hits = 0

    def _key(self, messages: list[dict]) -> str:
        blob = json.dumps({"m": self.model, "msgs": messages, "n": self.max_tokens}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict]) -> str:
        key = self._key(messages)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache_hits += 1
                return hit
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx,
                        "num_predict": self.max_tokens},
        }
        for attempt in range(3):
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                text = r.json()["message"]["content"]
                break
            except (requests.RequestException, KeyError) as e:
                if attempt == 2:
                    raise RuntimeError(f"Ollama call to {self.model} failed: {e}") from e
                time.sleep(2 * (attempt + 1))
        text = strip_think(text)
        self.calls += 1
        if self.cache is not None:
            self.cache.put(key, text)
        return text


REASONING_MODELS = ("gpt-oss", "glm-4.7")  # accept a reasoning-effort setting


class ModelMismatch(RuntimeError):
    """The provider answered with a different model than the one requested."""


PROVIDERS = {  # prefix -> (base URL, API-key env var)
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepinfra": ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
}


class OpenRouterLLM(OllamaLLM):
    """OpenAI-compatible chat client (OpenRouter, DeepInfra, any /chat/completions API).

    Same interface and cache as OllamaLLM. Needs the provider's API key in the env.
    Reasoning models (e.g. openai/gpt-oss-120b) get `reasoning_effort`; their
    hidden reasoning is excluded from the reply so extract_sql/json still work.
    """

    def __init__(self, model: str, host: str = "https://openrouter.ai/api/v1",
                 cache: LLMCache | None = None, num_ctx: int = 8192,
                 max_tokens: int = 1024, timeout: int = 600,
                 reasoning_effort: str | None = "low", api_key: str | None = None,
                 provider: str = "openrouter"):
        super().__init__(model, host, cache, num_ctx, max_tokens, timeout)
        import os
        env = PROVIDERS[provider][1]
        self.provider = provider
        self.api_key = api_key or os.environ.get(env)
        if not self.api_key:
            raise RuntimeError(f"Set {env} to use a {provider}: model")
        # only reasoning models accept the effort setting
        self.reasoning_effort = reasoning_effort if any(r in model.lower() for r in REASONING_MODELS) else None

    def _key(self, messages: list[dict]) -> str:
        blob = json.dumps({"m": self.provider + ":" + self.model, "msgs": messages,
                           "n": self.max_tokens, "r": self.reasoning_effort}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict]) -> str:
        key = self._key(messages)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache_hits += 1
                return hit
        payload = {"model": self.model, "messages": messages, "temperature": 0,
                   "seed": 0, "max_tokens": self.max_tokens}
        if self.reasoning_effort:
            if self.provider == "openrouter":
                payload["reasoning"] = {"effort": self.reasoning_effort, "exclude": True}
            else:
                payload["reasoning_effort"] = self.reasoning_effort
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "X-Title": "SkillEvo CSE572"}
        for attempt in range(10):  # ~8 min of patience: DeepInfra answers 429 "Model busy" under load
            try:
                r = requests.post(f"{self.host}/chat/completions", json=payload,
                                  headers=headers, timeout=self.timeout)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(f"{r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                j = r.json()
                served = j.get("model")
                if served and served.split(":")[0].lower() != self.model.split(":")[0].lower():
                    # DeepInfra silently redirects retired models (e.g. Llama-3.2-1B -> gemma-4-31B);
                    # never let a run record results under the wrong model name
                    raise ModelMismatch(f"asked for {self.model}, DeepInfra served {served}")
                text = j["choices"][0]["message"].get("content") or ""
                break
            except ModelMismatch:
                raise
            except (requests.RequestException, KeyError, IndexError) as e:
                if attempt == 9:
                    raise RuntimeError(f"{self.provider} call to {self.model} failed: {e}") from e
                time.sleep(min(90, 2 ** (attempt + 1)) * (0.75 + 0.5 * random.random()))
        text = strip_think(text)
        self.calls += 1
        if self.cache is not None and text:
            self.cache.put(key, text)
        return text


def make_llm(spec: str, host: str, cache: LLMCache | None, **kw) -> OllamaLLM:
    """'openrouter:openai/gpt-oss-120b' or 'deepinfra:Qwen/Qwen2.5-7B-Instruct' -> API client;
    anything else -> local Ollama."""
    prefix, _, rest = spec.partition(":")
    if prefix == "anthropic" and rest:  # Claude via the Anthropic SDK (skillevo/anthropic_llm.py)
        from .anthropic_llm import AnthropicLLM
        return AnthropicLLM(rest, cache=cache, max_tokens=kw.get("max_tokens", 64000))
    if prefix in PROVIDERS and rest:
        kw.pop("num_ctx", None)
        return OpenRouterLLM(rest, PROVIDERS[prefix][0], cache=cache, provider=prefix, **kw)
    kw.pop("reasoning_effort", None)
    return OllamaLLM(spec, host, cache, **kw)


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def extract_sql(text: str) -> str:
    # "sqlite" must be tried before "sql", or a ```sqlite fence leaves "ite" in front of the query
    blocks = re.findall(r"```(?:sqlite|sql)?\s*(.*?)```", text, flags=re.S | re.I)
    sql = blocks[-1] if blocks else text
    return sql.strip().rstrip(";").strip()


def extract_json(text: str):
    """Pull the first JSON object/array out of a model reply."""
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    candidates = fenced + [text]
    for c in candidates:
        c = c.strip()
        for opener, closer in (("[", "]"), ("{", "}")):
            i, j = c.find(opener), c.rfind(closer)
            if i != -1 and j > i:
                try:
                    return json.loads(c[i:j + 1])
                except json.JSONDecodeError:
                    continue
    raise ValueError("no JSON found in model output")
