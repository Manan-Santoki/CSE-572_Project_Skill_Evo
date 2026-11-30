"""Claude (Anthropic Messages API) backend, used as an evolver: spec 'anthropic:claude-sonnet-5-5'.

Same interface and response cache as OllamaLLM (`chat(messages) -> str`, `.calls`, `.cache_hits`).
Needs ANTHROPIC_API_KEY. Notes for this experiment:
- Claude Sonnet 5.5 rejects non-default temperature, so there is no temperature 0; the response
  cache is what makes reruns replay the same skills.
- Thinking is adaptive (always available on Sonnet 5.5) and its tokens count toward max_tokens,
  so max_tokens is at least 64k; requests stream (the SDK needs streaming for limits this large).
- Refusals: server-side fallbacks are on, but if another model answered, the call raises
  ModelMismatch, because a run must never record skills written by a model it doesn't name.
"""
from __future__ import annotations

import hashlib
import json

import anthropic

from .llm import LLMCache, ModelMismatch, OllamaLLM


MIN_MAX_TOKENS = 64000


class AnthropicLLM(OllamaLLM):
    def __init__(self, model: str, cache: LLMCache | None = None, max_tokens: int = 64000,
                 effort: str | None = "high", timeout: int = 600):
        super().__init__(model, "https://api.anthropic.com", cache, 0, max(max_tokens, MIN_MAX_TOKENS), timeout)
        self.effort = effort
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=8)  # retries 429/5xx itself

    def _key(self, messages: list[dict]) -> str:
        blob = json.dumps({"m": "anthropic:" + self.model, "msgs": messages, "n": self.max_tokens,
                           "e": self.effort}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, messages: list[dict]) -> str:
        key = self._key(messages)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache_hits += 1
                return hit
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        convo = [m for m in messages if m["role"] != "system"]
        kw = {"output_config": {"effort": self.effort}} if self.effort else {}
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system or anthropic.NOT_GIVEN,
            messages=convo,
            thinking={"type": "adaptive"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **kw,
        ) as stream:
            response = stream.get_final_message()
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"{self.model} hit max_tokens={self.max_tokens}; raise MIN_MAX_TOKENS")
        if any(getattr(e, "type", None) == "fallback_message" for e in (response.usage.iterations or [])):
            raise ModelMismatch(f"asked for {self.model}, a fallback model answered ({response.model})")
        if response.stop_reason == "refusal":
            raise RuntimeError(f"{self.model} refused: {getattr(response.stop_details, 'category', None)}")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        self.calls += 1
        if self.cache is not None and text:
            self.cache.put(key, text)
        return text
