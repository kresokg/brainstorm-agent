"""Thin wrapper over the SDK: structured outputs, cost tracking and an estimated budget."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import TypeVar

import anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

SMART_MODEL = os.environ.get("BRAINSTORM_SMART_MODEL", "claude-opus-5-5")
FAST_MODEL = os.environ.get("BRAINSTORM_FAST_MODEL", "claude-haiku-5-5")

# USD per million tokens (input, output). Haiku 5.5 price is for prompts up to 100K tokens.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Server-side refusal fallback is available on Opus 5.5 / Sonnet 5.5, not on Haiku 5.5.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


class BudgetExceeded(RuntimeError):
    pass


class RefusedError(RuntimeError):
    pass


@dataclass
class LLM:
    budget_usd: float = 1.0
    smart_model: str = SMART_MODEL
    fast_model: str = FAST_MODEL
    spent_usd: float = 0.0
    calls: int = 0
    client: anthropic.Anthropic = field(default_factory=anthropic.Anthropic)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def remaining(self) -> float:
        return self.budget_usd - self.spent_usd

    def _charge(self, model: str, usage) -> None:
        pin, pout = PRICES.get(model, PRICES["claude-opus-5-5"])
        with self._lock:
            self.spent_usd += (usage.input_tokens * pin + usage.output_tokens * pout) / 1_000_000
            self.calls += 1

    def parse(
        self,
        schema: type[T],
        system: str,
        prompt: str,
        *,
        smart: bool = True,
        effort: str = "medium",
        max_tokens: int = 16000,
    ) -> T:
        """One structured-output call. Raises BudgetExceeded before a call once the budget is spent."""
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(f"budget ${self.budget_usd:.2f} reached")
        model = self.smart_model if smart else self.fast_model
        kwargs = {}
        if model in FALLBACK_MODELS:
            kwargs = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        resp = self.client.beta.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            output_config={"effort": effort},
            **kwargs,
        )
        self._charge(model, resp.usage)
        if resp.stop_reason == "refusal":
            raise RefusedError(str(getattr(resp, "stop_details", "")))
        if resp.parsed_output is None:
            raise ValueError(f"no structured output (stop_reason={resp.stop_reason})")
        return resp.parsed_output
