"""
services/llm_client.py — wraps OpenAI via OpenRouter API, trả về text + usage thực.
"""
from __future__ import annotations

import os
import time
import logging
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float

    @property
    def cost_usd(self) -> float:
        # rough estimate (tuỳ model OpenRouter)
        return (self.input_tokens + self.output_tokens) * 0.00001


def call_llm(
    messages: list[dict],
    system: str = "",
    max_tokens: int = 1500,
    model: str = "openai/gpt-4o-mini",
) -> LLMResponse:
    """Gọi OpenRouter API (OpenAI-compatible)."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    )

    # OpenAI format: system phải nằm trong messages
    formatted_messages = []

    if system:
        formatted_messages.append({
            "role": "system",
            "content": system
        })

    formatted_messages.extend(messages)

    t0 = time.perf_counter()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=formatted_messages,
            max_tokens=max_tokens,
        )
    except Exception as e:
        logger.error("LLM call failed: %s", e)
        raise

    latency_ms = (time.perf_counter() - t0) * 1000

    text = response.choices[0].message.content

    usage = response.usage

    return LLMResponse(
        text=text,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_ms=latency_ms,
    )


class LLMClient:
    """
    Wrapper cho benchmark + agents
    """

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 3,
        timeout: float = 60.0,
    ) -> None:
        self.model = model or os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
        self.max_retries = max_retries
        self.timeout = timeout
        logger.info("LLMClient khởi tạo: model=%s", self.model)

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return call_llm(
                    messages=[{"role": "user", "content": user_prompt}],
                    system=system_prompt,
                    model=self.model,
                )
            except Exception as e:
                last_error = e
                wait = 2 ** attempt
                logger.warning(
                    "LLMClient.complete thất bại attempt=%d/%d, retry sau %ds: %s",
                    attempt, self.max_retries, wait, e,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"LLMClient.complete thất bại sau {self.max_retries} lần. "
            f"Lỗi cuối: {last_error}"
        )