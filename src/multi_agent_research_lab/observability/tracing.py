"""
observability/tracing.py — Per-agent span tracing.

Priority:
  1. LangSmith  (nếu có LANGSMITH_API_KEY)
  2. Langfuse   (nếu có LANGFUSE_SECRET_KEY)
  3. JSON file  (fallback luôn hoạt động, không cần key)

Usage trong agent:
    tracer = get_tracer()
    with tracer.span("researcher", run_id=state.request.id) as span:
        span.set_input(query)
        result = do_work()
        span.set_output(result)
        span.set_tokens(llm_response.input_tokens, llm_response.output_tokens)
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

logger = logging.getLogger(__name__)

# Giá token OpenRouter (USD per 1M tokens) — dùng để tính cost
# Cập nhật theo model bạn đang dùng
TOKEN_PRICE: dict[str, dict[str, float]] = {
    "openai/gpt-4o-mini":    {"input": 0.15,  "output": 0.60},
    "openai/gpt-4o":         {"input": 2.50,  "output": 10.00},
    "anthropic/claude-3-5-sonnet": {"input": 3.00, "output": 15.00},
    "default":               {"input": 0.50,  "output": 1.50},
}


def _calc_cost(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if input_tokens is None or output_tokens is None:
        return None
    prices = TOKEN_PRICE.get(model, TOKEN_PRICE["default"])
    return (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000


# ─── Span dataclass ──────────────────────────────────────────────────────────

@dataclass
class Span:
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    run_id: str = ""
    agent_name: str = ""
    action: str = ""
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float | None = None
    latency_ms: float | None = None

    input_data: str = ""
    output_data: str = ""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    model: str = ""

    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def set_input(self, data: Any) -> None:
        self.input_data = str(data)[:500]  # truncate để tránh log quá dài

    def set_output(self, data: Any) -> None:
        self.output_data = str(data)[:500]

    def set_tokens(
        self,
        input_tokens: int | None,
        output_tokens: int | None,
        model: str = "",
    ) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model = model or os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
        self.cost_usd = _calc_cost(self.model, input_tokens, output_tokens)

    def finish(self, error: str | None = None) -> None:
        self.end_time = time.perf_counter()
        self.latency_ms = (self.end_time - self.start_time) * 1000
        if error:
            self.error = error

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "run_id": self.run_id,
            "agent": self.agent_name,
            "action": self.action,
            "latency_ms": round(self.latency_ms or 0, 2),
            "input": self.input_data,
            "output": self.output_data,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "model": self.model,
            "error": self.error,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **self.metadata,
        }


# ─── Backend implementations ─────────────────────────────────────────────────

class JSONFileTracer:
    """Fallback tracer — ghi spans vào JSONL file local."""

    def __init__(self, path: str = "reports/traces.jsonl") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("JSONFileTracer → %s", self._path)

    def record(self, span: Span) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(span.to_dict(), ensure_ascii=False) + "\n")

    def load_spans(self, run_id: str | None = None) -> list[dict]:
        if not self._path.exists():
            return []
        spans = []
        with self._path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    s = json.loads(line)
                    if run_id is None or s.get("run_id") == run_id:
                        spans.append(s)
                except json.JSONDecodeError:
                    pass
        return spans


class LangSmithTracer:
    """LangSmith tracer — chỉ active khi có LANGSMITH_API_KEY."""

    def __init__(self) -> None:
        try:
            from langsmith import Client
            self._client = Client()
            self._available = True
            logger.info("LangSmithTracer khởi tạo OK")
        except Exception as e:
            logger.warning("LangSmith không available: %s", e)
            self._available = False

    def record(self, span: Span) -> None:
        if not self._available:
            return
        try:
            self._client.create_run(
                name=f"{span.agent_name}.{span.action}",
                run_type="chain",
                inputs={"input": span.input_data},
                outputs={"output": span.output_data},
                extra={
                    "latency_ms": span.latency_ms,
                    "input_tokens": span.input_tokens,
                    "output_tokens": span.output_tokens,
                    "cost_usd": span.cost_usd,
                },
                error=span.error,
                tags=[span.agent_name, span.run_id],
            )
        except Exception as e:
            logger.warning("LangSmith record lỗi: %s", e)


# ─── Unified Tracer ───────────────────────────────────────────────────────────

class Tracer:
    """
    Unified tracer — tự chọn backend phù hợp.
    Luôn ghi vào JSON, optionally ghi vào LangSmith/Langfuse.
    """

    def __init__(self, trace_path: str = "reports/traces.jsonl") -> None:
        self._json = JSONFileTracer(path=trace_path)
        self._backends: list[Any] = [self._json]

        # Thêm LangSmith nếu có key
        if os.getenv("LANGSMITH_API_KEY"):
            os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
            os.environ.setdefault(
                "LANGCHAIN_PROJECT",
                os.getenv("LANGCHAIN_PROJECT", "lab20-multi-agent"),
            )
            self._backends.append(LangSmithTracer())
            logger.info("LangSmith backend enabled")

        logger.info("Tracer khởi tạo với %d backend(s)", len(self._backends))

    @contextmanager
    def span(
        self,
        agent_name: str,
        action: str = "run",
        run_id: str = "",
        metadata: dict | None = None,
    ) -> Generator[Span, None, None]:
        """
        Context manager tạo span và tự record khi exit.

        Usage:
            with tracer.span("researcher", "search_and_synthesize", run_id=rid) as span:
                span.set_input(query)
                response = llm.complete(sys, usr)
                span.set_output(response.content)
                span.set_tokens(response.input_tokens, response.output_tokens)
        """
        s = Span(
            agent_name=agent_name,
            action=action,
            run_id=run_id,
            metadata=metadata or {},
        )
        error_msg = None
        try:
            yield s
        except Exception as e:
            error_msg = str(e)
            raise
        finally:
            s.finish(error=error_msg)
            for backend in self._backends:
                try:
                    backend.record(s)
                except Exception as be:
                    logger.warning("Backend %s record lỗi: %s", type(backend).__name__, be)
            logger.debug(
                "[%s.%s] %.0fms | in=%s out=%s | cost=$%s",
                agent_name, action,
                s.latency_ms or 0,
                s.input_tokens, s.output_tokens,
                f"{s.cost_usd:.6f}" if s.cost_usd else "?",
            )

    def load_spans(self, run_id: str | None = None) -> list[dict]:
        """Load spans từ JSON file — dùng cho benchmark."""
        return self._json.load_spans(run_id=run_id)


# ─── Singleton factory ────────────────────────────────────────────────────────

_tracer_instance: Tracer | None = None


def get_tracer(trace_path: str = "reports/traces.jsonl") -> Tracer:
    """Module-level singleton — import và dùng trực tiếp trong agents."""
    global _tracer_instance
    if _tracer_instance is None:
        _tracer_instance = Tracer(trace_path=trace_path)
    return _tracer_instance


def reset_tracer() -> None:
    """Dùng trong tests để reset singleton."""
    global _tracer_instance
    _tracer_instance = None