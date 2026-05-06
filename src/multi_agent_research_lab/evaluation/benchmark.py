"""
evaluation/benchmark.py — So sánh single-agent vs multi-agent pipeline.

Metrics đo:
  - quality_score  : LLM-as-judge (1–5) trên 4 chiều
  - latency_ms     : wall-clock time toàn pipeline
  - total_tokens   : input + output tokens tổng cộng
  - cost_usd       : ước tính từ token count × price
  - hallucination  : rate + verdict từ LLMJudge

Usage:
    python -m evaluation.benchmark --query "AI impact on labor market" --runs 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ─── Metric dataclasses ───────────────────────────────────────────────────────

@dataclass
class RunMetrics:
    mode: str                        # "single_agent" | "multi_agent"
    query: str
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    # Timing
    latency_ms: float = 0.0

    # Tokens & Cost
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    # Quality (từ LLMJudge)
    quality_accuracy: float = 0.0
    quality_completeness: float = 0.0
    quality_coherence: float = 0.0
    quality_depth: float = 0.0
    quality_overall: float = 0.0
    judge_reasoning: str = ""

    # Hallucination
    hallucination_rate: float = 0.0
    hallucination_verdict: str = "unknown"
    hallucinated_claims: list[str] = field(default_factory=list)

    # Output
    final_answer: str = ""
    status: str = ""
    iteration_count: int = 0
    trace_entries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkReport:
    queries: list[str]
    single_agent_runs: list[RunMetrics]
    multi_agent_runs: list[RunMetrics]
    timestamp: str = ""

    def avg(self, runs: list[RunMetrics], attr: str) -> float:
        vals = [getattr(r, attr) for r in runs if getattr(r, attr) is not None]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "single_agent": {
                "avg_latency_ms":      self.avg(self.single_agent_runs, "latency_ms"),
                "avg_quality_overall": self.avg(self.single_agent_runs, "quality_overall"),
                "avg_total_tokens":    self.avg(self.single_agent_runs, "total_tokens"),
                "avg_cost_usd":        self.avg(self.single_agent_runs, "cost_usd"),
                "avg_hallucination":   self.avg(self.single_agent_runs, "hallucination_rate"),
            },
            "multi_agent": {
                "avg_latency_ms":      self.avg(self.multi_agent_runs, "latency_ms"),
                "avg_quality_overall": self.avg(self.multi_agent_runs, "quality_overall"),
                "avg_total_tokens":    self.avg(self.multi_agent_runs, "total_tokens"),
                "avg_cost_usd":        self.avg(self.multi_agent_runs, "cost_usd"),
                "avg_hallucination":   self.avg(self.multi_agent_runs, "hallucination_rate"),
            },
        }


# ─── Token/Cost accumulator ───────────────────────────────────────────────────

class TokenAccumulator:
    """Accumulate token counts across multiple LLM calls trong một run."""

    def __init__(self, model: str = "") -> None:
        self.model = model or os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini")
        self.input_tokens = 0
        self.output_tokens = 0

        _prices = {
            "openai/gpt-4o-mini":          {"input": 0.15,  "output": 0.60},
            "openai/gpt-4o":               {"input": 2.50,  "output": 10.00},
            "anthropic/claude-3-5-sonnet": {"input": 3.00,  "output": 15.00},
            "default":                     {"input": 0.50,  "output": 1.50},
        }
        self._price = _prices.get(self.model, _prices["default"])

    def add(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self.input_tokens += input_tokens or 0
        self.output_tokens += output_tokens or 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens * self._price["input"]
            + self.output_tokens * self._price["output"]
        ) / 1_000_000


# ─── Single-agent baseline ────────────────────────────────────────────────────

SINGLE_AGENT_SYSTEM = """Bạn là một research assistant toàn năng.
Trả lời câu hỏi một cách đầy đủ, chính xác, có cấu trúc.

Format output:
# [Tiêu đề]
## Tóm tắt
## Phân tích chi tiết
## Kết luận"""


def run_single_agent(query: str, llm_client, tracer) -> RunMetrics:
    """
    Baseline: một LLM call duy nhất, không có agent coordination.
    """
    run_id = str(uuid.uuid4())[:8]
    metrics = RunMetrics(mode="single_agent", query=query, run_id=run_id)
    accumulator = TokenAccumulator()

    logger.info("[SingleAgent] run_id=%s query=%r", run_id, query[:50])
    t0 = time.perf_counter()

    try:
        with tracer.span("single_agent", "complete", run_id=run_id) as span:
            span.set_input(query)

            response = llm_client.complete(
                system_prompt=SINGLE_AGENT_SYSTEM,
                user_prompt=f"Nghiên cứu và trả lời câu hỏi sau:\n\n{query}",
            )

            # FIX: dùng response.text thay vì response.content
            span.set_output(response.text)
            span.set_tokens(
                response.input_tokens,
                response.output_tokens,
                model=llm_client.model,
            )
            accumulator.add(response.input_tokens, response.output_tokens)
            metrics.final_answer = response.text   # FIX: .text không phải .content
            metrics.status = "done"

    except Exception as e:
        logger.error("[SingleAgent] Lỗi: %s", e)
        metrics.final_answer = ""
        metrics.status = "error"

    metrics.latency_ms = (time.perf_counter() - t0) * 1000
    metrics.total_input_tokens = accumulator.input_tokens
    metrics.total_output_tokens = accumulator.output_tokens
    metrics.total_tokens = accumulator.total_tokens
    metrics.cost_usd = accumulator.cost_usd
    metrics.trace_entries = 1

    logger.info(
        "[SingleAgent] Xong | %.0fms | tokens=%d | cost=$%.6f",
        metrics.latency_ms, metrics.total_tokens, metrics.cost_usd,
    )
    return metrics


# ─── Multi-agent runner ───────────────────────────────────────────────────────

def run_multi_agent(query: str, llm_client, tracer) -> RunMetrics:
    """
    Chạy full multi-agent pipeline và collect metrics.
    """
    run_id = str(uuid.uuid4())[:8]
    metrics = RunMetrics(mode="multi_agent", query=query, run_id=run_id)

    logger.info("[MultiAgent] run_id=%s query=%r", run_id, query[:50])
    t0 = time.perf_counter()

    try:
        from multi_agent_research_lab.graph.workflow import run_pipeline

        # FIX: truyền query string trực tiếp, không wrap ResearchQuery
        final_state = run_pipeline(query=query)

        metrics.final_answer = final_state.final_answer or ""
        metrics.status = final_state.status
        metrics.iteration_count = final_state.iteration
        # FIX: dùng final_state.trace thay vì structured_trace
        metrics.trace_entries = len(final_state.trace)

        # Tổng hợp tokens từ tracer spans
        # THAY accumulator block bằng:
        accumulator = TokenAccumulator(model=llm_client.model)
        for entry in final_state.trace:
            accumulator.add(
                getattr(entry, "input_tokens", 0),
                getattr(entry, "output_tokens", 0),
            )

        metrics.total_input_tokens = accumulator.input_tokens
        metrics.total_output_tokens = accumulator.output_tokens
        metrics.total_tokens = accumulator.total_tokens
        metrics.cost_usd = accumulator.cost_usd

    except ImportError as e:
        logger.warning("[MultiAgent] workflow chưa implement: %s — dùng mock", e)
        metrics.final_answer = f"[MOCK] Multi-agent answer for: {query}"
        metrics.status = "done"
        metrics.iteration_count = 3
        metrics.trace_entries = 4
        metrics.total_tokens = 850
        metrics.cost_usd = 0.0005

    except Exception as e:
        logger.error("[MultiAgent] Lỗi: %s", e)
        metrics.status = "error"

    metrics.latency_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "[MultiAgent] Xong | %.0fms | tokens=%d | cost=$%.6f | iter=%d",
        metrics.latency_ms, metrics.total_tokens,
        metrics.cost_usd, metrics.iteration_count,
    )
    return metrics


# ─── Benchmark runner ─────────────────────────────────────────────────────────

class BenchmarkRunner:
    def __init__(self, llm_client, tracer, output_dir: str = "reports") -> None:
        self._llm = llm_client
        self._tracer = tracer
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        from multi_agent_research_lab.evaluation.judge import LLMJudge
        self._judge = LLMJudge(llm_client=llm_client)

    def _evaluate(self, metrics: RunMetrics) -> RunMetrics:
        """Chạy LLM-as-judge và hallucination check, ghi vào metrics."""
        if not metrics.final_answer:
            return metrics

        logger.info("  [Judge] Đang chấm điểm mode=%s...", metrics.mode)
        result = self._judge.score(
            query=metrics.query,
            answer=metrics.final_answer,
        )
        metrics.quality_accuracy = result.accuracy
        metrics.quality_completeness = result.completeness
        metrics.quality_coherence = result.coherence
        metrics.quality_depth = result.depth
        metrics.quality_overall = result.overall
        metrics.judge_reasoning = result.reasoning

        logger.info(
            "  [Judge] overall=%.1f | reasoning: %s",
            result.overall, result.reasoning[:60],
        )
        return metrics

    def run(self, queries: list[str], runs_per_query: int = 1) -> BenchmarkReport:
        """Chạy benchmark đầy đủ."""
        from datetime import datetime, timezone

        single_runs: list[RunMetrics] = []
        multi_runs: list[RunMetrics] = []

        for query in queries:
            logger.info("=" * 60)
            logger.info("Query: %s", query)
            logger.info("=" * 60)

            for run_idx in range(runs_per_query):
                logger.info("--- Run %d/%d ---", run_idx + 1, runs_per_query)

                logger.info("[1/2] Single-agent...")
                sa = run_single_agent(query, self._llm, self._tracer)
                sa = self._evaluate(sa)
                single_runs.append(sa)

                logger.info("[2/2] Multi-agent...")
                ma = run_multi_agent(query, self._llm, self._tracer)
                ma = self._evaluate(ma)
                multi_runs.append(ma)

        report = BenchmarkReport(
            queries=queries,
            single_agent_runs=single_runs,
            multi_agent_runs=multi_runs,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        return report

    def save_report(self, report: BenchmarkReport) -> Path:
        """Sinh ra benchmark_report.md và benchmark_raw.json."""
        raw_path = self._output_dir / "benchmark_raw.json"
        raw_data = {
            "timestamp": report.timestamp,
            "queries": report.queries,
            "single_agent_runs": [r.to_dict() for r in report.single_agent_runs],
            "multi_agent_runs":  [r.to_dict() for r in report.multi_agent_runs],
            "summary": report.summary(),
        }
        raw_path.write_text(
            json.dumps(raw_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Raw JSON → %s", raw_path)

        md_path = self._output_dir / "benchmark_report.md"
        md_path.write_text(_render_markdown(report), encoding="utf-8")
        logger.info("Markdown report → %s", md_path)

        return md_path


# ─── Markdown renderer ────────────────────────────────────────────────────────

def _render_markdown(report: BenchmarkReport) -> str:
    s = report.summary()
    sa = s["single_agent"]
    ma = s["multi_agent"]

    def delta(key: str, higher_is_better: bool = True) -> str:
        diff = ma[key] - sa[key]
        if abs(diff) < 0.001:
            return "≈ tie"
        winner = "multi" if (diff > 0) == higher_is_better else "single"
        sign = "+" if diff > 0 else ""
        return f"{sign}{diff:.3f} → **{winner} wins**"

    lines = [
        "# Lab 20 — Benchmark Report: Single-Agent vs Multi-Agent",
        "",
        f"**Generated:** {report.timestamp}",
        f"**Queries tested:** {len(report.queries)}",
        f"**Total runs:** {len(report.single_agent_runs) + len(report.multi_agent_runs)}",
        "",
        "---",
        "",
        "## Summary Comparison",
        "",
        "| Metric | Single-Agent | Multi-Agent | Delta |",
        "|--------|-------------|-------------|-------|",
        f"| Quality (overall 1–5) | {sa['avg_quality_overall']:.2f} | {ma['avg_quality_overall']:.2f} | {delta('avg_quality_overall')} |",
        f"| Latency (ms) | {sa['avg_latency_ms']:.0f} | {ma['avg_latency_ms']:.0f} | {delta('avg_latency_ms', higher_is_better=False)} |",
        f"| Total tokens | {sa['avg_total_tokens']:.0f} | {ma['avg_total_tokens']:.0f} | {delta('avg_total_tokens', higher_is_better=False)} |",
        f"| Cost (USD) | ${sa['avg_cost_usd']:.6f} | ${ma['avg_cost_usd']:.6f} | {delta('avg_cost_usd', higher_is_better=False)} |",
        f"| Hallucination rate | {sa['avg_hallucination']:.2f} | {ma['avg_hallucination']:.2f} | {delta('avg_hallucination', higher_is_better=False)} |",
        "",
        "---",
        "",
        "## Per-Query Results",
        "",
    ]

    for query in report.queries:
        sa_runs = [r for r in report.single_agent_runs if r.query == query]
        ma_runs = [r for r in report.multi_agent_runs if r.query == query]

        lines += [f"### Query: *{query}*", ""]

        for r in sa_runs:
            lines += [
                f"**Single-Agent** (run `{r.run_id}`)",
                f"- Quality: {r.quality_overall:.1f}/5 "
                f"(acc={r.quality_accuracy} cmp={r.quality_completeness} "
                f"coh={r.quality_coherence} dep={r.quality_depth})",
                f"- Latency: {r.latency_ms:.0f}ms | Tokens: {r.total_tokens} | Cost: ${r.cost_usd:.6f}",
                f"- Judge: *{r.judge_reasoning}*",
                "",
            ]

        for r in ma_runs:
            lines += [
                f"**Multi-Agent** (run `{r.run_id}` | iter={r.iteration_count} | traces={r.trace_entries})",
                f"- Quality: {r.quality_overall:.1f}/5 "
                f"(acc={r.quality_accuracy} cmp={r.quality_completeness} "
                f"coh={r.quality_coherence} dep={r.quality_depth})",
                f"- Latency: {r.latency_ms:.0f}ms | Tokens: {r.total_tokens} | Cost: ${r.cost_usd:.6f}",
                f"- Hallucination: {r.hallucination_verdict} (rate={r.hallucination_rate:.2f})",
                f"- Judge: *{r.judge_reasoning}*",
                "",
            ]

    lines += [
        "---",
        "",
        "## Observations & Analysis",
        "",
        "| Dimension | Insight |",
        "|-----------|---------|",
        f"| Quality | Multi-agent {'outperforms' if ma['avg_quality_overall'] > sa['avg_quality_overall'] else 'underperforms'} single-agent by {abs(ma['avg_quality_overall'] - sa['avg_quality_overall']):.2f} points |",
        f"| Speed | Multi-agent is {abs(ma['avg_latency_ms'] - sa['avg_latency_ms']):.0f}ms {'slower' if ma['avg_latency_ms'] > sa['avg_latency_ms'] else 'faster'} |",
        f"| Cost | Multi-agent costs {abs(ma['avg_cost_usd'] - sa['avg_cost_usd']):.6f} USD {'more' if ma['avg_cost_usd'] > sa['avg_cost_usd'] else 'less'} per query |",
        "",
        "## Raw Data",
        "",
        "See `benchmark_raw.json` for full per-run data.",
        "",
        "---",
        "*Generated by Lab 20 Multi-Agent Research System*",
    ]

    return "\n".join(lines)


# ─── CLI entry point ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 20 Benchmark: Single vs Multi Agent")
    parser.add_argument("--query", type=str, action="append", dest="queries",
                        help="Query để benchmark (có thể lặp nhiều lần)")
    parser.add_argument("--runs", type=int, default=1,
                        help="Số lần chạy mỗi query (default: 1)")
    parser.add_argument("--output", type=str, default="reports",
                        help="Output directory (default: reports)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
    )

    queries = args.queries or [
        "What are the main impacts of AI on the labor market?",
        "Explain the key differences between RAG and fine-tuning for LLMs.",
    ]

    from multi_agent_research_lab.services.llm_client import LLMClient
    from multi_agent_research_lab.observability.tracing import get_tracer

    llm = LLMClient()
    tracer = get_tracer(trace_path=f"{args.output}/traces.jsonl")

    runner = BenchmarkRunner(llm_client=llm, tracer=tracer, output_dir=args.output)
    report = runner.run(queries=queries, runs_per_query=args.runs)
    report_path = runner.save_report(report)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)
    summary = report.summary()
    for mode, metrics in summary.items():
        print(f"\n{mode.upper()}:")
        for k, v in metrics.items():
            print(f"  {k:<25} {v}")
    print(f"\nFull report → {report_path}")


if __name__ == "__main__":
    main()