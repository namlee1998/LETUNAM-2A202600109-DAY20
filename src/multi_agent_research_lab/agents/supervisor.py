"""
agents/supervisor.py — Supervisor Agent
Nhiệm vụ: nhận state → quyết định next_node → trả về state với next_node đã set
Guardrails: max_iterations=10, fallback cứng sau iteration 5
"""

import logging
import time

from multi_agent_research_lab.core.state import ResearchState

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 10
FORCE_WRITER_AFTER = 5

VALID_NODES = {"researcher", "analyst", "writer", "critic", "done"}


def run_supervisor(state: ResearchState) -> ResearchState:
    """
    Supervisor agent — quyết định next node.
    Rule-based routing, KHÔNG dùng LLM → input_tokens/output_tokens luôn = 0.
    """
    logger.info(f"[Supervisor] iteration={state.iteration} status={state.status}")
    start = time.perf_counter()

    # Guardrail 1: max iterations
    if state.iteration >= MAX_ITERATIONS:
        logger.warning("[Supervisor] Max iterations đạt — ép sang done")
        return state.model_copy(update={
            "next_node": "done",
            "status": "error",
            "error_message": "Max iterations exceeded",
        })

    # Guardrail 2: done state
    if state.status == "done":
        return state.model_copy(update={"next_node": "done"})
    if state.final_answer and state.critique_notes:
        return state.model_copy(update={"next_node": "done", "status": "done"})

    # Guardrail 3: force writer
    if state.iteration >= FORCE_WRITER_AFTER and not state.final_answer:
        logger.warning(f"[Supervisor] iteration >= {FORCE_WRITER_AFTER} — force writer")
        return state.model_copy(update={
            "next_node": "writer",
            "status": "writing",
        })

    # Rule-based routing (FAST PATH — KHÔNG LLM)
    if not state.research_notes:
        next_node = "researcher"
    elif not state.analysis_notes:
        next_node = "analyst"
    elif not state.final_answer:
        next_node = "writer"
    elif not state.critique_notes:
        next_node = "critic"
    else:
        next_node = "done"

    elapsed = (time.perf_counter() - start) * 1000
    logger.info(f"[Supervisor] → {next_node} ({elapsed:.0f}ms)")

    status_map = {
        "researcher": "researching",
        "analyst":    "analyzing",
        "writer":     "writing",
        "critic":     "critiquing",
        "done":       "done",
    }

    updated = state.model_copy(update={
        "next_node": next_node,
        "status": status_map.get(next_node, state.status),
    })

    return updated.add_trace(
        agent="supervisor",
        action="routing_decision",
        input_summary=f"iteration={state.iteration}, status={state.status}",
        output_summary=f"next_node={next_node}",
        latency_ms=elapsed,
        input_tokens=0,   # ✅ supervisor không dùng LLM
        output_tokens=0,
    )