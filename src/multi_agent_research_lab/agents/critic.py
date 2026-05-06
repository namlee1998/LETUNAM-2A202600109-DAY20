"""Optional critic agent — fact-check + quality review."""

import logging
import time

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)


class CriticAgent(BaseAgent):
    """Fact-checking + quality evaluation agent."""

    name = "critic"

    def __init__(self):
        self.llm = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Validate final answer and append critique."""
        logger.info("[Critic] Bắt đầu review final answer")
        start = time.perf_counter()

        if not state.final_answer:
            logger.warning("[Critic] No final_answer found — skip")
            return state

        query = state.query
        answer = state.final_answer

        system_prompt = """You are a strict critic agent.

Your job:
- Check factual correctness
- Detect hallucinations or unsupported claims
- Check completeness vs query
- Evaluate clarity

Return in this format:
## Critique
[short critique]

## Issues
- [issue 1 if any]
- [issue 2 if any]

## Quality Score
Score: X/10
"""

        user_prompt = f"""QUERY:
{query}

ANSWER:
{answer}

Critically evaluate this answer."""

        # FIX: init tokens trước try — tránh NameError nếu exception xảy ra
        input_tokens = 0
        output_tokens = 0

        try:
            response = self.llm.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
            critique = response.text
            input_tokens = response.input_tokens    # ← gán vào biến riêng
            output_tokens = response.output_tokens  # ← gán vào biến riêng
            logger.info(
                f"[Critic] LLM OK — in={input_tokens} "
                f"out={output_tokens} cost=${response.cost_usd:.5f}"
            )
        except Exception as e:
            logger.error(f"[Critic] LLM failed: {e}")
            critique = f"Critic failed: {str(e)}"

        # Heuristic scoring
        score = 7
        if len(answer) < 200:
            score -= 2
        if "I don't know" in answer:
            score -= 1

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(f"[Critic] Xong trong {elapsed:.0f}ms — score={score}")

        updated = state.model_copy(update={
            "critique_notes": critique,
            "quality_score": score,
            "status": "done",
            "iteration": state.iteration + 1,
        })

        return updated.add_trace(
            agent="critic",
            action="review_final_answer",
            input_summary=f"query={query}, answer={len(answer)} chars",
            output_summary=f"score={score}, critique={len(critique)} chars",
            latency_ms=elapsed,
            input_tokens=input_tokens,    # ✅ luôn defined
            output_tokens=output_tokens,  # ✅ luôn defined
        )