"""
graph/workflow.py — LangGraph StateGraph wiring tất cả agents.
Flow: supervisor → researcher/analyst/writer → critic → supervisor → done
"""

import logging
from typing import Any

from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.agents.supervisor import run_supervisor
from multi_agent_research_lab.agents.researcher import run_researcher
from multi_agent_research_lab.agents.analyst import run_analyst
from multi_agent_research_lab.agents.writer import run_writer
from multi_agent_research_lab.agents.critic import CriticAgent

logger = logging.getLogger(__name__)

critic_agent = CriticAgent()


def _state_to_dict(state: ResearchState) -> dict:
    return state.model_dump()


def _dict_to_state(d: dict) -> ResearchState:
    return ResearchState(**d)


# ─── nodes ─────────────────────────────────────────

def supervisor_node(state: dict) -> dict:
    s = _dict_to_state(state)
    result = run_supervisor(s)
    return _state_to_dict(result)


def researcher_node(state: dict) -> dict:
    s = _dict_to_state(state)
    result = run_researcher(s)
    return _state_to_dict(result)


def analyst_node(state: dict) -> dict:
    s = _dict_to_state(state)
    result = run_analyst(s)
    return _state_to_dict(result)


def writer_node(state: dict) -> dict:
    s = _dict_to_state(state)
    result = run_writer(s)
    return _state_to_dict(result)


def critic_node(state: dict) -> dict:
    s = _dict_to_state(state)
    result = critic_agent.run(s)
    return _state_to_dict(result)


def routing_decision(state: dict) -> str:
    return state.get("next_node", "done")


# ─── build graph ───────────────────────────────────

def build_workflow():
    from langgraph.graph import StateGraph, END

    graph = StateGraph(dict)

    # nodes
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("supervisor")

    # supervisor routing
    graph.add_conditional_edges(
        "supervisor",
        routing_decision,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "writer": "writer",
            "critic": "critic",
            "done": END,
        },
    )

    # return loop
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("writer", "supervisor")
    graph.add_edge("critic", "supervisor")

    return graph.compile()


# ─── runner ───────────────────────────────────────

def run_pipeline(query: str, timeout_seconds: int = 120) -> ResearchState:
    import time

    logger.info(f"[Pipeline] query={query}")
    start = time.perf_counter()

    initial_state = ResearchState(query=query)
    workflow = build_workflow()

    try:
        final_state_dict = workflow.invoke(_state_to_dict(initial_state))
        final_state = _dict_to_state(final_state_dict)
    except Exception as e:
        logger.error(f"[Pipeline] error: {e}")
        final_state = initial_state.model_copy(update={
            "status": "error",
            "error_message": str(e),
        })

    elapsed = (time.perf_counter() - start) * 1000

    logger.info(
        f"[Pipeline] done {elapsed:.0f}ms | "
        f"status={final_state.status} | "
        f"iters={final_state.iteration}"
    )

    return final_state


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    query = " ".join(sys.argv[1:]) or "What are AI agents?"
    result = run_pipeline(query)

    print("\nFINAL ANSWER\n")
    print(result.final_answer)

    print("\nTRACE\n")
    for t in result.trace:
        print(f"{t.agent}: {t.action} ({t.latency_ms:.0f}ms)")