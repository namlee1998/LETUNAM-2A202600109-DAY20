"""
agents/researcher.py — Researcher Agent
Nhiệm vụ: search → tổng hợp → ghi vào state.research_notes
CHỈ ĐƯỢC GHI: research_notes, status, trace

FIX: Bỏ instance LLMClient() thừa bên trong run_researcher() —
     trước đây tạo 2 instance, instance thứ 2 không có search results.
FIX: Init input_tokens/output_tokens = 0 trước try block —
     tránh NameError khi response chưa được assign.
"""

import logging
import time

from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import get_search_client, SearchResult

logger = logging.getLogger(__name__)

# Module-level singleton — khởi tạo 1 lần duy nhất
_llm_client = LLMClient()

SYSTEM_PROMPT = """Bạn là một Research Analyst chuyên nghiệp.
Nhiệm vụ: Tổng hợp kết quả tìm kiếm thành research notes có cấu trúc rõ ràng.

Output PHẢI theo format:
## RESEARCH NOTES

### Tóm tắt tổng quan
[2-3 câu tóm tắt chính xác]

### Các điểm quan trọng
- [điểm 1 — có số liệu/ví dụ cụ thể nếu có]
- [điểm 2 — có số liệu/ví dụ cụ thể nếu có]
- [điểm 3 — có số liệu/ví dụ cụ thể nếu có]

### Bằng chứng & nguồn
- [nguồn 1]: [thông tin cụ thể, trích dẫn trực tiếp nếu có]
- [nguồn 2]: [thông tin cụ thể, trích dẫn trực tiếp nếu có]

### Gaps & hạn chế
[Những gì chưa tìm được hoặc còn mơ hồ]

Viết súc tích, không dài hơn 500 từ. Ưu tiên số liệu và ví dụ cụ thể hơn phát biểu chung chung."""


def _format_search_results(results: list[SearchResult]) -> str:
    if not results:
        return "Không có kết quả tìm kiếm."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[Nguồn {i}] {r.title}")
        lines.append(f"URL: {r.url}")
        lines.append(f"Nội dung: {r.content}")
        lines.append("")
    return "\n".join(lines)


def run_researcher(state: ResearchState) -> ResearchState:
    logger.info(f"[Researcher] Bắt đầu research cho query: {state.query!r}")
    start = time.perf_counter()

    # 1. Search
    search_client = get_search_client()
    try:
        results = search_client.search(query=state.query, max_results=5)
        logger.info(f"[Researcher] Tìm được {len(results)} kết quả")
    except Exception as e:
        logger.error(f"[Researcher] Search thất bại: {e}")
        results = []

    raw_context = _format_search_results(results)

    # 2. LLM call
    user_message = f"""Query cần research: {state.query}

Kết quả tìm kiếm:
{raw_context}

Hãy tổng hợp thành research notes theo format đã quy định."""

    # FIX: init tokens trước try — tránh NameError nếu exception xảy ra
    input_tokens = 0
    output_tokens = 0

    try:
        response = _llm_client.complete(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_message,
        )
        research_notes = response.text
        input_tokens = response.input_tokens    # ← gán vào biến riêng
        output_tokens = response.output_tokens  # ← gán vào biến riêng
        logger.info(
            f"[Researcher] LLM OK — in={input_tokens} "
            f"out={output_tokens} cost=${response.cost_usd:.5f}"
        )
    except Exception as e:
        logger.error(f"[Researcher] LLM call thất bại: {e}")
        research_notes = (
            f"## RESEARCH NOTES\n\nLLM unavailable. Raw data:\n{raw_context}"
        )

    elapsed = (time.perf_counter() - start) * 1000
    logger.info(f"[Researcher] Xong trong {elapsed:.0f}ms")

    updated = state.model_copy(update={
        "research_notes": research_notes,
        "status": "analyzing",
        "iteration": state.iteration + 1,
    })

    return updated.add_trace(
        agent="researcher",
        action="search_and_synthesize",
        input_summary=f"query='{state.query}', search_results={len(results)}",
        output_summary=f"research_notes={len(research_notes)} chars",
        latency_ms=elapsed,
        input_tokens=input_tokens,    # ✅ luôn defined
        output_tokens=output_tokens,  # ✅ luôn defined
    )