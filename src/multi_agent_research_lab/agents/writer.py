"""
agents/writer.py — Writer Agent
Nhiệm vụ: đọc research_notes + analysis_notes → tổng hợp final_answer → status=done
CHỈ ĐƯỢC GHI: final_answer, status, trace

FIX: Bỏ truncate cứng [:2000] — trước đây cắt mất phần cuối của analysis_notes.
FIX: Thêm yêu cầu "ví dụ cụ thể" và "so sánh" vào system prompt để tăng depth score.
"""

import logging
import time
import uuid

from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.observability.tracing import get_tracer

logger = logging.getLogger(__name__)

tracer = get_tracer()
_llm_client = LLMClient()

SYSTEM_PROMPT = """Bạn là một Senior Writer chuyên viết báo cáo research chuyên sâu.
Nhiệm vụ: Tổng hợp research notes và analysis notes thành báo cáo hoàn chỉnh, sâu sắc.

Output PHẢI theo format:
# [Tiêu đề phù hợp với query]

## Tóm tắt điều hành
[3-4 câu: câu trả lời trực tiếp + điểm quan trọng nhất]

## Phân tích chi tiết
[Trình bày đầy đủ các findings — BẮT BUỘC có:
 - Ít nhất 2 ví dụ cụ thể hoặc số liệu
 - So sánh rõ ràng nếu topic có nhiều phương án
 - Giải thích cơ chế hoạt động, không chỉ liệt kê]

## Kết luận
[Kết luận dứt khoát, actionable — "Nên dùng X khi Y vì Z"]

## Hạn chế & nghiên cứu thêm
[Điểm còn chưa rõ, câu hỏi cần research tiếp]

Không thêm thông tin ngoài input.
Ưu tiên depth và cụ thể hơn độ dài — tối đa 700 từ."""


def run_writer(state: ResearchState) -> ResearchState:
    run_id = str(uuid.uuid4())
    logger.info("[Writer] Bắt đầu viết final answer")
    start = time.perf_counter()

    has_research = bool(state.research_notes)
    has_analysis = bool(state.analysis_notes)

    if not has_research and not has_analysis:
        fallback = f"# Kết quả Research\n\nKhông đủ dữ liệu cho: {state.query}"
        return state.model_copy(update={
            "final_answer": fallback,
            "status": "critiquing",
            "iteration": state.iteration + 1,
        }).add_trace(
            agent="writer",
            action="skip_empty",
            input_summary="empty",
            output_summary="fallback",
            latency_ms=0,
        )

    # FIX: Bỏ [:2000] — truyền toàn bộ notes vào writer
    # Nếu lo ngại context window, dùng max_tokens cao hơn thay vì truncate input
    user_message = f"""Query: {state.query}

=== RESEARCH NOTES ===
{state.research_notes}

=== ANALYSIS NOTES ===
{state.analysis_notes}

Hãy viết báo cáo hoàn chỉnh. Đảm bảo có ví dụ cụ thể và so sánh rõ ràng."""
    input_tokens = 0
    output_tokens = 0
    try:
        with tracer.span("writer", "write_final_answer", run_id=run_id) as span:
            span.set_input(state.query)

            response = _llm_client.complete(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_message,
            )
            final_answer = response.text

            span.set_output(final_answer)
            span.set_tokens(
                input_tokens = response.input_tokens,
                output_tokens = response.output_tokens,
                model=_llm_client.model,
            )
            logger.info(
                f"[Writer] LLM OK — in={response.input_tokens} "
                f"out={response.output_tokens} cost=${response.cost_usd:.5f}"
            )

    except Exception as e:
        logger.error(f"[Writer] LLM call thất bại: {e}")
        final_answer = (
            f"# Error fallback\n\nQuery: {state.query}\n\n"
            f"{state.research_notes}\n\n{state.analysis_notes}"
        )

    elapsed = (time.perf_counter() - start) * 1000

    updated = state.model_copy(update={
        "final_answer": final_answer,
        "status": "critiquing",
        "iteration": state.iteration + 1,
    })

    return updated.add_trace(
        agent="writer",
        action="synthesize_final_answer",
        input_summary=f"research={len(state.research_notes)}c analysis={len(state.analysis_notes)}c",
        output_summary=f"final={len(final_answer)} chars",
        latency_ms=elapsed,
        input_tokens=response.input_tokens,   # ← THÊM
        output_tokens=response.output_tokens,
    )