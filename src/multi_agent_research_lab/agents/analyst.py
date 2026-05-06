"""
agents/analyst.py — Analyst Agent
Nhiệm vụ: đọc research_notes → phân tích có cấu trúc → ghi vào state.analysis_notes
CHỈ ĐƯỢC GHI: analysis_notes, status, trace

FIX: Xoá hàm analyze() dead code (được define nhưng không bao giờ được gọi).
FIX: Tăng depth — yêu cầu so sánh, ví dụ cụ thể, trade-offs trong prompt.
FIX: Init input_tokens/output_tokens = 0 trước try block —
     tránh NameError khi response chưa được assign.
"""

import logging
import time

from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)

_llm_client = LLMClient()

SYSTEM_PROMPT = """Bạn là một Senior Analyst với tư duy phản biện sắc bén.
Nhiệm vụ: Phân tích research notes và rút ra insights có chiều sâu.

Output PHẢI theo format:
## ANALYSIS NOTES

### Câu trả lời cốt lõi
[Trả lời trực tiếp câu hỏi gốc trong 2-3 câu — rõ ràng, không mơ hồ]

### Điểm chính (Key Findings)
1. [Finding 1 — kèm ví dụ cụ thể hoặc số liệu từ research]
2. [Finding 2 — kèm ví dụ cụ thể hoặc số liệu từ research]
3. [Finding 3 — kèm ví dụ cụ thể hoặc số liệu từ research]

### So sánh & Trade-offs
[Nếu topic có nhiều phương án/góc nhìn: so sánh rõ ràng pros/cons,
 khi nào dùng cái nào, điểm khác biệt quan trọng nhất — 3-5 câu]

### Phân tích sâu
[Ý nghĩa thực tiễn, tác động, ngữ cảnh áp dụng — 3-5 câu có ví dụ cụ thể]

### Hạn chế & điểm cần lưu ý
- [Hạn chế 1]
- [Hạn chế 2]

### Khuyến nghị
[1-2 khuyến nghị hành động cụ thể dựa trên evidence — "nên làm X khi Y"]

Không được bịa đặt thông tin không có trong research notes.
Nếu bằng chứng không đủ, nói rõ "evidence chưa đủ kết luận".
Ưu tiên phân tích so sánh và ví dụ cụ thể hơn phát biểu chung chung.
Giữ trong 450 từ."""


def run_analyst(state: ResearchState) -> ResearchState:
    logger.info("[Analyst] Bắt đầu phân tích research notes")
    start = time.perf_counter()

    if not state.research_notes:
        logger.warning("[Analyst] research_notes rỗng — không thể phân tích")
        updated = state.model_copy(update={
            "analysis_notes": "## ANALYSIS NOTES\n\nKhông có research notes để phân tích.",
            "status": "writing",
            "iteration": state.iteration + 1,
        })
        return updated.add_trace(
            agent="analyst",
            action="skip_empty_notes",
            input_summary="research_notes=empty",
            output_summary="skipped",
            latency_ms=0,
            input_tokens=0,
            output_tokens=0,
        )

    user_message = f"""Query gốc: {state.query}

Research notes từ Researcher agent:
{state.research_notes}

Hãy phân tích theo format đã quy định. Đặc biệt chú ý phần So sánh & Trade-offs."""

    # FIX: init tokens trước try — tránh NameError nếu exception xảy ra
    input_tokens = 0
    output_tokens = 0

    try:
        response = _llm_client.complete(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_message,
        )
        analysis_notes = response.text
        input_tokens = response.input_tokens    # ← gán vào biến riêng
        output_tokens = response.output_tokens  # ← gán vào biến riêng
        logger.info(
            f"[Analyst] LLM OK — in={input_tokens} "
            f"out={output_tokens} cost=${response.cost_usd:.5f}"
        )
    except Exception as e:
        logger.error(f"[Analyst] LLM call thất bại: {e}")
        analysis_notes = (
            "## ANALYSIS NOTES\n\n"
            f"LLM unavailable. Raw research notes được forward:\n{state.research_notes}"
        )

    elapsed = (time.perf_counter() - start) * 1000
    logger.info(f"[Analyst] Xong trong {elapsed:.0f}ms")

    updated = state.model_copy(update={
        "analysis_notes": analysis_notes,
        "status": "writing",
        "iteration": state.iteration + 1,
    })

    return updated.add_trace(
        agent="analyst",
        action="analyze_research",
        input_summary=f"research_notes={len(state.research_notes)} chars",
        output_summary=f"analysis_notes={len(analysis_notes)} chars",
        latency_ms=elapsed,
        input_tokens=input_tokens,    # ✅ luôn defined
        output_tokens=output_tokens,  # ✅ luôn defined
    )