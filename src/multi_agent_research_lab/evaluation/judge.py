"""
evaluation/judge.py — Improved LLM-as-judge for benchmark.

Fixes:
- Strict scoring rubric (avoid always-5 issue)
- Verbosity penalty
- Output validation
- Raw logging for debugging
- Pairwise comparison support
"""

from __future__ import annotations

import json
import logging
import re
from typing import Tuple, List

logger = logging.getLogger(__name__)


# ======================
# PROMPTS
# ======================

JUDGE_SYSTEM_PROMPT = """Bạn là evaluator CỰC KỲ KHẮT KHE.

Chấm điểm từ 1-5 theo quy tắc:

- 5 = gần như hoàn hảo, không có lỗi đáng kể
- 4 = tốt nhưng còn thiếu hoặc chưa sâu
- 3 = trung bình, có thiếu sót rõ
- 2 = kém, nhiều vấn đề
- 1 = rất tệ

Tiêu chí:
- accuracy: sai 1 fact quan trọng → <=3
- completeness: thiếu ý lớn → <=3
- coherence: khó đọc → <=3
- depth: chỉ liệt kê → <=3

QUAN TRỌNG:
- KHÔNG được cho tất cả tiêu chí = 5 trừ khi thật sự xuất sắc
- Câu trả lời dài nhưng không thêm giá trị → trừ điểm depth

Trả về DUY NHẤT JSON:
{
  "accuracy": int,
  "completeness": int,
  "coherence": int,
  "depth": int,
  "overall": float,
  "reasoning": "..."
}
"""


PAIRWISE_SYSTEM_PROMPT = """Bạn là evaluator.

So sánh hai câu trả lời A và B cho cùng một câu hỏi.

Tiêu chí:
- accuracy
- completeness
- clarity
- depth
- conciseness (trừ điểm nếu dài dòng)

QUY TẮC:
- Phải chọn bên tốt hơn nếu có khác biệt
- Chỉ chọn "tie" nếu gần như tương đương

Trả về JSON:
{
  "winner": "A" | "B" | "tie",
  "reasoning": "..."
}
"""


HALLUCINATION_SYSTEM_PROMPT = """Bạn là fact-checker.

Kiểm tra xem final_answer có claim nào KHÔNG có trong research_notes không.

Trả về JSON:
{
  "hallucinated_claims": ["..."],
  "hallucination_rate": float,
  "verdict": "clean" | "minor" | "major"
}
"""


# ======================
# MODELS
# ======================

class JudgeResult:
    def __init__(
        self,
        accuracy: float,
        completeness: float,
        coherence: float,
        depth: float,
        overall: float,
        reasoning: str,
        hallucination_rate: float = 0.0,
        hallucinated_claims: List[str] | None = None,
        hallucination_verdict: str = "clean",
    ):
        self.accuracy = accuracy
        self.completeness = completeness
        self.coherence = coherence
        self.depth = depth
        self.overall = overall
        self.reasoning = reasoning
        self.hallucination_rate = hallucination_rate
        self.hallucinated_claims = hallucinated_claims or []
        self.hallucination_verdict = hallucination_verdict

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "completeness": self.completeness,
            "coherence": self.coherence,
            "depth": self.depth,
            "overall": self.overall,
            "reasoning": self.reasoning,
            "hallucination_rate": self.hallucination_rate,
            "hallucinated_claims": self.hallucinated_claims,
            "hallucination_verdict": self.hallucination_verdict,
        }


# ======================
# HELPERS
# ======================

def _parse_json_response(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _validate_score(data: dict):
    for k in ["accuracy", "completeness", "coherence", "depth"]:
        if k not in data:
            raise ValueError(f"Missing field: {k}")
        if not isinstance(data[k], (int, float)) or not (1 <= data[k] <= 5):
            raise ValueError(f"Invalid score {k}={data[k]}")


# ======================
# MAIN CLASS
# ======================

class LLMJudge:
    def __init__(self, llm_client) -> None:
        self._llm = llm_client

    # -------- SINGLE SCORE --------
    def score(self, query: str, answer: str) -> JudgeResult:
        user_prompt = f"""Câu hỏi:
{query}

Câu trả lời:
{answer}
"""

        try:
            response = self._llm.complete(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            logger.info("RAW JUDGE RESPONSE: %s", response.text)

            data = _parse_json_response(response.text)
            _validate_score(data)

            scores = [
                data["accuracy"],
                data["completeness"],
                data["coherence"],
                data["depth"],
            ]

            overall = data.get("overall", round(sum(scores) / 4, 1))

            return JudgeResult(
                accuracy=float(data["accuracy"]),
                completeness=float(data["completeness"]),
                coherence=float(data["coherence"]),
                depth=float(data["depth"]),
                overall=float(overall),
                reasoning=data.get("reasoning", ""),
            )

        except Exception as e:
            logger.error("Judge lỗi: %s", e)

            return JudgeResult(
                accuracy=2.5,
                completeness=2.5,
                coherence=2.5,
                depth=2.5,
                overall=2.5,
                reasoning=f"Judge error: {e}",
            )

    # -------- PAIRWISE --------
    def compare(self, query: str, answer_a: str, answer_b: str) -> Tuple[str, str]:
        user_prompt = f"""Câu hỏi:
{query}

Answer A:
{answer_a}

Answer B:
{answer_b}
"""

        try:
            response = self._llm.complete(
                system_prompt=PAIRWISE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            logger.info("RAW COMPARE RESPONSE: %s", response.text)

            data = _parse_json_response(response.text)

            winner = data.get("winner", "tie")
            reasoning = data.get("reasoning", "")

            if winner not in ["A", "B", "tie"]:
                raise ValueError(f"Invalid winner: {winner}")

            return winner, reasoning

        except Exception as e:
            logger.error("Compare lỗi: %s", e)
            return "tie", f"error: {e}"

    # -------- HALLUCINATION --------
    def check_hallucination(
        self, research_notes: str, final_answer: str
    ) -> Tuple[float, List[str], str]:

        if not research_notes or not final_answer:
            return 0.0, [], "clean"

        user_prompt = f"""Research notes:
{research_notes[:1500]}

Answer:
{final_answer[:1500]}
"""

        try:
            response = self._llm.complete(
                system_prompt=HALLUCINATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )

            logger.info("RAW HALLUCINATION RESPONSE: %s", response.text)

            data = _parse_json_response(response.text)

            return (
                float(data.get("hallucination_rate", 0.0)),
                data.get("hallucinated_claims", []),
                data.get("verdict", "clean"),
            )

        except Exception as e:
            logger.error("Hallucination lỗi: %s", e)
            return 0.0, [], "unknown"