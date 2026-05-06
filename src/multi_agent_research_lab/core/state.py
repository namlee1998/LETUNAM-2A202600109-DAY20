"""
core/state.py — Shared state cho toàn bộ LangGraph workflow.
Mỗi agent CHỈ được ghi vào field của mình.
"""

from typing import Literal
from pydantic import BaseModel, Field
import time


class TraceEntry(BaseModel):
    agent: str
    action: str
    input_summary: str
    output_summary: str
    latency_ms: float
    timestamp: float = Field(default_factory=time.time)
    input_tokens: int = 0    
    output_tokens: int = 0 


class ResearchState(BaseModel):
    # === Input ===
    query: str

    # === Agent fields — mỗi agent chỉ ghi vào field của mình ===
    research_notes: str = ""     
    analysis_notes: str = ""     
    final_answer: str = "" 
    critique_notes: str = ""     
    quality_score: int = 0       

    # === Control flow ===
    iteration: int = 0
    status: Literal[
        "routing", "researching", "analyzing", "writing", "critiquing", "done", "error"
        
    ] = "routing"
    next_node: str = ""          # Supervisor quyết định

    # === Observability ===
    trace: list[TraceEntry] = Field(default_factory=list)
    error_message: str = ""

    def add_trace(
        self,
        agent: str,
        action: str,
        input_summary: str,
        output_summary: str,
        latency_ms: float,
        input_tokens: int = 0,    # ← THÊM
        output_tokens: int = 0, 
    ) -> "ResearchState":
        """Trả về state mới với trace entry được append (immutable)."""
        entry = TraceEntry(
            agent=agent,
            action=action,
            input_summary=input_summary,
            output_summary=output_summary,
            latency_ms=latency_ms,
            input_tokens=input_tokens,    
            output_tokens=output_tokens,
        )
        return self.model_copy(update={"trace": [*self.trace, entry]})