# Multi-Agent Research Lab

## Tổng quan

Đây là skeleton của một lab multi-agent research workflow.
Nội dung chính gồm:

- `src/multi_agent_research_lab/cli.py`: CLI entrypoint với 2 command `baseline` và `multi-agent`.
- `src/multi_agent_research_lab/graph/workflow.py`: định nghĩa pipeline LangGraph, supervisor routing giữa các agent.
- `src/multi_agent_research_lab/core/state.py`: model trạng thái chung `ResearchState` và trace.
- `src/multi_agent_research_lab/services/llm_client.py`: wrapper LLM/OpenAI/OpenRouter, gộp token và latency.
- `src/multi_agent_research_lab/evaluation/benchmark.py`: benchmark so sánh single-agent vs multi-agent.
- `reports/`: chứa output benchmark và trace sau khi chạy.
- `tests/`: kiểm thử unit cho các agent và report rendering.

## Cấu trúc chính

- `src/multi_agent_research_lab/agents/`: định nghĩa các agent `researcher`, `analyst`, `writer`, `supervisor`, `critic`.
- `src/multi_agent_research_lab/graph/`: xây dựng state graph và `run_pipeline(query)`.
- `src/multi_agent_research_lab/evaluation/`: benchmark và report.
- `src/multi_agent_research_lab/observability/`: logging và tracing.

## Workflow của bài

1. `supervisor` đọc `ResearchState` và quyết định agent tiếp theo.
2. Nếu chưa có `research_notes`, workflow đi qua `researcher`.
3. Nếu đã có `research_notes` nhưng chưa có `analysis_notes`, workflow đi qua `analyst`.
4. Nếu đã có `analysis_notes` nhưng chưa có `final_answer`, workflow đi qua `writer`.
5. `critic` có thể chạy để đánh giá/chấm lại kết quả.
6. Sau mỗi agent, trạng thái trở lại `supervisor` để kiểm tra bước tiếp theo.
7. Khi `final_answer` đã có hoặc đạt giới hạn iteration, workflow kết thúc.

```mermaid
flowchart TD
    Supervisor[Supervisor]
    Researcher[Researcher]
    Analyst[Analyst]
    Writer[Writer]
    Critic[Critic]
    Done[Done]

    Supervisor -->|no research_notes| Researcher
    Supervisor -->|has research_notes| Analyst
    Supervisor -->|has analysis_notes| Writer
    Supervisor -->|review required| Critic
    Supervisor -->|final_answer ready| Done

    Researcher --> Supervisor
    Analyst --> Supervisor
    Writer --> Supervisor
    Critic --> Supervisor
```

## Cách dùng

### 1. Chuẩn bị môi trường

1. Kích hoạt virtualenv:

```bash
source .venv/Scripts/activate
```

2. Cài dependencies và cài package dưới dạng editable:

```bash
python -m pip install -e .
```

3. Tạo file `.env` ở gốc repo với thông tin API:

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_MODEL=gpt-4o-mini
```

Tùy chọn:

```env
LANGSMITH_API_KEY=...
TAVILY_API_KEY=...
LOG_LEVEL=INFO
```

### 2. Chạy CLI demo

- Single-agent baseline:

```bash
malab baseline --query "What are the main impacts of AI on the labor market?"
```

- Multi-agent workflow:

```bash
malab multi-agent --query "What are the main impacts of AI on the labor market?"
```

Nếu `malab` chưa có, bạn có thể chạy trực tiếp bằng Python sau khi đã cài package:

```bash
python -m multi_agent_research_lab.cli baseline --query "..."
python -m multi_agent_research_lab.cli multi-agent --query "..."
```

## Chạy benchmark

Benchmark so sánh hai chế độ `single-agent` và `multi-agent`, ghi ra:

- `reports/benchmark_raw.json`
- `reports/benchmark_report.md`
- `reports/traces.jsonl`

### Câu lệnh benchmark cơ bản

```bash
python -m multi_agent_research_lab.evaluation.benchmark \
  --query "What are the main impacts of AI on the labor market?" \
  --runs 2 \
  --output reports
```

Nếu muốn benchmark nhiều truy vấn cùng lúc:

```bash
python -m multi_agent_research_lab.evaluation.benchmark \
  --query "What are the main impacts of AI on the labor market?" \
  --query "Explain the key differences between RAG and fine-tuning for LLMs." \
  --runs 3
```

### Điểm quan trọng

- `--runs`: số lần lặp cho mỗi truy vấn.
- `--output`: thư mục chứa `benchmark_report.md`, `benchmark_raw.json`, `traces.jsonl`.
- Nếu không chỉ định `--query`, benchmark dùng hai truy vấn mặc định.

## Kết quả benchmark

Sau khi chạy, mở file:

- `reports/benchmark_report.md` để xem tóm tắt so sánh.
- `reports/benchmark_raw.json` để xem chi tiết từng lượt chạy.

## Ghi chú

- `src/multi_agent_research_lab/evaluation/benchmark.py` dùng `LLMClient` và `LLMJudge` để đo chất lượng và hallucination.
- `src/multi_agent_research_lab/graph/workflow.py` là trái tim của multi-agent pipeline.
- `src/multi_agent_research_lab/core/state.py` lưu toàn bộ state và phép trace các agent.

---

## Tóm tắt nhanh các lệnh chính

| Mục đích | Lệnh |
|---|---|
| Cài package | `python -m pip install -e .` |
| Chạy baseline | `malab baseline --query "..."` |
| Chạy multi-agent | `malab multi-agent --query "..."` |
| Chạy benchmark | `python -m multi_agent_research_lab.evaluation.benchmark --query "..." --runs 2` |

## Những điểm đã làm thêm:
1. đã dùng thêm critic agent.
2. đã làm guardrail cho hệ thống.

## Các file cần nộp:
1. Các ảnh cần nộp tại screenshots
2. reports/benchmark_report.md
3. failure_modes.md
