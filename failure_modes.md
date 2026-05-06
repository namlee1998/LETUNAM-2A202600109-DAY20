# Failure Modes & Cách Fix — Lab 20 Multi-Agent Research System

## 1. Supervisor loop vô hạn

**Triệu chứng:** Route history lặp lại một agent mãi — `['researcher', 'researcher', 'researcher', ...]` — không bao giờ tiến sang analyst hay writer.

**Nguyên nhân:** `_fast_route()` trả về `None` nhưng LLM cũng ra route sai, hoặc worker agent chạy xong nhưng không ghi đúng field vào state (ví dụ `research_notes` vẫn `None` sau khi Researcher chạy xong).

**Cách fix:**

```python
# Trong supervisor._fast_route(), thêm fallback cứng
if state.iteration > 3 and state.research_notes is None:
    state.errors.append("Researcher failed 3 times, forcing analyst")
    return "analyst"
```

Và luôn verify sau mỗi worker:

```python
# Cuối _run_researcher()
assert state.research_notes is not None, "Researcher did not populate research_notes"
```

---

## 2. State không được cập nhật đúng

**Triệu chứng:** Supervisor thấy `research_notes=None` dù Researcher đã chạy. Log thấy `ResearcherAgent: xong` nhưng supervisor vẫn route về researcher.

**Nguyên nhân:** Đây là bug điển hình khi dùng LangGraph `StateGraph` — list fields như `route_history` bị **overwrite** thay vì append do cơ chế shallow merge của LangGraph.

**Cách fix:** Dùng manual loop thay vì LangGraph StateGraph:

```python
# ĐÚNG — truyền thẳng object, không qua LangGraph merge
state = worker_fn(state)

# SAI — LangGraph merge sẽ reset list fields
return {"research_notes": ..., "route_history": [...]}
```

---

## 3. LLM trả về route không hợp lệ

**Triệu chứng:** `SupervisorAgent: LLM tra ve route khong hop le 'researcher.'` (có dấu chấm), hoặc LLM trả về cả câu như `"I think the next step is analyst"`.

**Nguyên nhân:** Model không tuân thủ instruction "reply with exactly one word" — đặc biệt hay xảy ra với các model nhỏ như `gpt-4o-mini`.

**Cách fix:** Strip aggressively + whitelist check:

```python
import re

route = resp.content.strip().lower()
route = re.sub(r"[^a-z]", "", route)  # xóa mọi ký tự không phải chữ
if route not in VALID_ROUTES:
    route = self._fast_route(state) or "researcher"  # fallback về fast-path
```

---

## 4. Token cost nổ khi context dài

**Triệu chứng:** `tokens_in=8000+` ở Writer hoặc Analyst — bill tăng nhanh, latency cao (10s+/call).

**Nguyên nhân:** `research_notes` chứa toàn bộ snippet từ Tavily (5–10 sources × 500 words), rồi truyền nguyên xi vào Analyst, sau đó cả `research_notes + analysis_notes` truyền vào Writer.

**Cách fix:** Truncate trước khi pass:

```python
# Trong _run_analyst()
MAX_RESEARCH_CHARS = 3000
truncated = state.research_notes[:MAX_RESEARCH_CHARS]
if len(state.research_notes) > MAX_RESEARCH_CHARS:
    truncated += "\n[... truncated for token efficiency]"
```

---

## 5. Tavily timeout làm treo pipeline

**Triệu chứng:** Pipeline treo im lặng 30–60 giây tại `ResearcherAgent: bat dau search`, không có log tiếp theo.

**Nguyên nhân:** Tavily API không có timeout mặc định trong SDK, một số query phức tạp có thể mất rất lâu hoặc không trả về.

**Cách fix:** Wrap search call với timeout:

```python
import threading

def _search_with_timeout(self, query: str, timeout: int = 10) -> list:
    result = []

    def run():
        try:
            result.extend(self._real_search(query, 5))
        except Exception as e:
            pass

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=timeout)

    if not result:
        logger.warning("Search timeout sau %ds, fallback sang mock", timeout)
        return self._mock_search(query)
    return result
```

---

## 6. Critic chạy không đúng lúc

**Triệu chứng:** Critic được gọi trước khi có `final_answer`, gây ra `AttributeError: 'NoneType' object` khi đọc `state.final_answer`.

**Nguyên nhân:** Supervisor routing logic không enforce thứ tự — Critic có thể được LLM chọn bất kỳ lúc nào.

**Cách fix:** Hard-code điều kiện trong `_fast_route()`:

```python
# Critic chỉ được chạy sau khi writer xong
if "writer" in state.route_history and state.final_answer:
    if "critic" not in state.route_history:
        return "critic"
```

Không để Supervisor tự quyết định có gọi Critic hay không — đây là điều kiện logic, không phải judgment call.

---

## Tổng hợp nhanh

| # | Failure Mode | Dấu hiệu nhận biết | Fix chính |
|---|---|---|---|
| 1 | Supervisor loop vô hạn | route_history lặp 1 agent | Fallback cứng sau N iterations |
| 2 | State không persist | Field vẫn None sau khi worker chạy | Dùng manual loop, bỏ LangGraph merge |
| 3 | LLM route không hợp lệ | Route có dấu câu hoặc là cả câu | Strip + regex + whitelist fallback |
| 4 | Token cost nổ | tokens_in > 5000, latency > 15s | Truncate notes trước khi pass |
| 5 | Tavily timeout | Pipeline treo im lặng | Wrap search với threading timeout |
| 6 | Critic sai thứ tự | AttributeError trên final_answer | Hard-code điều kiện trong _fast_route |
