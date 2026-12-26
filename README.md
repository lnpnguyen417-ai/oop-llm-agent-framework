# Mini Agent

Framework LLM agent nhỏ theo phong cách LangChain: agent nhận yêu cầu bằng ngôn ngữ tự
nhiên, gọi LLM để lập kế hoạch và dùng các công cụ để hoàn thành nhiệm vụ.
Phần lõi chỉ dùng thư viện chuẩn và `numpy`.

Đồ án môn Phương pháp lập trình hướng đối tượng (Python), HK1 2026–2027, đề tài 8.

**Trạng thái:** hoàn thành Mốc 1. Bốn tầng LLM, bộ nhớ, tool và agent đã chạy cùng nhau với `FakeLLM`.

## Cài đặt

Cần Python 3.12 trở lên.

**Bước 1. Mở terminal ở thư mục dự án**, là thư mục có file `pyproject.toml`.

- Nếu đã giải nén từ file zip: mở terminal ngay trong thư mục vừa giải nén, không cần clone.
- Nếu chưa có mã nguồn: clone repo.

```
git clone https://github.com/lnpnguyen417-ai/oop-llm-agent-framework.git
cd oop-llm-agent-framework
```

**Bước 2. Tạo môi trường ảo và cài đặt.**

Windows, dùng Command Prompt:

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

macOS hoặc Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

- Terminal của VS Code trên Windows thường là PowerShell: gõ `cmd` rồi mới chạy các lệnh trên.
- Máy Windows không có lệnh `py` thì thay bằng `python`.
- Nếu pip báo `requires a different Python`, máy đang dùng bản cũ hơn 3.12: cài bản mới,
  xóa thư mục `.venv` rồi làm lại bước 2.

## Chạy

```bash
python -m mini_agent
```

Hiện lệnh này chỉ in thông báo khởi động. Các lệnh demo sẽ được bổ sung ở Mốc 2.

### Ví dụ: đổi 150 USD sang VND

Lưu đoạn sau thành `vi_du.py` ở thư mục gốc rồi chạy `python vi_du.py`. `FakeLLM` trả lời
theo kịch bản, còn hai tool là thật.

```python
from pathlib import Path

from mini_agent.agent.agent import Agent
from mini_agent.agent.react import ReActStrategy
from mini_agent.llm.fake import FakeLLM
from mini_agent.memory.conversation import ConversationMemory
from mini_agent.tools import CalculatorTool, ExchangeRateTool, ToolRegistry
from mini_agent.tracing import ListTracer

llm = FakeLLM(
    [
        'Action: exchange_rate\nAction Input: {"base": "USD", "quote": "VND"}',
        'Action: calculator\nAction Input: {"expression": "150 * 25400"}',
        "Final Answer: 150 USD = 3810000 VND.",
    ]
)
rates = ExchangeRateTool.from_file(Path("data/exchange_rates.json"))
tracer = ListTracer()
agent = Agent(
    name="assistant",
    llm=llm,
    memory=ConversationMemory(),
    registry=ToolRegistry([rates, CalculatorTool()]),
    strategy=ReActStrategy(),
    tracer=tracer,
)

print(agent.run("Đổi 150 USD sang VND."))
for event in tracer:
    print(event.step, event.kind, event.name, event.result.splitlines()[0])
```

Kết quả gồm câu trả lời và vết của từng bước:

```
150 USD = 3810000 VND.
1 llm fake Action: exchange_rate
1 tool exchange_rate 1 USD = 25400 VND
2 llm fake Action: calculator
2 tool calculator 3810000
3 llm fake Final Answer: 150 USD = 3810000 VND.
```

## Kiểm tra

```bash
ruff check .
mypy --strict src
pytest --cov=src --cov-report=term-missing
```

Test không cần mạng hay API key.

## Cấu trúc

```
src/mini_agent/   mã nguồn
tests/            unit test (pytest)
data/             dữ liệu giả lập cho tool
docs/             giao diện giữa các tầng, đề xuất (chỉ có trong repo Git)
```

- [Giao diện giữa các tầng](https://github.com/lnpnguyen417-ai/oop-llm-agent-framework/blob/main/docs/interfaces.md)
- [Đề xuất đồ án](https://github.com/lnpnguyen417-ai/oop-llm-agent-framework/blob/main/docs/proposal/DeXuat.pdf)

## Thành viên

| MSSV | Họ và tên | Phụ trách |
|---|---|---|
| 25122074 | Đào Minh Đăng Khoa | Tầng LLM và bộ nhớ |
| 25122054 | Lê Nguyễn Phúc Nguyên | Tầng công cụ và ghi vết |
| 25122069 | Nguyễn Đức Huy | Tầng agent, chiến lược lập kế hoạch và điều phối |
