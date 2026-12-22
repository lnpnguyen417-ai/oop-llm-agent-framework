# Giao diện giữa các tầng

Mục tiêu: chốt **hợp đồng** giữa các tầng trước khi cài đặt, để mỗi người làm song song
rồi ghép ở T3 mà không phải sửa phần của nhau. Tài liệu chỉ nêu kiểu dữ liệu và chữ ký;
cách cài đặt do người phụ trách tự quyết.

Trạng thái: **Đã chốt** (2026-12-22). Tóm tắt ở mục [Quyết định đã chốt](#quyết-định-đã-chốt).
Riêng mục 7 (`Tracer`) mới bổ sung, **chờ PN và ĐH duyệt**.
Muốn đổi một điểm nào thì mở PR sửa file này trước, rồi mới sửa mã.

## 0. Bố cục module

```
src/mini_agent/
  errors.py        # cây exception chung
  mixins.py        # JsonMixin, ReprMixin
  messages.py      # Role, Message, ToolCall (kiểu dùng chung)
  llm/             # KĐ: LLM (ABC), FakeLLM, OllamaLLM (Mốc 2)
  memory/          # KĐ: Memory (ABC), ConversationMemory, WindowMemory, LongTermMemory (Mốc 2)
  tools/           # PN
  tracing.py       # PN: Tracer (Protocol), TraceEvent, ListTracer
  agent/           # ĐH
```

Quy tắc phụ thuộc: `errors`, `mixins`, `messages` không import tầng nào.
`llm`, `memory`, `tools`, `tracing` chỉ import các module dùng chung. Chỉ `agent` import các tầng khác.

## 1. `Message` (`messages.py`)

| Thành phần | Quyết định |
|---|---|
| `Role` | `enum.StrEnum`: `SYSTEM`, `USER`, `ASSISTANT`, `TOOL` |
| `Message` | `@dataclass(frozen=True)`: `role: Role`, `content: str`, `name: str \| None = None` |
| Ràng buộc | `role == TOOL` thì bắt buộc có `name` (tên tool); role khác thì `name` là `None`. Kiểm tra trong `__post_init__` |
| Chuyển đổi | `to_dict() -> dict[str, Any]`, `@classmethod from_dict(data)`; `role` ghi ra JSON bằng giá trị chuỗi |

Lý do:
- `Enum` giúp mypy bắt lỗi gõ sai role.
- `frozen=True` cho `__eq__` và `__hash__` nhất quán.
- Mỗi bước chỉ gọi một tool, nên chỉ cần `name`, không cần `tool_call_id`.

## 2. `LLM` (`llm/base.py`)

```
class LLM(ABC):
    @abstractmethod
    def generate(self, messages: Sequence[Message]) -> str: ...
    @property
    def model_name(self) -> str: ...
```

- LLM **chỉ trả văn bản**. Việc phân tích văn bản thành hành động thuộc về chiến lược
  lập kế hoạch (tầng agent), mỗi chiến lược có bộ phân tích riêng.
- Lý do: ReAct và Plan-Execute cần hai định dạng đầu ra khác nhau. Nếu LLM tự phân tích
  thì tầng LLM phải biết đang chạy chiến lược nào, tức là phụ thuộc ngược lên tầng agent.
- LLM không biết `Memory` tồn tại: agent lấy lịch sử từ memory rồi truyền vào `generate`.

Định dạng văn bản ReAct:

```
Thought: cần tỷ giá USD/VND
Action: exchange_rate
Action Input: {"base": "USD", "quote": "VND"}
```
hoặc khi kết thúc:
```
Final Answer: 150 USD ≈ ... VND
```

Quy ước:
- Mỗi phản hồi có **đúng một** trong hai: cặp `Action` + `Action Input`, hoặc `Final Answer`.
- Từ khóa viết đúng như trên, mỗi từ khóa ở đầu một dòng; `Thought` có thể bỏ qua.
- `Action Input` là một object JSON trên một dòng; không cần tham số thì ghi `{}`.
- Văn bản sai định dạng thì bộ phân tích báo lỗi thuộc cây `AgentError` (ĐH đặt tên).

## 3. `ToolCall` (`messages.py`)

| Thành phần | Quyết định |
|---|---|
| Kiểu | `@dataclass(frozen=True)`: `tool_name: str`, `args: Mapping[str, Any]` |
| Defensive copy | `__post_init__` sao chép `args` thành `MappingProxyType(dict(args))` |
| Hash | `args` khai báo `field(hash=False)` vì mapping không hash được |
| Nguồn | Bộ phân tích của chiến lược tạo ra từ `Action` và `Action Input` (JSON object) |

Luồng: agent nhận `ToolCall`, gọi registry của PN để tra tool theo `tool_name`,
tool kiểm tra `args` rồi chạy. Kết quả trả về là `str` và được agent ghi vào lịch sử
dưới dạng `Message(Role.TOOL, kết_quả, name=tool_name)`. Lỗi báo bằng `ToolError`.

## 4. `FakeLLM` (`llm/fake.py`)

- `FakeLLM(responses: Iterable[str])`: sao chép kịch bản vào danh sách nội bộ.
- Mỗi lần `generate` trả câu tiếp theo theo thứ tự. Hết kịch bản thì báo
  `ScriptExhaustedError`, thông điệp ghi rõ số lần đã gọi.
- `calls` (property): bản sao các danh sách tin nhắn đã nhận. Test dùng để kiểm tra
  agent gửi đúng lịch sử cho LLM.
- `remaining` (property): số câu trả lời còn lại.
- `@classmethod from_json(path)` để nạp kịch bản demo từ `data/` (Mốc 2).

Kịch bản là các chuỗi giống hệt đầu ra của mô hình thật, nên test kiểm tra luôn bộ phân tích.

## 5. `Memory` (`memory/`)

```
Memory (ABC)
  + add(message: Message) -> None          abstract
  + messages() -> list[Message]            abstract, trả về bản sao
  + clear() -> None
      ▲
ConversationMemory   __len__, __iter__, __contains__, recent(n) là generator
      ▲
WindowMemory         max_messages: property, kiểm tra > 0
                     override add(): giữ tin SYSTEM đầu, bỏ tin cũ nhất khi vượt giới hạn
```

- **Agent** gọi `add` sau mỗi bước (câu hỏi người dùng, phản hồi LLM, kết quả tool).
- `LongTermMemory` (Mốc 2) là lớp riêng, **không** kế thừa `Memory`:
  `remember(text) -> None` và `search(keyword) -> list[str]`. Nó lưu tri thức chứ không
  lưu hội thoại, nên `messages()` vô nghĩa với nó. Ép kế thừa sẽ vi phạm LSP.
- Lưu và tải phiên (Mốc 2): `to_dict` và `from_dict`, kết hợp `JsonMixin`.

## 6. Exception (`errors.py`) và mixin (`mixins.py`)

```
AgentError
 ├─ LLMError
 │   └─ ScriptExhaustedError        (KĐ)
 ├─ ToolError                       (PN)
 │   ├─ ToolNotFoundError
 │   └─ InvalidToolArgsError
 └─ MaxStepsExceededError           (ĐH)
```

- KĐ tạo `errors.py` với `AgentError`, `LLMError`, `ScriptExhaustedError`.
  PN và ĐH bổ sung lớp của mình qua PR.
- `JsonMixin`: `to_json() -> str` và `@classmethod from_json(s)`. Yêu cầu lớp dùng mixin
  tự có `to_dict()` và `from_dict()`; ghi rõ trong docstring. KĐ viết, dùng cho `Message`;
  PN dùng lại cho `TraceEvent`.
- `ReprMixin`: sinh `__repr__` từ các thuộc tính; dùng cho `FakeLLM` và `ConversationMemory`.

## 7. `Tracer` (`tracing.py`)

```
class Tracer(Protocol):
    def record(self, event: TraceEvent) -> None: ...
```

| Thành phần | Đề xuất |
|---|---|
| `TraceEvent` | `@dataclass(frozen=True)`, dùng `JsonMixin`: `kind: str` (`"llm"` hoặc `"tool"`), `name: str` (tên mô hình hoặc tool), `args: Mapping[str, Any]`, `result: str`, `started_at: float`, `duration: float` (giây) |
| `args` | Sao chép phòng thủ và `field(hash=False)` như `ToolCall`; với lời gọi LLM thì để `{}` |
| `ListTracer` | Giữ sự kiện trong bộ nhớ: `record(event)`, `events` (property, trả về bản sao). Không kế thừa `Tracer` |

- `Agent` nhận `tracer: Tracer` qua constructor và gọi `record` sau mỗi lời gọi LLM và mỗi lần chạy tool.
- Dùng `Protocol` thay vì ABC vì agent chỉ cần một khả năng (`record`), các cài đặt không có
  mã chung. Lớp nào có `record` đúng chữ ký đều dùng được, kể cả tracer giả trong test.
- Mốc 1 cần `Tracer`, `TraceEvent`, `ListTracer` (đề yêu cầu có `Protocol` ở Mốc 1).
  Xuất vết ra file để Mốc 2.

## Luồng một bước

```
Agent (ĐH)                          LLM (KĐ)      Tools (PN)      Memory (KĐ)
  msgs = memory.messages() ─────────────────────────────────────────▶
  text = llm.generate(msgs) ────────▶
  action = parser.parse(text)   → ToolCall | FinalAnswer
  nếu ToolCall: result = registry.get(call.tool_name).run(call.args) ─▶
  memory.add(Message(Role.TOOL, result, name=call.tool_name)) ──────▶
  (tracer ghi lại từng bước: LLM call, tool, tham số, kết quả, thời gian)
```

Agent chỉ thấy kiểu `LLM`, `Memory` và `Tracer`; cài đặt cụ thể được truyền qua constructor, ví dụ
`Agent(llm=FakeLLM([...]), memory=ConversationMemory(), tracer=ListTracer(), ...)`.

## Quyết định đã chốt

| # | Câu hỏi | Quyết định | Người phụ trách |
|---|---|---|---|
| 1 | Mỗi bước ReAct chỉ gọi một tool? | Có | Cả nhóm |
| 2 | `LLM.generate` trả `str` (phân tích ở chiến lược) hay đối tượng có cấu trúc? | `str` | KĐ + ĐH |
| 3 | Tool trả kết quả `str` hay kiểu `ToolResult` riêng? | `str`, lỗi báo bằng `ToolError` | PN |
| 4 | Các trường của `ToolCall` | `tool_name`, `args` | PN + ĐH |
| 5 | Ai gọi `memory.add`? | Agent | KĐ + ĐH |
| 6 | Tên và vị trí exception gốc | `errors.AgentError` | Cả nhóm |
| 7 | Định dạng văn bản ReAct (`Thought` / `Action` / `Action Input` / `Final Answer`) | Như mục 2, kèm quy ước | ĐH |
| 8 | Agent ghi vết qua kiểu nào? | `Tracer` (Protocol), như mục 7 (_chờ duyệt_) | PN + ĐH |

## Thứ tự PR

1. `feat/core-types`: `errors.py`, `mixins.py`, `messages.py` kèm test. Merge trước để PN và ĐH dùng.
2. `feat/llm-memory`: `LLM`, `FakeLLM`, `Memory`, `ConversationMemory`, `WindowMemory` kèm test.
3. Song song sau PR 1: tầng tool và `tracing.py` (PN), tầng agent với `FakeLLM` (ĐH).
