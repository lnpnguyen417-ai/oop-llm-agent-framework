# Giao diện giữa các tầng

Mục tiêu: chốt **hợp đồng** giữa các tầng trước khi cài đặt, để mỗi người làm song song
rồi ghép ở T3 mà không phải sửa phần của nhau. Tài liệu chỉ nêu kiểu dữ liệu và chữ ký;
cách cài đặt do người phụ trách tự quyết.

Trạng thái: **Đã chốt** (2026-12-22). Tóm tắt ở mục [Bảng quyết định](#bảng-quyết-định).
Muốn đổi một điểm nào thì mở PR sửa file này trước, rồi mới sửa mã.

## 0. Bố cục module

```
src/mini_agent/
  errors.py        # cây exception chung
  mixins.py        # JsonMixin, ReprMixin
  messages.py      # Role, Message, ToolCall (kiểu dùng chung)
  llm/             # KĐ: LLM (ABC), FakeLLM, OllamaLLM (Mốc 2)
  memory/          # KĐ: Memory (ABC), ConversationMemory, WindowMemory, LongTermMemory (Mốc 2)
  tools/           # PN: ToolParam, BaseTool (ABC), ToolRegistry, các tool cụ thể
  tracing.py       # PN: Tracer (Protocol), TraceEvent, TraceSpan, ListTracer, NullTracer, CallbackTracer
  agent/           # ĐH: Agent, RunContext, PlanningStrategy (ABC), ReActStrategy, ReActParser,
                   #     AgentStep (ABC), ToolStep, FinalStep,
                   #     AgentTool, RememberTool (Mốc 2)
```

Quy tắc phụ thuộc: `errors`, `mixins`, `messages` không import tầng nào.
`llm`, `memory`, `tools`, `tracing` chỉ import các module dùng chung. Chỉ `agent` import các tầng khác.

## 1. `Message` (`messages.py`)

| Thành phần | Quyết định |
|---|---|
| `Role` | `enum.StrEnum`: `SYSTEM`, `USER`, `ASSISTANT`, `TOOL` |
| `Message` | `@dataclass(frozen=True)`: `role: Role`, `content: str`, `name: str \| None = None` |
| Ràng buộc | `role == TOOL` thì bắt buộc có `name` (tên tool); role khác thì `name` là `None`. Kiểm tra trong `__post_init__`, sai thì báo `ValueError` |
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
    @abstractmethod
    def model_name(self) -> str: ...
```

- LLM **chỉ trả văn bản**. Việc phân tích văn bản thành hành động thuộc về chiến lược
  lập kế hoạch (tầng agent), mỗi chiến lược có bộ phân tích riêng.
- Lý do: ReAct và Plan-Execute cần hai định dạng đầu ra khác nhau. Nếu LLM tự phân tích
  thì tầng LLM phải biết đang chạy chiến lược nào, tức là phụ thuộc ngược lên tầng agent.
- LLM không biết `Memory` tồn tại: chiến lược lấy lịch sử từ memory rồi truyền vào `generate`.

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
- Văn bản sai định dạng thì bộ phân tích báo `ParseError`; cách xử lý ở mục 9.

## 3. `ToolCall` (`messages.py`)

| Thành phần | Quyết định |
|---|---|
| Kiểu | `@dataclass(frozen=True)`: `tool_name: str`, `args: Mapping[str, Any]` |
| Defensive copy | `__post_init__` sao chép `args` thành `MappingProxyType(dict(args))` |
| Hash | `args` khai báo `field(hash=False)` vì mapping không hash được |
| Nguồn | Bộ phân tích của chiến lược tạo ra từ `Action` và `Action Input` (JSON object) |

Luồng: `ToolStep` (mục 9) giữ `ToolCall`, gọi `ToolRegistry` (mục 8) để tra tool theo `tool_name`,
tool kiểm tra `args` rồi chạy. Kết quả trả về là `str`, được yield dưới dạng
`Message(Role.TOOL, kết_quả, name=tool_name)` để `Agent` ghi vào lịch sử. Lỗi báo bằng `ToolError` (mục 9).

## 4. `FakeLLM` (`llm/fake.py`)

- `FakeLLM(responses: Iterable[str])`: sao chép kịch bản vào danh sách nội bộ.
- Mỗi lần `generate` trả câu tiếp theo theo thứ tự. Hết kịch bản thì báo
  `ScriptExhaustedError`, thông điệp ghi rõ số lần đã gọi.
- `calls` (property): bản sao các danh sách tin nhắn đã nhận. Test dùng để kiểm tra
  agent gửi đúng lịch sử cho LLM.
- `remaining` (property): số câu trả lời còn lại.
- `@classmethod from_file(path)` để nạp kịch bản demo từ `data/` (Mốc 2).
  Không đặt tên `from_json` vì `JsonMixin.from_json` nhận chuỗi JSON, không nhận đường dẫn.

Kịch bản là các chuỗi giống hệt đầu ra của mô hình thật, nên test kiểm tra luôn bộ phân tích.

## 5. `Memory` (`memory/`)

```
Memory (ABC)
  + add(message: Message) -> None          abstract
  + messages() -> list[Message]            abstract, trả về bản sao
  + clear() -> None                        abstract
      ▲
ConversationMemory   __len__, __iter__, __contains__, recent(n) là generator
      ▲
WindowMemory         max_messages: property, kiểm tra >= 2
                     override add(): giữ tin SYSTEM đầu, bỏ tin cũ nhất khi vượt giới hạn
```

- `clear` là abstract vì `Memory` không giữ dữ liệu, còn `messages()` chỉ trả bản sao.
- Chỉ **`Agent`** gọi `add`: một lần cho câu hỏi người dùng, rồi cho từng `Message` mà chiến lược
  yield (mục 9). Chiến lược chỉ đọc memory, nên có một nơi ghi duy nhất và không ghi trùng.
- `WindowMemory`:
  - `max_messages` không tính tin `SYSTEM` đầu.
  - Sau khi cắt, nếu tin còn lại đầu tiên là `TOOL` thì bỏ luôn, vì tin `Action` của nó đã mất.
    Do đó giới hạn tối thiểu là 2: đủ cho một cặp `Action` và kết quả tool.
  - Câu hỏi của người dùng cũng có thể bị cắt giữa một lần `run`; chiến lược xử lý việc này (mục 9).
    Muốn giữ đủ mọi bước của một lần `run` thì chọn `max_messages >= 2 * max_steps`.
- `LongTermMemory` (Mốc 2) là lớp riêng, **không** kế thừa `Memory`:
  `remember(text: str) -> None` và `search(query: str, limit: int = 5) -> list[str]`. Nó lưu
  tri thức chứ không lưu hội thoại, nên `messages()` vô nghĩa với nó. Ép kế thừa sẽ vi phạm LSP.
  - `search` tách `query` thành từ khóa, không phân biệt hoa thường, trả về tối đa `limit` mục
    khớp nhiều từ nhất trước; không có mục nào khớp thì trả về danh sách rỗng.
  - `remember` bỏ qua mục đã có, nên gọi lại với cùng nội dung không tạo bản trùng.
  - Dùng `JsonMixin` để lưu và tải, tách khỏi file phiên hội thoại vì tri thức dùng chung cho nhiều phiên.
  - Cách `Agent` dùng: xem mục 9.
- Lưu và tải phiên (Mốc 2): `to_dict` và `from_dict` (trả về `Self`), kết hợp `JsonMixin`.
  `WindowMemory` override cả hai để lưu thêm `max_messages`. Ghi và đọc file dùng `save`, `load` của mixin (mục 6).

## 6. Exception (`errors.py`) và mixin (`mixins.py`)

```
AgentError
 ├─ LLMError
 │   └─ ScriptExhaustedError        (KĐ)
 ├─ ToolError                       (PN)
 │   ├─ ToolNotFoundError
 │   └─ InvalidToolArgsError
 ├─ ParseError                      (ĐH)
 └─ MaxStepsExceededError           (ĐH)
```

- KĐ tạo `errors.py` với `AgentError`, `LLMError`, `ScriptExhaustedError`.
  PN và ĐH bổ sung lớp của mình qua PR.
- `JsonMixin`: `to_json() -> str` và `@classmethod from_json(s)`. Mixin khai báo
  `to_dict()` và `from_dict()` là abstract để mypy kiểm tra được; lớp dùng mixin phải cài đặt. KĐ viết, dùng cho `Message`;
  PN dùng lại cho `TraceEvent`. Mốc 2 thêm `save(path)` và `@classmethod load(path)`.
- `ReprMixin`: sinh `__repr__` từ các thuộc tính; dùng cho `FakeLLM`, `ConversationMemory`,
  `BaseTool`, `PlanningStrategy` và `ListTracer`.

## 7. `Tracer` (`tracing.py`)

```
class Tracer(Protocol):
    def record(self, event: TraceEvent) -> None: ...
```

`TraceEvent` là `@dataclass(frozen=True)`, dùng `JsonMixin`:

| Trường | Ý nghĩa |
|---|---|
| `step: int` | Bước trong vòng lặp, bắt đầu từ 1 |
| `kind: EventKind` | `enum.StrEnum`: `LLM`, `TOOL` |
| `name: str` | Tên mô hình hoặc tên tool |
| `args: Mapping[str, Any]` | Sao chép phòng thủ và `field(hash=False)` như `ToolCall`; lời gọi LLM thì để `{}` |
| `result: str` | Văn bản trả về; chuỗi rỗng nếu lời gọi lỗi |
| `started_at: float` | Thời điểm bắt đầu (`time.time()`) |
| `duration: float` | Số giây, đo bằng `time.perf_counter()` |
| `error: str \| None = None` | Thông điệp lỗi; `None` nếu thành công |

- `to_dict()` phải đổi `args` về `dict(self.args)`, vì `json.dumps` và `dataclasses.asdict`
  không xử lý được `MappingProxyType`.
- `TraceEvent` cài `__lt__` so sánh theo `started_at` để sắp xếp sự kiện theo thời gian.
- `ListTracer`: giữ sự kiện trong bộ nhớ; `record(event)`, `events` (property, trả về bản sao).
- `NullTracer`: `record` không làm gì, dùng khi không cần ghi vết. Nhờ vậy `tracer` luôn có giá trị,
  không phải kiểm tra `None` ở từng bước.
- `CallbackTracer(callback)`: gọi `callback(event)` mỗi khi `record(event)` được gọi
  (đáp ứng yêu cầu truyền hàm làm tham số).
- Các lớp trên không kế thừa `Tracer`.
- `TraceSpan(tracer, step, kind, name, args)` là context manager bọc một lời gọi: `__enter__` lưu
  mốc `time.time()` (cho `started_at`) và mốc `time.perf_counter()` (cho `duration`),
  `set_result(result)` ghi kết quả, `__exit__` tạo `TraceEvent` rồi gọi `record`. Nếu có
  exception thì ghi vào `error` và **không** nuốt lỗi.
- `Agent` nhận `tracer: Tracer` qua constructor rồi đưa vào `RunContext`. Chiến lược mở `TraceSpan`
  quanh mỗi lời gọi LLM, `ToolStep` mở quanh mỗi lần chạy tool, nên lời gọi lỗi cũng được ghi.
- Dùng `Protocol` thay vì ABC vì nơi gọi chỉ cần một khả năng (`record`), các cài đặt không có
  mã chung. Lớp nào có `record` đúng chữ ký đều dùng được, kể cả tracer giả trong test.
- Mốc 1 cần `Tracer`, `TraceEvent`, `TraceSpan`, `ListTracer`, `NullTracer`, `CallbackTracer`
  (đề yêu cầu có `Protocol` ở Mốc 1).
- Mốc 2:
  - `CompositeTracer`: chuyển sự kiện tới nhiều tracer, để vừa lưu vừa in ra màn hình.
  - `ExecutionTrace`: kế thừa `ListTracer` và `JsonMixin` để lưu/tải vết ra file; cài toán tử
    `__add__` để gộp hai trace và sắp xếp lại sự kiện bằng `__lt__`.

## 8. Tool (`tools/`)

```
class BaseTool(ABC):
    @property
    def name(self) -> str: ...
    @property
    def description(self) -> str: ...
    @property
    def params(self) -> tuple[ToolParam, ...]: ...
    def run(self, args: Mapping[str, Any]) -> str: ...
    def _validate(self, args: Mapping[str, Any]) -> None: ...
    @abstractmethod
    def _execute(self, args: Mapping[str, Any]) -> str: ...

class ToolRegistry:
    def register(self, tool: BaseTool) -> None: ...
    def get(self, tool_name: str) -> BaseTool: ...
    def list_tools(self, key: Callable[[BaseTool], str] | None = None) -> list[BaseTool]: ...
    def describe_all(self) -> list[str]: ...
    # __len__, __iter__ (duyệt BaseTool), __contains__ (theo tên)
```

| Thành phần | Quyết định |
|---|---|
| `ToolParam` | `@dataclass(frozen=True)`: `name: str`, `type: ParamType`, `description: str`, `required: bool = True` |
| `ParamType` | `enum.StrEnum`: `STRING`, `INTEGER`, `NUMBER`, `BOOLEAN` |
| `run` | Hàm cụ thể (Template Method): gọi `_validate(args)`, rồi gọi `_execute(args)`, và bọc lỗi lạ thành `ToolError` |
| `_validate` | Kiểm tra `args` theo `params`; thiếu, thừa hoặc sai kiểu thì báo `InvalidToolArgsError` |
| `_execute` | `@abstractmethod`; lớp con cài đặt logic thực thi sau khi tham số đã hợp lệ |
| `register` | Trùng tên thì báo `ValueError` |
| `get` | Không có tool thì báo `ToolNotFoundError` |
| `list_tools` | Trả về bản sao danh sách tool, có tham số `key=` tùy chọn để sắp xếp |
| `describe_all` | Mỗi tool một chuỗi gồm tên, mô tả và các tham số, để đưa vào system prompt |

- `params` dùng cho cả việc mô tả tool với LLM và việc kiểm tra `args`, nên hai bên không lệch nhau.
- Tool chỉ để lọt ra ngoài lỗi thuộc `ToolError`; lỗi khác (ví dụ `ZeroDivisionError`) được
  `BaseTool.run` bọc lại bằng `raise ToolError(...) from exc`.
- Mốc 2: `ToolFactory` tạo `ToolRegistry` từ file cấu hình. Factory tra hàm tạo tool trong một `dict`
  theo tên loại (`register(kind, builder)`), không dùng chuỗi `if/elif`.

## 9. Chiến lược và `Agent` (`agent/`)

```
@dataclass(frozen=True)
class RunContext:
    llm: LLM
    memory: Memory
    registry: ToolRegistry
    tracer: Tracer
    query: str

class PlanningStrategy(ABC):
    @abstractmethod
    def iter_steps(self, context: RunContext) -> Iterator[Message]: ...

class AgentStep(ABC):
    @property
    def is_final(self) -> bool: ...      # mặc định False, FinalStep override thành True
    @abstractmethod
    def run(self, context: RunContext, step: int) -> Iterator[Message]: ...

class ReActParser:
    def parse(self, text: str) -> AgentStep: ...

class Agent:
    def __init__(
        self,
        name: str,
        llm: LLM,
        memory: Memory,
        registry: ToolRegistry,
        strategy: PlanningStrategy,
        tracer: Tracer,
    ) -> None: ...
    def run(self, query: str) -> str: ...
```

| Lớp con của `AgentStep` | Giữ | `run` yield |
|---|---|---|
| `ToolStep` | văn bản LLM, `ToolCall` | `Message(ASSISTANT, văn_bản)`, rồi `Message(TOOL, kết_quả, name=tool_name)` |
| `FinalStep` | câu trả lời | `Message(ASSISTANT, câu_trả_lời)` |

- Chiến lược chạy vòng lặp và yield tin nhắn; `Agent` ghi từng tin vào memory.
- **Hợp đồng của `iter_steps`:**
  - Nơi gọi phải `memory.add` tin vừa nhận **trước khi** lấy tin tiếp theo. Chiến lược đọc lại
    `context.memory.messages()` ở mỗi bước nên luôn thấy lịch sử mới nhất.
  - Tin cuối cùng là `ASSISTANT` chứa câu trả lời; `Agent.run` trả về `content` của tin đó.
  - Câu hỏi đã có sẵn trong memory khi `iter_steps` bắt đầu.
- **Giữ câu hỏi trong prompt:** `Agent.run(query)` đặt câu hỏi vào `RunContext.query`. Khi dựng prompt,
  nếu `context.memory.messages()` không còn `Message(Role.USER, context.query)` (ví dụ đã bị
  `WindowMemory` cắt), chiến lược chèn lại tin này ngay sau system prompt.
  - Chỉ chèn vào danh sách gửi cho LLM, **không** ghi vào memory.
  - Không để `WindowMemory` tự ghim tin `USER` mới nhất, vì thông báo `ParseError` cũng là tin `USER`
    nên memory không phân biệt được đâu là câu hỏi.
- `RunContext` gom các thành phần luôn đi cùng nhau trong một lần `run`, nên thêm một thành phần không phải sửa chữ ký
  của mọi chiến lược.
- Bộ phân tích trả về `AgentStep` thay vì `ToolCall | FinalAnswer`: vòng lặp chỉ gọi `step.run(...)`,
  không cần `isinstance` để phân biệt hai trường hợp.
- **System prompt** do chiến lược tạo từ `registry.describe_all()` và quy ước định dạng (mục 2).
  Nó được đặt trước lịch sử mỗi lần gọi LLM và **không** ghi vào memory, nên không bị lặp khi
  gọi `run` nhiều lần.
- Mỗi lần gọi LLM tính là một bước. Hết `max_steps` mà chưa có `FinalStep` thì báo
  `MaxStepsExceededError`.

Xử lý lỗi trong vòng lặp:

| Lỗi | Nơi xử lý | Xử lý |
|---|---|---|
| `ToolError` (cả lớp con) | `ToolStep` | Yield `Message(Role.TOOL, thông_báo_lỗi, name=tool_name)` rồi chạy tiếp để LLM tự sửa |
| `ParseError` | Chiến lược | Yield `Message(Role.ASSISTANT, văn_bản)` và `Message(Role.USER, thông_báo_lỗi)` rồi chạy tiếp; không dùng `TOOL` vì không có tên tool |
| `LLMError` | Không bắt | `TraceSpan` ghi vết, lỗi báo ra ngoài và dừng vòng lặp |

Mốc 2:
- **Bộ nhớ dài hạn:** constructor của `Agent` thêm `long_term: LongTermMemory | None = None`, và
  `RunContext` thêm `facts: tuple[str, ...] = ()`. Cả hai có giá trị mặc định nên mã Mốc 1 không phải sửa.
  - Đầu mỗi lần `run(query)`, `Agent` gọi `long_term.search(query)` và đặt kết quả vào `facts`.
  - Chiến lược đưa `facts` vào system prompt. Chúng **không** được ghi vào memory hội thoại, nên không
    bị lặp giữa các lần `run` và không chiếm chỗ trong `WindowMemory`.
  - `Agent` chỉ đọc, không tự lưu câu trả lời sau mỗi `run`, để không lưu nhầm câu sai của LLM.
    Việc ghi do nơi dùng framework gọi `remember`, hoặc do LLM chủ động gọi qua `RememberTool`.
- **`RememberTool` (tùy chọn):** kế thừa `BaseTool`, nhận `LongTermMemory` qua constructor, có một
  tham số `text: STRING` và gọi `long_term.remember(text)`. Bật hay tắt bằng cách đăng ký tool,
  không phải sửa `Agent`.
  - Đặt ở `agent/` vì `tools/` không được import `memory/`.
  - `Agent` và `RememberTool` phải nhận **cùng một** đối tượng `LongTermMemory`; nếu khác, điều đã nhớ
    sẽ không bao giờ được tìm thấy mà cũng không có lỗi nào báo.
  - Điều vừa nhớ xuất hiện trong `facts` từ lần `run` sau, vì `Agent` chỉ tìm ở đầu mỗi `run`.
  - Tool chỉ ghi vào bộ nhớ; nơi dùng framework gọi `save(path)` để lưu ra file.
  - Chiến lược ghi `facts` vào system prompt như dữ liệu tham khảo, không phải chỉ dẫn, vì nội dung có
    thể đến từ file mà tool khác đọc.
  - Khác `NoteTool`: `NoteTool` ghi ghi chú cho người dùng ra file, `RememberTool` ghi tri thức để
    agent dùng lại.
- **Đa agent:** `AgentTool` kế thừa `BaseTool` và bọc một `Agent` (Adapter). Agent điều phối là một
  `Agent` bình thường có các `AgentTool` trong registry, nên không cần lớp con riêng.
- **`PlanAndExecuteStrategy`:** có `PlanParser` riêng và giao từng bước cho một `PlanningStrategy` khác.

## Luồng một bước

`Agent.run(query)`:

```
memory.add(Message(Role.USER, query))
với mỗi message trong strategy.iter_steps(context):
    memory.add(message)
trả về content của message cuối cùng
```

Mỗi bước trong `ReActStrategy.iter_steps(context)`:

```
Chiến lược (ĐH)                     LLM (KĐ)      Tools (PN)      Memory (KĐ)
  msgs = [system_prompt, *memory.messages()] ───────────────────────▶
         (chèn lại câu hỏi sau system_prompt nếu đã bị cắt)
  text = llm.generate(msgs) ────────▶                (trong TraceSpan)
  step = parser.parse(text)     → AgentStep
  yield từng Message của step.run(context, số_bước)
     ToolStep: registry.get(tool_name).run(args) ──▶ (trong TraceSpan)
  nếu step.is_final: dừng
```

Tầng agent chỉ thấy kiểu `LLM`, `Memory` và `Tracer`; cài đặt cụ thể được truyền qua constructor, ví dụ
`Agent(llm=FakeLLM([...]), memory=ConversationMemory(), tracer=ListTracer(), ...)`.

## Bảng quyết định

| # | Câu hỏi | Quyết định | Người phụ trách |
|---|---|---|---|
| 1 | Mỗi bước ReAct chỉ gọi một tool? | Có | Cả nhóm |
| 2 | `LLM.generate` trả `str` (phân tích ở chiến lược) hay đối tượng có cấu trúc? | `str` | KĐ + ĐH |
| 3 | Tool trả kết quả `str` hay kiểu `ToolResult` riêng? | `str`, lỗi báo bằng `ToolError` | PN |
| 4 | Các trường của `ToolCall` | `tool_name`, `args` | PN + ĐH |
| 5 | Ai gọi `memory.add`? | Agent, với từng `Message` chiến lược yield | Cả nhóm |
| 6 | Tên và vị trí exception gốc | `errors.AgentError` | Cả nhóm |
| 7 | Định dạng văn bản ReAct (`Thought` / `Action` / `Action Input` / `Final Answer`) | Như mục 2, kèm quy ước | ĐH |
| 8 | Ghi vết qua kiểu nào? | `Tracer` (Protocol), `TraceEvent` có `step`, `kind`, `error`, như mục 7; ghi qua `TraceSpan` | PN + ĐH |
| 9 | Mô tả tham số của tool dạng gì? | `ToolParam` (dataclass frozen), như mục 8 | PN + ĐH |
| 10 | Lỗi tool và lỗi parse xử lý thế nào? | Gửi lại cho LLM, tính vào số bước, như mục 9 | PN + ĐH |
| 11 | Ai tạo system prompt? | Chiến lược, không ghi vào memory | ĐH |
| 12 | Chữ ký `PlanningStrategy` và `Agent` | `iter_steps(context: RunContext)`, như mục 9 | ĐH |
| 13 | `Memory.clear` là abstract; `WindowMemory` cắt tin thế nào? | Như mục 5 | KĐ |
| 14 | Bộ phân tích trả về kiểu gì? | `AgentStep` (ABC): `ToolStep`, `FinalStep` | ĐH |
| 15 | Đa agent (Mốc 2) làm thế nào? | `AgentTool` bọc `Agent` thành tool | PN + ĐH |
| 16 | `Agent` dùng `LongTermMemory` (Mốc 2) thế nào? | Tìm một lần mỗi `run`, đưa vào system prompt qua `RunContext.facts` | KĐ + ĐH |
| 17 | Agent tự ghi nhớ (Mốc 2, tùy chọn) bằng cách nào? | LLM gọi `RememberTool`; `Agent` không tự lưu | KĐ + ĐH |
| 18 | Câu hỏi bị `WindowMemory` cắt giữa một lần `run` thì sao? | Chiến lược chèn lại từ `RunContext.query`, như mục 9 | KĐ + ĐH |

## Thứ tự PR

1. `feat/core-types`: `errors.py`, `mixins.py`, `messages.py` kèm test. Merge trước để PN và ĐH dùng.
2. `feat/llm-memory`: `LLM`, `FakeLLM`, `Memory`, `ConversationMemory`, `WindowMemory` kèm test.
3. Song song sau PR 1: tầng tool và `tracing.py` (PN), tầng agent với `FakeLLM` (ĐH).
