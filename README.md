# Mini Agent

Framework LLM agent nhỏ theo phong cách LangChain: agent nhận yêu cầu bằng ngôn ngữ tự
nhiên, gọi LLM để lập kế hoạch và dùng các công cụ để hoàn thành nhiệm vụ.
Phần lõi chỉ dùng thư viện chuẩn và `numpy`.

Đồ án môn Phương pháp lập trình hướng đối tượng (Python), HK1 2026–2027, đề tài 8.

**Trạng thái:** đã chốt giao diện giữa các tầng, đang cài đặt các lớp lõi.

## Cài đặt

Cần Python 3.12 trở lên.

```bash
git clone https://github.com/lnpnguyen417-ai/oop-llm-agent-framework.git
cd oop-llm-agent-framework
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Chạy

```bash
python -m mini_agent
```

Hiện lệnh này chỉ in thông báo khởi động. Các lệnh demo sẽ được bổ sung ở Mốc 2.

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
docs/             giao diện giữa các tầng, đề xuất
```

- [Giao diện giữa các tầng](docs/interfaces.md)
- [Đề xuất đồ án](docs/proposal/DeXuat.pdf)

## Thành viên

| MSSV | Họ và tên | Phụ trách |
|---|---|---|
| 25122074 | Đào Minh Đăng Khoa | Tầng LLM và bộ nhớ |
| 25122054 | Lê Nguyễn Phúc Nguyên | Tầng công cụ và ghi vết |
| 25122069 | Nguyễn Đức Huy | Tầng agent, chiến lược lập kế hoạch và điều phối |
