# Cài đặt, chạy và phát triển local

Tài liệu này dành cho người chạy mã nguồn trên máy cá nhân. Hướng dẫn triển khai bản cloud nằm
riêng tại [Cloud Run](../deploy/CLOUD_RUN.md).

## Yêu cầu

- Python 3.11 trở lên.
- [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường và dependency.
- API key của nhà cung cấp model muốn dùng. Chat cloud cần `GEMINI_API_KEY` hoặc
  `OPENAI_API_KEY`; các tích hợp khác là tùy chọn.
- Tesseract nếu muốn dùng OCR dự phòng. Cài PaddleOCR bằng `uv sync --extra paddle-ocr`; lần OCR
  đầu có thể cần tải model về máy.

## Cài đặt và khởi chạy

Chạy tại thư mục gốc dự án:

```bash
uv sync --extra dev
cp .env.example .env
```

Mở `.env`, thêm API key cần thiết. `GEMINI_MODEL` mặc định là `gemini-3.1-flash-lite`.
`TAVILY_API_KEY` bật tra cứu web; nếu chưa cấu hình, chat thường vẫn hoạt động nhưng tìm web sẽ
trả thông báo cấu hình.

```bash
uv run uvicorn app.main:app --reload
```

Mở <http://127.0.0.1:8000>. Kiểm tra dịch vụ tại <http://127.0.0.1:8000/health>.

Để cài thêm MCP hoặc browser automation:

```bash
uv sync --extra dev --extra mcp --extra browser
uv run playwright install chromium
```

Sau đó khởi chạy server như trên. Browser automation chỉ được mở các domain nằm trong
`BROWSER_ALLOWED_DOMAINS`.

## Cấu hình nhà cung cấp và dữ liệu

- Khóa API chỉ đặt ở `.env` hoặc secret manager; không nhúng vào frontend hay commit lên Git.
- Chọn nhà cung cấp và model trong khung chat. Gemini dùng Google OpenAI-compatible endpoint;
  model mặc định đọc từ `GEMINI_MODEL`.
- Chọn `OCR_ENGINE=auto` để ưu tiên PaddleOCR nếu cài được rồi dùng Tesseract dự phòng;
  `paddle` yêu cầu PaddleOCR; `tesseract` chỉ dùng Tesseract.
- `DEFAULT_TIMEZONE` nhận tên IANA, ví dụ `Asia/Ho_Chi_Minh`.
- Dữ liệu local mặc định gồm SQLite tại `data/app.db`, file tải lên tại `UPLOAD_DIR`, và chỉ mục
  Chroma tại `RAG_STORE_DIR`. Giữ các thư mục này ngoài Git và sao lưu riêng nếu cần.
- `.env` đã được Git ignore. Dùng `.env.example` làm danh sách biến mẫu, không ghi giá trị bí mật
  vào đó.

## Luồng chat và công cụ

Frontend gửi nội dung tới backend qua `POST /api/chat/stream` và nhận Server-Sent Events. Trình
duyệt tự gửi `conversation_id`; client khác có thể tạo hội thoại bằng `POST /api/conversations` rồi
đính ID vào các lượt chat tiếp theo. API chat truyền JSON có trường `message`.

```bash
curl -N http://127.0.0.1:8000/api/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"Xin chào"}'
```

Agent đăng ký tool trong `app/tools.py`; router chọn các schema liên quan cho từng lượt. Mỗi tool
có kiểm tra tham số, giới hạn thời gian và ngân sách số lần gọi. Tác vụ có thể thay đổi trạng thái
bên ngoài sẽ tạo đề xuất để người dùng duyệt. Các giới hạn thường dùng gồm `MAX_TOOL_CALLS`,
`TOOL_TIMEOUT_SECONDS`, và `TOOL_MAX_RETRIES`.

Các tool tích hợp sẵn gồm web search/fetch, calculator, simple interest, ngày giờ/múi giờ, thời
tiết, đổi tiền, tìm kiếm tài liệu và các thao tác dựa trên kết nối tùy chọn. Web search dùng
Tavily, hỗ trợ tối đa năm nguồn trích dẫn. Web fetch kiểm tra DNS/IP công khai và giới hạn nội dung
đọc được.

## Tài liệu và RAG

Tệp có thể tải lên gồm PDF, DOCX, TXT, Markdown, PNG, JPG, WEBP, TIFF, BMP, HEIC và HEIF. Mặc định
giới hạn kích thước là 10 MB (`MAX_UPLOAD_BYTES`). PDF được trích xuất theo trang; trang scan và ảnh
được OCR. Mặc định OCR giới hạn 15 trang scan mỗi PDF và ảnh 40 megapixel.

Nội dung được tách theo cấu trúc/heading trước, sau đó chia theo kích thước và overlap; metadata
giữ tên tệp, trang và trạng thái OCR. Chỉ mục local dùng Chroma và embedding multilingual của
FastEmbed. Truy vấn kết hợp tìm vector với BM25, hòa thứ hạng bằng RRF, rồi có thể rerank bằng
multilingual cross-encoder. Với câu hỏi khác ngôn ngữ tài liệu, model có thể tạo biến thể truy vấn
tiếng Anh để bổ sung kết quả; câu hỏi gốc vẫn được dùng khi tổng hợp câu trả lời.

Các biến chỉnh retrieval gồm `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, số lượng ứng viên,
`RAG_TOP_K`, `RAG_MIN_RELEVANCE_SCORE`, `RAG_RERANK_ENABLED`, `RAG_RERANK_SCORE_MARGIN`, và
`RAG_SEARCH_TIMEOUT_SECONDS`. Các model embedding/reranking có thể tải lần đầu và được lưu dưới
`RAG_STORE_DIR/models`.

API quản lý hội thoại: `GET/POST /api/conversations`,
`GET /api/conversations/{id}/messages`, `PATCH/DELETE /api/conversations/{id}`.
API tài liệu: `POST /api/files`, `GET /api/files`, `GET /api/files/{id}`,
`POST /api/files/{id}/index`, `DELETE /api/files/{id}`. API ghi nhớ gồm
`GET/POST /api/memories`, `PATCH/DELETE /api/memories/{id}`.

## Kiểm tra mã nguồn

```bash
uv run pytest -q
uv run ruff check app tests scripts benchmarks
```

GitHub Actions chạy kiểm thử và static checks khi push hoặc mở pull request. Không cần API key để
chạy bộ hồi quy offline; một số bài đánh giá live cần provider credentials.

## Chạy benchmark

Đánh giá RAG trên toàn bộ 100 câu hỏi fixture:

```bash
uv run python -m scripts.evaluate_rag
```

Đánh giá router trên toàn bộ 72 câu hỏi fixture:

```bash
uv run python -m scripts.evaluate_router
```

Router benchmark gửi prompt tới model đã cấu hình, có thể tiêu thụ quota hoặc phát sinh phí. Nó
đánh giá quyết định route/action, không thực thi tool và không chấm tính đúng đắn của câu trả lời.
Các lỗi provider làm lần chạy chưa hoàn chỉnh; không so sánh số liệu đó với lần chạy đủ.

Chấm các quan sát đã ghi và gán nhãn thủ công, không gọi model hay dịch vụ production:

```bash
uv run python -m scripts.evaluate_quality eval-input.json
```

Schema, định nghĩa chỉ số, fixture, holdout và giới hạn của các kết quả được mô tả trong
[benchmark methodology](../benchmarks/README.md). Kết quả benchmark cố định là tín hiệu hồi quy
cho bộ dữ liệu đó, không đảm bảo chất lượng cho mọi người dùng.

## Kết nối tùy chọn

### MCP

Cài extra MCP, sao chép `config/mcp_servers.example.json` thành `config/mcp_servers.json`, rồi
cấu hình các biến `GOOGLE_DRIVE_CLIENT_ID`, `GOOGLE_DRIVE_CLIENT_SECRET` và
`GOOGLE_DRIVE_REFRESH_TOKEN`. Có thể tạo refresh token trên máy local bằng
`uv run python scripts/google_drive_oauth.py`; helper chỉ yêu cầu scope `drive.readonly` và lưu
token vào `.secrets/google-drive-refresh-token`. File cấu hình thật bị Git ignore. Trong
`DEMO_MODE`, chỉ Firebase owner (`OWNER_FIREBASE_UID`) được thấy/dùng Google Drive MCP;
`GET /api/mcp/servers` cũng yêu cầu owner. App chỉ expose `search_files`, `read_file_content`,
`get_file_metadata` và `list_recent_files`; parser từ chối config Drive có endpoint hoặc tool
khác.

### Tài khoản Google, GitHub và Telegram

- GitHub public lookup không cần token; `GITHUB_TOKEN` thêm quyền truy cập xác thực.
  `GITHUB_TASK_REPO=owner/repo` chọn repository cho thao tác issue.
- Gmail/Calendar cần `GOOGLE_ACCESS_TOKEN` hoặc cả `GOOGLE_CLIENT_ID`,
  `GOOGLE_CLIENT_SECRET`, `GOOGLE_REFRESH_TOKEN` với OAuth scopes tương ứng. Drive MCP dùng bộ
  credential riêng `GOOGLE_DRIVE_*`.
- Telegram cần `TELEGRAM_BOT_TOKEN` và `TELEGRAM_CHAT_ID`.

Lưu credentials trong `.env`; không commit chúng. Gửi email/tin nhắn, tạo lịch, thay đổi issue,
nhấp trong browser và các MCP write calls cần người dùng duyệt trước khi thực thi.
