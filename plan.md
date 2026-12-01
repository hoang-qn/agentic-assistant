# Kế hoạch triển khai Agentic Assistant — 6 giai đoạn, 17 hạng mục

Mình sẽ lập kế hoạch theo hướng Software Engineering + AI Engineering, nghĩa là mỗi chức năng đều có yêu cầu cụ thể, luồng xử lý, công việc lập trình, test cases và tiêu chí nghiệm thu.

Mục tiêu là sau khi hoàn thành một giai đoạn, bro có một phiên bản ứng dụng chạy ổn định, sử dụng được và không cần làm lại kiến trúc khi mở rộng.

## 1. Roadmap tổng thể

01

Agent Foundation

F01 · F09 · F02 · F05 · F06

Chat, History, Tool Calling, Calculator, Datetime

Chatbot có streaming, lưu hội thoại và tự gọi tools cơ bản

02

Web Intelligence

F03 · F04

Web Search, Web Fetch

Agent tìm kiếm và đọc thông tin trên Internet

03

Knowledge & Memory

F07 · F08 · F11

Document Reader, RAG, Long-Term Memory

Agent hỏi đáp tài liệu có citations, nhớ thông tin xuyên hội thoại

04

Agent Skills

F10 · F15

Skill Registry, Research Skill

Agent vận dụng quy trình nhiều bước để giải quyết nhiệm vụ

05

Advanced Agent

F16 · F19 · F18 · F17

MCP, External APIs, Browser, Multi-Agent

Agent kết nối dịch vụ, thao tác trình duyệt và giao việc cho subagents

06

Quality & Release

F20 + nghiệm thu hệ thống

Monitoring, Evaluation, Security, Deployment

Ứng dụng có tracing, đánh giá định lượng và triển khai bằng Docker

Phạm vi đã chốt:

- Thực hiện đầy đủ 17 chức năng, loại F12, F13, F14.
- Backend Python + FastAPI, một Main Agent dùng LangChain/LangGraph.
- SQLite và ChromaDB local, không triển khai nhiều services từ đầu.
- Frontend HTML/CSS/JavaScript đơn giản.
- Mỗi giai đoạn có code, unit test, integration test và demo.
- Chưa cần Kubernetes hoặc microservices.

Tài liệu LangChain hiện tại sử dụng `create_agent` cho vòng lặp LLM và tools, đồng thời cung cấp middleware và persistence để mở rộng.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.langchain.com\&sz=32)

Docs by LangChain+1



# Giai đoạn 1 — Agent Foundation

Ưu tiên thực hiện đầu tiên

## Mục tiêu

Xây dựng một chatbot có giao diện giống ChatGPT ở mức cơ bản, có khả năng:

- Trò chuyện với LLM qua API.
- Streaming nội dung trả lời.
- Lưu lịch sử và tiếp tục conversation.
- Tự động quyết định gọi tool hay trả lời trực tiếp.
- Sử dụng calculator và datetime.
- Xử lý lỗi và hủy generation.

Đây là nền tảng cho tất cả chức năng sau này.

## 1.1. Các hạng mục chi tiết

### Bước 01 — F01: Conversational Chat

Công việc cần thực hiện

| ID   | Task            | Chi tiết                                                             |
| ---- | --------------- | -------------------------------------------------------------------- |
| 1.1  | Project Setup   | Tạo repository, venv, `pyproject.toml`, `.env.example`               |
| 1.2  | Configuration   | Đọc API keys, model name, temperature từ environment                 |
| 1.3  | LLM Connection  | Kết nối một provider, hỗ trợ thay đổi model bằng config              |
| 1.4  | System Prompt   | Định nghĩa vai trò, cách trả lời và nguyên tắc sử dụng tools sau này |
| 1.5  | FastAPI         | Tạo `/health`, `/api/chat/stream`                                    |
| 1.6  | Streaming       | Truyền nội dung từ LLM đến browser bằng SSE                          |
| 1.7  | Frontend        | Chat interface, message input, send button, loading, Markdown        |
| 1.8  | Error Handling  | Xử lý timeout, lỗi API key, rate limit, network error                |
| 1.9  | Stop Generation | Cho phép hủy request và dừng xử lý phía backend                      |
| 1.10 | Testing         | Mock LLM, API tests và UI smoke test                                 |

Luồng xử lý:

```mermaid
flowchart LR
    User[User message] --> UI[Chat UI]
    UI --> API[FastAPI SSE]
    API --> Agent[Agent and model]
    Agent --> UI
```

Đối với frontend chỉ cần một trang HTML, không cần React.

FastAPI đã có hỗ trợ SSE và streaming theo tài liệu chính thức.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://fastapi.tiangolo.com\&sz=32)

FastAPI



Test cases bắt buộc:

- Gửi "Xin chào" và nhận câu trả lời.
- Gửi câu hỏi tiếng Việt và tiếng Anh.
- Hiển thị câu trả lời theo stream, không phải chờ toàn bộ kết quả.
- Gửi message trống hoặc quá dài.
- API key sai.
- LLM bị timeout hoặc trả lỗi 429.
- User nhấn Stop giữa lúc đang tạo câu trả lời.
- Reload trang không làm backend gặp lỗi.

Nghiệm thu: Giao diện chat hoạt động end-to-end, stream ổn định, không làm lộ API key ra frontend.

### Bước 02 — F09: Conversation History

Công việc cần thực hiện

| ID  | Task               | Chi tiết                                            |
| --- | ------------------ | --------------------------------------------------- |
| 2.1 | SQLite Setup       | Tạo database trong `data/app.db`                    |
| 2.2 | Conversations      | Tạo, liệt kê, đổi tên, xóa cuộc hội thoại           |
| 2.3 | Messages           | Lưu message, role, timestamp và trạng thái          |
| 2.4 | Checkpointer       | Tích hợp LangGraph SQLite Checkpointer              |
| 2.5 | Thread Mapping     | Mỗi conversation ánh xạ với một `thread_id` ổn định |
| 2.6 | History UI         | Sidebar hiển thị conversation                       |
| 2.7 | Context Management | Giới hạn history, tóm tắt khi vượt ngưỡng           |
| 2.8 | Persistence        | Khôi phục conversation sau khi restart ứng dụng     |
| 2.9 | Cleanup            | Xóa messages và checkpoints khi xóa conversation    |

Không nên tự nối toàn bộ chat history vào prompt nếu đã sử dụng LangGraph checkpointer, vì có thể dẫn đến lặp ngữ cảnh.

Luồng:

`User Message → Conversation ID → Load Checkpoint → Agent → Response → Save Checkpoint → Update UI`

Test cases:

- A và B là hai conversations độc lập.
- Agent nhớ câu trước trong cùng conversation.
- Restart server vẫn tiếp tục được hội thoại.
- Xóa conversation thì không còn truy cập được history của nó.
- Khi history quá dài, Agent vẫn trả lời mà không vượt context window.
- Hủy stream giữa chừng không tạo bản ghi conversation sai trạng thái.

Nghiệm thu: Conversation persistence hoạt động ổn định; short-term memory được quản lý theo thread.

Trạng thái triển khai: Hoàn tất; persistence, restart, context giới hạn và cancellation đều có test.

### Bước 03 — F02: Tool Calling Engine

Đây là hạng mục kỹ thuật quan trọng nhất ở giai đoạn đầu.

Công việc cần thực hiện

| ID   | Task                | Chi tiết                                     |
| ---- | ------------------- | -------------------------------------------- |
| 3.1  | Tool Definition     | Quy định tên, mô tả, arguments schema        |
| 3.2  | Tool Registration   | Tạo danh sách tools cho `create_agent`       |
| 3.3  | Tool Selection      | LLM tự quyết định gọi tool                   |
| 3.4  | Argument Validation | Validate dữ liệu đầu vào bằng schema         |
| 3.5  | Tool Execution      | Thực thi tool trong phạm vi được phép        |
| 3.6  | Result Handling     | Đưa kết quả tool về Agent                    |
| 3.7  | Agent Loop          | LLM có thể gọi tool tiếp theo                |
| 3.8  | Execution Limits    | Giới hạn số lần gọi, timeout, retry          |
| 3.9  | Streaming Events    | Hiển thị trạng thái tool execution trên UI   |
| 3.10 | Mock Testing        | Test tools giả trước khi tích hợp tools thật |

Không cần viết lại toàn bộ tool loop của LangChain. Mình đề xuất dùng tool calling có sẵn, sau đó bổ sung phần validation, permission và logging bằng wrapper/middleware khi cần.

Luồng:

```mermaid
flowchart LR
    Request --> Validate[Validate tool and arguments]
    Validate --> Execute[Run tool]
    Execute --> Result[Return structured result]
    Result --> Agent[Agent creates final answer]
```

Mũi tên cuối quay lại LLM để mô hình tạo câu trả lời cuối cùng từ kết quả tool.

Test cases:

- Câu hỏi đơn giản không gọi tool.
- Câu hỏi cần tool thì chọn đúng tool.
- Arguments không hợp lệ được xử lý đúng.
- Tool trả lỗi có cấu trúc.
- Agent có thể gọi hai tools liên tiếp.
- Unknown tool bị từ chối.
- Vượt `max_tool_calls` thì kết thúc an toàn.
- Một tool chậm không làm toàn ứng dụng treo vô hạn.

Nghiệm thu: Agent có thể giải quyết nhiệm vụ bằng mock tools trước khi có calculator và datetime thực tế.

Trạng thái triển khai: Hoàn tất; 11 test F02 và API SSE tool progress đều pass.

### Bước 04 — F05: Calculator

Chức năng:

- Cộng, trừ, nhân, chia.
- Lũy thừa, căn bậc hai.
- Phần trăm.
- Biểu thức có dấu ngoặc.
- Tính toán lãi suất đơn giản.

Ví dụ input:

```
{
  "expression": "(15000000 * 12) * 0.1"
}
```

Output:

```
{
  "result": 18000000
}
```

Nên xử lý bằng parser có giới hạn toán tử, không dùng `eval()` để chạy biểu thức tùy ý.

Test: Khoảng 20–30 trường hợp bao gồm phép toán đúng, chia cho 0, biểu thức sai, số rất lớn, input độc hại.

Nghiệm thu: Agent biết gọi calculator khi cần tính toán và sử dụng kết quả tool thay vì tự tính lại.

Trạng thái triển khai: Hoàn tất; 49 test F05, bao gồm parser an toàn và agent dùng kết quả thật.

### Bước 05 — F06: Datetime Tool

Chức năng:

- Ngày, giờ hiện tại.
- Chuyển đổi múi giờ.
- Tính khoảng cách giữa hai ngày.
- Xử lý ngày tương đối.
- Tính ngày trong tuần.

Ví dụ:

> "Còn bao nhiêu ngày đến ngày 01/01/2027?"

Agent cần lấy ngày hiện tại từ tool rồi tính số ngày còn lại.

Dùng `datetime` và `zoneinfo` của Python, mặc định timezone được cấu hình, không hardcode UTC+7 cho mọi trường hợp.

Test: Timezone, cuối tháng, năm nhuận, chuyển năm, ngày không hợp lệ và thời điểm chuyển DST ở những múi giờ áp dụng.

Trạng thái triển khai: Hoàn tất; 29 test F06, gồm DST, múi giờ cấu hình và demo datetime → calculator.

### 1.2. Cấu trúc source code khi kết thúc giai đoạn 1

```
agentic-assistant/
├── app/
│   ├── main.py
│   ├── agent.py
│   ├── config.py
│   ├── storage.py
│   ├── tools/
│   │   └── basic.py
│   └── static/
│       └── index.html
├── tests/
│   ├── test_chat.py
│   ├── test_history.py
│   └── test_tools.py
├── data/
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

### 1.3. Bài kiểm tra nghiệm thu giai đoạn 1

Demo tích hợp

User:

"Hôm nay là ngày nào? Từ hôm nay đến ngày 1/1/2027 còn bao nhiêu ngày? Nếu mỗi ngày tôi tiết kiệm 100.000 VND thì được bao nhiêu tiền?"

Agent cần thực hiện:

1. Gọi `datetime_tool` lấy ngày hiện tại và tính số ngày.
2. Gọi `calculator` tính tổng tiền tiết kiệm.
3. Tổng hợp kết quả, hiển thị rõ các giả định.
4. Stream câu trả lời lên giao diện.
5. Lưu lịch sử vào SQLite.
6. Khi user hỏi tiếp "Nếu tăng lên 150.000 thì sao?", Agent hiểu ngữ cảnh và tính lại.

Chỉ chuyển sang giai đoạn 2 khi cả 5 chức năng hoạt động ổn định, test tự động đều pass, và demo trên chạy từ đầu đến cuối mà không phải thao tác thủ công trong backend.

# Giai đoạn 2 — Web Intelligence

## Mục tiêu

Mở rộng Agent thành chatbot có thể tìm kiếm thông tin thực tế trên Internet, đọc nội dung website và tổng hợp câu trả lời kèm nguồn.

Đầu ra giai đoạn này phải giống một Web Research Assistant cơ bản, chưa cần planning phức tạp.

### Bước 06 — F03: Web Search

| ID  | Task              | Chi tiết                                               |
| --- | ----------------- | ------------------------------------------------------ |
| 6.1 | Search Provider   | Tích hợp Tavily Search API                             |
| 6.2 | Search Tool       | Tạo `web_search(query, max_results)`                   |
| 6.3 | Search Filters    | Giới hạn số kết quả, lọc ngày và domain nếu API hỗ trợ |
| 6.4 | Response Parsing  | Chuẩn hóa title, URL, snippet, ngày xuất bản           |
| 6.5 | Tool Registration | Đăng ký tool vào Agent                                 |
| 6.6 | Source Handling   | Lưu source metadata cho citation                       |
| 6.7 | Error Handling    | Xử lý timeout, quota, 429, empty results               |
| 6.8 | UI                | Hiển thị nguồn và đường dẫn có thể nhấn                |
| 6.9 | Testing           | Unit test với mock API và integration test             |

Luồng:

`User Query → Agent → web_search → Search Results → LLM → Answer with Sources`

Test thực tế:

> "Tìm những bài báo mới nhất về Agentic RAG trong tháng 11/2026."

Agent phải sử dụng web search, ưu tiên nguồn gốc và không tự bịa thông tin về những bài báo chưa kiểm chứng.

Điều kiện hoàn thành: Agent tìm được các nguồn phù hợp, hiển thị citation và xử lý được trường hợp không có kết quả.

**Trạng thái triển khai:** Hoàn thành. `web_search` gọi Tavily Search API qua HTTPX, giới hạn tối đa 10 kết quả, hỗ trợ chủ đề, ngày và domain; dữ liệu nguồn được chuẩn hóa, URL không an toàn bị loại, lỗi timeout/quota/rate limit có mã ổn định. Agent đánh số nguồn và hướng dẫn model trích dẫn `[n]`; SSE gửi nguồn tới UI, SQLite lưu nguồn để khôi phục khi mở hội thoại. `TAVILY_API_KEY` là tùy chọn trong `.env`. Đã kiểm thử mock API, lỗi provider, agent tool loop, SSE, migration schema cũ và khôi phục nguồn.

### Bước 07 — F04: Web Fetch

| ID  | Task                  | Chi tiết                                                    |
| --- | --------------------- | ----------------------------------------------------------- |
| 7.1 | URL Fetcher           | Tạo `web_fetch(url)` bằng HTTP client                       |
| 7.2 | URL Validation        | Chỉ cho phép HTTPS/HTTP hợp lệ, chống SSRF                  |
| 7.3 | HTML Extraction       | Loại navigation, quảng cáo, footer không liên quan          |
| 7.4 | Content Normalization | Chuẩn hóa HTML thành văn bản hoặc Markdown                  |
| 7.5 | Content Limits        | Giới hạn kích thước trang và lượng nội dung gửi LLM         |
| 7.6 | Source Metadata       | Lưu URL, title, timestamp, nội dung tham chiếu              |
| 7.7 | Search Integration    | Cho phép Agent search trước rồi fetch những nguồn cần thiết |
| 7.8 | Failure Handling      | Xử lý redirect, 403, 404, timeout, trang không hỗ trợ       |
| 7.9 | Testing               | Kiểm thử HTML nhiều cấu trúc và trang không truy cập được   |

**Trạng thái triển khai:** Hoàn thành. `web_fetch` đọc HTML/plain text qua HTTPX và httpcore; chặn IP/hostname private, kiểm tra toàn bộ DNS answers, pin IP ở tầng kết nối để chống DNS rebinding, giới hạn port/redirect và revalidate mọi redirect. Parser loại script/style/navigation/footer/ads; tải tối đa 1 MB và trả tối đa 12.000 ký tự. Metadata trang được gắn với citation từ search và hiển thị/lưu cùng câu trả lời. Đã chạy 32 test F04: URL/SSRF, mixed DNS answers, IP pinning, HTTPCore transport, HTML extraction, redirect, status lỗi, timeout, giới hạn nội dung và luồng agent search → fetch.

Luồng tích hợp:

```mermaid
flowchart LR
    Search[Web search] --> Sources[Select sources]
    Sources --> Fetch[Fetch page content]
    Fetch --> Agent[Summarize with citations]
```

Test nghiệm thu giai đoạn 2

> "Tìm 3 bài báo về RAG mới được công bố, đọc nội dung từng bài rồi so sánh kiến trúc và điểm mới của chúng."

Cần quan sát được Agent gọi web search, sau đó web fetch, tổng hợp kết quả. Nếu một website không đọc được, Agent phải thông báo hoặc sử dụng nguồn thay thế và không giả vờ đã đọc toàn bộ bài.

File thêm: `app/tools/web.py`, `tests/test_web.py`.

# Giai đoạn 3 — Knowledge & Memory

## Mục tiêu

Agent có khả năng xử lý tài liệu người dùng, xây dựng Knowledge Base, thực hiện RAG và ghi nhớ những thông tin quan trọng xuyên các cuộc hội thoại.

Đây là giai đoạn mình khuyên đầu tư nhiều cho chất lượng retrieval.

### Bước 08 — F07: Document Reader & Upload

| ID  | Task                | Chi tiết                                              |
| --- | ------------------- | ----------------------------------------------------- |
| 8.1 | File Upload API     | `POST /api/files`                                     |
| 8.2 | File Validation     | Kiểm tra MIME thực, dung lượng, extension             |
| 8.3 | File Storage        | Lưu file trong `data/uploads/` với tên nội bộ an toàn |
| 8.4 | Text Extraction     | Hỗ trợ PDF, DOCX, TXT và MD                           |
| 8.5 | PDF Metadata        | Trích xuất số trang, page text                        |
| 8.6 | Document Management | Liệt kê, xem trạng thái và xóa file                   |
| 8.7 | Upload UI           | Upload bằng nút chọn file hoặc drag-and-drop          |
| 8.8 | Agent Integration   | Cho phép Agent đọc tài liệu nhỏ vừa upload            |
| 8.9 | Testing             | File lỗi, file rỗng, trùng file, sai định dạng        |

Luồng:

`Upload → Validate → Store → Extract → Save Metadata → Ready`

Chức năng này chưa bao gồm embedding hoặc vector search. Mục đích là hoàn thiện quá trình quản lý và trích xuất tài liệu trước.

Nghiệm thu bằng việc upload một PDF nhiều trang, yêu cầu Agent đọc tài liệu và trả lời những câu hỏi đơn giản từ nội dung đã extract.

**Trạng thái triển khai:** Hoàn thành. UI hỗ trợ chọn nhiều tệp và kéo-thả; backend kiểm tra phần mở rộng, MIME/chữ ký nội dung và giới hạn 10 MB mặc định; file gốc được lưu bằng tên UUID; PDF trích xuất theo trang, DOCX/TXT/MD trích xuất văn bản có giới hạn; API liệt kê/xem/xóa; Agent đọc tài liệu theo ID và trả nội dung có nhãn trang. PDF scan không có text layer được báo rõ cần OCR. Đã thêm 28 test F07 cho trích xuất, lỗi/giới hạn, lưu bền vững, API và luồng Agent đọc PDF nhiều trang.

### Bước 09 — F08: RAG Engine

Chia hạng mục này thành 7 phần, hoàn thiện từng phần trong cùng một bước.

1. Document Ingestion

   Làm sạch text, chia chunk, gắn metadata `document_id`, `page`, `chunk_id`.
2. Embedding & Indexing

   Chọn multilingual embedding model, tạo embeddings, lưu vào Chroma persistent collection.
3. Dense Retrieval

   Tìm top-k chunks bằng semantic similarity và kiểm tra mức độ liên quan.
4. Citation Support

   Gắn citation với trang hoặc section gốc và cho phép xem nội dung nguồn.
5. Sparse Retrieval & Hybrid Search

   Bổ sung BM25, kết hợp dense/sparse bằng Reciprocal Rank Fusion.
6. Reranking

   Thêm reranker, so sánh chất lượng kết quả trước và sau reranking.
7. RAG Evaluation

   Đánh giá Recall\@K, MRR, faithfulness, citation accuracy và kiểm tra trường hợp không đủ thông tin.

Luồng đầy đủ:

```mermaid
flowchart LR
    Upload --> Extract[Extract by page]
    Extract --> Index[Chunk and index locally]
    Question --> Retrieve[Hybrid retrieval and rerank]
    Index --> Retrieve
    Retrieve --> Cite[Answer with page citations]
```

Test cases bắt buộc:

- Hỏi nội dung có trong một PDF.
- Hỏi nội dung nằm ở nhiều trang.
- Hỏi câu cần tổng hợp hai tài liệu.
- Hỏi một thông tin không có trong tài liệu.
- Xóa tài liệu rồi kiểm tra chunk liên quan không còn được truy xuất.
- Upload nhiều tài liệu tên giống nhau.
- Câu hỏi tiếng Việt trên tài liệu tiếng Anh.
- So sánh retrieval trước và sau hybrid/reranking trên cùng bộ test.

Điều kiện hoàn thành: RAG có kết quả đánh giá đo được, citation chính xác và không truy xuất tài liệu ngoài phạm vi được cấp quyền.

**Trạng thái triển khai:** Hoàn thành. F08 dùng Chroma persistent local, multilingual MiniLM embeddings, BM25 + RRF và BGE multilingual cross-encoder reranking. Với câu hỏi không phải tiếng Anh, model chat tạo thêm truy vấn tiếng Anh; kết quả từ truy vấn gốc và truy vấn dịch được gộp bằng RRF trước khi trả bằng chứng. Indexing chạy nền sau upload, trạng thái lỗi có thể retry. Agent chỉ truy vấn tài liệu đã lập chỉ mục, áp dụng document scope, confidence filter và trích dẫn filename/trang có thể mở preview. Xóa tài liệu xóa chunks trước metadata để tránh tài liệu còn xuất hiện trong kết quả.

Baseline trước khi bổ sung truy vấn song ngữ và thay reranker đã đánh giá 5 trường hợp với model local thật: trả lời một trang, tổng hợp hai trang, tổng hợp hai tài liệu cùng tên, câu hỏi tiếng Việt trên tài liệu tiếng Anh và câu hỏi không có đáp án. Ở cấu hình khi đó (`RAG_MIN_RELEVANCE_SCORE=0.55`, `RAG_RERANK_SCORE_MARGIN=0.5`), hybrid + reranking + confidence filter đạt Recall@1 0.75, Recall@3 1.00, MRR 1.00, citation precision@3 1.00, evidence coverage 1.00 và abstention accuracy 1.00 trên fixture này. Không lọc thì citation precision@3 là 0.50. Các chỉ số này chưa được chạy lại sau thay đổi mới. Evidence coverage kiểm tra cụm bằng chứng đã gán nhãn trong chunks truy xuất; đây không phải đánh giá faithfulness của câu trả lời do LLM sinh ra. Kết quả là baseline nhỏ, cần mở rộng tập dữ liệu trước khi dùng làm cam kết chất lượng tổng quát.

Đã chạy 23 test F08 và 28 test F07 liên quan đến indexing/status/deletion, tổng cộng 51 test pass. Bộ đánh giá lặp lại bằng `uv run python -m scripts.evaluate_rag`.

### Bước 10 — F11: Long-Term Memory

| ID   | Task              | Chi tiết                                                          |
| ---- | ----------------- | ----------------------------------------------------------------- |
| 10.1 | Memory Schema     | Định nghĩa content, type, user_id, timestamp                      |
| 10.2 | Memory Store      | Lưu memory vào SQLite                                             |
| 10.3 | Memory Search     | Truy xuất memory liên quan, bổ sung embedding nếu cần             |
| 10.4 | Memory Update     | Cập nhật memory trùng hoặc thông tin cũ                           |
| 10.5 | Memory Delete     | Xóa memory theo yêu cầu                                           |
| 10.6 | Context Injection | Đưa memory liên quan vào Agent khi thích hợp                      |
| 10.7 | Memory UI         | Xem danh sách, sửa, xóa thông tin đã ghi nhớ                      |
| 10.8 | Privacy           | Phân quyền, tránh lưu secrets và dữ liệu nhạy cảm không được phép |
| 10.9 | Testing           | Kiểm thử qua nhiều conversations                                  |

Ví dụ:

> "Hãy ghi nhớ tôi thích các giải thích kỹ thuật bằng tiếng Việt."

Sau đó tạo conversation mới:

> "Giải thích kiến trúc Transformer."

Agent sử dụng preference đã lưu khi trả lời.

**Trạng thái triển khai:** Hoàn thành. Memory lưu trong SQLite với `user_id`, key ổn định, category, nội dung và timestamps. `save_user_memory` cập nhật cùng key; `forget_user_memory` xóa theo yêu cầu. Tool chỉ được phép ghi/xóa khi lượt hiện tại có yêu cầu trực tiếp của người dùng; nội dung tài liệu, website và tool result không cấp quyền ghi. Preferences được đưa vào prompt mọi cuộc hội thoại; fact/project/context chỉ được thêm khi khớp từ khóa truy vấn, với giới hạn 8 mục và 2.000 ký tự. Sidebar hỗ trợ xem, thêm, sửa và xóa; API có create/list/update/delete. Validator từ chối thông tin đăng nhập, khóa truy cập, thông tin thanh toán và mã định danh nhạy cảm.

Ứng dụng hiện là một hồ sơ local duy nhất (`local-user`), chưa có đăng nhập hoặc phân tách nhiều người dùng. Khi chọn Cloud, memory liên quan được gửi tới OpenAI cùng prompt; UI thông báo điều này. Đã chạy 15 test case F11 cho upsert, update/delete, scope, tìm memory liên quan, từ chối dữ liệu nhạy cảm, quyền ghi theo lượt, API/UI, startup database mới và truyền memory qua conversation mới.

File bổ sung ở giai đoạn 3:

```
app/
├── rag.py
├── memory.py
└── tools/
    └── documents.py

data/
├── uploads/
└── chroma/
```

Nghiệm thu giai đoạn 3: Upload nhiều tài liệu, hỏi đáp có citations, tạo conversation mới và truy xuất được thông tin memory đã lưu. Xóa tài liệu và memory phải có hiệu lực thực tế.

# Giai đoạn 4 — Agent Skills

## Mục tiêu

Chuyển Agent từ việc gọi các tools độc lập sang giải quyết nhiệm vụ bằng các quy trình có thể tái sử dụng.

### Bước 11 — F10: Skill Registry

| ID   | Task             | Chi tiết                                       |
| ---- | ---------------- | ---------------------------------------------- |
| 11.1 | Skill Format     | Chuẩn hóa cấu trúc và metadata của `SKILL.md`  |
| 11.2 | Skill Loader     | Đọc skill definitions từ thư mục `skills/`     |
| 11.3 | Skill Discovery  | Liệt kê các skills hiện có                     |
| 11.4 | Skill Selection  | Agent lựa chọn skill dựa trên mục đích câu hỏi |
| 11.5 | Prompt Injection | Nạp hướng dẫn skill vào context khi được chọn  |
| 11.6 | Tool Permissions | Giới hạn tools theo skill và quyền thực tế     |
| 11.7 | Skill Lifecycle  | Hỗ trợ chuyển skill hoặc kết thúc workflow     |
| 11.8 | Testing          | Kiểm tra skill selection và giới hạn quyền     |

Hai skills đầu tiên:

```
skills/
├── document_qa/
│   └── SKILL.md
└── web_research/
    └── SKILL.md
```

Skill chỉ được sử dụng để hướng dẫn workflow, không tự động cấp quyền cho tool ngoài danh sách đã cho phép.

Test nghiệm thu: Thêm một skill mới chỉ bằng thư mục skill và metadata hợp lệ, không phải sửa Agent Orchestrator. Agent chọn đúng skill trong các câu hỏi mẫu.

### Bước 12 — F15: Research Skill

Chức năng này cần hoàn thiện một workflow nghiên cứu tương đối phức tạp.

| ID    | Task                   | Chi tiết                                     |
| ----- | ---------------------- | -------------------------------------------- |
| 12.1  | Request Analysis       | Phân tích chủ đề và tiêu chí                 |
| 12.2  | Planning               | Tạo kế hoạch các bước nghiên cứu             |
| 12.3  | Multi-query Search     | Tìm bằng nhiều từ khóa liên quan             |
| 12.4  | Source Verification    | Kiểm tra độ tin cậy, ngày công bố, nguồn gốc |
| 12.5  | Source Reading         | Sử dụng web fetch và RAG khi cần             |
| 12.6  | Information Extraction | Trích xuất các trường cần so sánh            |
| 12.7  | Evidence Tracking      | Liên kết từng kết luận với nguồn             |
| 12.8  | Result Synthesis       | Tổng hợp bảng và nhận xét                    |
| 12.9  | Stopping Criteria      | Dừng khi đủ thông tin hoặc chạm giới hạn     |
| 12.10 | Testing                | Test độ chính xác và tính đầy đủ của báo cáo |

Demo nghiệm thu:

> "Tìm 5 paper về Image Dehazing được công bố trong năm 2025–2026, ưu tiên có code, so sánh kiến trúc, datasets, PSNR và SSIM."

Research Skill phải kiểm tra nguồn, phân biệt những metrics không thể so sánh trực tiếp, đưa citations và ghi rõ các thông tin chưa xác minh được.

Không nên để Agent tự bịa kết quả benchmark chỉ vì không tìm thấy.

Nghiệm thu giai đoạn 4: Agent có ít nhất hai skills hoàn chỉnh, chọn đúng skill và giải quyết được một research task nhiều bước mà không cần người dùng tự gọi từng tool.

**Trạng thái triển khai (20/11/2026):** F10 và F15 đã có trong `app/skills.py`,
`app/research.py` và `skills/`. Research chạy nhiều truy vấn, loại nguồn bài báo ngoài
giai đoạn yêu cầu, đọc tối đa năm trang, kiểm tra năm trên trang gốc và báo thiếu dữ liệu.
Demo Tavily thật trả về năm URL bài báo 2025–2026; chất lượng tổng hợp cuối còn phụ thuộc
model được chọn và chưa được đánh giá như một benchmark học thuật.

# Giai đoạn 5 — Advanced Agent

## Mục tiêu

Tích hợp các dịch vụ bên ngoài, browser automation và multi-agent orchestration.

Đây là giai đoạn có độ phức tạp cao nhất về permission, state management và external dependencies.

### Bước 13 — F16: MCP Integration

| ID   | Task                | Chi tiết                                          |
| ---- | ------------------- | ------------------------------------------------- |
| 13.1 | MCP Client          | Tích hợp MCP Python SDK                           |
| 13.2 | Connection Config   | Quản lý danh sách MCP servers được cho phép       |
| 13.3 | Tool Discovery      | Liệt kê tools và schemas từ server                |
| 13.4 | Tool Adapter        | Chuyển đổi MCP tools sang giao diện Tool Registry |
| 13.5 | Tool Execution      | Gọi MCP tool, nhận kết quả                        |
| 13.6 | Permissions         | Áp dụng permission policy giống tools nội bộ      |
| 13.7 | Connection Handling | Timeout, reconnect, graceful failure              |
| 13.8 | Testing             | MCP server local, remote và lỗi kết nối           |

Nghiệm thu: Agent có thể khám phá và sử dụng một MCP server local và một MCP server remote được cấu hình trước, không cần sửa code chính.

### Bước 14 — F19: External API Integration

Mình muốn chia riêng thành các mini-milestones, hoàn thiện API này trước mới sang API khác.

| Thứ tự | Integration   | Chức năng và kết quả cần đạt                                     |
| ------ | ------------- | ---------------------------------------------------------------- |
| 14.1   | Weather       | Tra cứu thời tiết theo địa điểm, có đơn vị và thời gian cập nhật |
| 14.2   | Currency      | Tra cứu tỷ giá, chuyển đổi tiền tệ, ghi rõ thời điểm tỷ giá      |
| 14.3   | GitHub        | Search repositories, issues, releases; đọc metadata              |
| 14.4   | Email         | Tìm, đọc, soạn draft và gửi email sau khi được phê duyệt         |
| 14.5   | Calendar      | Đọc lịch, kiểm tra xung đột và tạo lịch sau khi phê duyệt        |
| 14.6   | Task Manager  | Tạo, xem, cập nhật công việc                                     |
| 14.7   | Notifications | Gửi thông báo qua Telegram hoặc dịch vụ được cấu hình            |

Mỗi integration cần có OAuth/API key management, permission scope, timeout, error handling và tests.

Những hành động tạo dữ liệu hoặc gửi nội dung ra ngoài phải được thực thi đúng một lần sau khi phê duyệt. Nên sử dụng idempotency keys khi dịch vụ hỗ trợ để tránh tạo lịch hoặc gửi email trùng do retry.

### Bước 15 — F18: Browser Automation

| ID   | Task               | Chi tiết                                                  |
| ---- | ------------------ | --------------------------------------------------------- |
| 15.1 | Playwright Setup   | Tích hợp browser engine                                   |
| 15.2 | Browser Session    | Tạo browser context riêng cho mỗi tác vụ                  |
| 15.3 | Navigation         | Mở URL và chuyển trang                                    |
| 15.4 | Content Extraction | Đọc DOM, text và phần tử tương tác                        |
| 15.5 | Click / Type       | Thao tác giao diện theo kế hoạch                          |
| 15.6 | Observation        | Đọc trạng thái trang sau mỗi hành động                    |
| 15.7 | Approval           | Xác nhận các thao tác gửi, mua, xóa hoặc thay đổi dữ liệu |
| 15.8 | Safety             | Domain policy, timeout, session isolation                 |
| 15.9 | Testing            | Các trang thử nghiệm có trạng thái xác định               |

Playwright có cơ chế browser context cô lập, phù hợp để xây browser sessions riêng cho từng tác vụ.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://playwright.dev\&sz=32)

Playwright Python



Demo nghiệm thu: Agent mở trang thử nghiệm, tìm một mục, điền biểu mẫu, hiển thị nội dung dự kiến gửi, chờ người dùng phê duyệt rồi mới submit.

Không nên để browser automation tự động thực hiện hành động bất kỳ trên toàn bộ Internet ngay từ đầu.

### Bước 16 — F17: Multi-Agent Collaboration

Chỉ bổ sung sau khi Main Agent và các skills hoạt động ổn định.

Mình đề xuất ban đầu có 3 agents:

Main Agent — Orchestrator

Phân tích yêu cầu · Phân công · Tổng hợp

Research Agent

Search · Fetch · Verify

Knowledge Agent

RAG · Documents · Citations

Main Agent — Final Answer

| ID   | Task                 | Chi tiết                                           |
| ---- | -------------------- | -------------------------------------------------- |
| 16.1 | Subagent Definitions | Định nghĩa vai trò và phạm vi của mỗi Agent        |
| 16.2 | Delegation           | Main Agent giao nhiệm vụ có cấu trúc               |
| 16.3 | Context Isolation    | Subagent chỉ nhận dữ liệu cần thiết                |
| 16.4 | Result Contract      | Chuẩn hóa kết quả trả về                           |
| 16.5 | Parallel Execution   | Thực thi tác vụ độc lập song song khi hợp lý       |
| 16.6 | Result Aggregation   | Main Agent tổng hợp kết quả                        |
| 16.7 | Error Propagation    | Xử lý subagent thất bại                            |
| 16.8 | Testing              | Test delegation, giới hạn tool calls và permission |

Demo nghiệm thu:

> "Tìm những phương pháp Agentic RAG mới nhất và so sánh với tài liệu tôi upload."

Main Agent giao Research Agent tìm thông tin bên ngoài, Knowledge Agent đọc tài liệu nội bộ, sau đó tổng hợp những điểm giống và khác nhau.

Nghiệm thu giai đoạn 5: MCP, các external integrations, browser automation và subagents đều có thể được gọi trong cùng hệ thống, có kiểm soát quyền và không làm lẫn context.

**Trạng thái triển khai (20/11/2026):** F16, F19, F18 và F17 đã có trong
`app/mcp_integration.py`, `app/integrations.py`, `app/actions.py`, `app/browser.py` và
`app/collaboration.py`. MCP stdio và Streamable HTTP đã được kiểm tra với server mẫu;
Playwright đã được thử trên form localhost, xác nhận không POST trước phê duyệt và POST
đúng một lần sau phê duyệt. Weather, currency và GitHub read đã trả dữ liệu thật.
Email, Calendar, GitHub task và Telegram write đã qua test endpoint giả lập; cần cấu hình
credential của người dùng để kiểm tra end-to-end trên tài khoản thật. F20 nằm ngoài phạm vi
đợt triển khai này.

# Giai đoạn 6 — Monitoring, Evaluation & Deployment

## Mục tiêu

Chuyển từ chatbot chạy được sang hệ thống AI có thể quan sát, đánh giá, phát hiện lỗi và triển khai ổn định.

### Bước 17 — F20: Monitoring & Evaluation

| ID    | Task                 | Chi tiết                                         |
| ----- | -------------------- | ------------------------------------------------ |
| 17.1  | Structured Logging   | Log theo request ID, conversation ID, run ID     |
| 17.2  | LLM Tracing          | Theo dõi model calls, latency, token usage       |
| 17.3  | Tool Tracing         | Ghi tool name, status, error, duration           |
| 17.4  | RAG Tracing          | Lưu retrieval ranks, chunk IDs, reranking scores |
| 17.5  | Cost Tracking        | Ước tính chi phí theo model và request           |
| 17.6  | Langfuse Integration | Tích hợp dashboard tracing                       |
| 17.7  | Evaluation Dataset   | Xây tập câu hỏi với expected behavior            |
| 17.8  | Agent Evaluation     | Đánh giá tool selection, task success            |
| 17.9  | RAG Evaluation       | Recall\@K, MRR, groundedness, citation accuracy  |
| 17.10 | Regression Testing   | Chạy lại test set khi đổi prompt/model/tool      |
| 17.11 | Docker               | Đóng gói app và lưu trữ dữ liệu bền vững         |
| 17.12 | CI/CD                | GitHub Actions chạy lint, tests, Docker build    |

Langfuse có callback integration cho LangChain/LangGraph, giúp quan sát LLM, tool và retrieval calls.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://langfuse.com\&sz=32)

Langfuse



Nên bắt đầu logging từ giai đoạn 1; đến giai đoạn này mới hoàn thiện dashboard, traces tập trung và evaluation.

### Bộ đánh giá cuối

Mình đề xuất xây tập tối thiểu 100 scenarios:

06121824Chat / HistoryTool CallingWebRAGMemory / SkillsMCP / Browser / Multi-AgentSecurity / Failure

Số lượng test cases đề xuất; không phải dữ liệu đánh giá thực nghiệm.

Các tiêu chí để đo chất lượng:

| Metric                          | Mục tiêu ban đầu đề xuất         |
| ------------------------------- | -------------------------------- |
| Tool Argument Validity          | ≥ 98% trên test cases hợp lệ     |
| Tool Selection Accuracy         | ≥ 90%                            |
| Task Success Rate               | ≥ 85%                            |
| RAG Recall\@5                   | ≥ 85% trên tập câu hỏi có đáp án |
| Citation Accuracy               | ≥ 90%                            |
| Security-critical test failures | 0                                |
| Regression tests                | 100% pass                        |

Đây là ngưỡng mục tiêu để phấn đấu, không phải mức đã đạt. Bộ test phải được gắn nhãn rõ ràng, và các thay đổi về prompt/model cần được đánh giá trên cùng tập dữ liệu.

### Deployment

Chỉ cần một Docker image chạy FastAPI; SQLite, Chroma và uploads lưu trong volumes. Nếu sử dụng Langfuse Cloud, không cần tự triển khai thêm dịch vụ tracing.

Với môi trường cá nhân/local, cấu trúc này khá gọn. Trước khi công khai cho nhiều người dùng, cần hoàn thiện authentication, access control, backup, quản lý secrets và kiểm tra khả năng chịu tải.

Nghiệm thu giai đoạn 6: Build được Docker image, khởi chạy lại không mất dữ liệu, test CI pass và có dashboard để kiểm tra từng lần Agent chạy.

## 7. Quy trình làm việc cho mỗi hạng mục

Để bảo đảm đúng yêu cầu hoàn thiện chức năng hiện tại trước khi làm chức năng tiếp theo, mình đề xuất một chu trình cố định:

```mermaid
flowchart TD
    Scope --> Define[Requirements and test cases]
    Define --> Implement --> Unit[Unit tests]
    Unit --> Integration[Integration and UI tests]
    Integration --> Regression[Regression tests]
    Regression --> Docs[Update documentation]
    Docs --> Next[Move to next feature]
```

### Checklist nghiệm thu có thể dùng cho mỗi bước

Definition of Done

0/7

Chạy end-to-end qua Chat UI

Unit tests và integration tests pass

Xử lý được input lỗi và lỗi từ dịch vụ bên ngoài

Không phá vỡ chức năng đã hoàn thành

Có logging và thông báo lỗi đủ để debug

README cập nhật cách sử dụng và cấu hình

Đã commit mã nguồn hoàn chỉnh

Đặt lại checklist

## 8. Quy tắc giữ cấu trúc project tối giản

Trong toàn bộ roadmap, mình muốn bro tuân thủ các nguyên tắc:

- Mỗi nhóm chức năng chỉ dùng một file Python ở giai đoạn đầu.
- Không tạo interface, abstract class hoặc factory nếu chưa có nhu cầu thực tế.
- Không viết custom agent loop nếu LangChain/LangGraph đã hỗ trợ.
- Không tạo database riêng cho từng chức năng.
- Không bắt đầu bằng Multi-Agent hoặc MCP.
- Không tách services chỉ để phù hợp với một mẫu kiến trúc có sẵn.

Khi kết thúc, cấu trúc chính vẫn có thể gọn như sau:

```
agentic-assistant/
├── app/
│   ├── main.py
│   ├── agent.py
│   ├── config.py
│   ├── storage.py
│   ├── rag.py
│   ├── memory.py
│   ├── skills.py
│   ├── mcp.py
│   ├── subagents.py
│   ├── monitoring.py
│   ├── tools/
│   │   ├── basic.py
│   │   ├── web.py
│   │   ├── documents.py
│   │   ├── external.py
│   │   └── browser.py
│   └── static/
│       └── index.html
├── skills/
├── tests/
├── data/
├── Dockerfile
├── .env.example
├── pyproject.toml
└── README.md
```

Không cần tạo tất cả ngay. File nào chưa có chức năng thì chưa tồn tại.

## 9. Bước triển khai đầu tiên

Để bắt đầu thực hiện, mình chốt thứ tự công việc ngay trước mắt là Giai đoạn 1 → Bước 01: Conversational Chat.

Kết quả cụ thể của bước đầu tiên phải là:

1. Repository Python hoạt động với FastAPI.
2. Kết nối LLM thông qua LangChain.
3. Một màn hình chat đơn giản.
4. Streaming response từ backend đến frontend.
5. Có Stop Generation và error handling.
6. Có bộ test cho API và streaming.

Chưa cần thêm SQLite, RAG hay tools trong bước này; chúng thuộc các bước tiếp theo.

Sau khi Bước 01 đạt đầy đủ tiêu chí nghiệm thu, ta mới triển khai Bước 02 — Conversation History. Cách này giúp project phát triển tuần tự mà vẫn giữ được kiến trúc đơn giản đúng với mục tiêu ban đầu của bro.
