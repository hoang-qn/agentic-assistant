# Agentic Assistant — Hướng dẫn trải nghiệm

Agentic Assistant là trợ lý hội thoại có thể trả lời câu hỏi, tra cứu web và tìm thông tin
trong tài liệu bạn tải lên. Bản demo công khai được thiết kế để khách trải nghiệm các luồng
này mà không cần cài đặt phần mềm.

## Bạn có thể làm gì?

- **Trò chuyện với AI:** hỏi bằng tiếng Việt hoặc tiếng Anh; câu trả lời được hiển thị dần
  trong lúc tạo. Ở bản demo, bạn có thể chọn một trong các model Gemini đang được bật trong
  giao diện.
- **Tra cứu thông tin trên web:** hỏi về tin tức, dữ liệu hoặc sự kiện mới. Câu trả lời có
  thể kèm tối đa năm nguồn tham khảo để mở và kiểm tra.
- **Hỏi đáp về tài liệu:** tải tài liệu lên, đặt câu hỏi theo tên tệp hoặc số thứ tự, rồi
  xem các đoạn trích dẫn quay về đúng tệp và trang khi có thông tin trang.
- **Đọc ảnh và PDF scan:** hệ thống nhận dạng chữ trong ảnh hoặc trang PDF scan bằng OCR,
  sau đó lập chỉ mục để có thể tìm kiếm nội dung.
- **Công cụ hỗ trợ:** tính toán biểu thức và lãi đơn; xem giờ, đổi múi giờ, tính khoảng cách
  ngày; tra cứu thời tiết và tỷ giá.
- **Quản lý cuộc trò chuyện:** tạo cuộc trò chuyện mới, đổi tên, mở lại hoặc xóa lịch sử.
  Có chế độ trò chuyện tạm thời sẽ bị xóa khi tải lại trang.
- **Tài khoản tùy chọn:** đăng ký bằng email/mật khẩu hoặc Google, xác minh email, đăng nhập,
  đặt lại mật khẩu và quản lý tài khoản. Khách dùng thử không cần đăng nhập.

## Bắt đầu nhanh

1. Mở một cuộc trò chuyện mới và nhập câu hỏi vào khung chat.
2. Chọn model Gemini trong menu cạnh nút gửi nếu muốn đổi model.
3. Để tra cứu thông tin mới, hỏi rõ chủ đề và thời điểm cần biết, ví dụ: “Giá vàng SJC hôm
   nay, tính theo lượng là bao nhiêu? Hãy nêu ngày cập nhật và dẫn nguồn.”
4. Để hỏi về tài liệu, nhấn biểu tượng kẹp giấy, chọn tệp và đợi trạng thái tải lên/lập chỉ
   mục hoàn tất. Sau đó hỏi, ví dụ: “Tài liệu số 1 nói gì về thời gian thử việc?”
5. Mở các liên kết nguồn hoặc trích dẫn trong câu trả lời để kiểm tra thông tin gốc.

Nếu tệp là ảnh hoặc PDF scan, bước OCR có thể lâu hơn ở lần đầu. Nếu câu trả lời không tìm
được bằng chứng, thử nêu rõ tên tệp, số tài liệu, chủ đề hoặc trang cần tìm. Không nên xem
một câu trả lời chưa có nguồn là dữ liệu đã được xác minh.

## Hỏi đáp tài liệu diễn ra thế nào?

```mermaid
flowchart LR
    A[Chọn tệp] --> B[Kiểm tra định dạng và dung lượng]
    B --> C[Trích xuất chữ hoặc OCR trang scan]
    C --> D[Chia nội dung theo cấu trúc tài liệu]
    D --> E[Lập chỉ mục tìm kiếm]
    F[Đặt câu hỏi] --> G[Tìm đoạn liên quan]
    E --> G
    G --> H[Sắp xếp và chọn bằng chứng]
    H --> I[Model tổng hợp câu trả lời và trích dẫn]
```

Hệ thống kết hợp tìm kiếm theo ý nghĩa và tìm kiếm từ khóa, sau đó sắp xếp lại các đoạn
phù hợp trước khi gửi phần bằng chứng cần thiết cho model. Nếu tài liệu không có thông tin
đủ liên quan, trợ lý nên nói rõ điều đó thay vì suy đoán. Tệp vẫn có thể không tìm được nếu
ảnh mờ, chữ bị lỗi OCR, nội dung không được trích xuất hoặc tài liệu chưa hoàn tất lập chỉ
mục. Kho RAG của demo có cả hướng dẫn chức năng Agentic Assistant và bộ tài liệu nhân sự
hư cấu để thử chức năng; tài liệu nhân sự không phải chính sách của doanh nghiệp thật hay tư
vấn pháp lý.

## Tra cứu web và nguồn

Khi câu hỏi cần thông tin bên ngoài, trợ lý tìm trang phù hợp rồi tổng hợp kết quả thay vì
chỉ liệt kê liên kết. Nguồn tham khảo xuất hiện dưới câu trả lời; hãy kiểm tra ngày đăng,
ngày cập nhật, đơn vị xuất bản và sự thống nhất giữa các nguồn. Một trang có tiêu đề phù
hợp chưa chắc chứa dữ liệu mới nhất. Với giá cả hoặc thông tin thay đổi liên tục, câu trả
lời chỉ chính xác trong phạm vi dữ liệu tìm được tại thời điểm tra cứu.

## Tài liệu được hỗ trợ và giới hạn bản demo

- Định dạng: PDF, DOCX, TXT, Markdown, PNG, JPG/JPEG, WEBP, TIFF, BMP, HEIC và HEIF.
- Dung lượng tối đa mặc định: **10 MB mỗi tệp**.
- Tối đa mặc định: **5 tài liệu cho mỗi trình duyệt khách hoặc tài khoản**.
- OCR xử lý tối đa 15 trang scan trong một PDF và ảnh tối đa 40 megapixel.
- Hạn mức chat của khách và tài khoản có thể khác nhau; giới hạn chung của bản demo cũng
  có thể khiến dịch vụ tạm hết lượt trong ngày. Mức hiện hành được hiển thị trong giao diện.
- Các mức trên là cấu hình của bản demo và có thể được người vận hành thay đổi.

## Lịch sử, tài khoản và quyền riêng tư

- Khách dùng thử có lịch sử riêng gắn với trình duyệt. Đăng nhập giúp gắn lịch sử với tài
  khoản để có thể mở trên trình duyệt khác.
- Lịch sử khách tự hết hạn sau tối đa bảy ngày. Hạn mức hiện cấu hình cho khách là năm lượt
  chat và năm cuộc trò chuyện mới mỗi ngày; tài khoản đăng nhập có hạn mức riêng. Bản demo
  còn có giới hạn tổng lượt dùng chung trong ngày, nên có thể hết lượt sớm hơn.
- Cuộc trò chuyện tạm thời được đánh dấu trong giao diện và bị xóa khi tải lại trang.
- Danh sách tài liệu riêng được phân tách theo trình duyệt khách hoặc tài khoản; tài liệu
  mẫu của bộ demo chỉ đọc.
- Sau khi Cloud Run được cấu hình theo hướng dẫn deploy, hội thoại, metadata/văn bản tài liệu
  và vector index được lưu trong Cloud SQL; file gốc được lưu trong bucket GCS riêng tư.
  File cũ từng nằm trên ổ tạm không tự chuyển sang bucket, nên cần tải lại nếu còn cần dùng.
  Không tải tài liệu mật hoặc dữ liệu cá nhân nhạy cảm lên bản demo công khai.
- Câu hỏi và đoạn tài liệu được chọn làm bằng chứng có thể được gửi tới nhà cung cấp model
  để tạo câu trả lời. Tra cứu web sử dụng dịch vụ tìm kiếm bên ngoài. Không nhập mật khẩu,
  khóa API, dữ liệu thanh toán hoặc thông tin nhạy cảm.
- Khách dùng thử không có quyền MCP. Sau khi owner cấu hình Google Drive MCP, chỉ tài khoản
  owner mới được tìm và đọc file Drive; nội dung được chọn sẽ được gửi tới model Gemini để trả lời.
  Bản demo không cung cấp MCP có thao tác ghi.

## Công nghệ ở mức tổng quan

Giao diện web gửi yêu cầu tới API FastAPI. Bộ điều phối phân tích mục tiêu, chọn trả lời
trực tiếp hoặc cấp các công cụ phù hợp cho model. Kết quả công cụ được kiểm tra theo schema,
giới hạn số lượt và thời gian chạy; model tổng hợp câu trả lời và giao diện hiển thị tiến
trình cùng nguồn tham khảo.

```mermaid
flowchart LR
    U[Người dùng] --> W[Giao diện web]
    W --> A[API FastAPI]
    A --> R[Bộ điều phối]
    R -->|Câu hỏi thông thường| M[Gemini]
    R -->|Cần tra cứu| T[Web, tài liệu hoặc công cụ]
    T --> M
    M --> S[Câu trả lời và nguồn]
    S --> W
```

Các thành phần chính gồm FastAPI, LangChain/LangGraph, Gemini, Tavily cho web search,
FastEmbed và pgvector trên Cloud SQL cho truy xuất tài liệu trên cloud (Chroma khi chạy local),
PaddleOCR/Tesseract cho OCR, Google Cloud Storage cho file upload, Cloud Tasks cho OCR/index,
Firebase Authentication cho tài khoản và Google Cloud Run để chạy ứng dụng.

## Gặp trục trặc?

- **Không gửi được chat:** tải lại trang; nếu vẫn lỗi, thử cửa sổ riêng tư hoặc trình duyệt
  khác và kiểm tra kết nối.
- **Model báo hết quota hoặc quá tải:** thử lại sau; việc này phụ thuộc hạn mức của dịch vụ
  model, không phải số tài liệu trong kho.
- **Không thấy tài liệu hoặc kết quả RAG:** kiểm tra trạng thái lập chỉ mục, thử tải lại
  trang và hỏi bằng số thứ tự/tên tệp cụ thể. Nếu file đã được tải lên trước khi bật GCS,
  hãy tải lại file đó để lưu bản gốc bền vững.
- **Web search không có câu trả lời cập nhật:** mở nguồn, kiểm tra ngày của trang và thử
  lại với cụm từ cụ thể hơn.

Đây là bản demo để trải nghiệm và đánh giá sản phẩm, không phải dịch vụ có cam kết thời gian
hoạt động, độ chính xác tuyệt đối hoặc lưu trữ dài hạn.
