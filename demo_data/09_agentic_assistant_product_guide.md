# Agentic Assistant — hướng dẫn chức năng sản phẩm

> Tài liệu giới thiệu sản phẩm được nạp sẵn vào kho RAG của bản demo. Có thể hỏi trợ lý về
> chức năng, cách sử dụng, quy trình hỏi đáp tài liệu, tra cứu web và giới hạn của bản demo.
> Đây là mô tả sản phẩm, tách biệt với bộ chính sách HR hư cấu của tổ chức Mây Tre.

## Agentic Assistant là gì?

Agentic Assistant là ứng dụng trợ lý AI hội thoại. Người dùng gửi câu hỏi trong giao diện
chat; hệ thống có thể trả lời trực tiếp hoặc chọn công cụ phù hợp, chẳng hạn tìm trong tài
liệu, tra cứu web hay thực hiện phép tính. Khi dùng công cụ, trợ lý tổng hợp kết quả và có
thể hiển thị nguồn tham khảo.

## Các chức năng hiện có

- **Trò chuyện với AI:** hỏi bằng ngôn ngữ tự nhiên; bản demo dùng các model Gemini được cấu
  hình và cho phép chọn model trong khung chat.
- **Gọi công cụ:** trợ lý có thể chọn công cụ theo yêu cầu như máy tính, tính lãi đơn, ngày
  giờ, thời tiết, tỷ giá, tìm kiếm web và hỏi đáp tài liệu. Công cụ chỉ được chạy trong
  phạm vi được ứng dụng cho phép.
- **Tra cứu web:** tìm thông tin công khai trên Internet, đọc nội dung một số trang và tổng
  hợp câu trả lời kèm tối đa năm nguồn. Với dữ liệu biến động như giá cả, hãy kiểm tra thời
  điểm cập nhật trên nguồn gốc.
- **RAG tài liệu có sẵn:** hỏi về tài liệu giới thiệu sản phẩm này hoặc bộ tài liệu HR mẫu
  hư cấu. Tài liệu mẫu chỉ dùng để minh họa khả năng truy xuất, không phải chính sách thật.
- **RAG tài liệu tải lên:** tải tệp của mình lên, chờ trạng thái lập chỉ mục hoàn tất, sau đó
  hỏi theo nội dung, tên tệp hoặc số thứ tự. Câu trả lời có thể dẫn về tài liệu/trang liên
  quan nếu hệ thống tìm được bằng chứng phù hợp.
- **OCR:** đọc chữ trong ảnh và trang PDF scan được hỗ trợ, sau đó đưa phần chữ nhận dạng
  vào chỉ mục để tìm kiếm. Chất lượng ảnh, độ phân giải và bố cục có thể ảnh hưởng kết quả.
- **Quản lý hội thoại:** tạo hội thoại, đổi tên, xóa và mở lại lịch sử. Chế độ trò chuyện
  tạm thời sẽ mất khi tải lại trang.
- **Tài khoản:** có thể trải nghiệm với tư cách khách hoặc đăng ký/đăng nhập bằng các phương
  thức đang bật trong giao diện. Tài khoản giúp gắn lịch sử với người dùng.

## Cách hỏi về chính ứng dụng

Hãy hỏi tự nhiên, ví dụ:

- “Agentic Assistant có những chức năng nào?”
- “Làm sao tải tài liệu lên rồi hỏi đáp?”
- “Tài liệu mẫu có phải chính sách thật không?”
- “Ứng dụng dùng công cụ nào để tìm kiếm web?”
- “Bản demo lưu tài liệu của tôi như thế nào?”
- “OCR hỗ trợ những loại tệp nào?”

## Luồng hỏi đáp tài liệu

1. Người dùng chọn tệp trong khung chat.
2. Ứng dụng kiểm tra loại tệp và dung lượng, rồi trích xuất văn bản; ảnh và trang PDF scan
   có thể được xử lý bằng OCR.
3. Nội dung được chuẩn hóa, chia thành các đoạn theo cấu trúc tài liệu và lập chỉ mục.
4. Khi có câu hỏi, hệ thống tìm các đoạn liên quan bằng tìm kiếm ngữ nghĩa và từ khóa, rồi
   xếp hạng các đoạn phù hợp.
5. Model dùng câu hỏi và các đoạn tìm được để soạn câu trả lời. Nếu không có bằng chứng đủ
   liên quan, trợ lý nên nói rõ thay vì tự suy đoán.

## Luồng tra cứu web

Khi câu hỏi cần thông tin bên ngoài hoặc mới cập nhật, trợ lý có thể gọi tìm kiếm web, đọc
một số trang kết quả rồi tổng hợp. Nguồn hiện ra bên dưới câu trả lời để người dùng kiểm tra.
Kết quả tìm kiếm có thể cũ, không chính xác hoặc không đại diện; cần xem ngày đăng/cập nhật
và nội dung trang gốc. Trợ lý không bảo đảm tìm được dữ liệu thời gian thực cho mọi câu hỏi.

## Các loại tệp và giới hạn demo

Bản demo hỗ trợ PDF, DOCX, TXT, Markdown và các ảnh PNG, JPG/JPEG, WEBP, TIFF, BMP. Mức mặc
định tối đa là 10 MB mỗi tệp, năm tài liệu cho mỗi khách/trình duyệt hoặc tài khoản, tối đa
15 trang scan cho OCR PDF và ảnh 40 megapixel. Người vận hành có thể thay đổi các giới hạn
này. Tệp cần hoàn tất lập chỉ mục trước khi hỏi đáp.

## Khách và tài khoản

- Khách dùng thử có lịch sử riêng gắn với trình duyệt; đổi trình duyệt hoặc xóa dữ liệu trình
  duyệt có thể làm mất liên kết tới lịch sử khách.
- Người đăng nhập có lịch sử gắn với tài khoản theo cấu hình hiện hành.
- Bản demo áp dụng giới hạn sử dụng để kiểm soát tài nguyên. Hạn mức có thể thay đổi hoặc
  hết trước khi hết ngày.
- Cuộc trò chuyện tạm thời không được giữ sau khi tải lại trang.

## Quyền riêng tư và giới hạn lưu trữ

Bản demo lưu dữ liệu hội thoại theo cấu hình dịch vụ hiện hành. Tệp tải lên và chỉ mục RAG
có thể nằm trên ổ đĩa tạm của Cloud Run, vì vậy chúng có thể mất khi instance khởi động lại
hoặc khi ứng dụng được triển khai phiên bản mới. Không dùng bản demo để lưu tệp lâu dài và
không tải tài liệu bí mật, thông tin cá nhân nhạy cảm, mật khẩu hoặc khóa API. Câu hỏi và
các đoạn bằng chứng được chọn có thể được gửi tới nhà cung cấp model để tạo câu trả lời.

## Những gì bản demo không làm

Bản demo không thay thế người dùng đưa ra quyết định quan trọng, không đảm bảo độ chính xác
tuyệt đối hoặc thời gian hoạt động, và không bật ghi nhớ dài hạn hay các hành động bên ngoài
như gửi email, quản lý lịch, điều khiển trình duyệt hoặc thao tác MCP.

## Mẹo khi câu trả lời chưa tốt

- Với tài liệu, nêu số thứ tự hoặc tên tệp và hỏi một ý cụ thể; kiểm tra tệp đã lập chỉ mục.
- Với web, nêu khu vực và thời điểm cần tra cứu; mở nguồn để xác minh ngày và dữ liệu.
- Nếu tệp scan, dùng bản rõ nét hơn và kiểm tra chữ OCR nếu kết quả không khớp.
- Nếu thiếu bằng chứng, tải đúng tài liệu hoặc hỏi lại cụ thể hơn; không coi nội dung suy đoán
  là sự thật.
