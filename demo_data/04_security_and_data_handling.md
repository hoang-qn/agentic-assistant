# An toàn thông tin và phân loại dữ liệu — Mây Tre (giả lập)

> Bộ quy tắc giả lập do dự án tạo để thử RAG. Không chứa dữ liệu doanh nghiệp thật.

## Ba mức phân loại

**Công khai:** thông tin đã được phê duyệt để đăng ra ngoài, ví dụ bài blog phát hành. Có thể chia sẻ bằng liên kết công khai.

**Nội bộ:** tài liệu vận hành, kế hoạch nhóm và hướng dẫn nhân viên. Chỉ chia sẻ trong tài khoản công ty; kiểm tra người nhận trước khi gửi liên kết.

**Nhạy cảm:** dữ liệu định danh, hồ sơ nhân sự, thông tin khách hàng, thông tin xác thực, khóa API và sự cố bảo mật. Chỉ truy cập khi nhiệm vụ cần, lưu ở hệ thống được phê duyệt và không đưa vào dịch vụ AI công cộng.

## Tài khoản và xác thực

Mỗi người dùng tài khoản riêng, bật xác thực đa yếu tố, không dùng chung tài khoản hoặc mã khôi phục. Mật khẩu và khóa API lưu trong trình quản lý bí mật được phê duyệt. Khi nghi ngờ thông tin đăng nhập bị lộ, báo ngay helpdesk và yêu cầu thu hồi phiên, đổi thông tin xác thực.

## Chia sẻ và lưu trữ

Trước khi gửi tệp, xác định mức phân loại, người nhận và mục đích. Dùng kho lưu trữ được phê duyệt và đặt hạn truy cập khi có thể. Không gửi dữ liệu nhạy cảm qua tài khoản cá nhân, ứng dụng nhắn tin không được duyệt hoặc liên kết không giới hạn người nhận. Khi phát hiện chia sẻ nhầm, không chỉ xóa tin nhắn: báo sự cố để nhóm xác nhận việc thu hồi quyền và đánh giá bản sao đã tải xuống.

## Công cụ AI

Chỉ đưa dữ liệu công khai hoặc dữ liệu nội bộ đã được cho phép vào công cụ AI trong danh mục công ty. Loại bỏ tên, email, mã khách hàng và bí mật kỹ thuật trước khi dùng nội dung làm ví dụ. Không tải hồ sơ nhân sự hay thông tin xác thực lên mô hình công cộng. Người dùng phải kiểm tra câu trả lời, trích dẫn và mã do AI tạo trước khi sử dụng.

## Lưu giữ và xóa

Tài liệu phải có chủ sở hữu, mục đích và thời hạn lưu. Khi hết thời hạn, chủ sở hữu yêu cầu xóa theo quy trình của hệ thống; bản sao lưu được xử lý theo chu kỳ lưu trữ. Không tự ý xóa bằng chứng liên quan đến điều tra hoặc sự cố đang mở.
