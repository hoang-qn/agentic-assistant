# Tiếp nhận và xử lý sự cố — Mây Tre (giả lập)

> Các mốc SLA, tên nhóm và quy trình trong tài liệu này hoàn toàn giả lập, phục vụ demo agentic assistant.

## Khi nào cần báo sự cố

Báo ngay khi mất thiết bị, bấm vào liên kết đáng ngờ, gửi nhầm dữ liệu, thấy đăng nhập bất thường, phát hiện dịch vụ ngừng hoạt động hoặc nghi ngờ dữ liệu bị truy cập trái phép. Nếu chưa chắc đó là sự cố, vẫn tạo phiếu; nhóm trực sẽ phân loại.

## Thông tin trong phiếu

Ghi thời điểm và múi giờ, hệ thống bị ảnh hưởng, triệu chứng quan sát được, số người dùng bị ảnh hưởng, thao tác cuối cùng trước khi xảy ra và ảnh chụp màn hình đã che bí mật. Không đính kèm mật khẩu, token, toàn bộ hồ sơ khách hàng hay dữ liệu cá nhân nếu không được đội ứng cứu yêu cầu qua kênh bảo mật.

## Mức độ ưu tiên demo

- **P1:** nguy cơ rò rỉ dữ liệu nhạy cảm hoặc hệ thống lõi ngừng hoạt động trên diện rộng. Gọi kênh trực sự cố ngay; đội trực phản hồi mục tiêu trong 15 phút.
- **P2:** chức năng quan trọng suy giảm hoặc nhiều nhóm bị ảnh hưởng nhưng còn cách làm thay thế. Tạo phiếu khẩn; phản hồi mục tiêu trong 1 giờ.
- **P3:** lỗi giới hạn, có cách làm thay thế và chưa thấy ảnh hưởng dữ liệu. Tạo phiếu thường; phản hồi mục tiêu trong một ngày làm việc.

Các mốc trên là mục tiêu huấn luyện, không phải cam kết dịch vụ thật.

## Các bước xử lý

1. Người phát hiện ghi nhận sự kiện và báo qua kênh đúng mức ưu tiên.
2. Người trực xác nhận tiếp nhận, đặt mã sự cố và chỉ định người điều phối.
3. Nhóm kỹ thuật khoanh vùng, bảo toàn nhật ký và giới hạn ảnh hưởng; chỉ thay đổi hệ thống theo quyền được cấp.
4. Người điều phối cập nhật tình trạng và hướng dẫn người dùng bị ảnh hưởng.
5. Sau khi khôi phục, nhóm xác minh chức năng và dữ liệu, rồi đóng sự cố.
6. Trong năm ngày làm việc, nhóm ghi nguyên nhân, tác động, biện pháp phòng ngừa, người phụ trách và hạn hoàn thành.
