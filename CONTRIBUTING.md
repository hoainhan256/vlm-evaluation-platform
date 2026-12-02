# Cách tham gia dự án

1. Clone repo, chạy demo theo [README](README.md) và chọn một mã trong [bảng phân công](docs/PHAN_CONG.md).
2. Mở issue. Ghi đầu ra cụ thể, người review và việc nào cần phối hợp. Ví dụ D01 dùng trước bundle trong `contracts/examples/`.
3. Cập nhật `main` và tạo nhánh ngắn cho từng đầu việc.

```powershell
git switch main
git pull --ff-only
git switch -c feat/b05-mmhal-adapter
```

4. Chạy kiểm tra liên quan. Push nhánh việc rồi mở PR. `work/benchmark` và `work/detect` là nhánh tích hợp thử của hai nhóm. Dùng PR khi ghép việc vào một nhánh tích hợp. Chỉ đưa nội dung đã review và qua kiểm tra vào `main`. Khi PR đổi hợp đồng API/schema, cần có người từ cả hai nhóm xem.
5. Đính kèm kết quả demo và ghi điều còn chưa kiểm tra trong PR. Chọn đường dẫn cụ thể khi stage. Giữ khóa API, ảnh dataset, đầu ra nội bộ và trọng số ngoài repo công khai.

Nếu cần viết code song song trên fixture, giữ `schema_version` cùng ví dụ JSON. Đổi schema theo cách tương thích hoặc viết hướng dẫn di trú nếu nhóm thống nhất thay đổi.
