# Trạng thái đồng bộ và giới hạn tái lập • 15/12/2026

## Phạm vi đã được xác minh
- Nhánh chuẩn: `main`, bộ chuẩn khí hậu độc lập **Climate9704 v1.0**.
- Một bản ZIP đóng băng `docs/Climate9704-v1.0.zip`, được kiểm bằng SHA-256 trong `climate9704/sync.py`.
- Bảng đã xuất: **9.704 patch_id**, **5.822 train / 1.941 val / 1.941 test**, **256 khối không gian**, **116.448** bản ghi khí hậu tháng và **1.941** dự đoán kiểm tra.
- Bảng chất lượng ghi **23** ước lượng lượng mưa âm, không che giấu hoặc tự động thay số.
- **100 epoch**, checkpoint tốt nhất theo mất mát xác thực ở **epoch 84**; các bảng cung cấp **112 giá trị chỉ số** (28 tổ hợp × 4 chỉ số).
- Kết quả định lượng và trọng số trong bộ Climate9704 là **thí nghiệm PRISM độc lập**, không chứng minh tái lập 100% nghiên cứu HydroJEPA của Rahman (2026).
- Bản HydroJEPA tham chiếu được giữ ở `reference/`; kiểm tra phiên bản và các số liệu công bố xem `REPRODUCTION.md`.

## Cổng kiểm tra trước khi công bố

Chạy từ thư mục gốc kho mã:

```bash
python restore.py
python climate9704/sync.py
python climate9704/audit_integrity.py
node climate9704/test_demo.cjs
```

Trong đó `sync.py` so ZIP, các bản trích xuất và snapshot trình duyệt; `audit_integrity.py` kiểm tra khóa duy nhất, phân chia theo khối không gian, đối chiếu nhãn và dự đoán, cờ mưa âm, từng chỉ số R²/RMSE/MAE/bias và 100 epoch. `test_demo.cjs` chạy các công thức trực tiếp của trang demo. Workflow GitHub Actions chạy các bước này trên mọi push và pull request.

Muốn phát hành bản dữ liệu mới, **không chỉnh sửa tại chỗ v1.0**. Tạo phiên bản mới, nguồn và giấy phép, mã băm tệp, trọng số, kết quả dự đoán, thống kê, dữ liệu GIS, snapshot demo và kiểm thử; chỉ chuyển trang chính khi toàn bộ phép kiểm tra thành công. Không nên diễn giải `patch_id` PC22 là tọa độ từ bài báo gốc, không dùng kết quả Climate9704 như kết quả vệ tinh năm modality.

## Nguồn gốc và giới hạn
- Nguồn khí hậu: PRISM (Oregon State University); nguồn biên giới/hồ: Natural Earth. URL và mã băm của từng tải xuống nằm ở `data/climate9704/sources.json`.
- Mã khoa học tham chiếu: `reference/` và `versions/` theo `REPRODUCTION.md`.
- Chưa có xác nhận độc lập rằng ảnh, dữ liệu đúng 9.704 vị trí, checkpoint của 5 Mini-JEPA, phân chia gốc và nhật ký giám khảo tác giả đầy đủ đều khả dụng. Vì thế chưa thể tuyên bố tái lập chính xác tất cả kết quả bài báo.
- Các thay đổi tại đây bổ sung **kiểm toán dữ liệu đã xuất**, không tái huấn luyện mô hình và không thay đổi các trọng số đóng băng.
