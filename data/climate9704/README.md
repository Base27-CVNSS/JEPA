# Dữ liệu Climate9704 v1.0

**PRISM Group, Oregon State University, https://prism.oregonstate.edu, truy cập ngày 15/12/2026.** Ranh giới và hồ từ Natural Earth 1:10m. Dữ liệu PRISM thuộc Oregon State University, xem [điều kiện sử dụng](https://prism.oregonstate.edu/terms/).

Bộ chuẩn khí hậu này được lấy mẫu độc lập. Không sử dụng mã PC22 để ghép với mã vị trí trong nghiên cứu HydroJEPA của Rahman.

| Tệp | Nội dung |
|---|---|
| [sites.csv](sites.csv) | 9.704 tâm lưới thuộc 48 bang, tọa độ NAD83, nhóm không gian và các giá trị năm 2022–2023 |
| [predictions.csv](predictions.csv) | 1.941 vị trí kiểm tra với giá trị quan sát năm 2023, ước lượng JEPA + Ridge và mốc dùng lại năm 2022 |
| [quality_flags.csv](quality_flags.csv) | 23 ước lượng mưa âm, gồm 18 ở Great_Plains và 5 ở Southwest theo phân vùng của script 14 |
| [sources.json](sources.json) | 69 nguồn đầu vào và mã SHA-256 |
| [SHA256SUMS](SHA256SUMS) | Mã băm của 14 tệp trong ZIP, đường dẫn tính từ thư mục đã giải nén |
| [metrics.csv](../../climate9704/metrics.csv) | 28 hàng kết quả, mỗi hàng gồm số mẫu và 4 chỉ số |
| [history.csv](../../climate9704/history.csv) | Nhật ký 100 epoch, trọng số được chọn tại epoch 84 |

[Gói đầy đủ Climate9704-v1.0.zip](../../docs/Climate9704-v1.0.zip) là bản chuẩn duy nhất. Gói chứa thêm monthly.csv (116.448 hàng), GeoPackage, các trọng số NPZ và 9.704 vector 64 chiều kèm khóa. Tệp quality_flags.csv được tính từ dự đoán để kiểm tra chất lượng. Các giá trị âm không có nghĩa vật lý và được giữ nguyên khi tính chỉ số nhằm bảo toàn kết quả đã phát hành.

## Ghép và diễn giải

Dùng patch_id để ghép. Không dựa vào số thứ tự dòng. row và col bắt đầu từ 0 trên lưới 2,5 phút cung. block là ô 2° × 2°. Fold 0 dành cho kiểm tra, fold 1 cho xác thực và các fold 2–4 cho huấn luyện. region dùng ngưỡng kinh vĩ độ để phân nhóm, có thể khác cách phân vùng hành chính. Vị trí cùng bang có thể thuộc các nhóm khác nhau.

ppt là tổng lượng mưa tính bằng mm. tmean, tmin, tmax và tdmean là các giá trị trung bình nhiệt độ, nhiệt độ cực tiểu, nhiệt độ cực đại và điểm sương theo °C. Hậu tố observed chỉ nhãn PRISM, JEPA chỉ ước lượng từ hồi quy trên vector JEPA, persistence chỉ giá trị của năm trước. Hai hồi quy sử dụng nhãn 2023 ở các khối khác. Kết quả đánh giá khả năng ước lượng hồi cứu theo không gian.

## Kiểm tra từ thư mục gốc của kho

```bash
python climate9704/sync.py
node climate9704/test_demo.cjs
```

Lệnh Python mặc định chỉ đọc và dùng thư viện chuẩn. Nếu các bản xuất bị sửa, sao lưu chỉnh sửa cần giữ rồi chạy `python climate9704/sync.py --write` để khôi phục từ ZIP đã xác minh. Lệnh này không ghi đè ZIP, mã mô hình hay trang demo. Để nạp trọng số, kiểm tra dự đoán, các lớp GIS và chỉ số toàn tập, cài thư viện theo [hướng dẫn](../../climate9704) và chạy `python climate9704/sync.py --full`.

Khi thay dữ liệu khoa học, phát hành phiên bản mới và tái tạo đồng thời các bảng, cờ chất lượng, dữ liệu bản đồ và kết quả kiểm thử. Không thay đầu vào của v1.0 để khớp số công bố.
