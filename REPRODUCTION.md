# Kiểm chứng kết quả HydroJEPA

## Bằng chứng hiện có

| Đối tượng | Phép kiểm tra | Kết quả |
|---|---|---|
| [Zenodo v1.0.2](https://doi.org/10.5281/zenodo.20170560) | So từng byte với ZIP đính kèm và kiểm tra SHA-256 từng tệp khôi phục | 30/30 tệp khớp |
| [HydroJEPA main](https://github.com/mashrekur/HydroJEPA/tree/e3fbcf9d00fa87ed36fa251db51a702164a4817d) | So mã Git tree với reference | 34/34 tệp khớp, tree 396b86132c3a74fe90272f247a9a90e9ffbe647e |
| Hai lượt chạy CPU | Mỗi lượt khởi tạo lại 5 mô hình và huấn luyện 1 batch trên dữ liệu giả lập | [5/5 SHA-256 trùng nhau](benchmarks/synthetic_cpu.csv), 3.200 số float32 mỗi lượt |
| Phép đo khoa học | So với 9.704 mẫu gốc, chỉ mục và 540 điểm chấm | Chưa đủ đầu vào để kết luận |

### Khôi phục phiên bản bài báo

Cài đặt theo [README](README.md). Mọi lệnh dưới đây chạy tại thư mục chứa README. Lệnh đầu không cần tệp ZIP. Lệnh thứ hai kiểm tra thêm ZIP và xuất mã vào thư mục mới.

```bash
python restore.py
python restore.py --zip HydroJEPA-v1.0.2.zip --export-v102 runs/original
python -m unittest -v
python repeat.py
```

[Danh mục SHA-256](versions/sha256.json) ghi mã băm của hai ZIP và từng tệp. Hai phiên bản dùng chung 28 tệp. Thư mục versions/v1.0.2 giữ riêng README và script 13 từ tệp người dùng gửi. Phiên bản mới bổ sung các script 14–17. Khi xuất, trình khôi phục lấy đúng 30 tệp v1.0.2 và giữ nguyên nội dung. Dấu thời gian, cấu trúc nén và tên thư mục bao ngoài ZIP không thuộc phép so tệp.

### Đánh giá lại từ dữ liệu của tác giả

Cách ngắn nhất để kiểm tra thống kê là dùng bảng nhãn và các vector đã trích xuất theo đúng thứ tự thí nghiệm. Lệnh sau nhận định dạng xuất của reference/agent/build_minijepa_indices.py. Thư mục đích phải chưa tồn tại.

```bash
python restore.py --import-index data/labels.parquet data/minijepa_index runs/original_eval
python evaluate.py runs/original_eval --importance
python audit.py runs/original_eval --scores data/judge_scores.jsonl
```

Mỗi cảm biến cần cặp `<sensor>.npy` và `<sensor>_keys.parquet` chứa patch_id, lon, lat. AlphaEarth có thể dùng 64 cột A00…A63 trong labels.parquet. Trình nhập kiểm tra kích thước 9704 × 64, khóa duy nhất, tọa độ và giá trị hữu hạn, ghi inputs.json và không chạy pickle. Không đổi thứ tự bảng nhãn. Đối chiếu embedding có sẵn chỉ xác minh giai đoạn sau huấn luyện. Huấn luyện lại từ đầu còn cần ảnh đúng năm cảm biến, mặt nạ, cấu hình, seed và phân chia gốc.

Có thể dùng CSV chứa qid, category, condition, judge_model, weighted_score hoặc JSONL có weighted theo mã tác giả. Mỗi lần chỉ dùng một mô hình trả lời. Phải có 90 câu, 3 điều kiện và 2 giám khảo cho từng câu. Thiếu tệp chấm thì bỏ tùy chọn --scores. Nếu không có scores.csv tại thư mục chạy, các mốc Hình 7 được ghi thiếu. Tệp mẫu 13 dòng chỉ dùng với `python experiment.py`.

## Bảng kiểm theo bài báo

| Hình | Số giá trị | Đầu ra so sánh |
|---|---:|---|
| 2 | 35 | [R²](fig2.csv) của 5 mô hình × 7 biến |
| 3 | 25 | [PR và chiều nội tại](benchmarks/geometry.csv), [10 cặp Cohen d](benchmarks/pairs.csv) |
| 5 trên | 42 | [Ba R², mức tăng ghép cặp và hai cận khoảng tin cậy](benchmarks/combined.csv) |
| 5 giữa | 35 | [ΔR² của 35 tổ hợp](benchmarks/gain.csv) |
| 5 dưới | 21 | [Hai trung vị R² và số vùng R² dương](benchmarks/holdout.csv) |
| 7 | 18 | [Hiệu ứng, p, chênh lệch và số câu tăng, giảm, hòa](benchmarks/agent.csv) |

Các mốc được đọc từ hình trong [bài báo](https://doi.org/10.1016/j.rsase.2026.102136). Tệp audit.csv chứa paper, measured, error và status. Mốc thập phân được so với sai số tối đa nửa đơn vị của chữ số cuối hiển thị. Số đếm phải khớp chính xác. Mã thoát 1 nếu có mục missing hoặc different. Khớp toàn bộ bảng chỉ xác nhận các số đã làm tròn ở các mục này. Bảng không kiểm chứng từng pixel bản đồ, từng câu trả lời hoặc trọng số mô hình.

Hình 5 dùng hai phép tính có thể cho kết quả khác nhau. Chẳng hạn với lượng mưa và S2-Phenology, ô giữa là 0,021, còn phần trên là 0,018. Script 13 tính hiệu sau khi lấy trung bình. Script 15 lấy hiệu trong từng fold trước khi tính trung bình và bootstrap. Bản tái dựng giữ cả hai cột và lưu 5 fold trong các tệp __joint_gain_folds.csv. Mô hình ở phần trên và phần dưới được đối chiếu theo đúng nhãn của từng hình, không tự chọn mô hình để giảm sai lệch.

Hình 7 dùng trực tiếp wilcoxon_paired và cohens_d_paired từ mã gốc. Khi so riêng từng giám khảo, tên mô hình cần chứa haiku hoặc gpt-oss. Mã không gán kết quả của mô hình khác vào hai giám khảo đã công bố.

## Giới hạn của nguồn công khai

Hai bản ZIP và lịch sử công khai đến e3fbcf9 không chứa bộ ảnh, bảng nhãn, checkpoint, các chỉ mục đầy đủ và nhật ký chấm gốc. Tác giả cũng ghi rõ bộ định tuyến và trình gọi API nằm trong kho riêng. Mã thay thế trong acquire.py và experiment.py có các giả định được ghi tại README. Cần lưu riêng đầu vào gốc và dữ liệu tự lấy lại. Không dùng dữ liệu mới để khẳng định đã khôi phục đúng 9.704 vị trí cũ.
