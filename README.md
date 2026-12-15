# JEPA cho thủy văn • Tái lập nghiên cứu Rahman (2026)

[Sensor-specialized JEPA foundation models complement planetary-scale embeddings for agentic hydrologic reasoning](https://doi.org/10.1016/j.rsase.2026.102136), *Remote Sensing Applications: Society and Environment*, 43, 102136.

**HydroJEPA trong bài báo** — Đã kiểm thử quy trình trên CPU với dữ liệu giả lập. Chưa xác minh các kết quả định lượng trên 9.704 vị trí gốc. [fig2.csv](fig2.csv) chép 35 số từ Hình 2 để đối chiếu. Chương trình chỉ dùng giá trị công bố khi lập bảng chênh lệch.

## Dữ liệu và mã nguồn Climate9704 v1.0

[Danh mục và từ điển dữ liệu](data/climate9704) · [9.704 vị trí](data/climate9704/sites.csv) · [1.941 dự đoán](data/climate9704/predictions.csv) · [23 ước lượng mưa âm](data/climate9704/quality_flags.csv) · [Mã huấn luyện](climate9704/train.py)

Từ thư mục gốc, chạy `python climate9704/sync.py` để đối chiếu các bảng với ZIP và dữ liệu trang demo. Chạy `node climate9704/test_demo.cjs` để tính lại 112 chỉ số. Dùng `python climate9704/sync.py --full` sau khi cài thư viện để kiểm tra thêm trọng số và dự đoán.

## Demo Climate9704

[Mở bản trực tuyến dành cho chủ sở hữu](https://climate9704-base27.creamyjuice4.chatgpt.site) · [Tải toàn bộ mã và demo](https://github.com/Base27-CVNSS/JEPA/archive/refs/heads/main.zip) · [Tải dữ liệu và trọng số](https://github.com/Base27-CVNSS/JEPA/raw/refs/heads/main/docs/Climate9704-v1.0.zip)

Giải nén kho và mở `docs/index.html` bằng trình duyệt để dùng ngoại tuyến. Giữ nguyên các tệp trong docs. Chọn mưa hoặc nhiệt độ, chọn vùng, xem sai số từng điểm và xuất CSV. Bấm **Tính lại và đối chiếu** để so sánh 112 chỉ số trên 1.941 điểm kiểm tra. Trình duyệt sử dụng dự đoán đã lưu. Xem [hướng dẫn huấn luyện lại](climate9704/README.md) để chạy từ dữ liệu tháng.

## Bộ chuẩn độc lập đã huấn luyện trên dữ liệu thật

[Climate9704 v1.0](climate9704) gồm 9.704 ô PRISM, chuỗi 12 tháng năm 2022 và kiểm tra nhãn 2023 theo khối địa lý. [Kết quả theo 6 vùng](climate9704/metrics.csv) và [100 epoch](climate9704/history.csv) thuộc thí nghiệm khí hậu riêng. Các trọng số này không tương thích với năm mô hình ảnh vệ tinh của bài báo.

## Kiểm tra phiên bản và tái lập số liệu

[Hướng dẫn đối chiếu 176 giá trị](REPRODUCTION.md) · [Sơ đồ Hình 6 do mã gốc tạo](benchmarks/fig6_agent_architecture.svg) · [SHA-256 hai lần chạy thử](benchmarks/synthetic_cpu.csv)

Đã kiểm tra đủ **30/30 tệp v1.0.2** và **34/34 tệp v1.0.3**. Sau khi cài thư viện, chạy `python restore.py` để xác minh mã nguồn và `python repeat.py` để so sánh hai lần chạy CPU. Dùng `python audit.py runs/conus` sau đánh giá để tạo bảng đối chiếu. Giá trị thiếu được đánh dấu riêng.

## Chạy nhanh ngoại tuyến

Dùng Python 3.12, Git và môi trường ảo. Sau khi cài gói, các lệnh kiểm thử không cần tài khoản Google, GPU hoặc khóa LLM.

```bash
git clone https://github.com/Base27-CVNSS/JEPA.git
cd JEPA
python -m venv .venv
```

Trên Windows CMD chạy `.venv\Scripts\activate.bat`. Trên Linux chạy `source .venv/bin/activate`. Nếu dùng GPU, cài bản PyTorch phù hợp trước khi cài các thư viện còn lại.

```bash
python -m pip install -r requirements.txt
python smoke.py
python -m unittest -v
python experiment.py
```

- `smoke.py` tạo 10 ảnh cho từng cảm biến, huấn luyện một batch, kiểm tra 38 token ngữ cảnh và 26 token đích, nạp lại checkpoint tốt nhất rồi xác nhận kích thước 10 × 64. Các tệp thử được xóa sau khi chạy. Dành khoảng 3 GB trống.
- `test_pipeline.py` dùng 240 vị trí giả lập, đảo thứ tự embedding để kiểm tra ghép theo ID, kiểm tra sáu vùng, 35 kết quả, 210 dòng theo vùng, truy xuất FAISS và 540 lượt chấm mô phỏng. Kiểm thử riêng ảnh thiếu dữ liệu dùng GeoTIFF trong bộ nhớ.
- `experiment.py` không có đối số sẽ phân tích CSV minh họa của tác giả. Chỉ 3/5 câu có đủ ba điều kiện, với một giám khảo. Không dùng số này để suy rộng ra 90 câu.
- [tested.txt](tested.txt) ghi phiên bản gói trực tiếp đã thử trên Linux, Python 3.12.16, PyTorch 2.8.0 CPU. Có thể thay requirements.txt bằng tested.txt để ghim phiên bản.

## Chạy trên ảnh thật

Cần một dự án Google Cloud đã bật Earth Engine và tài khoản có quyền truy cập các bộ dữ liệu. Thay YOUR_PROJECT_ID bằng mã dự án. Nên thử trước với `--count 10` trong một thư mục riêng để kiểm tra quyền, sản phẩm và lưới ảnh. Bộ thử nhỏ chỉ phục vụ kiểm tra tải dữ liệu.

```bash
earthengine authenticate
python acquire.py runs/conus --project YOUR_PROJECT_ID --count 10000
python fleet.py runs/conus
python evaluate.py runs/conus --importance
python experiment.py runs/conus
```

Mỗi điểm cần tối đa 5 lượt tải ảnh. Riêng 10.000 bộ ảnh float32 chưa nén chiếm khoảng 39 GB. Dành thêm dung lượng cho checkpoint, cache và báo cáo. Bước huấn luyện đầy đủ nên dùng GPU. Thu thập phụ thuộc hạn ngạch, có thể chạy lại lệnh tải trong cùng thư mục trước khi huấn luyện để dùng cache. Mỗi thí nghiệm cần thư mục riêng. Không trộn các lần lấy mẫu hoặc nạp trọng số không rõ nguồn gốc.

| Cảm biến | Kênh | Đầu vào năm 2022 |
|---|---:|---|
| s2_optical | 10 | Trung vị Sentinel-2 SR, lọc mây theo SCL |
| modis_lst | 2 | Trung bình MOD11A2 ngày và đêm, Kelvin |
| s1_sar | 2 | Trung vị Sentinel-1 GRD IW, VV và VH |
| topo_soil | 6 | SRTM, độ dốc, hướng dốc, sét, cát, carbon hữu cơ 0–5 cm |
| s2_phenology | 40 | Bốn trung vị theo quý, mỗi quý 10 kênh Sentinel-2 |

Ảnh 128 × 128, độ phân giải lưới 30 m, EPSG:5070. Lấy mẫu ngẫu nhiên trong các bang liền kề của Mỹ, seed 42. Loại điểm nước NLCD và điểm thiếu nhãn, loại ảnh có kênh thiếu trên 20%, bù phần thiếu còn lại bằng trung vị kênh. Đây là lựa chọn tái dựng vì thiếu danh sách tọa độ, ngưỡng lọc và tên ba thuộc tính đất gốc. Giữ cách xấp xỉ khô hạn P / [50 × (T + 20)] và phân lớp Köppen của mã tác giả. AlphaEarth ghép các ô ảnh cả năm. Số điểm sau lọc có thể khác 9.704.

`fleet.py` dùng ViT-S 12 lớp, 6 đầu chú ý, kích thước 384, token 16 × 16, dự đoán I-JEPA với EMA và VICReg, 100 epoch, batch 64, LR 0.00015. Chạy riêng một mô hình bằng `--sensor s1_sar`. Khi đã có checkpoint, mã dừng để tránh ghi đè. Lấy trung bình 64 token của bộ mã hóa ngữ cảnh tốt nhất. Nhãn môi trường chỉ phục vụ đánh giá sau huấn luyện. Phép giữ lại vùng áp dụng cho bộ hồi quy, ảnh vùng đó có thể đã xuất hiện ở bước tự giám sát.

## Dùng bộ dữ liệu riêng

Có thể bỏ qua thu thập hoặc cả huấn luyện khi đã có embedding. Ví dụ với thư mục runs/conus cần có các tệp sau.

- `labels.parquet` gồm patch_id chuỗi duy nhất, lat, lon, A00…A63 của AlphaEarth và 7 cột theo tên biến ở [fig2.csv](fig2.csv). Tối thiểu 200 nhãn hợp lệ mỗi biến, đủ sáu vùng và có biến thiên trong từng fold.
- `patches/<sensor>/<patch_id>.tif` đúng số kênh, giá trị hữu hạn, cùng vị trí và lưới giữa năm cảm biến. Chỉ cần khi huấn luyện.
- `embeddings/<sensor>.parquet` gồm patch_id và H00…H63. Mỗi cảm biến phải có đúng tập ID của bảng nhãn. Giữ thứ tự gốc của bảng nhãn vì KFold thường không xáo trộn.

## Đọc kết quả trong results

| Tệp | Ý nghĩa |
|---|---|
| comparison.csv, skill.png | R² đo được, mốc Hình 2, sai khác có dấu, R² chia khối, lợi ích kết hợp AlphaEarth |
| geometry.csv, pairs.csv, run.csv | PR toàn cục, PR cục bộ và khoảng tin cậy, n80, chiều nội tại, Cohen d, hoán vị, Kruskal–Wallis |
| regions.csv | R² khi giữ lại từng vùng, đối chiếu AlphaEarth |
| *_cca.csv, *_local.csv | Tương quan chính tắc và PCA cục bộ |
| <sensor>_<variable>.csv | Spearman, p và độ quan trọng hoán vị trên fold kiểm tra nếu bật --importance |

Hình 2 ghi S2-Optical đạt 0,74 cho mưa và 0,73 cho khô hạn dù phần lời chọn khô hạn. S2-Phenology có ba ô cùng làm tròn thành 0,81. Giữ số của hình. Mốc khác cần đối chiếu gồm PR toàn cục SAR 8,9, nhiệt 20,2 và ΔR² Topo-Soil + AlphaEarth cho SMAP +0,031.

Theo script 11, measured là trung bình R² KFold 5 phần, RF 200 cây, sâu tối đa 12, lá tối thiểu 20. blocked dùng GroupKFold 5 phần theo ô 2°, giữ toàn bộ ô trong cùng fold. Báo riêng hai phép đo vì mục 2.3 nhấn mạnh chia khối. Biến phân loại dùng mã số như bài, R² phụ thuộc cách mã hóa. Phần bổ sung và giữ vùng theo script 13–15 dùng lá tối thiểu 1. gain là R² ghép trừ giá trị tốt hơn giữa hai trung bình đơn. paired_gain lấy hiệu trong từng fold rồi tính trung bình và bootstrap 10.000 lần trên năm fold. Hai cách tính có thể khác nhau. PCA dùng tối đa 2.000 điểm phân tầng theo độ cao, 100 láng giềng và 20 thành phần như script 12. Luôn xem số điểm thực tế.

## Thí nghiệm hỏi đáp

`python experiment.py runs/conus` tạo 6 chỉ mục FAISS L2, thẻ mô hình và 90 câu trong index. Bộ câu hỏi theo mã tác giả, chỉnh số lượng thành 30/20/20/20 như bài. Truy xuất 5 điểm gần nhất, loại chính điểm hỏi. Để phân tích CSV đủ 540 điểm chấm có cùng cột như mẫu, dùng `python experiment.py --scores scores.csv`.

Tùy chọn `python experiment.py runs/conus --online` gửi câu hỏi, tọa độ, dữ liệu láng giềng và câu trả lời tới dịch vụ đã cấu hình, có thể phát sinh chi phí cho 990 yêu cầu. Chỉ bật khi có quyền. Đặt biến môi trường LLM_URL là URL đầy đủ của endpoint chat completions tương thích OpenAI, LLM_KEY là khóa bí mật, SYSTEM_MODEL là mô hình định tuyến và tổng hợp, JUDGE_1 và JUDGE_2 là hai mô hình chấm khác nhau. Không lưu khóa vào Git. Bài dùng Claude Sonnet 4.6 hoặc Opus 4.7, Haiku 4.5 và GPT-OSS-120B. Mã ghi scores.csv và effects.csv tại thư mục thí nghiệm. Do thiếu prompt và trọng số gốc, bản dựng dùng năm tiêu chí đồng trọng số, kiểm định Wilcoxon ghép cặp hai phía theo mã tác giả và bootstrap Cohen d. Không đồng nhất kết quả với mức +0,025 của bài.

## Nguồn và giới hạn

Bản [Zenodo được bài dẫn](https://doi.org/10.5281/zenodo.20170560) có một ZIP v1.0.2, 150.077 byte. [Bản v1.0.3](https://doi.org/10.5281/zenodo.20631487) có một ZIP 168.429 byte, bổ sung script 14–17. Cả hai thiếu corpus, checkpoint, chỉ mục và nhật ký đầy đủ. Để tái lập đúng mẫu gốc cần xin các tệp này từ tác giả.

Thư mục [reference](reference) giữ mã MIT của Mashrekur Rahman từ [HydroJEPA e3fbcf9](https://github.com/mashrekur/HydroJEPA/tree/e3fbcf9d00fa87ed36fa251db51a702164a4817d), SHA-256 của ZIP v1.0.3 là `3319043e84632053731d2c3c63044f42c35adb80f47bee699be1d251fcdd0d54`. Các hướng dẫn và đường dẫn trong đó thuộc dự án gốc. Dùng lệnh tại README này cho bản tái dựng. Các script vẽ hình độc lập của tác giả có thể cần thêm thư viện trong reference/requirements.txt và bố cục dữ liệu gốc.
