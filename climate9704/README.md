# Climate9704 • bộ chuẩn khí hậu độc lập v1.0

**PRISM Group, Oregon State University, https://prism.oregonstate.edu, truy cập 15/12/2026.** [Điều kiện sử dụng](https://prism.oregonstate.edu/terms/). Ranh giới và hồ lấy từ Natural Earth 1:10m. Tệp sources.json của bộ dữ liệu chứa URL và SHA-256 của 69 nguồn, gồm 60 lưới tháng, 7 lưới năm và 2 lớp địa lý.

Đây là thử nghiệm JEPA theo thời gian sử dụng lưới khí hậu, tách riêng khỏi thí nghiệm HydroJEPA trong bài Rahman (2026). Hai nghiên cứu cùng có 9.704 tâm và vector 64 chiều nhưng khác tọa độ, biến đầu vào, kiến trúc, chia tập và mục tiêu. Không dùng kết quả này để chứng nhận Hình 2–7 hoặc thay thế checkpoint Mini-JEPA vệ tinh. Giữ nguyên mã PC22 khi trích dẫn v1.0.

## Sử dụng ngay

[Tải gói dữ liệu và trọng số](../docs/Climate9704-v1.0.zip) · [Xem bảng và từ điển dữ liệu](../data/climate9704) · [Kiểm tra đồng bộ](sync.py)

Từ thư mục climate9704, chạy `python sync.py` để đối chiếu ZIP, các bảng và demo. Sau khi cài thư viện có thể dùng `python sync.py --full` mà không cần tự giải nén.

Từ thư mục climate9704 của kho mã, cài Python 3.12 và chạy các lệnh sau với đường dẫn thật của thư mục đã giải nén thay cho DATA. Lệnh verify chạy trên CPU, không cần mạng sau cài đặt.

```bash
python -m pip install -r requirements.txt
python verify.py DATA
```

Để chạy lại trong thư mục mới từ bảng đã đóng băng, dùng các lệnh sau. Chạy lệnh sample đầu tiên **chỉ khi muốn tải lại** dữ liệu nguồn vào CACHE và tạo NEW. Nếu dùng dữ liệu có sẵn, bỏ lệnh sample và thay NEW bằng thư mục khác đã sao chép sites.csv cùng monthly.csv.

```bash
python sample.py CACHE NEW
python train.py NEW NEW/model --epochs 100
python score.py NEW NEW/model NEW/results
python gis.py NEW NEW/climate9704.gpkg
python plot.py NEW CACHE/states.zip
```

Lệnh plot cần lớp bang trong CACHE. Có thể bỏ qua nếu chỉ dùng bảng số. Khi tải lại cần đối chiếu sources.json với bản v1.0 vì nguồn có thể được hiệu chỉnh. Không tự động thay thế bản v1.0 nếu giá trị nguồn thay đổi.

## Phương pháp và giới hạn

1. Lấy mẫu ngẫu nhiên seed 42, không hoàn lại từ các ô PRISM mưa năm 2022 hợp lệ. Chỉ nhận tâm nằm trong 48 bang liền kề và DC, loại tâm cắt các hồ do Natural Earth biểu diễn. Mẫu thực tế có 48 bang. Đây là mẫu đều theo ô kinh vĩ tuyến, không hiệu chỉnh diện tích. Không bảo đảm toàn bộ cửa sổ nằm trên đất liền. Tọa độ PRISM dùng NAD83 và phép lọc ranh giới xấp xỉ NAD83 với WGS84 ở quy mô lưới 2,5 phút cung.
2. Chia 256 khối 2° bằng GroupKFold 5 phần. Fold 0 kiểm tra (1.941), fold 1 xác thực (1.941), còn lại huấn luyện (5.822). Không có khối dùng chung, các điểm hai bên ranh giới vẫn có thể gần nhau. Sáu vùng dùng quy tắc kinh vĩ độ của script 14 của tác giả, chỉ dùng để phân tích, không phải sáu vùng được giữ lại lần lượt.
3. Mỗi tâm cung cấp 12 token tháng năm 2022 × 5 biến. Mưa qua log1p, chuẩn hóa theo tập huấn luyện. Bộ mã hóa hai lớp Transformer, 4 đầu chú ý, chiều 64, MLP 128. Mỗi lần hiển thị 7 tháng và dự đoán biểu diễn 5 tháng bị che qua một lớp dự đoán. Mô hình đích EMA xem đủ 12 tháng. Smooth L1 và phạt phương sai, hiệp phương sai kiểu VICReg. AdamW, 100 epoch, batch 64, LR đỉnh 0,00015, khởi động 5 epoch và giảm cosine. Ghi [nhật ký](history.csv). Chọn epoch có lỗi dự đoán ẩn thấp nhất trên tập xác thực với mặt nạ cố định.
4. Lấy trung bình 12 vector. Huấn luyện hai hồi quy Ridge trên nhãn năm 2023 của tập huấn luyện, chọn alpha theo MSE xác thực. Không sử dụng tọa độ làm đặc trưng. [Đánh giá](metrics.csv) trên 1.941 tâm ở khối khác, so với dùng lại giá trị năm 2022. R² là mức giải thích biến thiên giữa các vị trí. Vì có dùng nhãn 2023 ở những vị trí khác để học và chọn tham số, đây là phép ước lượng không gian hồi cứu, không chứng minh dự báo trước một năm hoặc chất lượng tại Việt Nam.
5. Hệ số R², MAE, RMSE và bias được tính cho toàn bộ tập kiểm tra và riêng từng vùng. Bias là trung bình dự đoán trừ quan sát. Luôn đối chiếu mốc dùng lại năm trước. Một số vùng có ít điểm và không nên diễn giải R² đơn lẻ.

## Đọc trọng số

Tệp NPZ chứa mảng số và tên đặc trưng. Mở với allow_pickle=False. Trong best.npz và last.npz, tiền tố encoder., ema., predictor. tương ứng bộ mã hóa, mạng đích và bộ dự đoán. mu và sd dùng cho dữ liệu tháng. Trong ridge.npz, mu và sd chuẩn hóa vector 64 chiều. Đây là trọng số phục vụ suy luận, không chứa trạng thái bộ tối ưu để tiếp tục chính xác giữa epoch.

```python
from pathlib import Path
import numpy as np
from train import encode

root = Path("DATA")
sites, h = encode(root, root / "model/best.npz")
with np.load(root / "results/ridge.npz", allow_pickle=False) as p:
    z = (h.astype(float) - p["mu"]) / np.maximum(p["sd"], 1e-8)
    rain = z @ p["ppt_coef"] + p["ppt_intercept"]
print(sites.patch_id.iloc[0], rain[0])
```

Khác biệt thư viện, kiến trúc CPU hoặc phép toán song song có thể làm kết quả huấn luyện mới khác ở phần thập phân. Dùng trọng số và bảng gốc đóng băng để tham chiếu. SHA-256 kiểm tra tệp, còn verify.py kiểm tra số học trong sai số dấu phẩy động.

## Demo và kiểm tra chéo

Bản ngoại tuyến trong [docs](../docs) và [bản trực tuyến riêng tư](https://climate9704-base27.creamyjuice4.chatgpt.site) dùng cùng 1.941 điểm kiểm tra. Trình duyệt tính 4 chỉ số × 2 biến × 2 phương pháp × 7 phạm vi, gồm 6 vùng và toàn bộ tập kiểm tra. Mức sai lệch tuyệt đối cho phép là 10⁻⁸. Đây là 112 chỉ số của Climate9704, tách biệt với 176 mốc trích từ bài báo.

| Biến | R² JEPA + Ridge | R² dùng lại 2022 | MAE JEPA + Ridge |
|---|---:|---:|---:|
| Tổng mưa | 0,8863 | 0,7619 | 113,30 mm |
| Nhiệt độ | 0,9915 | 0,9537 | 0,345 °C |

Riêng Đông Bắc (93 điểm), R² cho mưa là −0,1735, kém hơn mốc −0,1270. Hồi quy tuyến tính không giới hạn dấu tạo ra 23 giá trị mưa âm trên toàn bộ tập kiểm tra, nhỏ nhất −198,14 mm. Đây là lỗi mô hình, không phải quan sát vật lý. Giữ nguyên các giá trị đó trong CSV, bản đồ và đánh giá để tránh thay đổi tiêu chí sau khi xem tập kiểm tra. Nên thử mô hình đầu ra không âm trên một năm kiểm tra độc lập.

Để tạo lại dữ liệu trang từ thư mục climate9704, dùng lớp states.zip do sample.py tải vào CACHE và gói đã phát hành. Lệnh thứ hai chạy kiểm tra số học bằng Node.js, không cần thư viện ngoài.

```bash
python build_demo.py ../docs/Climate9704-v1.0.zip CACHE/states.zip
node test_demo.cjs
```

build_demo.py kiểm tra SHA-256 của gói và lớp bang, so sánh history.csv và metrics.csv với nội dung ZIP, ghép đúng patch_id và kiểm tra các giá trị quan sát. Khi thay bộ dữ liệu cần phát hành phiên bản mới và cập nhật mã băm, bảng tham chiếu và phần diễn giải đồng thời.
