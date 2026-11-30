# Thiết bị điều khiển bằng giọng nói (ESP32-C3 + IR)

Đồ án cuối kỳ môn Trí tuệ nhân tạo — Nhóm 5, lớp 22.38, Khoa Điện tử và Trí tuệ nhân tạo, Trường Đại học Bách khoa – Đại học Đà Nẵng.
Giảng viên hướng dẫn: ThS. Hoàng Lê Uyên Thục.

Thiết bị nhận dạng **5 lệnh tiếng Việt** — *tăng, giảm, bật, tắt, mode* — hoàn toàn trên vi điều khiển **ESP32-C3-DevKitM-1** (không cần mạng)
và phát mã **hồng ngoại** để điều khiển tivi hoặc điều hòa.

Nhóm: Trần Duy Đang (phần Machine Learning), Phạm Huỳnh Đức, Trần Văn Hạnh, Nguyễn Trần Tú Nhi.

## Cách hoạt động

```
Micro INMP441 (I2S, 16 kHz) → dò tiếng nói (năng lượng) → trích 294 đặc trưng (MFCC, delta, ZCR, RMS)
        → Random Forest (mã C, 7 lớp) → nếu độ tin cậy ≥ 0,40 → phát mã IR (+ còi báo)
```

- 7 lớp: `tang, giam, bat, tat, mode` (lệnh) và `noise, silence` (bỏ qua).
- Mô hình huấn luyện bằng scikit-learn, xuất sang C bằng [emlearn](https://github.com/emlearn/emlearn); phần trích đặc trưng được viết lại bằng C và khớp bản Python.
- Lệnh `mode` đổi đối tượng điều khiển giữa tivi và điều hòa; `tăng/giảm` đổi âm lượng hoặc nhiệt độ; `bật/tắt` điều khiển nguồn.

## Kết quả (đánh giá bỏ riêng từng người nói, 5 lần)

| | Random Forest | SVM RBF |
|---|---|---|
| Độ chính xác 7 lớp | **79,6%** | 72,3% |
| Gộp `noise` + `silence` | 86,3% | 78,6% |

Ở ngưỡng tin cậy 0,40 trên Random Forest: đúng 67,7%, nhầm sang lệnh khác 7,2%, bỏ sót 25,1%, báo nhầm 0,7%.
Trên ESP32-C3: flash 1,88 MB / 3 MB, RAM tĩnh 188 KB, bước dự đoán 4–5 ms. Chi tiết xem báo cáo trong `reports/`.

## Cấu trúc thư mục

```
data/raw/        Dữ liệu thu âm GỐC (.m4a/.wav), mỗi nhãn một thư mục: tang giam bat tat mode noise silence
src/             Pipeline Python (cắt clip, trích đặc trưng, huấn luyện, đánh giá, xuất C)
models/          model.joblib (mô hình đã huấn luyện)
esp32/voice_ir/  Firmware Arduino cho ESP32-C3 (voice_ir.ino + mô hình C + trích đặc trưng + phát IR)
esp32/ir_*       Sketch đọc mã IR từ remote thật; esp32/ir_codes.md ghi mã đã đọc
esp32/host_test/ Kiểm tra trên máy tính: mã C cho cùng kết quả với Python
reports/         Báo cáo, poster, ma trận nhầm lẫn, kết quả đánh giá
docs/            Ghi chú phát triển (DEV_NOTES.md) và bàn giao (HANDOFF.md)
```

Thư mục `data/clips/` (clip 1 giây, khoảng 8.900 file) và `models/dataset.npz` **không đưa lên kho mã** vì tạo lại được từ `data/raw/` bằng các bước dưới.

## 1. Chạy lại pipeline Python

Cần Python 3 và `ffmpeg` trong PATH (đọc file `.m4a`).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

cd src
python step1_split.py             # data/raw  -> data/clips (cắt thành clip 1 giây)
python step2_dataset.py           # data/clips -> models/dataset.npz (294 đặc trưng/clip)
python step3_train.py             # huấn luyện + so sánh Random Forest và SVM -> models/model.joblib
python step5_eval_loso.py         # đánh giá bỏ riêng từng người nói (số liệu trong báo cáo)
python step4_export.py            # xuất mô hình sang C (voice_model.h) cho ESP32
```

Tên file trong `data/raw/<nhãn>/` bắt đầu bằng tên người nói (ví dụ `dang_01.m4a`) — script dùng tên này để chia tập theo người nói.
Các file `bg_*.wav` trong `data/raw/silence/` là nhiễu nền của bộ Speech Commands v2 (P. Warden, 2018, giấy phép CC BY 4.0).

Tùy chọn: `step3b_report.py`, `step3c_threshold.py` (báo cáo từng người, ảnh hưởng ngưỡng), `step1c_validate.py`, `step1d_flag_noisy.py` (kiểm tra chất lượng clip), `predict.py`, `live_demo.py` (thử nhanh trên máy tính).

## 2. Nạp firmware lên ESP32-C3

1. Arduino IDE, cài gói bo mạch **esp32 by Espressif**, thư viện **IRremoteESP8266** (bản 2.9.0).
2. Mở `esp32/voice_ir/voice_ir.ino`. Chọn bo **ESP32C3 Dev Module**, *USB CDC On Boot: Disabled* (DevKitM-1 ra USB qua chip UART), *Partition Scheme: Huge APP (3MB No OTA/1MB SPIFFS)*.
3. Nạp chương trình; xem debug bằng Serial Monitor 921600 baud.
4. Khi bật nguồn, thiết bị đo tiếng nền 1 giây rồi bíp 3 tiếng ngắn — sẵn sàng nhận lệnh.

Mô hình hiện có trong `esp32/voice_ir/voice_model.h`; chỉ cần chạy lại `step4_export.py` nếu huấn luyện lại.

Nối dây:

| Linh kiện | Chân |
|---|---|
| Micro INMP441 | SCK → GPIO5, WS → GPIO6, SD → GPIO7, L/R → GND, VDD → 3V3 |
| LED hồng ngoại | GPIO1 → R 10 kΩ → B của 2N2222; LED + R 68 Ω nối 5 V tới C; E nối GND |
| Còi buzzer | GPIO4 |
| Nguồn | Pin 18650 → mạch sạc–tăng áp 5 V → công tắc → 5V |

Còi: 3 tiếng ngắn = sẵn sàng; 1 tiếng = đã phát IR; `mode` = 2 tiếng ngắn (tivi) hoặc 1 tiếng dài (điều hòa).

## Ghi chú

- Mã IR gồm nhiều hãng được phát lần lượt cho mỗi lệnh (tivi: Samsung, LG và một mã đọc từ remote thật; điều hòa: Mitsubishi, Mitsubishi Heavy, Midea/Funiki, Casper). Chỉ điều hòa Funiki được xác nhận bật/tắt thực tế bằng giọng nói.
- Dữ liệu thu từ 5 người nói (4 thành viên và 1 người ngoài nhóm) bằng điện thoại và micro máy tính; không có xác thực người nói.
- Ghi chú phát triển chi tiết (thử nghiệm bỏ pitch, ngưỡng tách từ, v.v.): `docs/DEV_NOTES.md`.
