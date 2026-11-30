# HANDOFF — Voice_ir: điều khiển thiết bị IR bằng giọng nói (ESP32-C3)

Môn Trí tuệ nhân tạo, Nhóm 5, đề tài B (Speech / Audio Processing).
Người viết: Đang Trần (phụ trách phần Machine Learning). Ngày viết: 30/10/2026.
Mốc gần nhất: demo sản phẩm Thứ Năm 26/11/2026.

> **Cách đọc file này.** Mọi con số kết quả lấy từ lần train ngày **12/10/2026**; nếu đã train lại thì
> cập nhật. Chỗ nào ghi **[CẦN XÁC NHẬN]** là phần mình chưa kiểm chứng được từ phía ML
> (chủ yếu là phần cứng / firmware), người nắm phần đó điền hoặc sửa lại.

---

## 1. Mục tiêu hệ thống

Thiết bị nhỏ dùng **ESP32-C3-DevKitM-1** nghe tiếng Việt qua micro, nhận ra 5 lệnh và phát mã
**hồng ngoại (IR)** tương ứng để điều khiển thiết bị có sẵn (TV, quạt, ...).

| Lệnh nói | Nhãn trong model | Hành động (`ACTION_MAP`) |
|---|---|---|
| "tăng" | `tang` | VOLUME_UP |
| "giảm" | `giam` | VOLUME_DOWN |
| "bật"  | `bat`  | POWER_ON |
| "tắt"  | `tat`  | POWER_OFF |
| "mode" | `mode` | MODE_SWITCH |
| (nói chuyện thường, tiếng ồn) | `noise` | IGNORE |
| (tiếng nền phòng, im lặng) | `silence` | IGNORE |

Yêu cầu ML cốt lõi: **speaker-independent** — người lạ nói vẫn nhận được, không cần đăng ký giọng.

## 2. Kiến trúc tổng thể

Thiết kế hiện tại là **edge AI: suy luận chạy ngay trên ESP32-C3**, không gọi server.

```
 [Micro]──►[ESP32-C3]──────────────────────────────►[LED IR]──►[Thiết bị]
              │ 1. thu âm 16 kHz, phát hiện có tiếng (cổng năng lượng)
              │ 2. cắt đoạn ~1 giây quanh từ
              │ 3. trích đặc trưng (MFCC + delta + ZCR + RMS ...) = 294 số   (viết bằng C)
              │ 4. Random Forest (mã C sinh bởi emlearn) -> nhãn + độ tin cậy
              │ 5. nếu tin cậy >= ngưỡng và nhãn là lệnh -> tra ACTION_MAP -> bắn mã IR
              ▲
   (huấn luyện offline trên PC, xuất file voice_model.h, nhúng vào firmware)
```

Đối chiếu với khuôn "thiết bị → gateway → server → model":

| Tầng | Trong dự án này |
|---|---|
| Thiết bị | ESP32-C3-DevKitM-1 + micro + LED IR. **[CẦN XÁC NHẬN]** loại micro (I2S INMP441 hay loại khác) và mạch phát IR |
| Gateway | Không có trong thiết kế ML. **[CẦN XÁC NHẬN]** nếu nhóm định thêm WiFi/MQTT/app điều khiển |
| Server | Không có. Không cần mạng khi chạy; chỉ dùng PC để train |
| Model | Random Forest, train trên PC (Python), xuất sang C bằng `emlearn` |

Phần firmware (thu âm I2S, tính MFCC bằng C, phát IR) **không nằm trong thư mục `Voice_ir`**
mình giữ. **[CẦN XÁC NHẬN]** nó nằm ở đâu và ai làm.

## 3. Phần train model

### 3.1 Cấu trúc thư mục

Thư mục gốc trên máy mình: `C:\1_TaiLieuHocTap\AI_Thuc\Final_Project_Group5\Voice_ir`

```
Voice_ir/
├─ data/
│  ├─ raw/<nhãn>/<người>_<lần>.m4a      file thu gốc, mỗi nhãn 1 thư mục
│  ├─ clips/<nhãn>/<người>_<lần>_<stt>.wav   clip 1 giây sau khi cắt (đầu vào của step2)
│  ├─ clips_review/                     clip nghi ngờ để nghe lại (do step1d tạo)
│  └─ archive_google_en/                dữ liệu tiếng Anh đã bỏ, chỉ để lưu (xem mục 5)
├─ models/    dataset.npz, model.joblib   (và voice_model.h sau step4)
├─ reports/   confusion_*.png, các file csv đánh giá
├─ src/       toàn bộ script + config.py
└─ requirements.txt, README.md
```

### 3.2 Dataset

**Nguồn**

- **Tự thu bằng điện thoại** (file `.m4a`) và mic laptop (`laptop.wav`): các lệnh tăng / giảm / bật / tắt / mode
  và lớp noise (nói chuyện bình thường, các từ gần giống lệnh). Khoảng 7 giọng: `dang, duc, hanh, kin, ngan, nhi, laptop`.
- **Google Speech Commands v2** (Kaggle, CC BY 4.0): **chỉ** dùng 6 file `_background_noise_` (tiếng bồn rửa,
  xe đạp, vòi nước, nhiễu trắng, nhiễu hồng, mèo kêu) làm lớp `silence`. Đổi tên thành `bg_*.wav`
  nên được tính là 1 "người nói" tên `bg`. (Phần từ tiếng Anh của bộ này đã bị loại, xem mục 5.)

**Quy ước đặt tên** (quan trọng, code dựa vào đó)

- File raw: `<người>_<lần thu>.m4a`, ví dụ `dang_01.m4a`.
- Tên clip: `<người>_<lần thu>_<stt>.wav`. **Phần trước dấu `_` đầu tiên là speaker id**; step2 và step3
  dựa vào đó để chia train/test theo người. Đặt sai tên = rò rỉ người nói giữa train và test.

**Định dạng**: audio 16 kHz, mono, đúng 1 giây (`CLIP_SECONDS = 1.0`). Nếu ngắn hơn, `features.pad_or_trim`
tự đệm thêm.

**Số lượng** (lúc 12/10)

| Nhãn | Số clip trên đĩa |
|---|---|
| bat | 1160 |
| tat | 1174 |
| tang | 720 |
| giam | 671 |
| mode | 644 |
| noise | 1931 |
| silence | 1839 |
| **Tổng** | **8139** |

Khi tạo dataset, mỗi nhãn bị giới hạn tối đa `MAX_PER_LABEL = 1500` clip (rút đều mỗi người nói, người ít clip
giữ nguyên hết) => `noise` và `silence` còn 1500, **tổng 7369 mẫu**, 8 "người nói" (`bg, dang, duc, hanh, kin, laptop, ngan, nhi`).

**Tiền xử lý** (`step1_split.py`)

1. Đọc file raw (m4a cần **ffmpeg** trong PATH), đổi về 16 kHz mono, chuẩn hoá biên độ theo từng file.
2. **Nhãn lệnh** (tang/giam/bat/tat/mode): tách từ theo năng lượng. Tham số trong `config.py`:
   `FRAME_LENGTH=512, HOP_LENGTH=128, ENERGY_PERCENTILE=75, MIN_WORD_MS=150, MIN_SILENCE_MS=120,
   MAX_WORD_MS=1000, PAD_MS=60`. Từ quá ngắn / quá dài được **đánh dấu** `_SHORT` / `_LONG` trong tên file,
   không tự xoá. Có thể chỉnh riêng cho từng bản ghi qua `SPLIT_OVERRIDES` (hiện có `tang/nhi_01: min_silence_ms=70`).
3. **Nhãn noise / silence**: không tách từ, chỉ chặt cơ học thành cửa sổ 1 giây, chồng lấp 50%.
4. `step1c_validate.py`: kiểm tra clip quá ngắn / quá dài để biết người nào cần override.
5. `step1d_flag_noisy.py`: xếp hạng clip lệnh "giống tiếng ồn" (gió, tiếng "phù") rồi copy ~150 clip nghi ngờ nhất
   ra `data/clips_review/`. **Phải nghe lại bằng tai**, xoá file nào đúng là ồn rồi chạy `--apply` để đồng bộ. Script không tự xoá.
6. (Tuỳ chọn) `step1b_augment.py`: trộn tạp âm nền (lấy từ lớp `silence`) vào clip lệnh. Chỉ dùng cho train, không bao giờ cho test.
   **Lần train hiện tại không dùng augmentation (0 clip).**

**Đặc trưng** (`features.py`, dùng chung cho train và lúc chạy thật) — vector **294 chiều**:

| Nhóm | Số chiều | Ghi chú |
|---|---|---|
| MFCC, trung bình theo 10 khoảng thời gian | 130 | 13 hệ số × 10 bin |
| MFCC, độ lệch chuẩn | 13 | |
| Delta MFCC theo 10 khoảng | 130 | |
| ZCR theo 10 khoảng | 10 | |
| RMS theo 10 khoảng | 10 | |
| Độ dài phần có tiếng | 1 | công tắc `USE_VOICED_DURATION = True` |

Thông số: `N_MFCC=13, N_FFT=512, FEAT_WIN=400 (25 ms), FEAT_HOP=160 (10 ms), N_BINS=10, PRE_EMPHASIS=0.97`.
Thứ tự xử lý: cắt bỏ im lặng hai đầu (`TRIM_REL_THRESHOLD=0.06, TRIM_MARGIN_FRAMES=6`) → chuẩn hoá đỉnh →
pre-emphasis (chỉ nhánh MFCC/delta, **không** áp cho RMS/ZCR) → cửa sổ Hann → FFT → bộ lọc Mel → log → DCT →
**trừ trung bình MFCC theo từng clip (CMN)** → gộp theo 10 bin thời gian. Thứ tự thứ nguyên vector in ở cuối file `voice_model.h`
sau khi xuất; firmware phải sắp **đúng thứ tự này**.

### 3.3 Model đã chọn và lý do

**Random Forest** (scikit-learn). So sánh với SVM RBF; Random Forest thắng:

- Chính xác hơn trên người lạ: **0.832** so với 0.772 (từng clip).
- `emlearn` chuyển cây quyết định sang mã C rất gọn; SVM RBF phải mang cả support vectors nên nặng cho ESP32-C3.

### 3.4 Hyperparameter (trong `step3_train.py`)

| Model | Tham số |
|---|---|
| Random Forest | `n_estimators=100, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42` |
| SVM RBF | `StandardScaler` + `SVC(C=10, gamma="scale", kernel="rbf", class_weight="balanced")` |

Hạt giống ngẫu nhiên: `RANDOM_SEED = 42` (trong `config.py`).

### 3.5 Cách chạy

Cài đặt (Windows):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt     # librosa, soundfile, audioread, numpy, scipy, scikit-learn, matplotlib, joblib, emlearn
pip install sounddevice              # chỉ cần cho record.py / live_demo.py
winget install ffmpeg                # để đọc .m4a
```

Pipeline (chạy trong `src/`, theo thứ tự):

```powershell
python step1_split.py              # cắt raw -> data/clips (có thể truyền tên nhãn: step1_split.py silence)
python step1c_validate.py          # (tuỳ chọn) kiểm tra clip quá ngắn / dài
python step1d_flag_noisy.py        # (tuỳ chọn) lọc clip nhiễu, sau đó nghe lại và --apply
python step2_dataset.py            # trích 294 đặc trưng -> models/dataset.npz
python step3_train.py              # train + đánh giá RF và SVM, lưu models/model.joblib
python step3c_threshold.py         # bảng ngưỡng tin cậy trên mọi người nói
python step3b_report.py <người>    # báo cáo riêng 1 người (train lại, bỏ người đó ra)
python step4_export.py             # xuất models/voice_model.h cho ESP32  (CHƯA chạy, xem mục 6)
```

Thử nhanh:

```powershell
python predict.py <file audio>                              # đoán nhãn của 1 file bất kỳ
python live_demo.py --threshold 0.40 --debug                # nghe qua micro máy tính
python live_demo.py --file <file.m4a> --debug               # chạy cùng logic trên 1 bản ghi
python record.py --name <tên không có dấu "_"> --labels noise silence --seconds 30   # thu thêm bằng mic mục tiêu
```

**Lưu ý bắt buộc:** sửa `config.py` hoặc `features.py` thì phải chạy lại `step2_dataset.py` rồi `step3_train.py`;
`dataset.npz` và `model.joblib` cũ có số chiều không còn khớp.

**Cách đánh giá (`step3_train.py`)**: leave-one-speaker-out. Lần lượt giữ 1 người nói ra ngoài, train trên các người còn lại,
test trên người đó. Bản ghi augment (nếu có) chỉ vào tập train. Sau đó train lại trên toàn bộ dữ liệu để lưu model.
`step3_train.py` còn in thêm điểm "gộp noise+silence" (vì thiết bị xử lý hai lớp này y hệt nhau) và tầm quan trọng của từng nhóm đặc trưng.

### 3.6 Kết quả hiện tại (train ngày 12/10/2026, Random Forest, 7 nhãn)

| Chỉ số | Giá trị |
|---|---|
| Accuracy từng clip | **0.832** |
| Accuracy gộp noise+silence (≈ mức hành động) | **0.895** |
| SVM RBF (để so sánh) | 0.772 (gộp: 0.829) |

Theo từng người nói (gộp noise+silence): bg 1.000, kin 0.961, dang 0.947, nhi 0.883, hanh 0.856, duc 0.834, laptop 0.834, ngan 0.829.

Theo lớp (precision / recall): tang 0.834 / 0.867, giam 0.900 / 0.844, bat 0.792 / 0.842, tat 0.835 / 0.837,
mode 0.832 / 0.755, noise 0.817 / 0.823, silence 0.848 / 0.841. Lớp yếu nhất: `mode` (recall 0.755).

**Ngưỡng tin cậy** (`step3c_threshold.py`, chỉ kích lệnh khi xác suất lớp thắng ≥ ngưỡng):

| Ngưỡng | Lệnh đúng | Lệnh nhầm sang lệnh khác | Bỏ sót | Báo động giả (noise/silence bị kích) |
|---|---|---|---|---|
| 0.00 | 83.2% | 15.9% | 0.8% | 1.3% |
| 0.35 | 78.2% | 9.0% | 12.8% | 0.9% |
| **0.40** | **72.6%** | **6.5%** | **20.9%** | **0.7%** |
| 0.50 | 56.9% | 2.5% | 40.6% | 0.3% |

Đề nghị dùng **0.40** cho demo; hạ xuống 0.35 nếu thấy bị bỏ sót nhiều. `live_demo.py` còn có `--margin`
(lớp thắng phải hơn á quân một khoảng) chưa thử, có thể giúp giảm lệnh nhầm.

Điểm yếu còn lại: `laptop` có tỉ lệ báo động giả cao (26% ở ngưỡng 0.30, 15% ở 0.40) trong khi người khác gần 0
(chỉ có ~59 clip noise/silence của giọng này, có thể chỉ do thiếu dữ liệu).

## 4. Các quyết định quan trọng

1. **Chấm điểm theo người nói, không theo clip ngẫu nhiên.** Clip cùng người rất giống nhau nên chia ngẫu nhiên sẽ báo điểm cao giả.
2. **Từ đồng nghĩa gộp ở tầng hành động (`ACTION_MAP`), không gộp trong model.** Thêm từ đồng nghĩa không cần train lại;
   firmware dùng chung bảng này.
3. **`noise` và `silence` là hai lớp tách riêng trong model.** Nhưng khi báo cáo thì gộp lại, vì thiết bị xử lý giống nhau.
   `silence` còn được dùng làm tạp âm nền cho augmentation; `noise` (có tiếng người) thì tuyệt đối không dùng vậy.
4. **Giới hạn 1500 clip mỗi nhãn, rút đều theo người nói**, để một lớp không lấn át và người ít clip không bị thiệt.
5. **Dùng ngưỡng tin cậy** thay vì lấy nhãn có xác suất cao nhất vô điều kiện: lệnh nhầm giảm từ 15.9% xuống 6.5% (ngưỡng 0.40).
6. **Chọn Random Forest** để xuất C gọn bằng `emlearn` (SVM nặng hơn cho ESP32-C3).
7. **Không thu thêm giọng đăng ký cho từng người.** Dựa vào MFCC + CMN (chuẩn hoá theo clip) để chạy được với người lạ.
8. **Không xoá clip chỉ vì model đoán sai.** Làm vậy làm điểm đẹp lên nhưng không cải thiện gì ngoài đời, và là chọn lọc kết quả
   trên tập test. Chỉ chuyển ra ngoài những clip *thực sự gán nhầm nhãn sau khi nghe lại*.
9. **Chỉ giữ lệnh tiếng Việt.** Xem mục 5.

## 5. Các hướng đã thử nhưng không dùng

| Hướng thử | Kết quả | Vì sao bỏ |
|---|---|---|
| Thêm pitch (F0 bằng `librosa.yin`) để bắt thanh điệu cho cặp tăng/tắt | f1 của `tat` y hệt (0.741) khi có hay không có pitch; accuracy tổng còn nhỉnh hơn khi bỏ (0.797 → 0.803) | Không có lợi ích đo được, lại là phần tốn công port sang C nhất |
| Augmentation đổi pitch / tốc độ | Đã thử, không đem lại lợi ích (xem đầu `step1b_augment.py`) | Chỉ giữ trộn tạp âm nền |
| Đặc trưng trung bình/độ lệch chuẩn toàn clip | Mất hình dạng của từ, "tang" và "tat" chồng lên nhau | Thay bằng chia 10 bin thời gian + CMN (số trong docstring `features.py` chạy trên các bộ dữ liệu khác nhau theo thời gian, **không so sánh trực tiếp được**) |
| **Thêm 4 lệnh tiếng Anh on/off/up/down** từ Google Speech Commands (~3000 clip/từ) | Điểm trên giọng Google cao (0.8 – 0.9) nhưng khi nói bằng mic thật thì "up" bị đoán thành "tắt" ~90%, "down" thành "giảm" | Model học "giọng + mic của nhóm = lớp tiếng Việt"; dữ liệu tiếng Anh chỉ có giọng Google. Người dùng thật cũng không nói tiếng Anh. Đã chuyển sang `data/archive_google_en/`, `config.py` còn dòng `LABELS` cũ ở dạng comment để thêm lại |
| Xoá các clip bị đoán sai trong tập test để tăng điểm | Chưa làm | Xem quyết định số 8 |
| SVM RBF | Thấp hơn (0.772), nặng hơn | Giữ để so sánh, không dùng |

Bài học rút ra: dữ liệu ngoài (khác mic, khác ngôn ngữ) không dùng lại được nếu không có cùng giọng và mic của người dùng cuối,
vì model sẽ học đường tắt "nguồn thu âm → nhãn". Trong tập hiện tại chỉ phần nền `bg_*` của Kaggle còn hữu ích.

## 6. Việc còn dang dở và bước tiếp theo

Theo thứ tự ưu tiên:

1. **Xuất model sang C và đo kích thước.** Chạy `python step4_export.py` (sinh `models/voice_model.h` bằng `emlearn`,
   đã kèm nhãn, bảng hành động và thứ tự đặc trưng). Tới thời điểm viết **chưa chạy**, nên chưa biết model có vừa
   flash và RAM của ESP32-C3 không. `model.joblib` nặng ~9 MB nhưng đó là kích thước file pickle,
   **không phải** kích thước mã C. Nếu quá nặng: giảm `n_estimators` (ví dụ 100 → 30 – 50) hoặc `max_depth`, train lại, so điểm.
   **[CẦN XÁC NHẬN]** dung lượng flash/RAM thực tế của board đang dùng.
2. **Viết lại phần trích đặc trưng bằng C trên ESP32**, đúng từng tham số trong `config.py` và đúng thứ tự vector 294 chiều:
   pre-emphasis → Hann → FFT 512 → Mel → log → DCT (13) → delta → CMN → trim im lặng → gộp 10 bin, thêm ZCR, RMS, độ dài phần có tiếng.
   **Kiểm chứng:** in vector đặc trưng của cùng 1 clip ở Python và trên ESP32, hai dãy số phải khớp tới ~2 chữ số thập phân
   trước khi tin vào kết quả dự đoán (xem README mục 6). Sai là model chạy được nhưng đoán bừa.
3. **Bộ phát hiện từ trên thiết bị.** Logic đã có bản Python trong `live_demo.py` để copy ý tưởng:
   đo tiếng nền phòng 1 giây đầu (`CALIBRATE_S`), giọng nói = to hơn nền `NOISE_MULTIPLE=3.0` lần (sàn `FLOOR=0.003`),
   kết thúc từ sau `SILENCE_MS=150`, giữ trước `PRE_ROLL_MS=120`, chống kích lặp `REFRACTORY_S=0.6`,
   và lệnh chỉ kích khi lớp thắng ≥ `--threshold` (đề nghị 0.40) và hơn á quân ≥ `--margin`.
4. **Thử bằng mic thật của ESP32** và thu thêm vài phút `noise` + `silence` bằng đúng mic đó
   (`record.py --name <tên> --labels noise silence`), rồi train lại. Mic khác sẽ làm lệch phân bố (xem mục 5).
5. **Phát mã IR** và nối `VOICE_ACTIONS[idx]` với mã IR của thiết bị thật. **[CẦN XÁC NHẬN]** ai làm, đã xong chưa.
6. Chuẩn bị demo 26/11: chọn ngưỡng cuối, thử nhiều người nói trong phòng ồn, ghi lại số liệu thật cho báo cáo.
7. (Nếu còn thời gian) giảm lệnh nhầm giữa các cặp ngắn như *bật/tắt*, *tăng/tắt*: thử `--margin`, thêm dữ liệu cho `giam` và `mode`
   (recall thấp nhất); xem `reports/confusion_random_forest_action.png` để biết cặp nào nhầm nhiều nhất.

## 7. Lỗi đã gặp và cách xử lý

| Vấn đề | Nguyên nhân | Cách xử lý |
|---|---|---|
| step3 báo có người nói tên `Bật3`, `Giảm3` | Clip của file `hanh_03.m4a` từng có tên gốc "Bật3"/"Giảm3" nên step2 coi là người nói riêng | Đổi 86 + 89 clip thành `hanh_03_<stt>.wav` (so giọng khớp Hạnh 84/86 và 89/89). Lưu ý: nên đổi tên raw và clip **trước** khi chạy step2 |
| Bộ Google có hàng nghìn "người nói" | Mỗi mã hash trong tên file `<hash>_nohash_<n>.wav` là 1 người, step3 sẽ chạy hàng nghìn lượt test | Đã gộp vào 8 nhóm giả `gg00..gg07` (`import_google_sc.py`, `crc32(hash) % 8`). Dữ liệu này nay đã archive |
| Thư mục `on/` có thư mục con `e` chứa bản gốc chưa đổi tên | Dán nhầm cả thư mục vào | `step2` chỉ đọc `*.wav` trực tiếp, không đọc thư mục con nên vô hại; đã chuyển cả cụm vào archive |
| Điểm "tụt" sau khi thêm dữ liệu Kaggle | Nhầm lẫn `noise` ↔ `silence` (không ảnh hưởng thiết bị) và noise bị đoán thành `down`/`on` | Báo cáo thêm điểm gộp noise+silence; bỏ các lớp tiếng Anh nên báo động giả của hanh / ngan về gần 0 |
| "Up" bị đoán thành "tắt" khi thử bằng mic thật | Lệch nguồn thu âm (mục 5) | Bỏ 4 từ tiếng Anh |
| Báo động giả cao với giọng `laptop` | Ít dữ liệu noise/silence của mic laptop (~59 clip) | Chưa xử lý; thu thêm bằng `record.py` nếu dùng mic laptop để demo |
| Icon `X` đỏ trên thư mục `clips` trong File Explorer | Google Drive đồng bộ lỗi sau khi đổi tên / di chuyển ~15.000 file; dữ liệu trên đĩa vẫn đủ 8139 clip, đúng tên | Mở biểu tượng Drive ở khay hệ thống để xem lỗi cụ thể, thử tạm dừng rồi tiếp tục đồng bộ; nếu còn kẹt thì đưa `archive_google_en/` ra khỏi thư mục đồng bộ. **Đừng xoá trực tiếp trên web Drive** vì xoá một phía sẽ đồng bộ sang phía còn lại |
| Số chiều không khớp / lỗi load sau khi sửa `config.py` hoặc `features.py` | `dataset.npz` và `model.joblib` cũ trích theo vector cũ | Chạy lại `step2_dataset.py` rồi `step3_train.py` |
| `step2` im lặng bỏ qua thư mục nhãn mới | Nhãn chưa có trong `LABELS` của `config.py` | Thêm vào `LABELS` (và `ACTION_MAP`) trước khi chạy step2 |
| Không đọc được `.m4a` | Thiếu **ffmpeg** trong PATH | `winget install ffmpeg` |
| Clip bị cắt dính 2 từ hoặc cắt cụt | Ngưỡng tách từ chung không hợp với tốc độ nói của từng người | Chạy `step1c_validate.py`, dùng `SPLIT_OVERRIDES` trong `config.py`; bảng chỉnh tham số ở README mục 4 |
| Clip là gió / tiếng "phù" bị cắt nhầm thành từ | Bộ tách từ dựa vào năng lượng | `step1d_flag_noisy.py` → nghe lại `data/clips_review/` → `--apply` |

## 8. Danh sách file chính trong `src/`

| File | Việc |
|---|---|
| `config.py` | Mọi tham số: audio, tách từ, đặc trưng, `LABELS`, `ACTION_MAP` |
| `audio_io.py`, `features.py` | Đọc audio, trích đặc trưng (dùng chung train và chạy thật) |
| `step1_split.py`, `step1b_augment.py`, `step1c_validate.py`, `step1d_flag_noisy.py` | Cắt clip, augment, kiểm tra, lọc nhiễu |
| `step2_dataset.py` | Trích đặc trưng -> `dataset.npz` |
| `step3_train.py`, `step3b_report.py`, `step3c_threshold.py` | Train + đánh giá, báo cáo từng người, bảng ngưỡng |
| `step4_export.py` | Xuất Random Forest sang `voice_model.h` bằng emlearn |
| `predict.py`, `live_demo.py`, `record.py` | Thử 1 file, thử qua micro, thu thêm dữ liệu |
| `import_google_sc.py` | Nhập Google Speech Commands (hiện không dùng cho lệnh tiếng Anh nữa) |
| `mfcc_demo.py`, `bucket_clips.py` | Script phụ (minh hoạ MFCC, gom nhóm clip); xem docstring ở đầu file |

## 9. Liên hệ

Câu hỏi về pipeline ML, dữ liệu, kết quả: Đang Trần. Phần firmware, IR và phần cứng: **[CẦN XÁC NHẬN]** người phụ trách.
