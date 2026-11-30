"""Minh hoạ từng bước tính MFCC - dùng cho báo cáo/thuyết trình Nhóm 3.

Script RIÊNG, độc lập hoàn toàn với pipeline chính: không file nào trong
project (step1_split.py, features.py, step2_dataset.py...) import file này,
và file này chỉ ĐỌC dữ liệu có sẵn (data/clips/), không ghi đè gì cả - an
toàn 100%, chỉnh sửa/xoá file này không ảnh hưởng gì tới hệ thống thật.

Vì sao KHÔNG dùng thẳng features.py: features.py gọi 1 dòng duy nhất
librosa.feature.mfcc(...) - hàm này làm gọn 5 bước (framing & windowing ->
FFT -> Mel filter bank -> logarithm -> DCT) bên trong, không lộ ra kết quả
từng bước. File này tính lại THỦ CÔNG từng bước, in ra số liệu + vẽ hình ở
mỗi bước, để phục vụ đúng yêu cầu đề bài "cách tính (công thức, code các
bước)". Cuối file có đối chiếu chéo với librosa.feature.mfcc() để chứng
minh kết quả tính tay khớp với hàm thư viện - không phải tự chế công thức.

Thông số dùng (N_FFT, khung, bước nhảy, hệ số pre-emphasis) lấy THẲNG từ
config.py của project chính - để chứng minh đây không phải số bịa cho demo,
mà là thông số đã thật sự tinh chỉnh và đang chạy trong hệ thống ESP32C3.
Riêng N_MELS (số bộ lọc Mel) demo chọn 26 cho dễ nhìn trên hình/slide -
project chính không tự chỉnh số này (dùng mặc định 128 của librosa).

Cách dùng:
    python mfcc_demo.py                    # chọn nhãn rồi chọn file qua menu
    python mfcc_demo.py --label tang       # liệt kê file trong nhãn "tang"
    python mfcc_demo.py --file ../data/clips/tang/duc_02_005.wav
    
Cần thêm 1 package (chỉ để in màu terminal, không ảnh hưởng gì khác):
    pip install colorama
"""
import argparse
import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")          # chỉ lưu file ảnh, không cần mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np
from scipy.fftpack import dct

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
except ImportError:
    sys.exit("Cần cài colorama để in màu terminal:\n    pip install colorama")

import audio_io
from config import (CLIPS_DIR, FEAT_HOP, FEAT_WIN, N_FFT, N_MFCC,
                    PRE_EMPHASIS, REPORT_DIR, SAMPLE_RATE)

# Số bộ lọc Mel - CHỈ riêng cho demo này (xem giải thích ở docstring trên)
N_MELS = 26


def header(title):
    print(f"\n{Fore.CYAN}{Style.BRIGHT}{'=' * 64}")
    print(title)
    print(f"{'=' * 64}{Style.RESET_ALL}")


def value(label, text):
    print(f"  {label}: {Fore.YELLOW}{text}{Style.RESET_ALL}")


def note(text):
    print(f"  {Fore.WHITE}{Style.DIM}-> {text}{Style.RESET_ALL}")


def pick_file(args):
    if args.file:
        path = Path(args.file)
        if not path.exists():
            sys.exit(f"Không tìm thấy file: {path}")
        return path

    label = args.label
    if not label:
        labels = sorted(p.name for p in CLIPS_DIR.iterdir() if p.is_dir())
        print(f"{Fore.GREEN}Chọn 1 nhãn:{Style.RESET_ALL}")
        for i, l in enumerate(labels):
            print(f"  [{i}] {l}")
        label = labels[int(input("Số thứ tự nhãn: "))]

    files = sorted((CLIPS_DIR / label).glob("*.wav"))
    if not files:
        sys.exit(f"Không tìm thấy file .wav nào trong {CLIPS_DIR / label}")

    show = files[:40]
    print(f"\n{Fore.GREEN}Chọn 1 file trong '{label}' ({len(files)} file):"
          f"{Style.RESET_ALL}")
    for i, f in enumerate(show):
        print(f"  [{i}] {f.name}")
    if len(files) > 40:
        print(f"  ... còn {len(files) - 40} file nữa - dùng --file để chọn "
              f"trực tiếp nếu cần file ngoài danh sách này")
    idx = int(input("Số thứ tự file: "))
    return show[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="đường dẫn file .wav cụ thể")
    ap.add_argument("--label", help="liệt kê file trong 1 nhãn, vd tang")
    args = ap.parse_args()

    path = pick_file(args)
    print(f"\n{Fore.GREEN}{Style.BRIGHT}Đang xử lý: {path}{Style.RESET_ALL}")

    # ---------- Bước 0: đọc audio ----------
    header("BƯỚC 0 - Đọc audio")
    y = audio_io.load(path, sr=SAMPLE_RATE)
    value("Sample rate", f"{SAMPLE_RATE} Hz")
    value("Số mẫu", f"{len(y)}  ({len(y) / SAMPLE_RATE:.3f} giây)")

    # ---------- Bước 1: Pre-emphasis ----------
    header(f"BƯỚC 1 - Pre-emphasis:  y'[n] = y[n] - a * y[n-1]   (a = {PRE_EMPHASIS})")
    y_pre = np.append(y[0], y[1:] - PRE_EMPHASIS * y[:-1])
    value("5 mẫu đầu TRƯỚC", np.round(y[:5], 4))
    value("5 mẫu đầu SAU", np.round(y_pre[:5], 4))
    note("Khuếch đại tần số cao - thường bị suy giảm tự nhiên do đặc tính "
         "bức xạ ở môi khi phát âm")

    # ---------- Bước 2: Framing & Windowing ----------
    header(f"BƯỚC 2 - Framing & Windowing:  "
           f"khung {FEAT_WIN} mẫu ({FEAT_WIN / SAMPLE_RATE * 1000:.0f}ms), "
           f"bước nhảy {FEAT_HOP} mẫu ({FEAT_HOP / SAMPLE_RATE * 1000:.0f}ms)")
    n_frames_est = 1 + max(0, len(y_pre) - FEAT_WIN) // FEAT_HOP
    value("Độ dài khung", f"{FEAT_WIN} mẫu")
    value("Bước nhảy", f"{FEAT_HOP} mẫu (chồng lấp "
                       f"{100 * (1 - FEAT_HOP / FEAT_WIN):.0f}%)")
    value("Số khung ước tính", f"~{n_frames_est}")
    note("Mỗi khung nhân với cửa sổ Hann trước khi FFT, để giảm rò rỉ phổ "
         "(spectral leakage) ở 2 biên khung")

    # ---------- Bước 3: FFT ----------
    header("BƯỚC 3 - FFT: chuyển mỗi khung từ miền thời gian sang miền tần số")
    stft = librosa.stft(y_pre, n_fft=N_FFT, hop_length=FEAT_HOP,
                        win_length=FEAT_WIN, window="hann")
    magnitude = np.abs(stft)
    power = magnitude ** 2
    value("Kích thước ma trận phổ", f"{power.shape}  (bin tần số x khung thời gian)")
    value("Số bin tần số", f"{N_FFT // 2 + 1}  (0 Hz -> {SAMPLE_RATE / 2:.0f} Hz)")
    note("Đây chính là spectrogram - cho biết mỗi khung thời gian gồm "
         "những tần số nào, mạnh yếu ra sao")

    # ---------- Bước 4: Mel filter bank + logarithm ----------
    header(f"BƯỚC 4 - Mel filter bank ({N_MELS} bộ lọc) + Logarithm")
    mel_basis = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS)
    mel_spec = mel_basis @ power
    log_mel_spec = librosa.power_to_db(mel_spec)
    value("Ma trận bộ lọc Mel", f"{mel_basis.shape}  (bộ lọc x bin tần số FFT)")
    value("Phổ Mel sau khi lọc", f"{mel_spec.shape}")
    note("Thang Mel nén các tần số cao lại gần nhau hơn - mô phỏng cách tai "
         "người phân biệt tần số thấp tốt hơn tần số cao. Logarithm mô "
         "phỏng cách tai người cảm nhận độ to theo thang log, không tuyến tính")

    # ---------- Bước 5: DCT ----------
    header(f"BƯỚC 5 - DCT: nén {N_MELS} bộ lọc Mel xuống còn {N_MFCC} hệ số MFCC")
    mfcc = dct(log_mel_spec, type=2, axis=0, norm="ortho")[:N_MFCC]
    value("Đặc trưng MFCC cuối cùng",
          f"{mfcc.shape}  ({N_MFCC} hệ số x {mfcc.shape[1]} khung thời gian)")
    note("DCT decorrelate các bộ lọc Mel (vốn chồng lấp nhau khá nhiều), "
         "nén phần lớn thông tin vào vài hệ số đầu tiên")

    # đối chiếu chéo với hàm chính thức của librosa - chứng minh công thức
    # tính tay ở trên là ĐÚNG, không phải tự chế
    mfcc_ref = librosa.feature.mfcc(y=y_pre, sr=SAMPLE_RATE, n_mfcc=N_MFCC,
                                    n_fft=N_FFT, hop_length=FEAT_HOP,
                                    win_length=FEAT_WIN, n_mels=N_MELS)
    diff = float(np.abs(mfcc - mfcc_ref).max())
    match = diff < 1e-3
    color = Fore.GREEN if match else Fore.RED
    print(f"\n  {color}{Style.BRIGHT}Đối chiếu với librosa.feature.mfcc(): "
          f"sai khác tối đa = {diff:.2e} -> "
          f"{'KHỚP, công thức tính tay đúng' if match else 'LỆCH, kiểm tra lại'}"
          f"{Style.RESET_ALL}")

    # ---------- Xuất toàn bộ vector MFCC ra file .txt ----------
    header("Xuất toàn bộ vector MFCC ra file .txt")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    txt_path = REPORT_DIR / f"mfcc_vectors_{path.stem}.txt"
    n_frames = mfcc.shape[1]
    frame_times = np.arange(n_frames) * FEAT_HOP / SAMPLE_RATE
    col_w = 12
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write(f"# MFCC vectors - file: {path.name}\n")
        fh.write(f"# Sample rate: {SAMPLE_RATE} Hz | N_MFCC: {N_MFCC} | "
                 f"khung: {FEAT_WIN} mẫu ({FEAT_WIN / SAMPLE_RATE * 1000:.0f}ms) | "
                 f"bước nhảy: {FEAT_HOP} mẫu ({FEAT_HOP / SAMPLE_RATE * 1000:.0f}ms)\n")
        fh.write(f"# Tổng số khung (frames): {n_frames}\n")
        fh.write(f"# Mỗi dòng = 1 khung 25ms. Cột c0..c{N_MFCC - 1} = 13 hệ số "
                 f"MFCC (chưa qua CMN), làm tròn 4 chữ số thập phân.\n")
        fh.write("#\n")
        col_headers = "".join(f"{'c' + str(i):>{col_w}}" for i in range(N_MFCC))
        fh.write(f"{'frame':<7}{'time(s)':<10}{col_headers}\n")
        for i in range(n_frames):
            row_vals = "".join(f"{v:>{col_w}.4f}" for v in mfcc[:, i])
            fh.write(f"{i:<7}{frame_times[i]:<10.4f}{row_vals}\n")
    value("Đã lưu file", str(txt_path))
    value("Số dòng (frames)", str(n_frames))
    note("Mỗi dòng là 1 vector MFCC đầy đủ (13 số) của đúng 1 khung 25ms - mở "
         "file này bằng Notepad hoặc Excel để xem từng con số thật, thay vì "
         "chỉ thấy hình dạng tổng quát qua ảnh heatmap")

    # ---------- Vẽ 4 hình minh hoạ pipeline ----------
    header("Xuất hình minh hoạ pipeline")
    fig, axes = plt.subplots(4, 1, figsize=(9, 11))

    t = np.arange(len(y)) / SAMPLE_RATE
    axes[0].plot(t, y, linewidth=0.6, color="#1f5fb4")
    axes[0].set_title("1. Dạng sóng âm thanh (waveform) - biên độ theo thời gian")
    axes[0].set_xlabel("Thời gian (giây)")
    axes[0].set_ylabel("Biên độ")

    img1 = librosa.display.specshow(
        librosa.amplitude_to_db(magnitude, ref=np.max), sr=SAMPLE_RATE,
        hop_length=FEAT_HOP, x_axis="time", y_axis="linear", ax=axes[1],
        cmap="Blues")
    axes[1].set_title('2. Phổ tần số theo thời gian (spectrogram, sau bước '
                      'FFT) - "âm thanh này gồm những tần số nào"')
    fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    img2 = librosa.display.specshow(
        log_mel_spec, sr=SAMPLE_RATE, hop_length=FEAT_HOP, x_axis="time",
        y_axis="linear", ax=axes[2], cmap="Blues")
    axes[2].set_title("3. Phổ Mel (sau bước Mel filter bank + logarithm) - "
                      "mô phỏng cách tai người cảm nhận tần số")
    axes[2].set_ylabel("Chỉ số bộ lọc Mel")
    fig.colorbar(img2, ax=axes[2], format="%+2.0f dB")

    img3 = librosa.display.specshow(
        mfcc, sr=SAMPLE_RATE, hop_length=FEAT_HOP, x_axis="time", ax=axes[3],
        cmap="Blues")
    axes[3].set_title("4. Đặc trưng MFCC cuối cùng (sau bước DCT) - dùng để "
                      "đưa vào bộ nhận dạng")
    axes[3].set_ylabel("Hệ số MFCC thứ #")
    fig.colorbar(img3, ax=axes[3])

    fig.suptitle(f"Pipeline tính MFCC - file: {path.name}", fontsize=13)
    fig.tight_layout()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / f"mfcc_pipeline_{path.stem}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Đã lưu hình: {Fore.GREEN}{Style.BRIGHT}{out_path}{Style.RESET_ALL}")
    print(f"\n{Fore.CYAN}Xong. Mở file ảnh trên để chèn vào slide/báo cáo.{Style.RESET_ALL}")


if __name__ == "__main__":
    main()