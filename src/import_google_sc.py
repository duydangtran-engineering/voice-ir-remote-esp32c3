"""Nhập Google Speech Commands v2 vào data/clips/ theo quy ước của pipeline.

Dùng (chạy trong venv của project, từ thư mục src/):
    python import_google_sc.py "<thư mục speech_commands đã giải nén>"
    python import_google_sc.py "<thư mục>" --per-word 2000 --noise-words 1000

Làm gì:
  * on / off / up / down  ->  data/clips/<từ>/gg<nhóm>_<mã>_<số>.wav
  * _background_noise_    ->  cắt cửa sổ 1 giây (bước 0.5 giây)
                              -> data/clips/silence/ggbg_<tên file>_<số>.wav
  * (tuỳ chọn) --noise-words N: lấy N clip từ các từ còn lại (bed, bird, cat,
    no, go, stop...) làm mẫu "noise" = người nói từ KHÔNG phải lệnh.

Vì sao phải đổi tên: step2_dataset.py và step3_train.py coi phần tên file
TRƯỚC dấu "_" đầu tiên là "người nói", và step3 chạy held-out-speaker cho TỪNG
người nói. Bộ Google có hàng nghìn người nói (mỗi mã hash 1 người) nên nếu
giữ nguyên thì step3 phải train hàng nghìn lần. Ở đây gộp mã hash vào
--buckets nhóm giả (gg00, gg01, ...). Cùng 1 mã hash luôn rơi vào cùng 1 nhóm
nên không bị rò rỉ người nói giữa train và test.

Clip Google dài <= 1 giây: không cần pad trước, features.extract() tự pad_or_trim.
Không ghi đè file đã có, nên chạy lại nhiều lần vẫn an toàn.
"""
import argparse
import random
import shutil
import sys
import zlib
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from config import CLIPS_DIR, LABELS
except ImportError:                       # chạy ngoài project: dùng mặc định
    CLIPS_DIR = Path(__file__).resolve().parent.parent / "data" / "clips"
    LABELS = None

COMMAND_WORDS = ["on", "off", "up", "down"]
SEED = 42


def bucket_of(speaker_hash, n_buckets):
    return f"gg{zlib.crc32(speaker_hash.encode()) % n_buckets:02d}"


def parse(stem):
    """'0a2b400e_nohash_3' -> ('0a2b400e', '3')."""
    parts = stem.split("_")
    return parts[0], parts[-1]


def copy_new(src, dst):
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def import_commands(src_root, per_word, n_buckets, rng):
    for word in COMMAND_WORDS:
        folder = src_root / word
        if not folder.is_dir():
            print(f"  [bỏ qua] không thấy thư mục {folder}")
            continue
        wavs = sorted(folder.glob("*.wav"))
        rng.shuffle(wavs)
        if per_word:
            wavs = wavs[:per_word]
        added = 0
        for wav in wavs:
            spk, idx = parse(wav.stem)
            name = f"{bucket_of(spk, n_buckets)}_{spk}_{idx}.wav"
            added += copy_new(wav, CLIPS_DIR / word / name)
        print(f"  {word:5s}: +{added} clip (đã chọn {len(wavs)})")


def import_background(src_root):
    folder = src_root / "_background_noise_"
    if not folder.is_dir():
        print(f"  [bỏ qua] không thấy {folder}")
        return
    total = 0
    for wav in sorted(folder.glob("*.wav")):
        audio, sr = sf.read(wav, dtype="int16")
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype("int16")
        win, hop = sr, sr // 2
        added = 0
        for i, start in enumerate(range(0, len(audio) - win + 1, hop)):
            dst = CLIPS_DIR / "silence" / f"ggbg_{wav.stem}_{i:04d}.wav"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, audio[start:start + win], sr, subtype="PCM_16")
            added += 1
        total += added
        print(f"  {wav.name:24s}: +{added} clip 1 giây")
    print(f"  tổng silence thêm: {total}")


def import_other_words(src_root, n_total, n_buckets, rng):
    others = [d for d in sorted(src_root.iterdir())
              if d.is_dir() and not d.name.startswith("_")
              and d.name not in COMMAND_WORDS]
    if not others or n_total <= 0:
        return
    per_dir = -(-n_total // len(others))          # làm tròn lên
    added = 0
    for folder in others:
        wavs = sorted(folder.glob("*.wav"))
        rng.shuffle(wavs)
        for wav in wavs[:per_dir]:
            spk, idx = parse(wav.stem)
            name = f"{bucket_of(spk, n_buckets)}_{spk}_{folder.name}{idx}.wav"
            added += copy_new(wav, CLIPS_DIR / "noise" / name)
    print(f"  noise: +{added} clip từ {len(others)} từ khác "
          f"(~{per_dir} clip/từ)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path, help="thư mục speech_commands đã giải nén")
    ap.add_argument("--per-word", type=int, default=None,
                    help="giới hạn số clip mỗi từ lệnh (mặc định: lấy hết). "
                         "Lưu ý step2_dataset.MAX_PER_LABEL (1500) vẫn cắt tiếp.")
    ap.add_argument("--buckets", type=int, default=8,
                    help="số nhóm người nói giả (mặc định 8)")
    ap.add_argument("--noise-words", type=int, default=0,
                    help="số clip lấy từ các từ không phải lệnh làm lớp noise")
    args = ap.parse_args()

    if not args.src.is_dir():
        sys.exit(f"Không thấy thư mục: {args.src}")

    rng = random.Random(SEED)
    print(f"Ghi vào: {CLIPS_DIR}\n")
    print("[1] Từ lệnh")
    import_commands(args.src, args.per_word, args.buckets, rng)
    print("\n[2] Tạp âm nền -> silence")
    import_background(args.src)
    if args.noise_words:
        print("\n[3] Từ khác -> noise")
        import_other_words(args.src, args.noise_words, args.buckets, rng)

    if LABELS is not None:
        missing = [w for w in COMMAND_WORDS if w not in LABELS]
        if missing:
            print(f"\n!! config.LABELS chưa có {missing} -> step2_dataset.py sẽ "
                  f"BỎ QUA các thư mục này. Thêm vào LABELS (và ACTION_MAP) "
                  f"trong config.py rồi chạy lại step2, step3.")
    print("\nXong. Chạy tiếp: python step2_dataset.py && python step3_train.py")


if __name__ == "__main__":
    main()
