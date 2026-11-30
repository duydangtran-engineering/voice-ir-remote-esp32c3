"""Đổi tên clip Google (đã chép thẳng vào data/clips/<từ>/) sang quy ước nhóm người nói.

Từ:  004ae714_nohash_0.wav   ->  gg03_004ae714_0.wav
Lý do: pipeline coi phần trước dấu "_" đầu tiên là người nói. Để nguyên thì có
~1800 "người nói" và step3 chạy held-out-speaker ~1800 vòng. Gộp thành 8 nhóm
(gg00..gg07); cùng 1 mã hash luôn vào cùng 1 nhóm nên không rò rỉ train/test.

Dùng (từ src/):
    python bucket_clips.py --dry-run     # xem thử, không đổi gì
    python bucket_clips.py               # đổi tên thật
Chạy lại an toàn: file đã bắt đầu bằng "gg" được bỏ qua; không ghi đè file nào.
"""
import argparse
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLIPS_DIR

WORDS = ["on", "off", "up", "down"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for word in WORDS:
        folder = CLIPS_DIR / word
        if not folder.is_dir():
            print(f"[bỏ qua] không thấy {folder}")
            continue
        done = skipped = 0
        for wav in sorted(folder.glob("*.wav")):
            if wav.stem.startswith("gg"):
                skipped += 1
                continue
            parts = wav.stem.split("_")
            spk, idx = parts[0], parts[-1]
            b = zlib.crc32(spk.encode()) % args.buckets
            dst = folder / f"gg{b:02d}_{spk}_{idx}.wav"
            if dst.exists():
                print(f"  [trùng tên, bỏ qua] {wav.name}")
                continue
            if not args.dry_run:
                wav.rename(dst)
            done += 1
        tag = "sẽ đổi" if args.dry_run else "đã đổi"
        print(f"{word:5s}: {tag} {done}, đã đúng tên sẵn {skipped}")


if __name__ == "__main__":
    main()
