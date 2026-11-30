"""Chọn --threshold cho live_demo.py bằng số liệu của MỌI người nói.

    python step3c_threshold.py

Chạy held-out-speaker (như step3_train.py, chỉ với random_forest) để lấy xác
suất dự đoán của từng clip khi người nói đó vắng mặt lúc train, rồi với mỗi
ngưỡng đo 3 thứ:
  * lệnh đúng   : model kích đúng hành động
  * lệnh sai    : model kích nhầm sang hành động khác (nguy hiểm: bật thành tắt)
  * bỏ sót      : model không kích gì
  * báo động giả: clip noise/silence mà model lại kích 1 lệnh

Chọn ngưỡng ở chỗ báo động giả đã đủ thấp mà lệnh đúng chưa tụt nhiều. Số này
đo trên MỌI clip noise nên khắt khe hơn thực tế: live_demo.py còn có cổng
năng lượng/độ dài lọc bớt tiếng không giống 1 từ trước khi tới model.
"""
import numpy as np
from sklearn.base import clone

from config import ACTION_MAP, MODEL_DIR
from step3_train import MODELS, speaker_folds

THRESHOLDS = [0.0, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]


def main():
    d = np.load(MODEL_DIR / "dataset.npz", allow_pickle=True)
    X, y = d["X"], d["y"].astype(str)
    speakers = d["speakers"].astype(str)
    is_aug = d["is_aug"] if "is_aug" in d else np.zeros(len(y), bool)

    classes = sorted(set(y))
    proba = np.zeros((len(y), len(classes)))
    tested = np.zeros(len(y), bool)
    for name, train, test in speaker_folds(speakers, is_aug):
        model = clone(MODELS["random_forest"]).fit(X[train], y[train])
        proba[test] = model.predict_proba(X[test])
        tested[test] = True
        print(f"  xong {name}", flush=True)

    classes = np.array(classes)
    y, speakers, proba = y[tested], speakers[tested], proba[tested]
    best = classes[proba.argmax(1)]
    top = proba.max(1)
    act_true = np.array([ACTION_MAP.get(v, "IGNORE") for v in y])
    act_best = np.array([ACTION_MAP.get(v, "IGNORE") for v in best])
    ignore = act_true == "IGNORE"
    command = ~ignore

    print("\nngưỡng | lệnh đúng   sai   bỏ sót | báo động giả (noise/silence)")
    for t in THRESHOLDS:
        fired = (act_best != "IGNORE") & (top >= t)
        n = command.sum()
        ok = (fired & command & (act_best == act_true)).sum()
        bad = (fired & command & (act_best != act_true)).sum()
        print(f" {t:.2f}  | {100 * ok / n:6.1f}% {100 * bad / n:5.1f}% "
              f"{100 * (n - ok - bad) / n:6.1f}% | "
              f"{100 * (fired & ignore).sum() / ignore.sum():5.1f}%")

    print("\nBáo động giả theo từng người nói ở vài ngưỡng "
          "(người nào cao bất thường thì nghe lại clip noise của họ):")
    for t in (0.30, 0.40):
        fired = (act_best != "IGNORE") & (top >= t)
        row = []
        for s in sorted(set(speakers)):
            m = ignore & (speakers == s)
            if m.sum():
                row.append(f"{s}={100 * (fired & m).sum() / m.sum():.1f}%")
        print(f"  ngưỡng {t:.2f}: " + "  ".join(row))


if __name__ == "__main__":
    main()
