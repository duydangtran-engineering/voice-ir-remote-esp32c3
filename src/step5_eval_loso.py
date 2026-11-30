"""Bước 5: đánh giá "bỏ riêng từng người nói" (leave-one-speaker-out) - số liệu dùng trong báo cáo.

Mỗi lần giữ lại 1 người để kiểm tra, huấn luyện trên 4 người còn lại cộng với nhiễu nền
Speech Commands (người "bg", luôn nằm trong tập huấn luyện). So sánh Random Forest với SVM RBF,
rồi tính tỉ lệ đúng / nhầm lệnh / bỏ sót / báo nhầm theo từng ngưỡng tin cậy.

Chạy:  python step5_eval_loso.py            (đọc ../models/dataset.npz, tạo bởi step2_dataset.py)
       python step5_eval_loso.py <dataset.npz>
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import MODEL_DIR, RANDOM_SEED

# Gộp các tên file thu (nhiều micro/thiết bị) về đúng 1 người, để không rò rỉ giọng giữa train và test.
# Tiền tố trước dấu "_" của tên clip -> người nói thật.
PERSON = {
    "dang": "dang", "dangpc": "dang", "kin": "dang", "laptop": "dang",   # Đang
    "duc": "duc", "ducpc": "duc",                                        # Đức
    "hanh": "hanh", "hanhpc": "hanh",                                    # Hạnh
    "nhi": "nhi",                                                        # Nhi
    "ngan": "ngan", "thumic": "ngan",                                    # Ngân (người ngoài nhóm)
    "bg": "bg",                                                          # nhiễu nền Speech Commands v2
}
FOLDS = ["dang", "duc", "hanh", "nhi", "ngan"]
IGNORE = ["noise", "silence"]
COMMANDS = ["tang", "giam", "bat", "tat", "mode"]
LABELS = ["bat", "giam", "mode", "noise", "silence", "tang", "tat"]


def make_model(kind):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=2,
                                      class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
    return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", kernel="rbf",
                                                class_weight="balanced", random_state=RANDOM_SEED))


def merged(a):
    return np.array(["ignore" if v in IGNORE else v for v in a])


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else MODEL_DIR / "dataset.npz"
    d = np.load(path, allow_pickle=True)
    X, y, speakers = d["X"], d["y"], d["speakers"]
    person = np.array([PERSON[s] for s in speakers])
    print(f"{len(y)} clip; theo người:", {p: int((person == p).sum()) for p in sorted(set(person))})

    for kind in ("rf", "svm"):
        yt_all, yp_all, proba_all = [], [], []
        for g in FOLDS:
            te, tr = np.where(person == g)[0], np.where(person != g)[0]
            model = make_model(kind).fit(X[tr], y[tr])
            pred = model.predict(X[te])
            yt_all.append(y[te]); yp_all.append(pred)
            if kind == "rf":
                proba_all.append(model.predict_proba(X[te])); classes = model.classes_
            print(f"[{kind}] kiểm tra {g:5s} n={len(te):5d}  acc={accuracy_score(y[te], pred):.3f}"
                  f"  (gộp noise+silence: {accuracy_score(merged(y[te]), merged(pred)):.3f})", flush=True)
        yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
        print(f"[{kind}] TOÀN BỘ acc={accuracy_score(yt, yp):.4f}  gộp={accuracy_score(merged(yt), merged(yp)):.4f}  n={len(yt)}")
        if kind != "rf":
            continue
        print(classification_report(yt, yp, digits=3))
        print(LABELS); print(confusion_matrix(yt, yp, labels=LABELS))
        proba = np.concatenate(proba_all)
        top, conf = classes[proba.argmax(1)], proba.max(1)
        is_cmd = np.isin(yt, COMMANDS)
        for thr in (0, 0.35, 0.40, 0.50):
            fire = (conf >= thr) & np.isin(top, COMMANDS)
            ok = (fire & (top == yt))[is_cmd].mean()
            wrong = (fire & (top != yt))[is_cmd].mean()
            print(f"ngưỡng {thr:.2f}: đúng {100*ok:.1f}%  nhầm lệnh {100*wrong:.1f}%  "
                  f"bỏ sót {100*(1-ok-wrong):.1f}%  báo nhầm {100*fire[~is_cmd].mean():.1f}%")


if __name__ == "__main__":
    main()
