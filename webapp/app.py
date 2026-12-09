"""Ứng dụng web thực nghiệm (Flask): phân tích cảm xúc đánh giá có chứa emoji.

Chạy:
    python src/train_models.py      # một lần, tạo models/models.joblib
    python webapp/app.py            # mở http://127.0.0.1:5000

API:
    GET  /                 giao diện web
    POST /api/predict      {"text": "...", "model": "LR|MNB|SVM|RF", "variant": "remove|builtin|sent"}
    GET  /api/metrics      độ chính xác của 12 mô hình trên tập kiểm thử (seed 42)
"""

import sys
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import clean, handle  # noqa: E402

app = Flask(__name__)
app.json.ensure_ascii = False

MODEL_FILE = ROOT / "models" / "models.joblib"
if not MODEL_FILE.exists():
    raise SystemExit("Chưa có models/models.joblib - hãy chạy: python src/train_models.py")
B = joblib.load(MODEL_FILE)

LABELS = ["Tiêu cực", "Trung lập", "Tích cực"]
MODEL_NAMES = {
    "LR": "Logistic Regression",
    "MNB": "Multinomial Naïve Bayes",
    "SVM": "SVM tuyến tính",
    "RF": "Random Forest",
}
VARIANT_NAMES = {
    "remove": "I. Bỏ emoji",
    "builtin": "II. Tên mô tả có sẵn",
    "sent": "III. Từ cảm xúc",
}
SAMPLES = [
    "I ❤️ flying @VirginAmerica. ☺️👍",
    "@united you lost my bag again :( 😡",
    "@united we landed 😊",
    "What time does gate B12 open? ✈️",
]


def probabilities(model, X):
    """Xác suất 3 lớp; SVM không có xác suất nên dùng softmax của khoảng cách tới siêu phẳng."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[0], True
    d = model.decision_function(X)[0]
    e = np.exp(d - d.max())
    return e / e.sum(), False


def top_words(model, vec, X, k, n=5):
    """Các từ đóng góp nhiều nhất cho lớp dự đoán (chỉ với mô hình tuyến tính/Bayes)."""
    if not hasattr(model, "coef_") and not hasattr(model, "feature_log_prob_"):
        return []
    w = (
        model.coef_[k]
        if hasattr(model, "coef_")
        else model.feature_log_prob_[k] - model.feature_log_prob_.mean(0)
    )
    idx = X.nonzero()[1]
    names = vec.get_feature_names_out()
    contrib = sorted(((float(w[i] * X[0, i]), names[i]) for i in idx), reverse=True)
    return [{"word": t, "score": round(s, 3)} for s, t in contrib[:n] if s > 0]


def run(var, mk, text):
    cleaned = clean(text, var)
    vec = B["vec"][var]
    X = vec.transform([cleaned])
    model = B["models"][(var, mk)]
    p, is_proba = probabilities(model, X)
    k = int(p.argmax())
    return cleaned, p, is_proba, k, X, vec, model


@app.route("/")
def index():
    return render_template(
        "index.html", samples=SAMPLES, models=MODEL_NAMES, variants=VARIANT_NAMES
    )


@app.post("/api/predict")
def predict():
    d = request.get_json(force=True)
    text = (d.get("text") or "").strip()
    mk, var = d.get("model", "LR"), d.get("variant", "sent")
    if not text:
        return jsonify(error="Hãy nhập một bình luận."), 400
    if mk not in MODEL_NAMES or var not in VARIANT_NAMES:
        return jsonify(error="Mô hình hoặc cách xử lý emoji không hợp lệ."), 400
    cleaned, p, is_proba, k, X, vec, model = run(var, mk, text)
    mt = B["metrics"][(var, mk)]
    compare = []
    for v in VARIANT_NAMES:
        _, pv, _, kv, _, _, _ = run(v, mk, text)
        compare.append(
            {
                "variant": VARIANT_NAMES[v],
                "label": LABELS[kv],
                "k": kv,
                "probs": [round(float(x) * 100, 1) for x in pv],
            }
        )
    return jsonify(
        label=LABELS[k],
        k=k,
        text=text,
        model=MODEL_NAMES[mk],
        variant=VARIANT_NAMES[var],
        emoji_text=handle(text, var).strip(),
        cleaned=cleaned,
        tokens=cleaned.split(),
        probs=[round(float(x) * 100, 1) for x in p],
        is_proba=is_proba,
        confidence=round(float(p[k]) * 100, 1),
        top_words=top_words(model, vec, X, k),
        accuracy=round(mt["acc"] * 100, 1),
        macro_f1=round(mt["f1"] * 100, 1),
        acc_emoji=round(mt["acc_emoji"] * 100, 1),
        compare=compare,
    )


@app.get("/api/metrics")
def metrics():
    rows = []
    for (var, mk), m in B["metrics"].items():
        rows.append(
            {
                "model": MODEL_NAMES[mk],
                "mk": mk,
                "variant": VARIANT_NAMES[var],
                "var": var,
                "acc": round(m["acc"] * 100, 1),
                "acc_raw": m["acc"],
                "f1": round(m["f1"] * 100, 1),
                "acc_emoji": round(m["acc_emoji"] * 100, 1),
                "cm": m["cm"],
            }
        )
    return jsonify(rows)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
