"""THỰC NGHIỆM PHÂN TÍCH CẢM XÚC TWEET CÓ EMOJI - chạy từ đầu đến cuối trong một tập tin.

Chạy:  python thuc_nghiem.py
Các bước: 1 Đọc dữ liệu -> 2 Xem nhãn, emoji -> 3 Tiền xử lý -> 4 Chia train/test
          -> 5 TF-IDF -> 6 SMOTE -> 7 Huấn luyện -> 8 Đánh giá -> 9 Dự đoán bình luận mới
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from preprocess import clean, has_emoji

TEN = ["Tiêu cực", "Trung lập", "Tích cực"]
CACH = "sent"  # cách xử lý emoji: remove (bỏ) | builtin (tên mô tả) | sent (từ cảm xúc)


def buoc(n, ten):
    print(f"\n{'=' * 70}\nBƯỚC {n}: {ten}\n{'=' * 70}")


# 1. Đọc dữ liệu -------------------------------------------------------------
buoc(1, "Đọc dữ liệu data/Tweets.csv")
df = pd.read_csv(Path(__file__).parent / "data" / "Tweets.csv")
print("Kích thước:", df.shape, "(dòng, cột)")
print("Hai cột dùng: text (nội dung tweet), airline_sentiment (nhãn)")
print(df[["text", "airline_sentiment"]].head(5).to_string())

# 2. Nhãn và emoji -----------------------------------------------------------
buoc(2, "Phân bố nhãn và số tweet có emoji")
print(df.airline_sentiment.value_counts().to_string())
y = df.airline_sentiment.map({"negative": 0, "neutral": 1, "positive": 2}).values
co_emoji = np.array([has_emoji(t) for t in df.text])
print(f"Tweet có emoji/emoticon: {co_emoji.sum()} ({co_emoji.mean() * 100:.1f}%)")

# 3. Tiền xử lý --------------------------------------------------------------
buoc(3, "Tiền xử lý: thay emoji bằng từ, chữ thường, bỏ @/URL, stop-words, lemmatization")
mau = "@united you lost my bag again :( 😡"
print("Trước:", mau)
print("Sau  :", clean(mau, CACH))
print("Đang xử lý 14.640 tweet (khoảng 20-40 giây)...")
txt = np.array([clean(t, CACH) for t in df.text], dtype=object)

# 4. Chia dữ liệu ------------------------------------------------------------
buoc(4, "Chia 80% huấn luyện - 20% kiểm thử (phân tầng theo nhãn)")
itr, ite = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
print("Huấn luyện:", len(itr), "| Kiểm thử:", len(ite))

# 5. TF-IDF ------------------------------------------------------------------
buoc(5, "TF-IDF: biến văn bản thành vector (tối đa 8000 từ, chỉ học trên tập huấn luyện)")
tfidf = TfidfVectorizer(max_features=8000)
Xtr = tfidf.fit_transform(txt[itr])
Xte = tfidf.transform(txt[ite])
print("Ma trận huấn luyện:", Xtr.shape, "| kiểm thử:", Xte.shape)

# 6. SMOTE -------------------------------------------------------------------
buoc(6, "SMOTE: cân bằng 3 lớp (chỉ trên tập huấn luyện)")
print("Trước SMOTE:", np.bincount(y[itr]))
Xs, ys = SMOTE(random_state=42).fit_resample(Xtr, y[itr])
print("Sau SMOTE  :", np.bincount(ys))

# 7. Huấn luyện --------------------------------------------------------------
buoc(7, "Huấn luyện 4 mô hình")
mo_hinh = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}
dudoan = {}
for ten, m in mo_hinh.items():
    m.fit(Xs, ys)
    dudoan[ten] = m.predict(Xte)
    print("đã huấn luyện:", ten)

# 8. Đánh giá ----------------------------------------------------------------
buoc(8, "Đánh giá trên tập kiểm thử")
print(f"{'Mô hình':22}{'Accuracy':>10}{'Macro-F1':>10}{'Acc (tweet có emoji)':>24}")
mask = co_emoji[ite]
for ten, p in dudoan.items():
    print(
        f"{ten:22}{accuracy_score(y[ite], p) * 100:9.1f}%{f1_score(y[ite], p, average='macro') * 100:9.1f}%"
        f"{accuracy_score(y[ite][mask], p[mask]) * 100:23.1f}%"
    )
p = dudoan["Logistic Regression"]
print("\nBáo cáo phân loại - Logistic Regression:")
print(classification_report(y[ite], p, target_names=TEN, digits=3))
print("Ma trận nhầm lẫn (hàng = thật, cột = dự đoán; thứ tự Tiêu cực, Trung lập, Tích cực):")
print(confusion_matrix(y[ite], p))

# 9. Dự đoán bình luận mới ---------------------------------------------------
buoc(9, "Dự đoán bình luận mới bằng Logistic Regression")
lr = mo_hinh["Logistic Regression"]
for s in [
    "I ❤️ flying @VirginAmerica. ☺️👍",
    "@united you lost my bag again :( 😡",
    "What time does gate B12 open? ✈️",
    "@united we landed 😊",
]:
    pr = lr.predict_proba(tfidf.transform([clean(s, CACH)]))[0]
    print(f"{s}\n  -> {TEN[pr.argmax()]} (xác suất {pr.max() * 100:.1f}%)")
