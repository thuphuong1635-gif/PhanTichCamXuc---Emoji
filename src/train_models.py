"""Huấn luyện và lưu mô hình cho ứng dụng web (chạy một lần: python src/train_models.py).
Cấu hình: chia 80:20 (seed 42), TF-IDF 8000 đặc trưng, SMOTE chỉ trên tập huấn luyện.
Với mỗi cách xử lý emoji (remove / builtin / sent) huấn luyện 4 mô hình: MNB, LR, SVM, RF."""

from config import DATA_CSV, MODELS, CACHE
import numpy as np, pandas as pd, joblib, time, os, pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from imblearn.over_sampling import SMOTE
from preprocess import clean, has_emoji

SEED = 42
df = pd.read_csv(DATA_CSV)
y = df.airline_sentiment.map({"negative": 0, "neutral": 1, "positive": 2}).values
itr, ite = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=y)
emo = np.array([has_emoji(t) for t in df.text.values])
bundle = {"vec": {}, "models": {}, "metrics": {}}
pk = CACHE / "clean.pkl"
CL = (
    pickle.load(open(pk, "rb"))
    if os.path.exists(pk)
    else {v: [clean(t, v) for t in df.text.values] for v in ("remove", "builtin", "sent")}
)
pickle.dump(CL, open(pk, "wb"))
for var in ("remove", "builtin", "sent"):
    txt = np.array(CL[var], dtype=object)
    v = TfidfVectorizer(max_features=8000)
    Xtr = v.fit_transform(txt[itr])
    Xte = v.transform(txt[ite])
    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, y[itr])
    bundle["vec"][var] = v
    for name, m in {
        "MNB": MultinomialNB(),
        "LR": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
        "RF": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    }.items():
        t0 = time.time()
        m.fit(Xs, ys)
        p = m.predict(Xte)
        bundle["models"][(var, name)] = m
        bundle["metrics"][(var, name)] = dict(
            acc=accuracy_score(y[ite], p),
            f1=f1_score(y[ite], p, average="macro"),
            acc_emoji=accuracy_score(y[ite][emo[ite]], p[emo[ite]]),
            cm=confusion_matrix(y[ite], p).tolist(),
            f1_class=precision_recall_fscore_support(y[ite], p, labels=[0, 1, 2])[2].tolist(),
        )
        print(var, name, bundle["metrics"][(var, name)], f"{time.time()-t0:.0f}s", flush=True)
joblib.dump(bundle, MODELS / "models.joblib", compress=3)
print("đã lưu", MODELS / "models.joblib")
