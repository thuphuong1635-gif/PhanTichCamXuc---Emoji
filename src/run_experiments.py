"""Chạy thực nghiệm: 6 cấu hình x 2 loại đặc trưng x 4 mô hình (Mục 5.3).
Dùng:  python src/run_experiments.py 42   |   python src/run_experiments.py 1 2 3
"""

from config import DATA_CSV, RESULTS, CACHE, LABELS
import sys, json, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
from imblearn.over_sampling import SMOTE
from preprocess import clean, has_emoji

LAB = {"negative": 0, "neutral": 1, "positive": 2}
df = pd.read_csv(DATA_CSV)
y = df.airline_sentiment.map(LAB).values
raw = df.text.values
emo = np.array([has_emoji(t) for t in raw])
print("tweets", len(df), "có emoji/emoticon", emo.sum(), flush=True)
import os, pickle

if os.path.exists(str(CACHE / "clean.pkl")):
    CL = pickle.load(open(str(CACHE / "clean.pkl"), "rb"))
else:
    CL = {v: [clean(t, v) for t in raw] for v in ("remove", "builtin", "sent")}
    pickle.dump(CL, open(str(CACHE / "clean.pkl"), "wb"))
CONFIGS = [
    ("I: bỏ emoji, không SMOTE", "remove", False),
    ("I+SMOTE: bỏ emoji, có SMOTE (đối chứng)", "remove", True),
    ("II: từ điển có sẵn + SMOTE", "builtin", True),
    ("III: EMOJI-SENT + SMOTE", "sent", True),
    ("II-: từ điển có sẵn, không SMOTE", "builtin", False),
    ("III-: EMOJI-SENT, không SMOTE", "sent", False),
]


def w2v_feats(train_txt, test_txt, seed):
    from gensim.models import Word2Vec  # chỉ cần khi dùng đặc trưng Word2Vec

    tr = [t.split() for t in train_txt]
    m = Word2Vec(tr, vector_size=300, window=5, min_count=1, sg=0, epochs=10, workers=1, seed=seed)

    def avg(txts):
        out = np.zeros((len(txts), 300), dtype=np.float32)
        for i, t in enumerate(txts):
            v = [m.wv[w] for w in t.split() if w in m.wv]
            if v:
                out[i] = np.mean(v, axis=0)
        return out

    return avg(train_txt), avg(test_txt)


def models(feat, seed):
    d = {
        "LR": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
        "RF": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
    }
    if feat == "tfidf":
        d = {"MNB": MultinomialNB(), **d}
    return d


def metrics(yt, yp, emo_t):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, labels=[0, 1, 2], zero_division=0)
    return dict(
        acc=accuracy_score(yt, yp),
        macro_f1=f1_score(yt, yp, average="macro"),
        P=p.tolist(),
        R=r.tolist(),
        F1=f.tolist(),
        acc_emoji=accuracy_score(yt[emo_t], yp[emo_t]),
        acc_noemoji=accuracy_score(yt[~emo_t], yp[~emo_t]),
    )


def run(seed):
    idx = np.arange(len(df))
    itr, ite = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
    res = []
    for cname, var, smote in CONFIGS:
        txt = np.array(CL[var], dtype=object)
        for feat in ("tfidf", "w2v"):
            if feat == "tfidf":
                v = TfidfVectorizer(max_features=8000)
                Xtr = v.fit_transform(txt[itr])
                Xte = v.transform(txt[ite])
            else:
                Xtr, Xte = w2v_feats(txt[itr], txt[ite], seed)
            ytr = y[itr]
            if smote:
                Xtr, ytr = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
            for mn, m in models(feat, seed).items():
                t0 = time.time()
                m.fit(Xtr, ytr)
                yp = m.predict(Xte)
                r = dict(
                    seed=seed,
                    config=cname,
                    feat=feat,
                    model=mn,
                    n_train=int(Xtr.shape[0]),
                    **metrics(y[ite], yp, emo[ite]),
                )
                res.append(r)
                print(
                    f"seed{seed} {cname[:12]:12s} {feat:5s} {mn:4s} acc={r['acc']:.4f} f1={r['macro_f1']:.4f} emo={r['acc_emoji']:.3f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )
    return res


def leaky(seed):
    """SMOTE trước khi chia tập (có rò rỉ) - mô phỏng nghi vấn về quy trình của bài [1]."""
    txt = np.array(CL["sent"], dtype=object)
    v = TfidfVectorizer(max_features=8000)
    X = v.fit_transform(txt)
    Xs, ys = SMOTE(random_state=seed).fit_resample(X, y)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, random_state=seed, stratify=ys)
    out = []
    for mn, m in models("tfidf", seed).items():
        m.fit(Xtr, ytr)
        yp = m.predict(Xte)
        out.append(
            dict(
                seed=seed,
                config="III-leaky: SMOTE trước khi chia",
                feat="tfidf",
                model=mn,
                n_test=int(Xte.shape[0]),
                acc=accuracy_score(yte, yp),
                macro_f1=f1_score(yte, yp, average="macro"),
            )
        )
        print("LEAKY", mn, out[-1]["acc"], flush=True)
    return out


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [42]
    allr = []
    for s in seeds:
        allr += run(s)
        allr += leaky(s)
        json.dump(
            allr,
            open(RESULTS / f'results_{"_".join(map(str,seeds))}.json', "w"),
            ensure_ascii=False,
            indent=1,
        )
