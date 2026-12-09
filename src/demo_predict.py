from config import DATA_CSV, CACHE
import numpy as np, pandas as pd, pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from preprocess import clean

df = pd.read_csv(DATA_CSV)
y = df.airline_sentiment.map({"negative": 0, "neutral": 1, "positive": 2}).values
CL = pickle.load(open(CACHE / "clean.pkl", "rb"))["sent"]
txt = np.array(CL, dtype=object)
itr, ite = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
v = TfidfVectorizer(max_features=8000)
X = v.fit_transform(txt[itr])
Xs, ys = SMOTE(random_state=42).fit_resample(X, y[itr])
m = LogisticRegression(max_iter=1000).fit(Xs, ys)
names = ["Negative", "Neutral", "Positive"]
tests = [
    "I ❤️ flying @VirginAmerica. ☺️👍",
    "@united you lost my bag again :( 😡",
    "Thanks for the quick help with my rebooking 🙏",
    "@AmericanAir flight delayed 3 hours, no update 😒",
    "What time does gate B12 open? ✈️",
    "Best crew ever :) 😍 #southwest",
    "Worst airline ever, never again 👎",
]
for s in tests:
    c = clean(s, "sent")
    p = m.predict_proba(v.transform([c]))[0]
    print(
        f"Input : {s}\nXử lý : {c}\nDự đoán: {names[p.argmax()]}  (P = neg {p[0]:.2f} | neu {p[1]:.2f} | pos {p[2]:.2f})\n"
    )
