"""Tinh chỉnh BERT-base theo siêu tham số của bài [1] (CHƯA chạy trong môi trường làm tiểu luận vì không tải được trọng số).
Chạy trên Kaggle Notebook / Google Colab có GPU:  python src/bert_finetune.py --variant sent
Yêu cầu: pip install torch transformers scikit-learn emoji nltk pandas
"""

from config import DATA_CSV, MODELS
import argparse, re, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizerFast, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from preprocess import handle  # xử lý emoji: remove | builtin | sent

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="sent", choices=["remove", "builtin", "sent"])
ap.add_argument("--balance", type=int, default=1)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
MAXLEN, BS, EPOCHS, LR = 80, 16, 10, 3e-5  # siêu tham số theo bài [1]
torch.manual_seed(a.seed)
np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
df = pd.read_csv(DATA_CSV)
y = df.airline_sentiment.map({"negative": 0, "neutral": 1, "positive": 2}).values


def light(t):
    t = handle(t, a.variant)
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    return re.sub(r"\s+", " ", t.replace("#", " ")).strip()


X = np.array([light(t) for t in df.text], dtype=object)
Xtr, Xtmp, ytr, ytmp = train_test_split(
    X, y, test_size=0.2, random_state=a.seed, stratify=y
)  # 80:20
Xva, Xte, yva, yte = train_test_split(
    Xtmp, ytmp, test_size=0.5, random_state=a.seed, stratify=ytmp
)  # 10:10
if a.balance:  # cân bằng CHỈ trên tập huấn luyện (oversampling ngẫu nhiên)
    rng = np.random.default_rng(a.seed)
    m = max(np.bincount(ytr))
    idx = []
    for c in range(3):
        ic = np.where(ytr == c)[0]
        idx += list(ic) + list(rng.choice(ic, m - len(ic), replace=True))
    Xtr, ytr = Xtr[idx], ytr[idx]
tok = BertTokenizerFast.from_pretrained("bert-base-uncased")


def enc(xs, ys):
    e = tok(list(xs), max_length=MAXLEN, padding="max_length", truncation=True, return_tensors="pt")
    return TensorDataset(e["input_ids"], e["attention_mask"], torch.tensor(ys))


dtr, dva, dte = enc(Xtr, ytr), enc(Xva, yva), enc(Xte, yte)
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=3).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=LR)


def evaluate(ds):
    model.eval()
    P = []
    with torch.no_grad():
        for ids, mk, _ in DataLoader(ds, batch_size=64):
            P += model(ids.to(dev), attention_mask=mk.to(dev)).logits.argmax(-1).cpu().tolist()
    return np.array(P)


best = 0
for ep in range(EPOCHS):
    model.train()
    for ids, mk, lb in DataLoader(dtr, batch_size=BS, shuffle=True):
        opt.zero_grad()
        out = model(ids.to(dev), attention_mask=mk.to(dev), labels=lb.to(dev))
        out.loss.backward()
        opt.step()
    acc = accuracy_score(yva, evaluate(dva))
    print(f"epoch {ep+1} val_acc={acc:.4f}")
    if acc > best:
        best = acc
        torch.save(model.state_dict(), str(MODELS / f"bert_{a.variant}.pt"))
model.load_state_dict(torch.load(str(MODELS / f"bert_{a.variant}.pt")))
p = evaluate(dte)
print("TEST acc", accuracy_score(yte, p))
print(classification_report(yte, p, target_names=["negative", "neutral", "positive"], digits=4))
