"""Hình minh họa kỹ thuật và mô hình (Mục 3, 4). Các hình NB, LR, SVM, RF dùng mô hình/dữ liệu thật."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, joblib, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from sklearn.decomposition import TruncatedSVD
from sklearn.svm import LinearSVC
from sklearn.tree import plot_tree
from config import FIGURES, CACHE, DATA_CSV
import pickle

plt.rcParams["font.family"] = "DejaVu Sans"
C = dict(
    blue=("#dbe8fb", "#4a7fd0"),
    green=("#d9efdc", "#4c9a5b"),
    red=("#f9d9d6", "#c8574d"),
    orange=("#fde5c8", "#e08a2e"),
    purple=("#e6dcf2", "#7e57b3"),
    grey=("#eceff3", "#7b8794"),
    yellow=("#fff4c9", "#c9a227"),
    white=("#ffffff", "#444444"),
)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, col="blue", fs=9, bold=False, r=1.5):
    fc, ec = C[col]
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=1.3
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color="#1c2733",
        linespacing=1.3,
    )


def arrow(ax, p, q, col="#444", lw=1.3, rad=0.0, style="-|>"):
    ax.annotate(
        "",
        xy=q,
        xytext=p,
        arrowprops=dict(
            arrowstyle=style,
            color=col,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- 1. TF-IDF
fig, ax = canvas(9, 3.7)
ax.text(45, 35, "Kỹ thuật TF-IDF", ha="center", fontsize=11, fontweight="bold", color="#1f3864")
box(ax, 2, 20, 19, 9, "Tập N văn bản\n(tweet đã làm sạch)", "grey")
box(ax, 2, 4, 19, 9, 'Một văn bản d\n"lost bag sad angry"', "blue")
box(ax, 29, 20, 19, 9, "Đếm df(t):\nsố văn bản chứa t", "purple")
box(ax, 29, 4, 19, 9, "Đếm số lần t\nxuất hiện trong d", "purple")
box(ax, 56, 20, 15, 9, "IDF(t) =\nlog(N / (1 + df))", "orange", 8)
box(ax, 56, 4, 15, 9, "TF(t, d) =\nsố lần t / |d|", "orange", 8)
ax.add_patch(Circle((77, 16.5), 3, fc=C["yellow"][0], ec=C["yellow"][1], lw=1.3))
ax.text(77, 16.5, "×", ha="center", va="center", fontsize=15)
arrow(ax, (21, 24.5), (29, 24.5))
arrow(ax, (21, 8.5), (29, 8.5))
arrow(ax, (48, 24.5), (56, 24.5))
arrow(ax, (48, 8.5), (56, 8.5))
arrow(ax, (71, 24.5), (76, 19))
arrow(ax, (71, 8.5), (76, 14))
box(ax, 81.5, 9, 7.5, 15, "Vector\nTF-IDF\n(8.000\nchiều)", "green", 7.8)
arrow(ax, (80, 16.5), (81.5, 16.5))
save(fig, "fig_tfidf.png")

# ---------------------------------------------------------------- 2. Transformer
fig, ax = canvas(9, 10.8)


def stack(cx, labels, y0, dec=False):
    return None


# encoder (trái)
ex, dx = 22, 58
box(ax, ex - 11, 3, 22, 5, "Inputs", "white", 9)
box(ax, ex - 11, 12, 22, 6, "Input\nEmbedding", "red", 8.5)
ax.add_patch(Circle((ex, 24), 2.2, fc="white", ec="#333", lw=1.2))
ax.text(ex, 24, "+", ha="center", va="center", fontsize=13)
ax.text(ex - 14, 24, "Positional\nencoding", ha="right", va="center", fontsize=8)
ax.add_patch(
    FancyBboxPatch(
        (ex - 14, 28),
        28,
        47,
        boxstyle="round,pad=0,rounding_size=3",
        fc="#f4f4f4",
        ec="#888",
        lw=1.2,
    )
)
box(ax, ex - 11, 31, 22, 8, "Multi-Head\nAttention", "orange", 8.5)
box(ax, ex - 11, 42, 22, 5, "Add & Norm", "yellow", 8.5)
box(ax, ex - 11, 51, 22, 8, "Feed\nForward", "blue", 8.5)
box(ax, ex - 11, 62, 22, 5, "Add & Norm", "yellow", 8.5)
ax.text(ex - 19, 52, "N×", fontsize=11, fontweight="bold", color="#555")
for a, b in [
    ((ex, 8), (ex, 12)),
    ((ex, 18), (ex, 21.8)),
    ((ex, 26.2), (ex, 31)),
    ((ex, 39), (ex, 42)),
    ((ex, 47), (ex, 51)),
    ((ex, 59), (ex, 62)),
]:
    arrow(ax, a, b)
ax.text(ex - 6, 79, "Encoder", ha="center", fontsize=10, fontweight="bold", color="#1f3864")
# decoder (phải)
box(ax, dx - 11, 3, 22, 5, "Outputs\n(shifted right)", "white", 8)
box(ax, dx - 11, 12, 22, 6, "Output\nEmbedding", "red", 8.5)
ax.add_patch(Circle((dx, 24), 2.2, fc="white", ec="#333", lw=1.2))
ax.text(dx, 24, "+", ha="center", va="center", fontsize=13)
ax.text(dx + 14, 24, "Positional\nencoding", ha="left", va="center", fontsize=8)
ax.add_patch(
    FancyBboxPatch(
        (dx - 14, 28),
        28,
        62,
        boxstyle="round,pad=0,rounding_size=3",
        fc="#f4f4f4",
        ec="#888",
        lw=1.2,
    )
)
box(ax, dx - 11, 31, 22, 8, "Masked Multi-Head\nAttention", "orange", 8)
box(ax, dx - 11, 42, 22, 5, "Add & Norm", "yellow", 8.5)
box(ax, dx - 11, 51, 22, 8, "Multi-Head\nAttention", "orange", 8.5)
box(ax, dx - 11, 62, 22, 5, "Add & Norm", "yellow", 8.5)
box(ax, dx - 11, 71, 22, 8, "Feed\nForward", "blue", 8.5)
box(ax, dx - 11, 82, 22, 5, "Add & Norm", "yellow", 8.5)
ax.text(dx + 15.5, 60, "N×", fontsize=11, fontweight="bold", color="#555")
for a, b in [
    ((dx, 8), (dx, 12)),
    ((dx, 18), (dx, 21.8)),
    ((dx, 26.2), (dx, 31)),
    ((dx, 39), (dx, 42)),
    ((dx, 47), (dx, 51)),
    ((dx, 59), (dx, 62)),
    ((dx, 67), (dx, 71)),
    ((dx, 79), (dx, 82)),
]:
    arrow(ax, a, b)
box(ax, dx - 11, 91, 22, 3.5, "Linear", "blue", 8)
box(ax, dx - 11, 96, 22, 3.5, "Softmax", "green", 8)
arrow(ax, (dx, 87), (dx, 91))
arrow(ax, (dx, 94.5), (dx, 96))
arrow(ax, (dx, 99.5), (dx, 101.5))
ax.text(dx, 103.5, "Output probabilities", ha="center", fontsize=8.5)
ax.text(dx, 105 + 0.5, "", fontsize=2)
# encoder -> decoder cross attention
ax.plot([ex, ex], [75, 81], color="#333", lw=1.2)
ax.plot([ex, ex + 17], [81, 81], color="#333", lw=1.2)
ax.plot([ex + 17, ex + 17], [81, 55], color="#333", lw=1.2)
ax.plot([ex + 17, dx - 11], [55, 55], color="#333", lw=1.2)
ax.annotate(
    "",
    xy=(dx - 11, 55),
    xytext=(dx - 14, 55),
    arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2),
)
arrow(ax, (ex, 67), (ex, 75), col="#444")
save(fig, "fig_transformer.png")

# ---------------------------------------------------------------- 3. Word2Vec
fig, ax = canvas(8, 3.6)
for off, (name, ctx_left) in zip(
    (0, 41), (("CBOW: ngữ cảnh → từ đích", True), ("Skip-gram: từ đích → ngữ cảnh", False))
):
    ax.text(off + 18.5, 33.5, name, ha="center", fontsize=9.5, fontweight="bold", color="#1f3864")
    ws = ["w(t−2)", "w(t−1)", "w(t+1)", "w(t+2)"]
    ys = [26, 19, 12, 5]
    cx = 2 + off if ctx_left else 24 + off
    tx = 25 + off if ctx_left else 2 + off
    for w, y in zip(ws, ys):
        box(ax, cx, y, 12, 5, w, "blue", 8.5)
    box(ax, tx, 15, 12, 6, "w(t)", "red", 9, bold=True)
    mid = 15 + off if False else None
    box(
        ax,
        15.5 + off,
        14,
        6,
        8,
        "Σ" if ctx_left else "tầng ẩn\n(300 chiều)",
        "orange",
        8 if not ctx_left else 12,
    )
    for y in ys:
        if ctx_left:
            arrow(ax, (cx + 12, y + 2.5), (15.5 + off, 18))
        else:
            arrow(ax, (21.5 + off, 18), (cx, y + 2.5))
    if ctx_left:
        arrow(ax, (21.5 + off, 18), (tx, 18))
    else:
        arrow(ax, (tx + 12, 18), (15.5 + off, 18))
save(fig, "fig_word2vec.png")

# ---------------------------------------------------------------- 4. SMOTE
rng = np.random.default_rng(7)
maj = rng.normal([0, 0], 1.0, (60, 2))
mino = rng.normal([2.4, 1.6], 0.55, (8, 2))
from sklearn.neighbors import NearestNeighbors

nn = NearestNeighbors(n_neighbors=3).fit(mino)
_, idx = nn.kneighbors(mino)
syn = []
for i in range(len(mino)):
    for _ in range(2):
        j = idx[i, rng.integers(1, 3)]
        syn.append(mino[i] + rng.random() * (mino[j] - mino[i]))
syn = np.array(syn)
fig, axs = plt.subplots(1, 2, figsize=(8, 3.5))
for a in axs:
    a.scatter(*maj.T, s=22, c="#9aa5b1", label="Lớp đa số")
    a.set_xticks([])
    a.set_yticks([])
axs[0].scatter(*mino.T, s=40, c="#2f6fdb", label="Lớp thiểu số")
axs[0].set_title("Trước SMOTE: mất cân bằng", fontsize=9.5)
axs[1].scatter(*mino.T, s=40, c="#2f6fdb")
axs[1].scatter(*syn.T, s=36, c="#e0502e", marker="x", label="Mẫu tổng hợp")
for i in range(len(mino)):
    j = idx[i, 1]
    axs[1].plot(*zip(mino[i], mino[j]), c="#2f6fdb", lw=0.6, ls="--", alpha=0.6)
axs[1].set_title("Sau SMOTE: nội suy giữa lân cận cùng lớp", fontsize=9.5)
for a in axs:
    a.legend(fontsize=7.5, loc="lower left")
fig.tight_layout()
save(fig, "fig_smote.png")

# ---------------------------------------------------------------- dữ liệu/mô hình thật
B = joblib.load(ROOT / "models" / "models.joblib")
CL = pickle.load(open(CACHE / "clean.pkl", "rb"))
df = pd.read_csv(DATA_CSV)
y = df.airline_sentiment.map({"negative": 0, "neutral": 1, "positive": 2}).values
from sklearn.model_selection import train_test_split

itr, ite = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
vec = B["vec"]["sent"]
names = vec.get_feature_names_out()
fi = {w: i for i, w in enumerate(names)}
EX = "lost bag sad angry"
Xe = vec.transform([EX])
cols = ["Tiêu cực", "Trung lập", "Tích cực"]
ccol = ["#f9d9d6", "#eceff3", "#d9efdc"]

# ---------------------------------------------------------------- 5. Naive Bayes (số thật)
nb = B["models"][("sent", "MNB")]
words = ["lost", "bag", "sad", "angry"]
lp = nb.feature_log_prob_[:, [fi[w] for w in words]]
prior = nb.class_log_prior_
post = nb.predict_proba(Xe)[0]
sums = lp.sum(1) + prior
fig, ax = canvas(9.6, 4.0)
ax.text(
    48,
    37,
    "Multinomial Naïve Bayes:  P(c | d)  ∝  P(c) · ∏ P(t | c)",
    ha="center",
    fontsize=10.5,
    fontweight="bold",
    color="#1f3864",
)
box(ax, 1.5, 14, 14, 10, 'Văn bản d\n"' + EX + '"', "blue", 8)
xs_ = [28, 36.5, 45, 53.5]
for k, w in enumerate(words):
    box(ax, xs_[k] - 4, 28, 8, 5, w, "purple", 8.5)
    arrow(ax, (15.5, 22), (xs_[k], 28))
(
    ax.text(
        17.5,
        25.8,
        "log P(t | c) lấy từ mô hình đã huấn luyện",
        fontsize=7.4,
        color="#444",
        va="center",
    )
    if False
    else None
)
for r, cn in enumerate(cols):
    yy = 21 - r * 6.2
    ax.add_patch(
        FancyBboxPatch(
            (17.5, yy - 2.4),
            52,
            5.0,
            boxstyle="round,pad=0,rounding_size=0.8",
            fc=ccol[r],
            ec="#999",
            lw=0.6,
        )
    )
    ax.text(19, yy + 0.1, cn, fontsize=8, va="center", fontweight="bold")
    for k in range(4):
        ax.text(xs_[k], yy + 0.1, f"{lp[r, k]:.2f}", fontsize=8.2, va="center", ha="center")
    ax.text(
        62.5, yy + 0.1, f"{sums[r]:.2f}", fontsize=8.2, va="center", ha="center", fontweight="bold"
    )
ax.text(
    62.5, 28.5, "Σ log P(t|c)\n+ log P(c)", fontsize=7.6, ha="center", va="center", color="#444"
)
ax.text(24.5, 25.3, "log P(t | c)", fontsize=7.6, ha="center", color="#444")
ax.text(82, 27.5, "softmax → P(c | d)", ha="center", fontsize=8, color="#444")
for r, (cn, p) in enumerate(zip(cols, post)):
    yy = 21 - r * 6.2
    ax.text(72, yy + 0.1, cn, fontsize=7.6, va="center")
    ax.add_patch(
        FancyBboxPatch(
            (82, yy - 1.2),
            8 * p + 0.3,
            2.4,
            boxstyle="round,pad=0,rounding_size=0.4",
            fc=["#c8574d", "#7b8794", "#4c9a5b"][r],
            ec="none",
        )
    )
    ax.text(82 + 8 * p + 1, yy + 0.1, f"{p*100:.1f}%", fontsize=7.8, va="center")
ax.text(
    1.5,
    3.2,
    f"Tiên nghiệm log P(c) = {prior[0]:.2f} cho cả ba lớp\n(sau SMOTE ba lớp cân bằng nên bằng nhau)",
    fontsize=7.6,
    color="#444",
    va="center",
)
save(fig, "fig_naive_bayes.png")

# ---------------------------------------------------------------- 6. Logistic Regression (số thật)
lr = B["models"][("sent", "LR")]
z = lr.decision_function(Xe)[0]
pz = lr.predict_proba(Xe)[0]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.5), gridspec_kw=dict(width_ratios=[1.1, 1]))
s = np.linspace(-7, 7, 300)
a = axs[0]
a.plot(s, 1 / (1 + np.exp(-s)), c="#e08a2e", lw=2.2, label=r"$f(s)=\frac{1}{1+e^{-s}}$")
a.plot(s, 0.5 + s / 14, c="#4a7fd0", lw=1.5, ls="--", label="Mô hình tuyến tính")
a.axhline(0.5, c="#999", lw=0.8, ls=":")
a.axvline(0, c="#999", lw=0.8, ls=":")
a.set_ylim(-0.05, 1.05)
a.set_xlabel("s = b + w·x")
a.set_ylabel("Xác suất p")
a.legend(fontsize=8, loc="upper left")
a.grid(alpha=0.25)
a.set_title("Hàm sigmoid (bài toán nhị phân)", fontsize=9.5)
b = axs[1]
b.axis("off")
b.set_xlim(0, 10)
b.set_ylim(0, 10)
b.set_title("Mở rộng ba lớp: hàm softmax", fontsize=9.5)
b.text(0.2, 8.4, f'x = TF-IDF("{EX}")', fontsize=8.3)
b.text(0.2, 7.0, "z_k = b_k + w_k·x", fontsize=8.8)
for k, cn in enumerate(cols):
    y0 = 5.2 - k * 1.75
    b.add_patch(
        FancyBboxPatch(
            (0.2, y0),
            3.2,
            1.2,
            boxstyle="round,pad=0,rounding_size=.2",
            fc=ccol[k],
            ec="#888",
            lw=0.8,
        )
    )
    b.text(1.8, y0 + 0.6, f"{cn}\nz = {z[k]:+.2f}", ha="center", va="center", fontsize=7.8)
    b.annotate(
        "",
        xy=(5.0, y0 + 0.6),
        xytext=(3.45, y0 + 0.6),
        arrowprops=dict(arrowstyle="-|>", color="#555"),
    )
    b.add_patch(
        FancyBboxPatch(
            (5.0, y0 + 0.15),
            4.6 * pz[k] + 0.05,
            0.9,
            boxstyle="round,pad=0,rounding_size=.1",
            fc=["#c8574d", "#7b8794", "#4c9a5b"][k],
            ec="none",
        )
    )
    b.text(
        5.0 + 4.6 * pz[k] + 0.2 if pz[k] < 0.7 else 5.15,
        y0 + 0.6,
        f"{pz[k]*100:.1f}%",
        va="center",
        fontsize=8,
        color="#222" if pz[k] < 0.7 else "white",
    )
b.text(5.0, 0.15, "p_k = softmax(z)_k", fontsize=8.5)
fig.tight_layout()
save(fig, "fig_logistic.png")

# ---------------------------------------------------------------- 7. SVM (2 đặc trưng tổng hợp từ TF-IDF thật)
rs = np.random.default_rng(3)
txt = np.array(CL["sent"], dtype=object)
lrm = B["models"][("sent", "LR")]
wdiff = lrm.coef_[2] - lrm.coef_[0]
pos_idx = np.argsort(wdiff)[-40:]
neg_idx = np.argsort(wdiff)[:40]
neg = rs.choice(itr[y[itr] == 0], 90, replace=False)
pos = rs.choice(itr[y[itr] == 2], 90, replace=False)
sel = np.r_[neg, pos]
ys = np.r_[np.zeros(90), np.ones(90)]
v2 = vec.transform(txt[sel])
P2 = np.c_[np.asarray(v2[:, neg_idx].sum(1)).ravel(), np.asarray(v2[:, pos_idx].sum(1)).ravel()]
P2j = P2 + rs.normal(0, 0.012, P2.shape)
sv = LinearSVC(C=1.0, max_iter=10000).fit(P2, ys)
w = sv.coef_[0]
b0 = sv.intercept_[0]
fig, a = plt.subplots(figsize=(6.2, 4.4))
a.scatter(*P2j[ys == 0].T, c="#c8574d", s=28, alpha=0.75, label="Tiêu cực")
a.scatter(*P2j[ys == 1].T, c="#4c9a5b", s=28, alpha=0.75, label="Tích cực")
xs = np.linspace(-0.05, P2[:, 0].max() + 0.1, 50)
for off, ls, lab in (
    (0, "-", "Siêu phẳng wᵀx + b = 0"),
    (1, "--", "Lề (margin)"),
    (-1, "--", None),
):
    a.plot(
        xs,
        (off - b0 - w[0] * xs) / w[1],
        c="#1f3864",
        ls=ls,
        lw=1.8 if off == 0 else 1.1,
        label=lab,
    )
sup = np.abs(sv.decision_function(P2)) <= 1.0
a.scatter(*P2j[sup].T, s=95, facecolors="none", edgecolors="#e08a2e", lw=1.4, label="Vector hỗ trợ")
a.set_xlim(-0.05, P2[:, 0].max() + 0.1)
a.set_ylim(-0.05, P2[:, 1].max() + 0.1)
a.set_xlabel("Điểm từ tiêu cực (tổng TF-IDF của 40 từ nghiêng về Tiêu cực)")
a.set_ylabel("Điểm từ tích cực")
a.legend(fontsize=8, loc="upper right")
a.grid(alpha=0.2)
a.set_title(
    "SVM tuyến tính trên 180 tweet thật (rút gọn vector TF-IDF còn 2 đặc trưng)", fontsize=9.5
)
fig.tight_layout()
save(fig, "fig_svm.png")

# ---------------------------------------------------------------- 8. Random Forest (cây thật)
rf = B["models"][("sent", "RF")]
Xr = vec.transform([EX])
lab_names = ["Tiêu cực", "Trung lập", "Tích cực"]
votes = np.array([int(e.predict(Xr.toarray().astype(np.float32))[0]) for e in rf.estimators_])
fig = plt.figure(figsize=(8, 4.7))
for i in range(3):
    ax_ = fig.add_axes([0.01 + i * 0.33, 0.34, 0.32, 0.55])
    ax_.axis("off")
    plot_tree(
        rf.estimators_[i],
        max_depth=1,
        feature_names=names,
        class_names=lab_names,
        filled=True,
        impurity=False,
        proportion=True,
        fontsize=7,
        ax=ax_,
        label="none",
    )
    fig.text(
        0.17 + i * 0.33,
        0.90,
        f"Cây quyết định {i+1}",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1f3864",
    )
    fig.text(0.17 + i * 0.33, 0.30, f"dự đoán: {lab_names[votes[i]]}", ha="center", fontsize=8.5)
fig.text(
    0.5,
    0.965,
    "Random Forest: 100 cây, mỗi cây học trên một mẫu bootstrap và một tập con đặc trưng",
    ha="center",
    fontsize=9.5,
)
cnt = np.bincount(votes, minlength=3)
fig.text(0.5, 0.20, "···  (100 cây)  ···", ha="center", fontsize=9)
bx = fig.add_axes([0.12, 0.02, 0.76, 0.14])
bx.axis("off")
bx.set_xlim(0, 10)
bx.set_ylim(0, 2)
bx.add_patch(
    FancyBboxPatch(
        (0, 0.1),
        10,
        1.8,
        boxstyle="round,pad=0,rounding_size=.2",
        fc="#d9efdc",
        ec="#4c9a5b",
        lw=1.3,
    )
)
bx.text(
    5,
    1.0,
    f'Bỏ phiếu đa số cho "{EX}":  Tiêu cực {cnt[0]} | Trung lập {cnt[1]} | Tích cực {cnt[2]}  →  {lab_names[cnt.argmax()]}',
    ha="center",
    va="center",
    fontsize=8.8,
    fontweight="bold",
)
save(fig, "fig_random_forest.png")
print("votes", cnt.tolist())

# ---------------------------------------------------------------- 9. BERT
fig, ax = canvas(9.4, 6.6)
toks = ["[CLS]", "love", "flying", "happy", "good", "[SEP]"]
x0 = 4
wd = 11.5
for i, t in enumerate(toks):
    xx = x0 + i * 12.3
    box(ax, xx, 3, wd, 5, t, "grey" if t.startswith("[") else "white", 8.5)
    box(ax, xx, 12, wd, 6, "E", "red", 9)
    arrow(ax, (xx + wd / 2, 8), (xx + wd / 2, 12))
ax.text(
    x0 + 6 * 12.3 + 1.5, 15, "Token +\nSegment +\nPosition\nembedding", fontsize=7.5, va="center"
)
ax.text(
    1, 0.4, "Đầu vào: bình luận sau khi thay emoji bằng từ (cách III)", fontsize=8, color="#444"
)
ax.add_patch(
    FancyBboxPatch(
        (x0 - 2, 22),
        6 * 12.3 + 1.5,
        24,
        boxstyle="round,pad=0,rounding_size=2",
        fc="#f4f4f4",
        ec="#888",
        lw=1.2,
    )
)
ax.text(
    x0 + 3 * 12.3,
    43.5,
    "12 tầng Transformer Encoder (768 đơn vị ẩn, 12 đầu chú ý)",
    ha="center",
    fontsize=8.8,
    fontweight="bold",
    color="#1f3864",
)
box(
    ax,
    x0 + 2,
    33,
    6 * 12.3 - 4,
    7,
    "Multi-Head Self-Attention (hai chiều: mỗi token nhìn toàn bộ câu)",
    "orange",
    8.5,
)
box(ax, x0 + 2, 24.5, 6 * 12.3 - 4, 6, "Feed Forward + Add & Norm", "blue", 8.5)
for i in range(6):
    arrow(ax, (x0 + i * 12.3 + wd / 2, 18), (x0 + i * 12.3 + wd / 2, 22))
for i in range(6):
    xx = x0 + i * 12.3
    box(ax, xx, 50, wd, 5, "h" + str(i), "purple" if i else "yellow", 8.5)
    arrow(ax, (xx + wd / 2, 46), (xx + wd / 2, 50))
ax.text(x0 + wd / 2, 57.2, "h_CLS", ha="center", fontsize=8, fontweight="bold")
arrow(ax, (x0 + wd / 2, 55), (x0 + wd / 2 + 6, 58.3), rad=-0.2)
box(ax, x0 + 14, 56.5, 28, 5, "Linear (768 → 3) + Softmax", "green", 8.5)
for k, (cn, cl) in enumerate(zip(cols, ["red", "grey", "green"])):
    box(ax, x0 + 47 + k * 8.2, 56.5, 7.7, 5, cn.split()[0] if False else cn, cl, 7)
arrow(ax, (x0 + 42, 59), (x0 + 47, 59))
save(fig, "fig_bert.png")

# ---------------------------------------------------------------- 10. Quy trình tổng thể
fig, ax = canvas(8.8, 2.9)
steps = [
    ("Bình luận\ngốc\n(chữ + emoji)", "blue"),
    ("Xử lý emoji\n(I / II / III)", "orange"),
    ("Làm sạch\nstop-words,\nlemmatization", "purple"),
    ("Trích xuất\nđặc trưng\nTF-IDF / W2V", "green"),
    ("SMOTE\n(chỉ tập\nhuấn luyện)", "yellow"),
    ("Huấn luyện\nNB, LR,\nSVM, RF", "red"),
    ("Dự đoán\nTiêu cực /\nTrung lập /\nTích cực", "blue"),
]
n = len(steps)
w = 10.4
gap = (84 - n * w) / (n - 1)
for i, (t, c) in enumerate(steps):
    x = 2 + i * (w + gap)
    box(ax, x, 8, w, 13, t, c, 7.6)
    if i:
        arrow(ax, (x - gap + 0.1, 14.5), (x - 0.1, 14.5))
ax.text(
    44,
    25.5,
    "Các bước thực hiện phân tích cảm xúc cho bình luận có emoji",
    ha="center",
    fontsize=10,
    fontweight="bold",
    color="#1f3864",
)
ax.text(
    44,
    2.8,
    "Chia tập huấn luyện/kiểm thử 80:20 được thực hiện trước mọi bước; SMOTE không áp dụng cho tập kiểm thử",
    ha="center",
    fontsize=7.8,
    color="#555",
)
save(fig, "fig_pipeline.png")
