"""Biểu đồ thống kê dữ liệu và kết quả thực nghiệm (Mục 5.2, 5.4) - tính từ dữ liệu và kết quả thật."""

import sys, json, pickle, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, joblib, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from config import FIGURES, CACHE, DATA_CSV, RESULTS

plt.rcParams["font.family"] = "DejaVu Sans"
sns.set_theme(style="whitegrid", font="DejaVu Sans")
df = pd.read_csv(DATA_CSV)
CL = pickle.load(open(CACHE / "clean.pkl", "rb"))
agg = pd.read_csv(RESULTS / "agg.csv")
pc = json.load(open(RESULTS / "perclass.json"))
ORD = [
    "I: bỏ emoji, không SMOTE",
    "I+SMOTE: bỏ emoji, có SMOTE (đối chứng)",
    "II: từ điển có sẵn + SMOTE",
    "III: EMOJI-SENT + SMOTE",
    "II-: từ điển có sẵn, không SMOTE",
    "III-: EMOJI-SENT, không SMOTE",
]
M = ["MNB", "LR", "SVM", "RF"]


def save(fig, n):
    fig.savefig(FIGURES / n, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", n)


# độ dài tweet
L = df.text.str.split().str.len()
fig, ax = plt.subplots(figsize=(7, 3.6))
sns.histplot(L, bins=36, kde=True, color="#4a7fd0", ax=ax)
ax.axvline(L.mean(), c="#c8574d", ls="--", lw=1.3, label=f"Trung bình = {L.mean():.1f} từ")
ax.legend()
ax.set_xlabel("Số từ trong tweet")
ax.set_ylabel("Số tweet")
ax.set_title("Phân bố độ dài tweet")
save(fig, "fig_len.png")

# từ và cụm hai từ phổ biến (văn bản đã làm sạch, cách III)
toks = [t.split() for t in CL["sent"]]
cw = collections.Counter(w for t in toks for w in t).most_common(20)
cb = collections.Counter(
    " ".join(t[i : i + 2]) for t in toks for i in range(len(t) - 1)
).most_common(20)
for data, name, pal, ttl in (
    (cw, "fig_words.png", "muted", "20 từ phổ biến nhất"),
    (cb, "fig_bigrams.png", "Blues_d", "20 cụm hai từ phổ biến nhất"),
):
    fig, ax = plt.subplots(figsize=(7, 5.2))
    sns.barplot(
        x=[c for _, c in data],
        y=[w for w, _ in data],
        hue=[w for w, _ in data],
        palette=pal,
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("Tần suất")
    ax.set_ylabel("")
    ax.set_title(ttl + " (sau tiền xử lý)")
    save(fig, name)


def row(model, cfg):
    return agg[(agg.feat == "tfidf") & (agg.model == model) & (agg.config == cfg)].iloc[0]


# Accuracy các mô hình (cấu hình I và III)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
w = 0.27
for k, (cfg, lab, col) in enumerate(
    (
        (ORD[0], "I (bỏ emoji, không SMOTE)", "#9DB7D5"),
        (ORD[3], "III (EMOJI-SENT + SMOTE)", "#4A7FB5"),
        (ORD[5], "III (EMOJI-SENT, không SMOTE)", "#1F3864"),
    )
):
    v = [row(m, cfg).acc_m * 100 for m in M]
    e = [row(m, cfg).acc_s * 100 for m in M]
    b = ax.bar(np.arange(4) + (k - 1) * w, v, w, yerr=e, capsize=2, label=lab, color=col)
    for x, y_ in zip(np.arange(4) + (k - 1) * w, v):
        ax.text(x, y_ + 1.2, f"{y_:.1f}", ha="center", fontsize=7)
ax.set_xticks(range(4))
ax.set_xticklabels(["Naïve Bayes", "Logistic Regression", "SVM", "Random Forest"])
ax.set_ylim(60, 85)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Độ chính xác trên tập kiểm thử (TF-IDF, trung bình 4 lần chia)")
ax.legend(fontsize=7.5, loc="upper left", ncol=1)
save(fig, "fig_acc.png")

# Accuracy, Macro-F1, Accuracy trên tweet có emoji của cấu hình III
fig, ax = plt.subplots(figsize=(7.2, 3.8))
w = 0.26
for k, (mc, lab, col) in enumerate(
    (
        ("acc_m", "Accuracy", "#87CEEB"),
        ("f1_m", "Macro-F1", "#90EE90"),
        ("emo_m", "Accuracy trên tweet có emoji", "#FA8072"),
    )
):
    v = [row(m, ORD[3])[mc] * 100 for m in M]
    ax.bar(np.arange(4) + (k - 1) * w, v, w, label=lab, color=col)
    for x, y_ in zip(np.arange(4) + (k - 1) * w, v):
        ax.text(x, y_ + 0.8, f"{y_:.0f}", ha="center", fontsize=7)
ax.set_xticks(range(4))
ax.set_xticklabels(["Naïve Bayes", "Logistic Regression", "SVM", "Random Forest"])
ax.set_ylim(40, 90)
ax.set_ylabel("Điểm (%)")
ax.set_title("So sánh hiệu suất các mô hình (cấu hình III, TF-IDF)")
ax.legend(fontsize=7.5, loc="upper left", ncol=3)
save(fig, "fig_metrics.png")

# Accuracy trên tweet có emoji: bỏ emoji vs xử lý emoji (không SMOTE)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
w = 0.38
for k, (cfg, lab, col) in enumerate(
    ((ORD[0], "I: bỏ emoji", "#9DB7D5"), (ORD[5], "III: EMOJI-SENT", "#1F3864"))
):
    v = [row(m, cfg).emo_m * 100 for m in M]
    e = [row(m, cfg).emo_s * 100 for m in M]
    ax.bar(np.arange(4) + (k - 0.5) * w, v, w, yerr=e, capsize=2, label=lab, color=col)
    for x, y_ in zip(np.arange(4) + (k - 0.5) * w, v):
        ax.text(
            x,
            y_ + e[int(round(x))] + 1.2 if False else y_ + 5.5,
            f"{y_:.1f}",
            ha="center",
            fontsize=7.5,
        )
ax.set_xticks(range(4))
ax.set_xticklabels(["Naïve Bayes", "Logistic Regression", "SVM", "Random Forest"])
ax.set_ylim(40, 82)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy trên các tweet có emoji (không SMOTE, TF-IDF)")
ax.legend(fontsize=8, loc="upper left")
save(fig, "fig_emoji_acc.png")

# F1 theo lớp (LR)
fig, ax = plt.subplots(figsize=(6.6, 3.5))
w = 0.38


def pcl(cfg):
    return [d for d in pc if d["feat"] == "tfidf" and d["model"] == "LR" and d["config"] == cfg][0]


for k, (cfg, lab, col) in enumerate(
    (
        (ORD[0], "I: bỏ emoji, không SMOTE", "#9DB7D5"),
        (ORD[3], "III: EMOJI-SENT + SMOTE", "#1F3864"),
    )
):
    v = np.array(pcl(cfg)["F1"]) * 100
    ax.bar(np.arange(3) + (k - 0.5) * w, v, w, label=lab, color=col)
    for x, y_ in zip(np.arange(3) + (k - 0.5) * w, v):
        ax.text(x, y_ + 1, f"{y_:.1f}", ha="center", fontsize=8)
ax.set_xticks(range(3))
ax.set_xticklabels(["Tiêu cực", "Trung lập", "Tích cực"])
ax.set_ylim(0, 100)
ax.set_ylabel("F1 (%)")
ax.set_title("F1 theo từng lớp, Logistic Regression (TF-IDF)")
ax.legend(fontsize=8, loc="lower left")
save(fig, "fig_perclass.png")

# Ma trận nhầm lẫn (seed 42, cùng SMOTE): bỏ emoji vs EMOJI-SENT
B = joblib.load(ROOT / "models" / "models.joblib")
N = ["Tiêu cực", "Trung lập", "Tích cực"]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, (var, ttl) in zip(
    axs, (("remove", "I + SMOTE: bỏ emoji"), ("sent", "III: EMOJI-SENT + SMOTE"))
):
    cm = np.array(B["metrics"][(var, "LR")]["cm"])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=N, yticklabels=N, ax=ax
    )
    ax.set_title(f"{ttl}\nAccuracy {cm.trace()/cm.sum()*100:.1f}%", fontsize=9)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_yticklabels(N, rotation=90, va="center")
fig.suptitle("Ma trận nhầm lẫn của Logistic Regression (lần chia seed 42)", fontsize=10)
fig.tight_layout()
save(fig, "fig_cm.png")
