"""Tổng hợp kết quả 4 lần chia: bảng agg/diffs/leak (CSV) và các hình tổng quan."""

from config import RESULTS, FIGURES
import json, glob, numpy as np, pandas as pd, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, collections

plt.rcParams["font.family"] = "DejaVu Sans"
R = []
for f in ["results_42.json", "results_1_2_3.json"]:
    R += json.load(open(RESULTS / f))
df = pd.DataFrame(R)
leak = df[df.config.str.contains("leaky")]
df = df[~df.config.str.contains("leaky")]
seeds = sorted(df.seed.unique())
print("seeds", seeds)
ORDER = [
    "I: bỏ emoji, không SMOTE",
    "I+SMOTE: bỏ emoji, có SMOTE (đối chứng)",
    "II: từ điển có sẵn + SMOTE",
    "III: EMOJI-SENT + SMOTE",
    "II-: từ điển có sẵn, không SMOTE",
    "III-: EMOJI-SENT, không SMOTE",
]
SHORT = {
    ORDER[0]: "I",
    ORDER[1]: "I+SMOTE",
    ORDER[2]: "II",
    ORDER[3]: "III",
    ORDER[4]: "II (không SMOTE)",
    ORDER[5]: "III (không SMOTE)",
}
g = df.groupby(["feat", "model", "config"])
agg = g.agg(
    acc_m=("acc", "mean"),
    acc_s=("acc", "std"),
    f1_m=("macro_f1", "mean"),
    f1_s=("macro_f1", "std"),
    emo_m=("acc_emoji", "mean"),
    emo_s=("acc_emoji", "std"),
    noemo_m=("acc_noemoji", "mean"),
).reset_index()
agg.to_csv(RESULTS / "agg.csv", index=False)
# per-class (mean) for LR tfidf configs
pc = []
for (feat, model, config), d in g:
    P = np.mean(d.P.tolist(), axis=0)
    Rr = np.mean(d.R.tolist(), axis=0)
    F = np.mean(d.F1.tolist(), axis=0)
    pc.append(
        dict(feat=feat, model=model, config=config, P=P.tolist(), R=Rr.tolist(), F1=F.tolist())
    )
json.dump(pc, open(RESULTS / "perclass.json", "w"), ensure_ascii=False)


# paired differences across seeds (emoji effect): III - I+SMOTE, II - I+SMOTE, III- - I
def diff(a, b, metric, feat, model):
    A = (
        df[(df.feat == feat) & (df.model == model) & (df.config == a)]
        .sort_values("seed")[metric]
        .values
    )
    B = (
        df[(df.feat == feat) & (df.model == model) & (df.config == b)]
        .sort_values("seed")[metric]
        .values
    )
    return A - B


rows = []
for feat, models in (("tfidf", ["MNB", "LR", "SVM", "RF"]), ("w2v", ["LR", "SVM", "RF"])):
    for m in models:
        for a, b, name in (
            (ORDER[3], ORDER[1], "III - I+SMOTE (tác động emoji, cùng có SMOTE)"),
            (ORDER[2], ORDER[1], "II - I+SMOTE"),
            (ORDER[1], ORDER[0], "I+SMOTE - I (tác động SMOTE)"),
            (ORDER[5], ORDER[0], "III- - I (emoji, không SMOTE)"),
            (ORDER[3], ORDER[2], "III - II (EMOJI-SENT vs từ điển có sẵn)"),
        ):
            for metric in ("acc", "macro_f1"):
                d = diff(a, b, metric, feat, m)
                rows.append(
                    dict(
                        feat=feat,
                        model=m,
                        cmp=name,
                        metric=metric,
                        mean=d.mean(),
                        std=d.std(ddof=1),
                        wins=int((d > 0).sum()),
                        n=len(d),
                    )
                )
pd.DataFrame(rows).to_csv(RESULTS / "diffs.csv", index=False)
lk = (
    leak.groupby("model")
    .agg(acc=("acc", "mean"), acc_s=("acc", "std"), f1=("macro_f1", "mean"))
    .reset_index()
)
lk.to_csv(RESULTS / "leak.csv", index=False)
print(lk)
# figures
S = json.load(open(RESULTS / "stats.json"))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
cl = ["negative", "neutral", "positive"]
vals = [S["cls"][c] for c in cl]
ax[0].bar(["Tiêu cực", "Trung lập", "Tích cực"], vals, color=["#C0504D", "#A6A6A6", "#4F81BD"])
for i, v in enumerate(vals):
    ax[0].text(i, v + 120, f"{v:,}".replace(",", "."), ha="center", fontsize=8)
ax[0].set_title("Phân bố nhãn (14.640 tweet)", fontsize=9)
ax[0].set_ylim(0, 10500)
r = [S["emo_rate_by_cls"][c] * 100 for c in cl]
ax[1].bar(["Tiêu cực", "Trung lập", "Tích cực"], r, color=["#C0504D", "#A6A6A6", "#4F81BD"])
for i, v in enumerate(r):
    ax[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)
ax[1].set_title("Tỷ lệ tweet có emoji/emoticon theo nhãn", fontsize=9)
ax[1].set_ylim(0, 18)
plt.tight_layout()
plt.savefig(FIGURES / "fig_data.png", dpi=150)
plt.close()
te = S["top_emoji_by_class"]
lab = [t[0] for t in te]
fig, ax = plt.subplots(figsize=(8, 3.4))
bot = np.zeros(len(te))
for j, (nm, c) in enumerate(
    (("Tiêu cực", "#C0504D"), ("Trung lập", "#A6A6A6"), ("Tích cực", "#4F81BD"))
):
    v = np.array([t[2 + j] for t in te])
    ax.bar(range(len(te)), v, bottom=bot, label=nm, color=c)
    bot += v
ax.set_xticks(range(len(te)))
ax.set_xticklabels(lab, fontsize=13, fontname="DejaVu Sans")
ax.set_ylabel("Số tweet chứa emoji")
ax.legend(fontsize=8)
ax.set_title("12 emoji phổ biến nhất và phân bố nhãn của các tweet chứa chúng", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES / "fig_emoji.png", dpi=150)
plt.close()
# fig: accuracy & macro-F1 for LR/SVM/RF/MNB tfidf across configs
cf = [ORDER[0], ORDER[1], ORDER[2], ORDER[3]]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (mc, sc, ttl) in zip(axs, (("acc_m", "acc_s", "Accuracy"), ("f1_m", "f1_s", "Macro-F1"))):
    w = 0.2
    for k, c in enumerate(cf):
        d = (
            agg[(agg.feat == "tfidf") & (agg.config == c)]
            .set_index("model")
            .loc[["MNB", "LR", "SVM", "RF"]]
        )
        ax.bar(
            np.arange(4) + (k - 1.5) * w,
            d[mc] * 100,
            w,
            yerr=d[sc] * 100,
            capsize=2,
            label=SHORT[c],
            color=["#9DB7D5", "#A6A6A6", "#4A7FB5", "#1F3864"][k],
        )
    ax.set_xticks(range(4))
    ax.set_xticklabels(["MNB", "LR", "SVM", "RF"])
    ax.set_ylabel(ttl + " (%)")
    ax.set_ylim(40 if ttl == "Macro-F1" else 60, 90 if ttl == "Accuracy" else 80)
    ax.grid(axis="y", alpha=0.3)
axs[0].legend(fontsize=7, loc="lower right")
plt.suptitle(
    "Đặc trưng TF-IDF, trung bình ± độ lệch chuẩn qua %d lần chia ngẫu nhiên" % len(seeds),
    fontsize=9,
)
plt.tight_layout()
plt.savefig(FIGURES / "fig_results.png", dpi=150)
plt.close()
# fig leak
cor = agg[(agg.feat == "tfidf") & (agg.config == ORDER[3])].set_index("model")
lk = lk.set_index("model")
ms = ["MNB", "LR", "SVM", "RF"]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(
    np.arange(4) - 0.2,
    [cor.loc[m, "acc_m"] * 100 for m in ms],
    0.4,
    label="SMOTE sau khi chia tập (đúng)",
    color="#4A7FB5",
)
ax.bar(
    np.arange(4) + 0.2,
    [lk.loc[m, "acc"] * 100 for m in ms],
    0.4,
    label="SMOTE trước khi chia tập (rò rỉ)",
    color="#C0504D",
)
for i, m in enumerate(ms):
    ax.text(
        i - 0.2,
        cor.loc[m, "acc_m"] * 100 + 0.5,
        f"{cor.loc[m,'acc_m']*100:.1f}",
        ha="center",
        fontsize=8,
    )
    ax.text(
        i + 0.2, lk.loc[m, "acc"] * 100 + 0.5, f"{lk.loc[m,'acc']*100:.1f}", ha="center", fontsize=8
    )
ax.set_xticks(range(4))
ax.set_xticklabels(ms)
ax.set_ylim(60, 95)
ax.set_ylabel("Accuracy (%)")
ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES / "fig_leak.png", dpi=150)
plt.close()
print(agg[agg.feat == "tfidf"].round(4).to_string())
