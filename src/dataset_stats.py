"""Thống kê bộ dữ liệu (tạo results/stats.json, dùng cho aggregate_results.py)."""

from config import DATA_CSV, RESULTS
import pandas as pd, emoji, collections, json
from preprocess import has_emoji

df = pd.read_csv(DATA_CSV)
df["emo"] = df.text.apply(has_emoji)
df["n_emoji"] = df.text.apply(emoji.emoji_count)
df["len"] = df.text.str.split().str.len()
S = {
    "n": len(df),
    "cls": df.airline_sentiment.value_counts().to_dict(),
    "emo_n": int(df.emo.sum()),
    "emo_cls": df[df.emo].airline_sentiment.value_counts().to_dict(),
    "emo_rate_by_cls": {
        k: float(df[df.airline_sentiment == k].emo.mean()) for k in df.airline_sentiment.unique()
    },
    "only_emoji_chars": int((df.n_emoji > 0).sum()),
    "len_mean": float(df.len.mean()),
    "len_median": float(df.len.median()),
    "len_max": int(df.len.max()),
    "airlines": df.airline.value_counts().to_dict(),
    "dups": int(df.text.duplicated().sum()),
}
c = collections.Counter(
    e["emoji"].replace("\ufe0f", "") for t in df.text for e in emoji.emoji_list(t)
)
S["distinct_emoji"] = len(c)
S["emoji_occ"] = sum(c.values())
S["top_emoji"] = c.most_common(15)
rows = []
for e, _ in c.most_common(12):
    m = df.text.apply(lambda t: e in t.replace("\ufe0f", ""))
    d = df[m].airline_sentiment.value_counts()
    rows.append(
        (
            e,
            int(m.sum()),
            int(d.get("negative", 0)),
            int(d.get("neutral", 0)),
            int(d.get("positive", 0)),
        )
    )
S["top_emoji_by_class"] = rows
json.dump(S, open(RESULTS / "stats.json", "w"), ensure_ascii=False, indent=1)
