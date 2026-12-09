"""Cấu hình đường dẫn dùng chung cho toàn bộ mã nguồn."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "Tweets.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
CACHE = ROOT / "results" / "cache"
for d in (RESULTS, FIGURES, MODELS, CACHE):
    d.mkdir(parents=True, exist_ok=True)

LABELS = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = ["Tiêu cực", "Trung lập", "Tích cực"]
SEEDS = [42, 1, 2, 3]  # 4 lần chia dữ liệu ngẫu nhiên
