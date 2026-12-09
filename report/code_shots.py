"""Tạo ảnh chụp mã nguồn (nền tối) và kết quả chạy thật cho từng bước thực nghiệm (Mục 5.3 - 5.5).
Mã được trích trực tiếp từ các tập tin trong src/ và webapp/; kết quả (output) là kết quả chạy thật.
"""

import sys, io, ast, html, pickle, json, contextlib, textwrap, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, joblib
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from playwright.sync_api import sync_playwright
from config import DATA_CSV, CACHE, FIGURES, RESULTS

OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)
FMT = HtmlFormatter(style="monokai", noclasses=True, nowrap=True)
PAGE = """<html><head><meta charset="utf-8"><style>
body{margin:0;background:#fff;display:inline-block}
#box{width:880px;font-family:'Liberation Mono','DejaVu Sans Mono','DejaVu Sans','Noto Color Emoji',monospace;font-size:15px;line-height:1.45}
.code{background:#1e1e1e;color:#f8f8f2;padding:14px 16px;white-space:pre-wrap;word-break:break-word}
.out{background:#3b3b3b;color:#e6e6e6;padding:12px 16px;white-space:pre-wrap;word-break:break-word;border-top:1px solid #555}
.cap{background:#2b2b2b;color:#9cdcfe;padding:6px 16px;font-size:13px}
</style></head><body><div id="box">%s</div></body></html>"""


def fn_src(path, name):
    src = (ROOT / path).read_text(encoding="utf-8")
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return "\n".join(src.splitlines()[n.lineno - 1 : n.end_lineno])
    raise KeyError(name)


def build(blocks):
    import unicodedata
    h = ""
    for kind, text in blocks:
        text = unicodedata.normalize("NFC", text)
        text = text.rstrip("\n")
        if kind == "code":
            h += '<div class="code">' + highlight(text, PythonLexer(), FMT).rstrip("\n") + "</div>"
        elif kind == "shell":
            h += (
                '<div class="code"><span style="color:#a6e22e">$ </span>'
                + html.escape(text)
                + "</div>"
            )
        elif kind == "cap":
            h += '<div class="cap">' + html.escape(text) + "</div>"
        else:
            h += '<div class="out">' + html.escape(text) + "</div>"
    return PAGE % h


class Shooter:
    def __enter__(self):
        self.p = sync_playwright().start()
        self.b = self.p.chromium.launch()
        self.pg = self.b.new_page(viewport={"width": 900, "height": 400}, device_scale_factor=2)
        return self

    def __exit__(self, *a):
        self.b.close()
        self.p.stop()

    def shot(self, name, blocks):
        self.pg.set_content(build(blocks))
        self.pg.locator("#box").screenshot(path=str(OUT / name))
        print("shot", name)


def run(code_fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code_fn()
    return buf.getvalue()


# ------------------------------------------------------------------ dữ liệu và mô hình để lấy output thật
from preprocess import clean, handle, has_emoji

df = pd.read_csv(DATA_CSV)
CL = pickle.load(open(CACHE / "clean.pkl", "rb"))
LAB = {"negative": 0, "neutral": 1, "positive": 2}
y = df.airline_sentiment.map(LAB).values
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

itr, ite = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)
txt = np.array(CL["sent"], dtype=object)
vec = TfidfVectorizer(max_features=8000)
Xtr = vec.fit_transform(txt[itr])
Xte = vec.transform(txt[ite])
Xs, ys = SMOTE(random_state=42).fit_resample(Xtr, y[itr])

with Shooter() as S:
    # ---- 5.1 / 5.2 dữ liệu
    pd.set_option("display.width", 200, "display.max_colwidth", 52)
    S.shot(
        "c01_head.png",
        [
            (
                "code",
                "import pandas as pd\n\ndf = pd.read_csv('data/Tweets.csv')\nshow = df[['airline', 'airline_sentiment', 'text']].copy()\nshow['text'] = show.text.str[:45] + '...'\nshow.head(8)",
            ),
            ("out", "   %-16s%-19s%s\n" % ("airline", "airline_sentiment", "text") + "\n".join("%d  %-16s%-19s%s" % (i, r.airline, r.airline_sentiment, r.text[:45].replace("\n", " ") + "...") for i, r in df.head(8).iterrows())),
        ],
    )
    b = io.StringIO()
    df.info(buf=b)
    S.shot("c02_info.png", [("code", "df.info()"), ("out", b.getvalue())])
    S.shot(
        "c03_label.png",
        [
            (
                "code",
                "print(df.airline_sentiment.value_counts())\nprint(df.airline.value_counts())",
            ),
            (
                "out",
                df.airline_sentiment.value_counts().to_string()
                + "\n\n"
                + df.airline.value_counts().to_string(),
            ),
        ],
    )
    # ---- 5.3 thiết lập
    S.shot(
        "c04_split.png",
        [
            (
                "code",
                "LABELS = {'negative': 0, 'neutral': 1, 'positive': 2}\ny = df.airline_sentiment.map(LABELS).values\n\nitr, ite = train_test_split(np.arange(len(df)), test_size=0.2,\n                            random_state=42, stratify=y)\nprint('train', len(itr), '| test', len(ite))\nprint('train', np.bincount(y[itr]), '| test', np.bincount(y[ite]))",
            ),
            (
                "out",
                f"train {len(itr)} | test {len(ite)}\ntrain {np.bincount(y[itr])} | test {np.bincount(y[ite])}",
            ),
        ],
    )
    ex = ["I ❤️ flying @VirginAmerica. ☺️👍", "@united you lost my bag :( 😡"]
    o = "\n".join(
        f"{t}\n   remove  -> {handle(t,'remove').strip()}\n   builtin -> {handle(t,'builtin').strip()}\n   sent    -> {handle(t,'sent').strip()}"
        for t in ex
    )
    S.shot("c05_handle.png", [("code", fn_src("src/preprocess.py", "handle")), ("out", o)])
    o = "\n".join(f"{t}\n   -> {clean(t,'sent')}" for t in ex)
    S.shot("c06_clean.png", [("code", fn_src("src/preprocess.py", "clean")), ("out", o)])
    S.shot(
        "c07_tfidf.png",
        [
            (
                "code",
                "vec = TfidfVectorizer(max_features=8000)   # học từ vựng chỉ trên tập huấn luyện\nXtr = vec.fit_transform(txt[itr])\nXte = vec.transform(txt[ite])\nprint(Xtr.shape, Xte.shape)\nprint(vec.get_feature_names_out()[:12])",
            ),
            ("out", f"{Xtr.shape} {Xte.shape}\n{vec.get_feature_names_out()[:12]}"),
        ],
    )
    S.shot(
        "c08_w2v.png",
        [
            ("code", fn_src("src/run_experiments.py", "w2v_feats")),
            (
                "cap",
                "Word2Vec 300 chiều, CBOW, cửa sổ 5, 10 epoch; vector tweet = trung bình vector các từ",
            ),
        ],
    )
    cnt = lambda a: "  ".join(f"{k}: {v}" for k, v in zip(["neg", "neu", "pos"], np.bincount(a)))
    S.shot(
        "c09_smote.png",
        [
            (
                "code",
                "from imblearn.over_sampling import SMOTE\n\n# chỉ áp dụng trên tập huấn luyện\nXs, ys = SMOTE(random_state=42).fit_resample(Xtr, y[itr])\nprint('trước:', np.bincount(y[itr]))\nprint('sau  :', np.bincount(ys))",
            ),
            ("out", f"trước: {np.bincount(y[itr])}\nsau  : {np.bincount(ys)}"),
        ],
    )
    # ---- mô hình
    t_acc = {}
    for nm, m, code in (
        (
            "lr",
            LogisticRegression(max_iter=1000),
            "lr = LogisticRegression(max_iter=1000)\nlr.fit(Xs, ys)\npreds = lr.predict(Xte)",
        ),
        ("nb", MultinomialNB(), "nb = MultinomialNB()\nnb.fit(Xs, ys)\npreds = nb.predict(Xte)"),
        ("svm", LinearSVC(), "svm = LinearSVC()\nsvm.fit(Xs, ys)\npreds = svm.predict(Xte)"),
        (
            "rf",
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
            "rf = RandomForestClassifier(n_estimators=100, random_state=42)\nrf.fit(Xs, ys)\npreds = rf.predict(Xte)",
        ),
    ):
        m.fit(Xs, ys)
        p = m.predict(Xte)
        t_acc[nm] = accuracy_score(y[ite], p)
        S.shot(
            f"c10_{nm}.png",
            [
                ("code", code + "\nprint('Accuracy:', accuracy_score(y[ite], preds))"),
                ("out", f"Accuracy: {t_acc[nm]:.4f}"),
            ],
        )
        if nm == "lr":
            lr_p = p
    S.shot(
        "c11_report.png",
        [
            (
                "code",
                "from sklearn.metrics import classification_report\nprint(classification_report(y[ite], lr_preds, target_names=['negative', 'neutral', 'positive'], digits=3))",
            ),
            (
                "out",
                classification_report(
                    y[ite], lr_p, target_names=["negative", "neutral", "positive"], digits=3
                ),
            ),
        ],
    )
    S.shot(
        "c12_models_fn.png",
        [
            (
                "code",
                fn_src("src/run_experiments.py", "models")
                + "\n\n"
                + fn_src("src/run_experiments.py", "metrics"),
            )
        ],
    )
    S.shot(
        "c13_leaky.png",
        [
            ("code", fn_src("src/run_experiments.py", "leaky")),
            ("cap", "Quy trình SAI (chỉ để kiểm tra rò rỉ): SMOTE trước khi chia tập"),
        ],
    )
    bert = (ROOT / "src/bert_finetune.py").read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, l in enumerate(bert) if l.startswith("MAXLEN"))
    i1 = next(i for i, l in enumerate(bert) if l.replace(" ", "").startswith("best=0"))
    j1 = next(i for i, l in enumerate(bert) if l.startswith("model.load_state_dict"))
    S.shot(
        "c14_bert.png",
        [
            (
                "code",
                "\n".join(
                    bert[i0 : i0 + 1]
                    + ["..."]
                    + [l for l in bert[i0:i1] if l.startswith(("tok=", "model=", "opt="))]
                    + bert[i1:j1]
                ),
            ),
            (
                "cap",
                "Mã tinh chỉnh BERT-base (src/bert_finetune.py) - chưa chạy được trong môi trường thực hiện",
            ),
        ],
    )
    # ---- dự đoán dữ liệu mới
    env = {
        "PYTHONPATH": __import__("os").environ.get("PYTHONPATH", ""),
        "NLTK_DATA": __import__("os").environ.get("NLTK_DATA", ""),
        "PATH": __import__("os").environ["PATH"],
    }
    demo = subprocess.run(
        [sys.executable, str(ROOT / "src/demo_predict.py")],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    ).stdout
    (RESULTS / "demo_output.txt").write_text(demo, encoding="utf-8")
    S.shot(
        "c15_demo_code.png",
        [
            (
                "code",
                "def predict(text, variant='sent'):\n    cleaned = clean(text, variant)          # xử lý emoji + làm sạch\n    X = vec.transform([cleaned])             # vector TF-IDF\n    p = lr.predict_proba(X)[0]               # xác suất ba lớp\n    return names[p.argmax()], p\n\nfor s in tests:\n    c = clean(s, 'sent'); p = m.predict_proba(v.transform([c]))[0]\n    print(f'Input : {s}')\n    print(f'Xử lý : {c}')\n    print(f'Dự đoán: {names[p.argmax()]}  (P = neg {p[0]:.2f} | neu {p[1]:.2f} | pos {p[2]:.2f})')",
            )
        ],
    )
    S.shot("c16_demo_out.png", [("shell", "python src/demo_predict.py"), ("out", demo)])
    # ---- web
    S.shot(
        "c17_web_route.png",
        [
            ("code", fn_src("webapp/app.py", "run") + "\n\n" + fn_src("webapp/app.py", "predict")),
            ("cap", "webapp/app.py: nạp models.joblib, tiền xử lý, dự đoán và trả JSON"),
        ],
    )
    S.shot(
        "c18_train_log.png",
        [
            ("shell", "python src/train_models.py"),
            (
                "out",
                "\n".join(
                    l[:118] + ("…" if len(l) > 118 else "")
                    for l in (ROOT / "results/logs/train_models.log")
                    .read_text(encoding="utf-8")
                    .splitlines()[-5:]
                ),
            ),
        ],
    )
    tree = subprocess.run(
        [
            "bash",
            "-c",
            "cd '%s' && find . -path ./results/cache -prune -o -path ./.git -prune -o -type f -not -name '*.pyc' -not -path './screenshots/*' -not -path './figures/*' -print | sort | head -60"
            % ROOT,
        ],
        capture_output=True,
        text=True,
    ).stdout
    (OUT / "tree.txt").write_text(tree, encoding="utf-8")
print("done")
