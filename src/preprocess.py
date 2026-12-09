"""Tiền xử lý: xử lý emoji/emoticon và làm sạch văn bản (Mục 4.1, 5.3)."""

import re, emoji, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from emoji_dict import MAP, EMOTICON_SENT

STOP = set(stopwords.words("english"))
LEM = WordNetLemmatizer()
EMOTICON_ANY = re.compile("|".join(p for p, _, _ in EMOTICON_SENT))


def has_emoji(t):
    return emoji.emoji_count(t) > 0 or bool(EMOTICON_ANY.search(t))


def handle(text, variant):
    """Xử lý emoji/emoticon theo một trong ba cách (Mục 4.1).

    variant = 'remove'  : bỏ emoji và emoticon              (Variant I)
              'builtin' : thay bằng tên mô tả của gói emoji  (Variant II)
              'sent'    : thay bằng từ cảm xúc EMOJI-SENT    (Variant III)
    """

    def emo_rep(e, data):
        if variant == "remove":
            return " "
        k = e.replace("\ufe0f", "")
        if variant == "sent" and k in MAP:
            return " " + MAP[k] + " "
        name = data["en"].strip(":").replace(" ", "_").replace("-", "_").lower()
        return " " + name + " "

    text = emoji.replace_emoji(text, replace=emo_rep)
    for pat, sent, tag in EMOTICON_SENT:
        rep = " " if variant == "remove" else (" " + (sent if variant == "sent" else tag) + " ")
        text = re.sub(pat, rep, text)
    return text


def clean(text, variant):
    """Làm sạch: xử lý emoji, chữ thường, bỏ URL/@mention/#, bỏ ký tự không phải chữ cái,
    tách từ, bỏ stop-words và lemmatization (WordNet)."""
    t = handle(text, variant).lower()
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = t.replace("#", " ")
    t = re.sub(r"[^a-z_\s]", " ", t)
    toks = [LEM.lemmatize(w) for w in word_tokenize(t) if w not in STOP and len(w) > 1]
    return " ".join(toks)


if __name__ == "__main__":
    for s in [
        "I ❤️ flying @VirginAmerica. ☺️👍",
        "@united you lost my bag :( 😡 http://t.co/x",
        "great flight :) 😍🙏 #love",
    ]:
        print(s)
        for v in ("remove", "builtin", "sent"):
            print("  ", v, "->", clean(s, v))
