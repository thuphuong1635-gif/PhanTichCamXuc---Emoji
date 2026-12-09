# Từ điển emoji -> từ cảm xúc (EMOJI-SENT): tự xây dựng, mô phỏng ý tưởng EMOJIXT của bài [1].
# Gán thủ công dựa trên ý nghĩa của emoji, KHÔNG dựa vào nhãn của dữ liệu (tránh rò rỉ nhãn).
POS_LOVE = "love"
MAP = {}


def add(word, chars):
    for c in chars:
        MAP[c] = word


add("thanks", "🙏")
add("funny", "😂😆😹")
add("airplane", "✈✈️🛫🛬")
add("sad", "😭😢😔😞😥💔😿")
add("good", "👍👌☀☀️🌞")
add("angry", "😡😠😤🤬")
add("happy", "😊😁😃😄😀☺☺️😺😸🙂😅")
add("great", "👏🙌🎉💯⭐🌟")
add("love", "❤❤️💙💗💕💝♥♥️💜💚💛😍😘😻💖💓")
add("playful", "😉😜😝😛😏")
add("peace", "✌✌️")
add("upset", "😩😫😖😣😓")
add("annoyed", "😒🙄😑")
add("bad", "👎💩")
add("help", "🆘")
add("confused", "😕😳")
add("indifferent", "😐")
add("cool", "😎")
add("scared", "😱😨")
add("no", "🙅")
add("cold", "❄❄️")
EMOTICON_SENT = [  # (regex, từ cảm xúc cho EMOJI-SENT, thẻ mô tả cho từ điển có sẵn)
    (r"<3", "love", "heart"),
    (r"(?<!\w)(?:[:=8][\'-]?\){1,}|\^_\^|[:=8][\'-]?D)(?!\w)", "happy", "smiley_face"),
    (r"(?<!\w)[:;=][\'-]?\({1,}|:'\(|T_T", "sad", "frowning_face"),
    (r"(?<!\w);[\'-]?[)pP]+(?!\w)|(?<!\w):[\'-]?[pP](?!\w)", "playful", "winking_face"),
    (r"(?<!\w)(?:[:=][\'-]?[/\\|]|-_-)(?!\w)", "annoyed", "skeptical_face"),
]
