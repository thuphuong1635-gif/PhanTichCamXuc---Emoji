"""Dựng tiểu luận (DOCX) rồi xuất PDF. Số trang của mục lục được lấy từ chính bản PDF (dựng 3 lượt).

Chạy:  python report/build_docx.py
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
import pandas as pd  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

from docx_lib import Builder, _set_font  # noqa: E402

FIG, SS, RES = ROOT / "figures", ROOT / "screenshots", ROOT / "results"
OUT_DIR = ROOT / "docs"
OUT_DIR.mkdir(exist_ok=True)
DOCX = OUT_DIR / "TieuLuan_PhanTichCamXuc_Emoji_NguyenThiThuPhuong_v6.docx"

agg = pd.read_csv(RES / "agg.csv")
diffs = pd.read_csv(RES / "diffs.csv")
leak = pd.read_csv(RES / "leak.csv").set_index("model")
perclass = json.load(open(RES / "perclass.json"))
stats = json.load(open(RES / "stats.json"))
ORD = ["I: bỏ emoji, không SMOTE", "I+SMOTE: bỏ emoji, có SMOTE (đối chứng)", "II: từ điển có sẵn + SMOTE", "III: EMOJI-SENT + SMOTE", "II-: từ điển có sẵn, không SMOTE", "III-: EMOJI-SENT, không SMOTE"]
SHORT = ["I", "I + SMOTE (đối chứng)", "II", "III", "II (không SMOTE)", "III (không SMOTE)"]
M4 = ["MNB", "LR", "SVM", "RF"]


def vn(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def vint(n):
    return f"{n:,}".replace(",", ".")


def row(feat, model, cfg):
    return agg[(agg.feat == feat) & (agg.model == model) & (agg.config == cfg)].iloc[0]


def pm(m, s):
    return f"{vn(m * 100)} ± {vn(s * 100)}"


# ============================================================================ NỘI DUNG
def cover(B):
    d = B.doc
    par = d.add_paragraph()
    par.paragraph_format.space_after = Pt(0)
    par.paragraph_format.line_spacing = 1.0
    B.anchor_background(par, ROOT / "report/assets/cover_border.png")

    def line(text, size, bold=False, italic=False, before=0, after=0, color=None):
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(after)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(text)
        _set_font(r, size=size, bold=bold, italic=italic, color=color)
        return p

    line("TRƯỜNG ĐẠI HỌC QUY NHƠN", 13, before=8)
    line("KHOA SƯ PHẠM", 13, bold=True, after=2)
    line("Trách nhiệm - Chuyên nghiệp - Chất lượng - Sáng tạo - Nhân văn", 12, italic=True)
    lp = d.add_paragraph()
    lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lp.paragraph_format.space_before = Pt(40)
    lp.paragraph_format.space_after = Pt(0)
    lp.add_run().add_picture(str(ROOT / "report/assets/logo_qnu.png"), width=Cm(5.0))
    red = RGBColor(0xC0, 0x00, 0x00)
    line("BÁO CÁO CUỐI KÌ", 28, bold=True, before=70, color=red)
    line("HỌC PHẦN NHẬP MÔN HỌC MÁY", 26, bold=True, color=red)
    line("ỨNG DỤNG HỌC MÁY PHÂN TÍCH ĐÁNH GIÁ NGƯỜI DÙNG CÓ CHỨA EMOJI", 13, bold=True, italic=True, before=12)

    def info(parts, before=0):
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(1.2)
        p.paragraph_format.space_before = Pt(before)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.2
        from docx.enum.text import WD_TAB_ALIGNMENT

        p.paragraph_format.tab_stops.add_tab_stop(Cm(4.9), WD_TAB_ALIGNMENT.LEFT)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(10.4), WD_TAB_ALIGNMENT.LEFT)
        for txt, b in parts:
            r = p.add_run(txt)
            _set_font(r, size=13, bold=b)

    info([("Họ và tên sinh viên\t: ", False), ("Nguyễn Thị Thu Phương", True)], before=60)
    info([("Mã sinh viên\t: ", False), ("4651130021", True), ("\tLớp : ", False), ("Sư phạm Tin học K46", True)])
    info([("Ngành\t: ", False), ("Sư phạm Tin học", True), ("\tKhoa : ", False), ("Sư phạm", True)])
    info([("Giảng viên hướng dẫn : ", False), ("TS. Lê Quang Hùng", True)])
    line("Quy Nhơn, Tháng 12/2026", 13, bold=True, italic=True, before=40)
    B.pagebreak()


def front_matter(B, pages):
    B.title_center("Mục lục")
    for lv, text in B.toc_prev:
        B.toc_line(text, pages.get(("h", text), "0"), lv, bold=(lv == 1))
    B.pagebreak()
    B.title_center("Mục lục hình ảnh")
    for n, cap in B.figs_prev:
        B.toc_line(f"Hình {n}: {cap}", pages.get(("Hình", n), "0"), 1)
    B.pagebreak()
    B.title_center("Mục lục bảng")
    for n, cap in B.tabs_prev:
        B.toc_line(f"Bảng {n}: {cap}", pages.get(("Bảng", n), "0"), 1)
    B.pagebreak()


def content(B):
    R = B.ref
    S = stats
    # ------------------------------------------------------------------ 1
    B.h(1, "1. Giới thiệu")
    B.p("Sentiment Analysis (phân tích cảm xúc, hay opinion mining) là một nhánh của Natural Language Processing (NLP), dùng để nhận dạng, phân tích và phân loại cảm xúc, ý kiến chủ quan từ văn bản, giọng nói hoặc video^[2]^. Mục tiêu chính là xác định thái độ của người viết về một chủ đề cụ thể, thường được phân thành ba nhóm: tích cực, tiêu cực và trung lập^[1]^.")
    B.p("Trên mạng xã hội, bên cạnh chữ viết, người dùng còn dùng nhiều emoji (ví dụ 😊, 👍, ❤️) và emoticon (ví dụ :) hoặc :() để biểu đạt thái độ. Khan và cộng sự^[1]^ nhận thấy emoji thường truyền tải ý kiến rõ ràng hơn phần văn bản, nhưng nhiều nghiên cứu vẫn loại bỏ chúng ngay ở bước tiền xử lý. Báo cáo này tập trung vào bài toán **phân tích đánh giá người dùng có chứa emoji**, dựa trên nghiên cứu thực nghiệm của Khan và cộng sự (2025)^[1]^ và bài khảo sát của Alahmadi và cộng sự (2025)^[2]^; toàn bộ thực nghiệm được em tự chạy bằng Python trên bộ dữ liệu Twitter US Airline Sentiment.")
    B.h(2, "1.1. Nghiên cứu nước ngoài")
    B.p("Theo khảo sát^[2]^, các nghiên cứu quốc tế đi từ học máy truyền thống và phương pháp dựa trên từ điển, qua học sâu, đến học chuyển giao với các mô hình Transformer. Một số kết quả tiêu biểu được trích dẫn: Pang và cộng sự dùng SVM với đặc trưng bag-of-words đạt 82,9% trên bộ IMDb; Socher và cộng sự dùng Recursive Neural Tensor Network đạt 85,4% (nhị phân) và 80,7% (nhiều mức) trên Stanford Sentiment Treebank; Tripathy và cộng sự kết hợp Naïve Bayes với SVM đạt 88,94% trên IMDb; ở nhóm học sâu, Dong và cộng sự đạt 91,96% trên IMDb với caps-BiLSTM; ở nhóm học chuyển giao, Prottasha và cộng sự đạt 94,15% cho tiếng Bangla bằng BERT kết hợp CNN-BiLSTM.")
    B.p("Riêng với emoji, các công trình được tổng hợp trong bài^[1]^ gồm: Alfreihat và cộng sự xây dựng từ điển cảm xúc emoji Emo-SL cho tweet tiếng Ả Rập (222 emoji phổ biến, tính từ 58.000 tweet); Liu và cộng sự dùng CEmo-LSTM với emoji embedding cho dữ liệu Weibo trong đại dịch COVID-19; Li và cộng sự dùng Bi-LSTM kết hợp vector hóa emoji cho bình luận vi blog; Fernández-Gavilanes và cộng sự dùng Emojipedia, CLDR, iEmoji để xây dựng từ điển cảm xúc emoji không giám sát; Surikov và cộng sự dùng emoji, emoticon và dấu câu với Word2vec, đạt 91% độ chính xác trên tiếng Nga. Với dữ liệu hãng hàng không Mỹ, các nghiên cứu của Prabhakar, Patel, Rane và Kumar, Rahat và cộng sự không khai thác emoji; Rahat và cộng sự còn loại bỏ chúng khi tiền xử lý.")
    B.p("Các thách thức còn tồn tại theo khảo sát^[2]^: quá khớp (overfitting), khác biệt giữa các miền dữ liệu, dữ liệu thưa và mất cân bằng, phần lớn dữ liệu là tiếng Anh, và thiên lệch (bias) của mô hình.")
    B.h(2, "1.2. Nghiên cứu trong nước")
    B.p("Tại Việt Nam, phân tích cảm xúc phát triển mạnh cùng với các bộ dữ liệu và mô hình ngôn ngữ dành riêng cho tiếng Việt. Nguyen và Nguyen^[13]^ công bố PhoBERT, mô hình ngôn ngữ tiền huấn luyện đơn ngữ đầu tiên quy mô lớn cho tiếng Việt, vượt các mô hình trước đó trên nhiều tác vụ xử lý ngôn ngữ tiếng Việt và được nhiều nghiên cứu sau này dùng làm mô hình nền. Ở mảng dữ liệu, Nguyen và cộng sự^[14]^ xây dựng UIT-VSFC, bộ ngữ liệu hơn 16.000 câu phản hồi của sinh viên được gán nhãn cảm xúc, là một chuẩn tham chiếu cho bài toán phân loại cảm xúc tiếng Việt.")
    B.p("Hai bài báo được chọn **không đề cập trực tiếp đến tiếng Việt** và cũng không có số liệu trong nước về emoji. Tuy vậy, khảo sát^[2]^ cho thấy nhiều hướng có thể làm tham chiếu cho tiếng Việt, vốn cũng là ngôn ngữ ít tài nguyên: học chuyển giao đa ngôn ngữ (mBERT, XLM-RoBERTa) cho các ngôn ngữ như Kurdish, Marathi, Bangla, Urdu; học xuyên ngôn ngữ cho tiếng Ba Tư; và các bộ phân loại dành cho tiếng Ả Rập. Các thách thức khi áp dụng cho tiếng Việt có thể suy ra từ những khó khăn chung của ngôn ngữ ít tài nguyên:")
    B.bul("Thiếu dữ liệu huấn luyện có gán nhãn chất lượng cao, đặc biệt là dữ liệu có chứa emoji.")
    B.bul("Đặc thù ngôn ngữ và văn hóa (cách diễn đạt, tiếng lóng, dấu thanh, ngữ cảnh) làm giảm khả năng chuyển giao của mô hình.")
    B.bul("Emoji thường bị coi là nhiễu và bị loại bỏ, như tình trạng được chỉ ra trong bài^[1]^.")
    B.h(2, "1.3. Tầm quan trọng và ứng dụng của phân tích cảm xúc")
    B.p("Phân tích cảm xúc ngày càng đóng vai trò quan trọng trong việc khai thác và hiểu dữ liệu người dùng. Theo khảo sát^[2]^, kỹ thuật này được ứng dụng trong nhiều lĩnh vực, và việc xử lý đúng emoji giúp nắm được sắc thái mà văn bản đơn thuần có thể bỏ sót^[1]^:", keep_next=True)
    B.bul("**Thương mại điện tử:** hiểu phản hồi khách hàng qua đánh giá và bình luận, tinh chỉnh chiến lược marketing và cải thiện trải nghiệm; Khan và cộng sự^[1]^ áp dụng cho đánh giá dịch vụ hàng không để hỗ trợ ra quyết định kinh doanh.")
    B.bul("**Tài chính:** theo dõi tâm lý thị trường từ tin tức và mạng xã hội để dự đoán biến động.")
    B.bul("**Y tế:** theo dõi xu hướng sức khỏe tinh thần qua ngôn ngữ trên mạng xã hội.")
    B.bul("**Quản lý khủng hoảng, thiên tai:** nắm bắt phản ứng công chúng và kiểm soát thông tin sai lệch.")
    B.bul("**Theo dõi mạng xã hội, giáo dục:** nắm bắt dư luận về sản phẩm, sự kiện, chính sách và cảm xúc của người học.")

    # ------------------------------------------------------------------ 2
    B.h(1, "2. Bài toán")
    B.h(2, "2.1. Định nghĩa ý kiến")
    B.p("Mục tiêu của phân tích cảm xúc không phải là phân tích cảm xúc của một cá nhân mà là phân tích tập hợp ý kiến từ nhiều người, từ đó rút ra phản ứng của khách hàng và mức độ hài lòng của họ về giá cả, chất lượng dịch vụ^[1]^. Do đó, việc định nghĩa chính xác một ý kiến là rất quan trọng.")
    B.p("Trong bài toán này, một “ý kiến” là một bình luận (đánh giá) của người dùng về sản phẩm, dịch vụ hoặc sự kiện, và bình luận có thể bao gồm cả chữ lẫn emoji/emoticon. Cảm xúc của một ý kiến được biểu diễn bằng một trong ba nhãn: **tích cực (Positive), trung lập (Neutral)** hoặc **tiêu cực (Negative)**^[1]^. Emoji đóng vai trò đặc biệt: chúng có thể truyền tải thông tin cảm xúc rõ ràng hơn văn bản, giúp phát hiện sắc thái và nâng cao độ chính xác phân loại.")
    B.h(2, "2.2. Các nhiệm vụ phân tích cảm xúc")
    B.p("Khảo sát^[2]^ nêu nhiều nhiệm vụ và mức độ phân tích khác nhau:", keep_next=True)
    B.bul("**Phân loại cảm xúc nhị phân và nhiều mức:** ví dụ phân loại tích cực/tiêu cực và phân loại chi tiết trên Stanford Sentiment Treebank.")
    B.bul("**Phân tích cảm xúc theo khía cạnh (ABSA):** xác định cảm xúc gắn với từng khía cạnh, gồm Aspect Category Detection và Opinion Target Expression.")
    B.bul("**Phân tích cảm xúc đa ngôn ngữ và xuyên ngôn ngữ:** hoạt động trên nhiều ngôn ngữ, kể cả ngôn ngữ ít tài nguyên.")
    B.bul("**Phân tích cảm xúc đa phương thức:** kết hợp văn bản, hình ảnh và âm thanh.")
    B.bul("**Phân tích cảm xúc theo mức câu và mức tài liệu**, trên nhiều miền dữ liệu như mạng xã hội, đánh giá sản phẩm, tin tức.")
    B.p("Báo cáo tập trung vào nhiệm vụ **phân loại cảm xúc ba lớp ở mức bình luận**, trong đó emoji được tận dụng như một nguồn thông tin cảm xúc.")
    B.h(2, "2.3. Phát biểu bài toán")
    B.p("Cho trước tập dữ liệu S = {(C₁, L₁), (C₂, L₂), ..., (Cₙ, Lₙ)}, trong đó:", keep_next=True)
    B.bul("Cᵢ là bình luận thứ i, biểu diễn dưới dạng chuỗi các từ **và có thể chứa emoji hoặc emoticon**.")
    B.bul("Lᵢ là nhãn cảm xúc tương ứng của Cᵢ, thuộc tập {Positive, Neutral, Negative}.")
    B.p("Mục tiêu: xây dựng một hàm g để xác định nhãn cảm xúc L của một bình luận C bất kỳ dựa trên tập dữ liệu S:", keep_next=True)
    B.eq(r"L = g(C, S)")
    B.p("Input: một bình luận C của người dùng, có thể gồm cả văn bản và emoji (ví dụ “I ❤️ flying 😊 👍”, lấy từ ví dụ của bài^[1]^).", indent=False, left=1.27)
    B.p("Output: nhãn cảm xúc L phù hợp nhất với bình luận C.", indent=False, left=1.27)
    B.p("Bài toán có ba lớp và dữ liệu mất cân bằng nên cần cân bằng dữ liệu; đồng thời phải quyết định cách biểu diễn emoji để mô hình tận dụng được thông tin cảm xúc^[1]^.")

    # ------------------------------------------------------------------ 3
    B.h(1, "3. Các kỹ thuật và mô hình")
    B.p("Mục này trình bày các kỹ thuật và mô hình được sử dụng hoặc mô tả trong hai bài báo^[1]^ và^[2]^. Các kỹ thuật được dùng trực tiếp trong thực nghiệm là của bài^[1]^; bài^[2]^ cung cấp bối cảnh và đánh giá chung. Mỗi kỹ thuật và mô hình đều có hình minh họa; với Naïve Bayes, Logistic Regression, SVM và Random Forest, hình được vẽ từ chính mô hình em đã huấn luyện trên dữ liệu thật.")
    B.h(2, "3.1. Các kỹ thuật")
    B.h(3, "3.1.1. TF-IDF")
    B.p("__TF-IDF (Term Frequency - Inverse Document Frequency)__ là kỹ thuật phổ biến trong NLP để đánh giá tầm quan trọng của một từ trong một tài liệu so với một tập hợp tài liệu. Kỹ thuật này chuyển văn bản thành vector số để làm đầu vào cho các mô hình học máy^[1]^. Khảo sát^[2]^ cũng xếp TF-IDF vào nhóm kỹ thuật chọn đặc trưng nhằm giảm tình trạng dữ liệu thưa.", indent=True)
    B.lead("TF (Term Frequency): tần suất xuất hiện của từ t trong tài liệu d:")
    B.eq(r"\mathrm{TF}(t,d)=\frac{\text{số lần từ } t \text{ xuất hiện trong } d}{\text{tổng số từ trong } d}")
    B.lead("IDF (Inverse Document Frequency): độ nghịch đảo tần suất tài liệu:")
    B.eq(r"\mathrm{IDF}(t)=\log\left(\frac{N}{1+\mathrm{DF}(t)}\right)")
    B.bul("N: tổng số tài liệu trong tập dữ liệu.")
    B.bul("DF(t): số tài liệu chứa từ t; cộng 1 ở mẫu số để tránh chia cho 0.")
    B.p("IDF giúp giảm trọng số của những từ phổ biến (như “and”, “the”) và tăng trọng số của các từ mang tính đặc trưng. Giá trị cuối cùng:", keep_next=True)
    B.eq(r"\mathrm{TF\text{-}IDF}(t,d)=\mathrm{TF}(t,d)\times\mathrm{IDF}(t)")
    B.p("Trong thực nghiệm, thư viện scikit-learn dùng biến thể làm trơn idf(t) = ln((1+N)/(1+DF(t))) + 1 rồi chuẩn hóa độ dài vector theo chuẩn L2. Hình " + str(R("fig_tfidf")) + " minh họa việc tạo vector TF-IDF cho một tweet đã làm sạch.")
    B.fig(FIG / "fig_tfidf.png", "Kỹ thuật TF-IDF", "fig_tfidf", width=15.0)
    B.h(3, "3.1.2. Transformer")
    B.p("__Transformer__ là kiến trúc mạng nơ-ron sâu ra đời năm 2017 qua bài báo “Attention Is All You Need” của Vaswani và cộng sự^[9]^. Khác với RNN và LSTM xử lý tuần tự, Transformer dùng cơ chế **self-attention** để học ngữ cảnh toàn cục của chuỗi, nhờ đó huấn luyện song song và xử lý tốt chuỗi dài. Theo bài^[1]^, BERT-base xây dựng trên Transformer với 12 tầng encoder, mỗi tầng 768 đơn vị ẩn. Phép tính chú ý được viết là:", keep_next=True)
    B.eq(r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V")
    B.p("với Q, K, V là các ma trận truy vấn, khóa và giá trị. Kiến trúc Transformer gồm hai thành phần chính:", keep_next=True)
    B.bul("**Encoder:** chuyển đầu vào (chuỗi văn bản) thành các biểu diễn số (vector) theo ngữ cảnh; mỗi tầng gồm multi-head self-attention và mạng truyền thẳng, kèm Add & Norm.")
    B.bul("**Decoder:** dựa trên biểu diễn từ encoder và thông tin đã sinh trước đó để tạo đầu ra.")
    B.p("Theo khảo sát^[2]^, các mô hình Transformer được tiền huấn luyện bằng mục tiêu tự giám sát; RoBERTa tăng kích thước mô hình, dữ liệu và bỏ bước dự đoán câu kế tiếp của BERT; ALBERT giảm số tham số; T5 thống nhất mọi tác vụ NLP theo dạng văn bản sang văn bản. Nhờ vậy học chuyển giao bằng mô hình tiền huấn luyện được đánh giá là chiến lược tổng quát hóa hiệu quả nhất, đặc biệt với ngôn ngữ ít tài nguyên.")
    B.fig(FIG / "fig_transformer.png", "Kiến trúc Transformer (encoder - decoder)", "fig_transformer", width=11.5)
    B.h(3, "3.1.3. Word2Vec")
    B.p("__Word2Vec__ (Mikolov và cộng sự^[11]^) biểu diễn mỗi từ bằng một vector thực (embedding) sao cho các từ có ngữ cảnh gần nhau có vector gần nhau. Bài^[1]^ dùng Word2Vec 300 chiều để trích xuất đặc trưng cho các mô hình học máy. Word2Vec có hai kiến trúc (Hình " + str(R("fig_word2vec")) + "):", keep_next=True)
    B.bul("**CBOW (Continuous Bag of Words):** dự đoán từ đích w(t) dựa trên các từ ngữ cảnh; hàm mất mát là −log P(w(t) | ngữ cảnh).")
    B.bul("**Skip-gram:** dự đoán các từ ngữ cảnh dựa trên từ đích; hàm mất mát là −Σ log P(ngữ cảnh | w(t)).")
    B.p("Vector của một tweet được tính bằng trung bình vector các từ của tweet đó.")
    B.fig(FIG / "fig_word2vec.png", "Hai kiến trúc của Word2Vec: CBOW và Skip-gram", "fig_word2vec", width=14.5)
    B.h(3, "3.1.4. SMOTE")
    B.p("__SMOTE (Synthetic Minority Over-sampling Technique)__^[8]^ là kỹ thuật cân bằng dữ liệu bằng cách **tạo mẫu tổng hợp** cho lớp thiểu số thay vì nhân bản mẫu cũ. Với mỗi mẫu xᵢ của lớp thiểu số, thuật toán chọn ngẫu nhiên một trong k láng giềng gần nhất cùng lớp x_nn rồi sinh mẫu mới trên đoạn thẳng nối hai điểm:", keep_next=True)
    B.eq(r"x_{\mathrm{new}}=x_i+\lambda\,(x_{nn}-x_i),\qquad \lambda\sim U(0,1)")
    B.p("Tập dữ liệu trong bài^[1]^ mất cân bằng nên tác giả dùng SMOTE để giúp huấn luyện hiệu quả và giảm quá khớp; khảo sát^[2]^ xếp tăng cường dữ liệu vào nhóm chiến lược tổng quát hóa quan trọng. Hình " + str(R("fig_smote")) + " minh họa nguyên lý của SMOTE.")
    B.fig(FIG / "fig_smote.png", "Nguyên lý của SMOTE: sinh mẫu mới bằng nội suy giữa các lân cận cùng lớp", "fig_smote", width=14.5)
    B.h(2, "3.2. Mô hình")
    B.p("Bài^[1]^ so sánh bốn mô hình học máy (SVM, Logistic Regression, Random Forest, Multinomial Naïve Bayes) với mô hình học sâu BERT-base. Theo khảo sát^[2]^, các nhóm phương pháp có đặc điểm như Bảng " + str(R("tab_groups")) + ".")
    B.table(["Khía cạnh", "Học máy truyền thống", "Học sâu", "Học chuyển giao"],
            [["Độ chính xác", "Trung bình, phụ thuộc dữ liệu và kỹ thuật đặc trưng", "Cao khi đủ dữ liệu gán nhãn", "Rất cao trên nhiều miền và tác vụ"],
             ["Chi phí tính toán", "Thấp", "Cao, nhất là khi huấn luyện", "Rất cao do tiền huấn luyện và tinh chỉnh"],
             ["Khả năng giải thích", "Trung bình (ví dụ trọng số SVM)", "Thấp, thường là hộp đen", "Thấp, khó diễn giải"],
             ["Yêu cầu dữ liệu", "Cần dữ liệu có nhãn", "Cần tập dữ liệu có nhãn lớn", "Hiệu quả với ít dữ liệu có nhãn"]],
            [3.2, 4.3, 4.2, 4.3], "So sánh các nhóm phương pháp phân tích cảm xúc^[2]^", "tab_groups", align=["left"] * 4)
    B.h(3, "3.2.1. Mô hình thuật toán Naïve Bayes")
    B.p("__Naïve Bayes__ là thuật toán học máy dựa trên định lý Bayes, mạnh cho phân tích dữ liệu văn bản và bài toán phân loại nhiều lớp^[1]^. Mô hình có tên “Naïve” (ngây thơ) vì giả định các đặc trưng độc lập với nhau, điều này hiếm khi đúng trong thực tế. Định lý Bayes dùng để tính xác suất có điều kiện:", keep_next=True)
    B.eq(r"P(A\mid B)=\frac{P(B\mid A)\,P(A)}{P(B)}")
    B.bul("**P(A|B):** xác suất xảy ra A khi biết B đã xảy ra (posterior).")
    B.bul("**P(B|A):** xác suất xảy ra B khi biết A đã xảy ra (likelihood).")
    B.bul("**P(A), P(B):** xác suất tiên nghiệm của A và của B (prior, evidence).")
    B.p("Có nhiều biến thể (Bernoulli, Multinomial, Gaussian); bài^[1]^ dùng **Multinomial Naïve Bayes (MNB)** với vector đặc trưng là số lần xuất hiện của từ. Với phân tích cảm xúc, nhãn được chọn là nhãn c có xác suất hậu nghiệm lớn nhất:", keep_next=True)
    B.eq(r"\hat{c}=\arg\max_{c}\; P(c)\prod_{t\in d}P(t\mid c)")
    B.p("Theo khảo sát^[2]^, Naïve Bayes xử lý nhanh tập dữ liệu lớn nhưng giả định độc lập có thể gây thiên lệch về các lớp chiếm ưu thế. Hình " + str(R("fig_nb")) + " minh họa cách mô hình em huấn luyện chấm điểm tweet “lost bag sad angry”: log P(t | c) lấy trực tiếp từ mô hình, cộng với tiên nghiệm rồi chuẩn hóa bằng softmax.")
    B.fig(FIG / "fig_naive_bayes.png", "Mô hình thuật toán Naïve Bayes (số liệu từ mô hình đã huấn luyện)", "fig_nb", width=15.0)
    B.h(3, "3.2.2. Mô hình hồi quy Logistic Regression")
    B.p("__Logistic Regression__ là thuật toán học có giám sát dùng để giải bài toán phân loại. Mặc dù tên gọi có từ “hồi quy”, mô hình không dự đoán giá trị liên tục như hồi quy tuyến tính mà dự đoán xác suất một mẫu thuộc về một lớp. Bài toán nhị phân dùng hàm sigmoid:", keep_next=True)
    B.eq(r"y=f(s)=\frac{1}{1+e^{-s}},\qquad s=b+\mathbf{w}^{\top}\mathbf{x}")
    B.p("Bài^[1]^ dùng **hồi quy logistic đa thức (multinomial)** cho bài toán ba lớp, tức mở rộng sang hàm softmax:", keep_next=True)
    B.eq(r"P(y=k\mid \mathbf{x})=\frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}},\qquad z_k=b_k+\mathbf{w}_k^{\top}\mathbf{x}")
    B.p("Mô hình đơn giản, hiệu quả và hoạt động rất tốt với đầu vào TF-IDF hoặc Word2Vec^[1]^. Hình " + str(R("fig_lr")) + " gồm đường sigmoid (trái) và ví dụ softmax ba lớp với các giá trị z thật của mô hình đã huấn luyện (phải).")
    B.fig(FIG / "fig_logistic.png", "Mô hình hồi quy Logistic Regression", "fig_lr", width=14.5)
    B.h(3, "3.2.3. Mô hình Support Vector Machine")
    B.p("__Support Vector Machine (SVM)__^[15]^ là thuật toán học có giám sát mạnh mẽ cho cả phân loại và hồi quy; SVM tìm siêu phẳng tối ưu để phân tách các lớp. Siêu phẳng tuyến tính có phương trình:", keep_next=True)
    B.eq(r"\mathbf{w}^{\top}\mathbf{x}+b=0")
    B.p("Với dữ liệu không tách tuyến tính hoàn toàn, bài toán tối ưu với ràng buộc mềm (soft margin) là:", keep_next=True)
    B.eq(r"\min_{\mathbf{w},b,\xi}\ \frac{1}{2}\lVert\mathbf{w}\rVert^{2}+C\sum_{i=1}^{l}\xi_i,\qquad y_i(\mathbf{w}^{\top}\mathbf{x}_i+b)\ge 1-\xi_i,\ \ \xi_i\ge 0")
    B.p("Trong đó w là vector trọng số, b là sai số điều chỉnh (bias), ξᵢ là biến bù và C là hệ số phạt. Trong bài^[1]^, SVM giải bài toán nhiều lớp bằng cách kết hợp nhiều bộ phân loại nhị phân; theo khảo sát^[2]^, SVM hiệu quả trên tập dữ liệu vừa và nhỏ nhưng tốn tính toán và cần điều chỉnh tham số cẩn thận. Để dễ hình dung, Hình " + str(R("fig_svm")) + " rút gọn vector TF-IDF của 180 tweet thật xuống hai đặc trưng (điểm từ tiêu cực, điểm từ tích cực) rồi huấn luyện SVM tuyến tính trên không gian hai chiều này.")
    B.fig(FIG / "fig_svm.png", "Mô hình Support Vector Machine (siêu phẳng, lề và các vector hỗ trợ)", "fig_svm", width=12.0)
    B.h(3, "3.2.4. Mô hình Random Forest")
    B.p("__Random Forest__ (RF)^[16]^ là phương pháp học máy tập hợp (ensemble): phân loại mẫu chưa biết dựa trên dự đoán của nhiều bộ phân loại được huấn luyện riêng biệt^[1]^. Nền tảng của RF là nhiều cây quyết định, mỗi cây học trên một tập con dữ liệu lấy mẫu có hoàn lại (**bootstrap aggregating**); ở mỗi nút chỉ xét một phần ngẫu nhiên các đặc trưng (**random subspace**) để giảm tương quan giữa các cây. Với tập các cây T₁, T₂, …, T_k, dự đoán cho đầu vào x là:", keep_next=True)
    B.eq(r"\hat{y}=\mathrm{mode}\{T_1(x),T_2(x),\ldots,T_k(x)\}\quad(\text{phân loại}),\qquad \hat{y}=\frac{1}{k}\sum_{i=1}^{k}T_i(x)\quad(\text{hồi quy})")
    B.p("RF hiệu quả với đặc trưng văn bản nhiều chiều như TF-IDF, giảm quá khớp nhờ lấy trung bình nhiều cây nên hữu ích cho dữ liệu nhiễu như tweet^[1]^; theo khảo sát^[2]^ các phương pháp ensemble giảm phương sai nhưng thường khó giải thích. Hình " + str(R("fig_rf")) + " vẽ ba cây thật (hai tầng đầu) trong rừng 100 cây em đã huấn luyện và kết quả bỏ phiếu cho tweet “lost bag sad angry”.")
    B.fig(FIG / "fig_random_forest.png", "Mô hình Random Forest (các cây và kết quả bỏ phiếu đa số)", "fig_rf", width=15.0)
    B.h(3, "3.2.5. Mô hình BERT")
    B.p("__BERT (Bidirectional Encoder Representations from Transformers)__^[10]^ là mô hình ngôn ngữ tiền huấn luyện lớn dựa trên kiến trúc Transformer, dùng cho nhiều tác vụ NLP^[1]^. Điểm chính của BERT là hiểu ngữ cảnh cả phía trước lẫn phía sau của từ đang xét nhờ huấn luyện hai chiều:", keep_next=True)
    B.bul("**Hai chiều (Bidirectional):** mỗi token “nhìn” toàn bộ câu qua cơ chế self-attention.")
    B.bul("**Masked Language Model (MLM):** che ngẫu nhiên một số token và dự đoán lại từ ngữ cảnh còn lại.")
    B.bul("**Next Sentence Prediction (NSP):** dự đoán hai câu có liên tiếp nhau hay không.")
    B.bul("**Tinh chỉnh (fine-tune):** thêm một lớp phân loại lên trạng thái ẩn của token [CLS] để dùng cho phân tích cảm xúc.")
    B.p("Bài^[1]^ dùng kiến trúc **BERT-base** (12 tầng encoder, 768 đơn vị ẩn) và các bước dự đoán: tách token; ánh xạ sang ID theo từ vựng; tạo attention mask; lấy embedding; cho qua 12 tầng; lấy trạng thái ẩn của [CLS] để tính logits rồi softmax, huấn luyện bằng mất mát cross-entropy:", keep_next=True)
    B.eq(r"\hat{\mathbf{y}}=\mathrm{softmax}(W\mathbf{h}_{\mathrm{CLS}}+\mathbf{b}),\qquad \mathcal{L}=-\sum_{i=1}^{C}y_i\log\hat{y}_i")
    B.p("Lưu ý rằng từ vựng WordPiece của BERT gốc không bao phủ nhiều emoji, nên thay emoji bằng từ (cách II, III) giúp mô hình “đọc” được thông tin này. Hình " + str(R("fig_bert")) + " minh họa luồng xử lý của BERT-base cho một tweet đã thay emoji bằng từ.")
    B.fig(FIG / "fig_bert.png", "Mô hình BERT", "fig_bert", width=14.5)

    # ------------------------------------------------------------------ 4
    B.h(1, "4. Phương pháp")
    B.p("Phương pháp theo bài^[1]^ gồm bốn bước chính (Hình " + str(R("fig_pipeline")) + "): tiền xử lý dữ liệu, trích xuất đặc trưng, huấn luyện mô hình và dự đoán cảm xúc. Điểm khác biệt là bước xử lý emoji được tích hợp để tận dụng thông tin cảm xúc thay vì loại bỏ.")
    B.fig(FIG / "fig_pipeline.png", "Các bước thực hiện phân tích cảm xúc cho bình luận có emoji", "fig_pipeline", width=15.5)
    B.h(2, "4.1. Tiền xử lý dữ liệu")
    B.p("Các bước xử lý, theo bài^[1]^:", keep_next=True)
    B.bul("**Tách từ (tokenization)** bằng bộ tách của NLTK.")
    B.bul("**Chuyển chữ thường**, loại bỏ URL, @mention, ký hiệu #, chữ số, ký hiệu đặc biệt và dấu câu bằng biểu thức chính quy.")
    B.bul("**Loại bỏ stop-words** bằng bộ công cụ NLTK.")
    B.bul("**Lemmatization:** đưa từ về dạng gốc bằng WordNetLemmatizer.")
    B.bul("**Xử lý emoji/emoticon:** loại bỏ hoặc thay thế theo chiến lược của từng biến thể.")
    B.p("Ba biến thể xử lý emoji của bài^[1]^: **Variant I** loại bỏ toàn bộ emoji/emoticon (coi là nhiễu) và không cân bằng dữ liệu; **Variant II** thay emoji bằng từ trong từ điển có sẵn và cân bằng dữ liệu bằng SMOTE; **Variant III** thay emoji bằng từ cảm xúc trong từ điển EMOJIXT và cân bằng bằng SMOTE. Bảng " + str(R("tab_emoji_ex")) + " minh họa cách thay thế; cách làm này cho phép mô hình xử lý emoji như các từ thông thường.")
    B.table(["Tweet gốc", "Từ điển có sẵn (Variant II)", "EMOJIXT (Variant III)"],
            [["I ❤️ flying 😊 👍", "I red_heart flying smiling_face thumbs_up", "I love flying happiness, like"],
             ["Follow me please this airline is beautiful 👏", "Follow me please this airline is beautiful clapping_hand", "Follow me please this airline is beautiful great"]],
            [4.6, 5.9, 5.5], "Ví dụ thay thế emoji bằng từ điển có sẵn và từ điển EMOJIXT^[1]^", "tab_emoji_ex", align=["left"] * 3)
    B.h(2, "4.2. Trích xuất đặc trưng")
    B.bul("**TF-IDF** và **Word2Vec (300 chiều)** cho các mô hình học máy (SVM, Logistic Regression, Random Forest, Multinomial Naïve Bayes).")
    B.bul("**BERT embedding** cho mô hình BERT-base: token được ánh xạ sang ID trong từ vựng, qua các tầng và cơ chế self-attention để tạo vector theo ngữ cảnh; hai token đặc biệt [CLS] và [SEP] dùng cho phân loại và phân tách câu.")
    B.p("Công cụ: TfidfVectorizer của scikit-learn^[12]^, gensim (Word2Vec) và thư viện transformers của Hugging Face cho BERT.")
    B.h(2, "4.3. Huấn luyện mô hình")
    B.p("Mô hình: SVM, Logistic Regression (đa thức), Random Forest, Multinomial Naïve Bayes và BERT-base. Quy trình huấn luyện:", keep_next=True)
    B.bul("Mô hình học máy: chia dữ liệu thành tập huấn luyện và kiểm thử theo tỷ lệ 80:20.")
    B.bul("BERT-base: chia 80:10:10 (huấn luyện, kiểm định, kiểm thử); độ dài đầu vào 80 token, batch size 16, 10 epoch, learning rate 3e-5, bộ tối ưu Adam^[1]^.")
    B.bul("Cân bằng dữ liệu bằng SMOTE **chỉ trên tập huấn luyện**.")
    B.p("Công cụ: NLTK^[17]^ (tách từ, stop-words, lemmatization), gói emoji (nhận diện và thay thế emoji), scikit-learn (TF-IDF và các mô hình), gensim (Word2Vec) và imbalanced-learn^[18]^ (SMOTE).")
    B.h(2, "4.4. Dự đoán cảm xúc")
    B.p("Với một bình luận mới, hệ thống thực hiện: (1) tiền xử lý; (2) thay emoji bằng từ theo từ điển đã chọn; (3) trích xuất đặc trưng; (4) đưa vào mô hình đã huấn luyện để dự đoán nhãn. Ví dụ minh họa (câu lấy từ bài^[1]^):", keep_next=True)
    B.bul("Input: “I ❤️ flying 😊 👍”")
    B.bul("Sau khi thay emoji bằng từ điển cảm xúc: “I love flying happiness, like”")
    B.bul("Output: Positive")

    # ------------------------------------------------------------------ 5
    B.h(1, "5. Thực nghiệm")
    B.p("Toàn bộ số liệu trong mục này do em tự chạy bằng mã Python trên bộ dữ liệu thật; số liệu của bài^[1]^ chỉ dùng để đối chiếu (Bảng " + str(R("tab_cmp")) + "). Mô hình BERT chưa chạy được trong môi trường thực hiện (xem Mục 5.4).")
    B.h(2, "5.1. Bộ dữ liệu")
    B.p("Nguồn: Twitter US Airline Sentiment^[3]^ (Kaggle: crowdflower/twitter-airline-sentiment). Kích thước: 14.640 dòng, 15 cột, trùng khớp với mô tả của bài^[1]^. Thực nghiệm chỉ dùng hai cột: text (nội dung tweet) và airline_sentiment (nhãn cảm xúc).")
    B.fig(SS / "c01_head.png", "Tập dữ liệu Twitter US Airline Sentiment (8 dòng đầu)", "fig_head", width=14.5)
    B.p("Ngoài bộ dữ liệu được dùng, Bảng " + str(R("tab_ds")) + " tổng hợp các nguồn dữ liệu liên quan đến phân tích cảm xúc có emoji, kèm nhận xét về mức độ phù hợp.")
    B.table(["Bộ dữ liệu", "Mô tả", "Mức độ phù hợp"],
            [["Twitter US Airline Sentiment (Kaggle)^[3]^", "Tweet về 6 hãng hàng không Mỹ, 3 nhãn cảm xúc", "Phù hợp và là bộ dữ liệu được dùng; khoảng 6% tweet có emoji"],
             ["Emoji Sentiment Ranking^[4]^", "Từ điển cảm xúc của 751 emoji, xây dựng từ hơn 1,6 triệu tweet 13 ngôn ngữ châu Âu do 83 người gán nhãn", "Phù hợp để làm từ điển emoji thay cho EMOJIXT; không phải bộ dữ liệu phân loại hoàn chỉnh"],
             ["SemEval-2018 Task 2^[6]^ và TweetEval^[7]^", "Dự đoán emoji cuối tweet với 20 nhãn emoji; TweetEval có 45.000 mẫu huấn luyện, 5.000 kiểm định, 50.000 kiểm thử và thêm tác vụ Sentiment", "Nhãn là emoji, không phải cảm xúc; phần Sentiment có thể lọc lấy các tweet chứa emoji"],
             ["Sentiment140 (Kaggle)^[5]^", "1,6 triệu tweet gán nhãn tự động bằng emoticon", "Không phù hợp: emoticon đã bị loại khỏi văn bản"]],
            [4.2, 6.2, 5.6], "Các bộ dữ liệu liên quan đến phân tích cảm xúc có emoji", "tab_ds", align=["left"] * 3)
    B.h(2, "5.2. Đánh giá số liệu")
    B.p("Thống kê dữ liệu:", indent=False, left=1.27, keep_next=True)
    B.bul("Thông tin chi tiết về dữ liệu:")
    B.fig(SS / "c02_info.png", "Thông tin chi tiết về bảng dữ liệu Twitter US Airline Sentiment", "fig_info", width=12.5)
    cls = S["cls"]
    n = S["n"]
    emo_cls = S["emo_cls"]
    B.table(["Thuộc tính", "Giá trị"],
            [["Số lượng tweet", vint(n)],
             ["Nhãn tiêu cực / trung lập / tích cực", f"{vint(cls['negative'])} ({vn(cls['negative'] / n * 100)}%) / {vint(cls['neutral'])} ({vn(cls['neutral'] / n * 100)}%) / {vint(cls['positive'])} ({vn(cls['positive'] / n * 100)}%)"],
             ["Số hãng hàng không", f"6 (nhiều nhất: United {vint(S['airlines']['United'])}; ít nhất: Virgin America {vint(S['airlines']['Virgin America'])})"],
             ["Độ dài tweet (số từ)", f"trung bình {vn(S['len_mean'])}; trung vị {int(S['len_median'])}; tối đa {S['len_max']}"],
             ["Tweet trùng nội dung", str(S["dups"])],
             ["Tweet có emoji hoặc emoticon", f"{S['emo_n']} ({vn(S['emo_n'] / n * 100)}%), trong đó {S['only_emoji_chars']} tweet có emoji Unicode"],
             ["Số loại emoji / số lần xuất hiện", f"{S['distinct_emoji']} loại / {S['emoji_occ']} lần"],
             ["Tweet có emoji theo nhãn (tiêu cực / trung lập / tích cực)", f"{emo_cls['negative']} / {emo_cls['neutral']} / {emo_cls['positive']}"]],
            [6.5, 9.5], "Thống kê bộ dữ liệu Twitter US Airline Sentiment (tính trực tiếp từ Tweets.csv)", "tab_stats", align=["left", "left"])
    B.bul("Phân bố nhãn và tỷ lệ tweet có emoji:")
    B.fig(FIG / "fig_data.png", "Phân bố nhãn và tỷ lệ tweet có emoji/emoticon theo từng nhãn", "fig_data", width=14.5)
    B.p("Dữ liệu mất cân bằng rõ rệt: lớp tiêu cực chiếm 62,7%. Số tweet có emoji (842 tweet, 5,8%) nhiều hơn một chút so với 794 mà bài^[1]^ báo cáo, vì em tính cả emoticon dạng ký tự như :) và :(. Emoji liên quan chặt chẽ đến nhãn: 14,6% tweet tích cực có emoji, trong khi tỷ lệ này chỉ là 6,4% ở nhóm trung lập và 3,3% ở nhóm tiêu cực. Điều này cho thấy emoji mang thông tin cảm xúc thật sự, nhưng vì chỉ chiếm khoảng 6% số tweet nên tác động lên độ chính xác tổng thể bị hạn chế.")
    rows = []
    for e, tot, ng, nu, po in S["top_emoji_by_class"]:
        rows.append([e, tot, ng, nu, po])
    B.table(["Emoji", "Số tweet chứa", "Tiêu cực", "Trung lập", "Tích cực"], rows, [2.2, 3.6, 3.4, 3.4, 3.4], "12 emoji phổ biến nhất và nhãn của các tweet chứa chúng", "tab_top_emoji", size=12)
    B.p("Bảng " + str(R("tab_top_emoji")) + " cho thấy mức “rõ nghĩa” rất khác nhau giữa các emoji: 😡 chỉ xuất hiện trong tweet tiêu cực (22/22), 👍 chủ yếu trong tweet tích cực (26/31), 🙏 không xuất hiện trong tweet tiêu cực nào, trong khi 😂 và 😭 phân tán và đa số rơi vào nhóm trung lập, tức là một emoji không phải lúc nào cũng cho biết cảm xúc.")
    B.bul("Độ dài của tweet:")
    B.fig(FIG / "fig_len.png", "Biểu đồ phân bố độ dài của tweet", "fig_len", width=12.5)
    B.bul("Tần suất xuất hiện của các từ phổ biến nhất (sau tiền xử lý, cách III):")
    B.fig(FIG / "fig_words.png", "Biểu đồ thể hiện tần suất xuất hiện của 20 từ phổ biến", "fig_words", width=12.5)
    B.bul("Cụm hai từ thường gặp nhất:")
    B.fig(FIG / "fig_bigrams.png", "Biểu đồ thể hiện tần suất xuất hiện của 20 cụm từ phổ biến", "fig_bigrams", width=12.5)
    B.p("Các từ như “thanks”, “love”, “happy”, “sad”, “angry” trong danh sách phổ biến chính là kết quả của bước thay emoji bằng từ cảm xúc, cho thấy thông tin của emoji đã được đưa vào không gian từ vựng của mô hình.")
    B.h(2, "5.3. Thiết lập thực nghiệm")
    B.p("**Môi trường.** Python 3.12; scikit-learn 1.9.1, imbalanced-learn, gensim, NLTK, emoji 2.16.0, pandas, numpy. Máy chạy 1 CPU, không GPU. Mã nguồn được sắp xếp theo thư mục (Bảng " + str(R("tab_struct")) + ") và có hướng dẫn chạy trong tập tin README.md.")
    B.p("**Chia tập dữ liệu:** 80% huấn luyện, 20% kiểm thử, có phân tầng theo nhãn, thực hiện **trước** mọi bước xử lý để tập kiểm thử luôn độc lập với tập huấn luyện; lặp lại với 4 hạt giống ngẫu nhiên (42, 1, 2, 3).")
    B.fig(SS / "c04_split.png", "Chia tập dữ liệu để huấn luyện và kiểm thử", "fig_split", width=13.5)
    B.p("Các bước thực nghiệm:", indent=False, left=1.27, keep_next=True)
    B.sub("a. Tiền xử lý:")
    B.bul("Xử lý emoji theo ba chiến lược: (a) bỏ emoji và emoticon; (b) thay bằng tên mô tả của gói emoji (ví dụ red_heart, thumbs_up); (c) thay bằng từ cảm xúc trong từ điển EMOJI-SENT.")
    B.fig(SS / "c05_handle.png", "Hàm xử lý emoji theo ba chiến lược và kết quả trên hai tweet ví dụ", "fig_handle", width=14.5)
    B.bul("Làm sạch văn bản: chữ thường, bỏ đường dẫn, @mention, ký tự #, bỏ ký tự không phải chữ cái; tách từ bằng NLTK; bỏ stop-words (198 từ của NLTK, giống bài^[1]^); lemmatization bằng WordNet.")
    B.fig(SS / "c06_clean.png", "Hàm làm sạch văn bản và lemmatization", "fig_clean", width=14.5)
    B.p("**Từ điển EMOJI-SENT.** Bài^[1]^ dùng từ điển EMOJIXT (250 emoji) nhưng từ điển này không công khai, nên em tự xây dựng từ điển EMOJI-SENT theo cùng ý tưởng: gán cho 78 ký hiệu emoji thường gặp trong dữ liệu một từ cảm xúc (ví dụ ❤️ → love, 😡 → angry, 👍 → good, 🙏 → thanks, 😢 → sad) và 5 quy tắc cho emoticon (ví dụ :) → happy, :( → sad). Việc gán dựa trên ý nghĩa của emoji, **không dựa vào nhãn của dữ liệu** nên không gây rò rỉ nhãn. Emoji không có trong từ điển được thay bằng tên mô tả như cách (b).")
    B.sub("b. Trích xuất đặc trưng:")
    B.bul("TF-IDF (tối đa 8.000 đặc trưng, chỉ học từ vựng trên tập huấn luyện).")
    B.fig(SS / "c07_tfidf.png", "Sử dụng TF-IDF để tạo vector đặc trưng cho mô hình học máy", "fig_tfidf_code", width=14.5)
    B.bul("Word2Vec 300 chiều (CBOW, cửa sổ 5, 10 epoch, chỉ huấn luyện trên tập huấn luyện; vector tweet là trung bình vector các từ).")
    B.fig(SS / "c08_w2v.png", "Trích xuất đặc trưng Word2Vec", "fig_w2v_code", width=14.5)
    B.sub("c. Cân bằng dữ liệu:")
    B.bul("SMOTE (k = 5) chỉ trên tập huấn luyện: mỗi lớp được đưa về cùng số mẫu với lớp lớn nhất; tập kiểm thử giữ nguyên.")
    B.fig(SS / "c09_smote.png", "Cân bằng dữ liệu bằng SMOTE trên tập huấn luyện", "fig_smote_code", width=13.5)
    B.sub("d. Huấn luyện mô hình:")
    B.bul("Multinomial Naïve Bayes (mặc định); Logistic Regression đa thức (max_iter = 1000); SVM tuyến tính LinearSVC (C = 1); Random Forest (100 cây). Multinomial Naïve Bayes chỉ dùng với TF-IDF vì vector Word2Vec có giá trị âm.")
    B.fig(SS / "c10_lr.png", "Huấn luyện mô hình Logistic Regression", "fig_tr_lr", width=13.0)
    B.fig(SS / "c10_nb.png", "Huấn luyện mô hình Naïve Bayes", "fig_tr_nb", width=13.0)
    B.fig(SS / "c10_svm.png", "Huấn luyện mô hình SVM", "fig_tr_svm", width=13.0)
    B.fig(SS / "c10_rf.png", "Huấn luyện mô hình Random Forest", "fig_tr_rf", width=13.0)
    B.bul("BERT-base: mã tinh chỉnh theo đúng siêu tham số của bài^[1]^ (độ dài 80 token, batch size 16, 10 epoch, learning rate 3e-5, chia 80:10:10) được viết trong tập tin bert_finetune.py nhưng **chưa chạy được** trong môi trường thực hiện (xem Mục 5.4).")
    B.fig(SS / "c14_bert.png", "Huấn luyện mô hình BERT (mã tinh chỉnh, chưa chạy)", "fig_tr_bert", width=14.5)
    B.p("**Sáu cấu hình thực nghiệm** (Bảng " + str(R("tab_cfg")) + "). Ngoài ba biến thể của bài^[1]^, em bổ sung cấu hình đối chứng “I + SMOTE” và hai cấu hình không SMOTE để tách riêng tác dụng của emoji khỏi tác dụng của SMOTE, điều mà bài^[1]^ không làm.")
    B.table(["Cấu hình", "Xử lý emoji", "Cân bằng dữ liệu"],
            [["I", "Bỏ emoji, emoticon", "Không"], ["I + SMOTE (đối chứng)", "Bỏ emoji, emoticon", "SMOTE"], ["II", "Tên mô tả của gói emoji", "SMOTE"],
             ["III", "Từ điển EMOJI-SENT", "SMOTE"], ["II (không SMOTE)", "Tên mô tả của gói emoji", "Không"], ["III (không SMOTE)", "Từ điển EMOJI-SENT", "Không"]],
            [5.0, 6.0, 5.0], "Các cấu hình thực nghiệm", "tab_cfg", align=["left", "left", "left"])
    B.fig(SS / "c12_models_fn.png", "Hàm khai báo các mô hình và hàm tính độ đo", "fig_models_fn", width=14.5)
    B.sub("e. Độ đo đánh giá:")
    B.p("Dựa trên TP, TN, FP, FN, các độ đo được dùng gồm:", indent=False, left=1.27, keep_next=True)
    B.eq(r"\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\qquad \mathrm{Precision}=\frac{TP}{TP+FP},\qquad \mathrm{Recall}=\frac{TP}{TP+FN}")
    B.eq(r"F_1=\frac{2\cdot \mathrm{Precision}\cdot \mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}},\qquad \text{Macro-}F_1=\frac{1}{3}\sum_{c=1}^{3}F_{1,c}")
    B.bul("**Macro-F1:** trung bình cộng F1 của ba lớp, không trọng số theo số mẫu, nên phản ánh khả năng nhận diện các lớp thiểu số (trung lập, tích cực) tốt hơn Accuracy khi dữ liệu mất cân bằng.")
    B.bul("**Accuracy trên tweet có emoji:** chỉ tính trên các tweet của tập kiểm thử có chứa emoji hoặc emoticon (khoảng 168 tweet mỗi lần chia). Vì hơn 94% tweet của tập kiểm thử không có emoji nên Accuracy tổng thể gần như không đổi khi chỉ xử lý emoji; độ đo này là cách trực tiếp nhất để kiểm tra việc xử lý emoji có hiệu quả hay không.")
    B.sub("f. Thí nghiệm kiểm tra rò rỉ dữ liệu:")
    B.p("Bài^[1]^ không nêu rõ SMOTE được áp dụng trước hay sau khi chia dữ liệu. Để kiểm tra ảnh hưởng, em chạy thêm quy trình “sai”: vector hóa toàn bộ dữ liệu, áp dụng SMOTE cho cả tập, rồi mới chia 80:20 (cấu hình III, TF-IDF). Khi đó tập kiểm thử chứa các mẫu tổng hợp được nội suy từ chính các mẫu trong tập huấn luyện.", indent=False, left=1.27)
    B.fig(SS / "c13_leaky.png", "Quy trình SMOTE trước khi chia tập (có rò rỉ) dùng để kiểm tra", "fig_leaky", width=14.5)
    B.table(["Thư mục / tập tin", "Vai trò"],
            [["README.md, requirements.txt", "Hướng dẫn cài đặt và chạy; danh sách thư viện"],
             ["data/Tweets.csv", "Bộ dữ liệu Twitter US Airline Sentiment (14.640 tweet)"],
             ["src/config.py, emoji_dict.py, preprocess.py", "Cấu hình đường dẫn; từ điển EMOJI-SENT; xử lý emoji và làm sạch văn bản"],
             ["src/run_experiments.py", "Chạy 6 cấu hình × 2 loại đặc trưng × 4 mô hình, kể cả thí nghiệm rò rỉ"],
             ["src/dataset_stats.py, aggregate_results.py", "Thống kê dữ liệu; tổng hợp kết quả 4 lần chia thành bảng CSV và hình"],
             ["src/train_models.py, demo_predict.py", "Huấn luyện 12 mô hình cho web; dự đoán thử các bình luận mới"],
             ["src/bert_finetune.py", "Tinh chỉnh BERT-base (cần GPU, chưa chạy)"],
             ["webapp/", "Ứng dụng web Flask: app.py, templates/, static/"],
             ["results/", "Kết quả thực nghiệm (JSON, CSV) và nhật ký chạy"],
             ["figures/, screenshots/, report/", "Hình trong báo cáo; ảnh chụp web và mã; tập lệnh dựng báo cáo"],
             ["docs/", "Báo cáo DOCX và PDF"]],
            [6.4, 9.6], "Cấu trúc thư mục mã nguồn", "tab_struct", align=["left", "left"], size=11)

    B.h(2, "5.4. Kết quả")
    B.p("**Kết quả chính (đặc trưng TF-IDF).** Bảng " + str(R("tab_acc")) + " và Bảng " + str(R("tab_f1")) + " trình bày Accuracy và Macro-F1 (%) theo trung bình ± độ lệch chuẩn qua 4 lần chia ngẫu nhiên; in đậm là giá trị cao nhất của từng mô hình.")

    def tab_main(metric_m, metric_s, caption, label):
        rows, bold = [], set()
        best = {m: max(range(6), key=lambda i: row("tfidf", m, ORD[i])[metric_m]) for m in M4}
        for i, cfg in enumerate(ORD):
            r_ = [SHORT[i]]
            for j, m in enumerate(M4):
                rr = row("tfidf", m, cfg)
                r_.append(pm(rr[metric_m], rr[metric_s]))
                if best[m] == i:
                    bold.add((i + 1, j + 1))
            rows.append(r_)
        B.table(["Cấu hình", "MNB", "LR", "SVM", "RF"], rows, [4.6, 2.9, 2.9, 2.9, 2.7], caption, label, bold_cells=bold)

    tab_main("acc_m", "acc_s", "Accuracy (%) trên tập kiểm thử, đặc trưng TF-IDF (trung bình ± độ lệch chuẩn, 4 lần chia)", "tab_acc")
    tab_main("f1_m", "f1_s", "Macro-F1 (%) trên tập kiểm thử, đặc trưng TF-IDF (trung bình ± độ lệch chuẩn, 4 lần chia)", "tab_f1")
    B.fig(FIG / "fig_acc.png", "Biểu đồ thể hiện độ chính xác của các mô hình", "fig_acc", width=13.5)
    B.fig(FIG / "fig_results.png", "Accuracy và Macro-F1 của các mô hình ở bốn cấu hình chính (TF-IDF)", "fig_results", width=15.5)
    B.p("Nhận xét: (1) Độ chính xác cao nhất đạt được là 78,2% (SVM, cấu hình “II (không SMOTE)”), thấp hơn đáng kể so với 85% (Random Forest) và 92% (BERT) mà bài^[1]^ công bố. (2) Khi so sánh cặp theo từng lần chia, xử lý emoji (III không SMOTE so với I) làm Accuracy tăng 0,3–0,5 điểm phần trăm ở cả bốn mô hình; mức tăng nhất quán ở 4/4 lần chia với Naïve Bayes, Logistic Regression và SVM, và 2/4 lần chia với Random Forest. Mức tăng này nhỏ nhưng ổn định. (3) Tác động của SMOTE phụ thuộc mô hình: Naïve Bayes hưởng lợi rất lớn (Accuracy +6,7 điểm, Macro-F1 +20,2 điểm) vì khi chưa cân bằng Macro-F1 của nó rất thấp (khoảng 50%); ngược lại với SVM, SMOTE làm giảm Accuracy 1,9 điểm và giảm cả Macro-F1.")
    B.p("**Hiệu quả của việc xử lý emoji trên các tweet có emoji.** Bảng " + str(R("tab_emo")) + " chỉ tính Accuracy trên các tweet kiểm thử có chứa emoji/emoticon (khoảng 168 tweet mỗi lần chia), nơi tác động của emoji thể hiện rõ nhất.")
    rows = []
    for i, cfg in enumerate(ORD):
        rows.append([SHORT[i]] + [pm(row("tfidf", m, cfg).emo_m, row("tfidf", m, cfg).emo_s) for m in M4])
    B.table(["Cấu hình", "MNB", "LR", "SVM", "RF"], rows, [4.6, 2.9, 2.9, 2.9, 2.7], "Accuracy (%) trên các tweet có emoji/emoticon của tập kiểm thử, đặc trưng TF-IDF", "tab_emo")
    B.p("Khi xử lý emoji thay vì bỏ, Accuracy trên tweet có emoji tăng rõ rệt: Logistic Regression từ 61,7% lên 71,0% (từ điển EMOJI-SENT) và 71,9% (tên mô tả) khi không dùng SMOTE; SVM từ 63,5% lên 69,8%; Random Forest từ 61,5% lên 68,6%; Naïve Bayes từ 49,9% lên 57,7%. Khi có SMOTE, so với đối chứng “I + SMOTE” Logistic Regression tăng từ 66,8% lên 71,6% (EMOJI-SENT) và 73,6% (tên mô tả). Đây là bằng chứng trực tiếp rằng emoji mang thông tin cảm xúc có ích, tuy độ lệch chuẩn khá lớn (khoảng 1–7 điểm) do tập con này chỉ có vài trăm mẫu.")
    B.fig(FIG / "fig_emoji_acc.png", "Accuracy trên các tweet có emoji khi bỏ emoji và khi thay emoji bằng từ cảm xúc", "fig_emoji_acc", width=13.0)
    B.fig(FIG / "fig_metrics.png", "Biểu đồ so sánh hiệu suất của các mô hình", "fig_metrics", width=13.0)
    B.p("**So sánh cặp để tách tác động của emoji khỏi SMOTE.** Bảng " + str(R("tab_diff")) + " trình bày chênh lệch trung bình của Accuracy (điểm phần trăm) giữa hai cấu hình trên cùng một lần chia; trong ngoặc là số lần chia (trên 4) mà cấu hình đầu cao hơn.")
    names = ["III - I+SMOTE (tác động emoji, cùng có SMOTE)", "III- - I (emoji, không SMOTE)", "I+SMOTE - I (tác động SMOTE)", "III - II (EMOJI-SENT vs từ điển có sẵn)"]
    rows = []
    for m in M4:
        r_ = [m]
        for nm in names:
            d = diffs[(diffs.feat == "tfidf") & (diffs.model == m) & (diffs.cmp == nm) & (diffs.metric == "acc")].iloc[0]
            sign = "+" if d["mean"] >= 0 else "−"
            r_.append(f"{sign}{vn(abs(d['mean']) * 100, 2)} ({int(d.wins)}/{int(d.n)})")
        rows.append(r_)
    B.table(["Mô hình", "Emoji, có SMOTE (III − I+SMOTE)", "Emoji, không SMOTE (III không SMOTE − I)", "Tác dụng của SMOTE (I+SMOTE − I)", "EMOJI-SENT − tên mô tả (III − II)"], rows, [2.0, 3.5, 3.7, 3.4, 3.4], "Chênh lệch Accuracy (điểm phần trăm) giữa các cấu hình, TF-IDF", "tab_diff", size=11)
    B.p("Với cùng điều kiện SMOTE, việc thay emoji bằng từ cảm xúc làm Accuracy tăng nhẹ (0,1–0,4 điểm) và Macro-F1 tăng 0,3–0,6 điểm. Chênh lệch giữa từ điển EMOJI-SENT và tên mô tả có sẵn nằm trong khoảng −0,24 đến +0,11 điểm, không có xu hướng nhất quán; điều này cho thấy lợi thế của từ điển tự xây so với từ điển có sẵn là không đáng kể trên bộ dữ liệu này.")
    B.p("**Đặc trưng Word2Vec.** Bảng " + str(R("tab_w2v")) + " trình bày Accuracy (Acc) và Macro-F1 (F1) với đặc trưng Word2Vec 300 chiều (trung bình 4 lần chia).")
    rows = []
    for i, cfg in enumerate(ORD):
        r_ = [SHORT[i]]
        for m in ["LR", "SVM", "RF"]:
            rr = row("w2v", m, cfg)
            r_ += [vn(rr.acc_m * 100), vn(rr.f1_m * 100)]
        rows.append(r_)
    B.table(["Cấu hình", "LR Acc", "LR F1", "SVM Acc", "SVM F1", "RF Acc", "RF F1"], rows, [4.4, 1.9, 1.9, 2.0, 1.9, 1.9, 1.9], "Accuracy và Macro-F1 (%) với đặc trưng Word2Vec", "tab_w2v", size=11)
    B.p("Word2Vec cho kết quả thấp hơn TF-IDF (Accuracy cao nhất 73,3%), vì Word2Vec chỉ được huấn luyện trên khoảng 11.700 tweet nên vector chưa tốt và phép lấy trung bình làm mất thông tin thứ tự. Xu hướng về emoji vẫn giữ nguyên: ở cấu hình không SMOTE, Random Forest tăng từ 71,8% (I) lên 73,3% (III không SMOTE); SMOTE làm Accuracy giảm 3–6 điểm nhưng làm Macro-F1 tăng (Logistic Regression từ 55,8% lên 61,0%).")
    B.p("**Kết quả theo từng lớp.** Bảng " + str(R("tab_cls")) + " so sánh Precision (P), Recall (R) và F1 (%) của Logistic Regression giữa cấu hình I (bỏ emoji, không SMOTE) và cấu hình III (EMOJI-SENT + SMOTE).")
    pcI = [d for d in perclass if d["feat"] == "tfidf" and d["model"] == "LR" and d["config"] == ORD[0]][0]
    pcIII = [d for d in perclass if d["feat"] == "tfidf" and d["model"] == "LR" and d["config"] == ORD[3]][0]
    rows = []
    for k, nm in enumerate(["Tiêu cực", "Trung lập", "Tích cực"]):
        rows.append([nm] + [vn(pcI[x][k] * 100) for x in ("P", "R", "F1")] + [vn(pcIII[x][k] * 100) for x in ("P", "R", "F1")])
    B.table(["Lớp", "I: P", "I: R", "I: F1", "III: P", "III: R", "III: F1"], rows, [3.0, 2.2, 2.2, 2.2, 2.2, 2.2, 2.2], "Precision, Recall, F1 (%) theo lớp của Logistic Regression (TF-IDF, trung bình 4 lần chia)", "tab_cls")
    B.p("Cấu hình I thiên về lớp tiêu cực (Recall 93,6%) và bỏ sót nhiều tweet trung lập (Recall 45,8%). Cấu hình III cân bằng hơn: Recall lớp trung lập tăng lên 63,4% và lớp tích cực lên 71,9% (từ 57,1%), đổi lại Recall lớp tiêu cực giảm còn 82,7%. Lớp trung lập khó nhất ở mọi cấu hình (F1 chỉ khoảng 54–60%), vì tweet trung lập thường là câu hỏi hoặc thông báo, không có từ cảm xúc rõ ràng.")
    B.fig(FIG / "fig_perclass.png", "Biểu đồ F1 theo từng lớp của Logistic Regression", "fig_perclass", width=12.0)
    B.fig(FIG / "fig_cm.png", "Ma trận nhầm lẫn của Logistic Regression khi bỏ emoji và khi dùng EMOJI-SENT", "fig_cm", width=14.0)
    B.fig(SS / "c11_report.png", "Báo cáo phân loại của Logistic Regression (cấu hình III, lần chia seed 42)", "fig_report", width=12.5)
    B.p("**Thí nghiệm rò rỉ dữ liệu.** Bảng " + str(R("tab_leak")) + " và Hình " + str(R("fig_leak")) + " so sánh Accuracy (%) của cấu hình III khi SMOTE được áp dụng đúng (chỉ trên tập huấn luyện) và sai (trước khi chia tập).")
    rows = []
    for m in M4:
        a = row("tfidf", m, ORD[3])
        lk = leak.loc[m]
        rows.append([m, pm(a.acc_m, a.acc_s), pm(lk.acc, lk.acc_s), f"+{vn((lk.acc - a.acc_m) * 100)} điểm"])
    B.table(["Mô hình", "SMOTE sau khi chia (đúng)", "SMOTE trước khi chia (rò rỉ)", "Chênh lệch"], rows, [2.6, 4.6, 4.8, 4.0], "Ảnh hưởng của thứ tự SMOTE và chia tập dữ liệu (Accuracy %, TF-IDF, 4 lần chia)", "tab_leak")
    B.fig(FIG / "fig_leak.png", "Accuracy khi SMOTE sau khi chia tập (đúng) và trước khi chia tập (rò rỉ)", "fig_leak", width=11.0)
    B.p("Khi SMOTE được áp dụng trước khi chia, Random Forest đạt 88,0% so với 75,9% khi làm đúng, tức tăng giả tạo 12,0 điểm; các mô hình khác tăng 3,7–8,2 điểm. Mức Accuracy của quy trình rò rỉ (Random Forest khoảng 88%) gần với con số 85% mà bài^[1]^ công bố cho Random Forest. Đây là **bằng chứng gián tiếp**: nếu bài^[1]^ áp dụng SMOTE trước khi chia tập thì kết quả của họ có thể đã bị thổi phồng theo cách này; em không thể khẳng định điều đó vì bài báo không nêu rõ quy trình.")
    B.p("**Đối chiếu với bài**^[1]^**.** Bảng " + str(R("tab_cmp")) + " đặt kết quả của em (TF-IDF, SMOTE sau khi chia tập) cạnh kết quả bài^[1]^ theo cùng tên biến thể.")
    paper = {"SVM": (72, 74, 74), "LR": (73, 75, 75), "MNB": (67, 81, 80), "RF": (73, 85, 85)}
    rows = []
    for m, nm in (("SVM", "SVM"), ("LR", "LR"), ("MNB", "MNB"), ("RF", "RF")):
        for k, (var, cfg) in enumerate((("I", ORD[0]), ("II", ORD[2]), ("III", ORD[3]))):
            rows.append([nm if k == 0 else "", var, str(paper[m][k]), vn(row("tfidf", m, cfg).acc_m * 100)])
    rows.append(["BERT-base", "I / II / III", "85 / 91 / 92", "chưa chạy được"])
    B.table(["Mô hình", "Biến thể", "Bài [1] (Accuracy %)", "Báo cáo này (Accuracy %)"], rows, [3.4, 3.2, 4.8, 4.6], "Đối chiếu Accuracy giữa bài [1] và thực nghiệm của báo cáo", "tab_cmp")
    B.p("Hai điểm khác biệt chính: (a) Ở biến thể I, kết quả của em cao hơn bài^[1]^ (Logistic Regression, SVM, Random Forest đạt khoảng 76–78% so với 72–73%), có thể do khác biệt về cách chia dữ liệu và tham số; (b) Ở biến thể II và III, bài^[1]^ báo cáo mức tăng rất lớn (Random Forest từ 73% lên 85%) mà em không tái hiện được: không có mức tăng đáng kể (thậm chí giảm nhẹ với Logistic Regression và SVM), và Accuracy của Naïve Bayes tăng từ khoảng 70% lên khoảng 77% chỉ nhờ SMOTE. Do đó, phần lớn mức tăng mà bài^[1]^ quy cho việc xử lý emoji không đến từ emoji.")
    B.p("**BERT-base chưa chạy được.** Môi trường thực hiện không tải được trọng số bert-base-uncased (không truy cập được máy chủ Hugging Face) và không có GPU, nên các con số BERT 85%, 91%, 92% trong Bảng " + str(R("tab_cmp")) + " chỉ là số liệu của bài^[1]^, không phải kết quả của em. Mã tinh chỉnh BERT đã viết theo đúng siêu tham số của bài^[1]^ nhưng **chưa được chạy thử**; có thể chạy trên Kaggle Notebook hoặc Google Colab có GPU bằng lệnh “python src/bert_finetune.py --variant sent”.")
    B.p("**Dự đoán với dữ liệu mới.** Mô hình Logistic Regression (TF-IDF, cấu hình III, lần chia seed 42) được dùng để dự đoán 7 bình luận mới tự soạn (tập tin demo_predict.py).")
    B.fig(SS / "c15_demo_code.png", "Hàm dự đoán cảm xúc cho bình luận mới", "fig_demo_code", width=14.5)
    B.fig(SS / "c16_demo_out.png", "Dự đoán với dữ liệu mới", "fig_demo_out", width=14.5)
    B.p("Mô hình dự đoán đúng 6/7 bình luận. Bình luận “What time does gate B12 open? ✈️” (câu hỏi trung lập) bị dự đoán thành tiêu cực với xác suất thấp (0,44), cho thấy lớp trung lập là điểm yếu, phù hợp với kết quả theo lớp ở Bảng " + str(R("tab_cls")) + ". Với bình luận có emoji như “:( 😡” hay “😒”, emoji được chuyển thành các từ sad, angry, annoyed và góp phần vào dự đoán tiêu cực với độ tin cậy cao.")
    B.p("**Tổng quan về hiệu suất** (Accuracy trung bình 4 lần chia, TF-IDF, cấu hình III):", keep_next=True)
    for m, nm, txt in (
        ("LR", "Logistic Regression", "mô hình tuyến tính đơn giản nhưng ổn định, có Macro-F1 cao nhất ở cấu hình có SMOTE; phù hợp với dữ liệu văn bản TF-IDF nhiều chiều và thưa."),
        ("MNB", "Naïve Bayes", "rất nhạy với mất cân bằng lớp: khi chưa cân bằng Macro-F1 chỉ khoảng 50%, sau SMOTE tăng vọt lên khoảng 70%."),
        ("SVM", "SVM", "đạt Accuracy cao nhất của báo cáo khi không dùng SMOTE; SMOTE làm giảm Accuracy nhưng không cải thiện Macro-F1."),
        ("RF", "Random Forest", "thấp hơn các mô hình tuyến tính trên đặc trưng TF-IDF thưa; không có trọng số từng từ nên khó giải thích."),
    ):
        B.bul(f"**{nm} ({vn(row('tfidf', m, ORD[3]).acc_m * 100, 0)}%):** {txt}")
    B.p("**Hạn chế của thực nghiệm.** (1) Chỉ khoảng 6% tweet có emoji nên tác động lên Accuracy tổng thể rất nhỏ và chỉ thấy rõ ở tập con tweet có emoji, nơi độ lệch chuẩn lớn. (2) Từ điển EMOJI-SENT do em gán thủ công, chưa kiểm chứng bởi nhiều người gán nhãn. (3) Chỉ có 4 lần chia ngẫu nhiên và không có kiểm định thống kê chính thức. (4) Chưa có BERT. (5) Chưa tối ưu siêu tham số (dùng giá trị mặc định hoặc cố định).")

    B.h(2, "5.5. Trang web thực nghiệm")
    B.p("Để thử nghiệm trực tiếp, em xây dựng một **ứng dụng web chạy thật** bằng Flask^[19]^ (thư mục webapp/). Ứng dụng nạp sẵn 12 mô hình (4 mô hình × 3 cách xử lý emoji) huấn luyện theo cấu hình ở Mục 5.3, và có thêm phần so sánh ba cách xử lý emoji cho cùng một bình luận.")
    B.fig(SS / "c18_train_log.png", "Huấn luyện và lưu 12 mô hình cho ứng dụng web", "fig_web_train", width=14.5)
    B.fig(SS / "c17_web_route.png", "Mã xử lý yêu cầu dự đoán của ứng dụng web (webapp/app.py)", "fig_web_code", width=14.0)
    B.table(["Đường dẫn", "Phương thức", "Chức năng"],
            [["/", "GET", "Giao diện web (thẻ Dự đoán, thẻ Kết quả mô hình)"],
             ["/api/predict", "POST", "Nhận {text, model, variant}; trả về nhãn, xác suất ba lớp, văn bản sau xử lý emoji và bảng so sánh ba cách"],
             ["/api/metrics", "GET", "Accuracy, Macro-F1, Accuracy trên tweet có emoji và ma trận nhầm lẫn của 12 mô hình"]],
            [3.2, 2.6, 10.2], "Các đường dẫn (API) của ứng dụng web", "tab_api", align=["left", "center", "left"])
    B.p("**Cách chạy.** Cài thư viện bằng “pip install -r requirements.txt”, chạy “python src/train_models.py” một lần để tạo models/models.joblib (khoảng một phút), rồi chạy “python webapp/app.py”; mở trình duyệt tại http://127.0.0.1:5000. Ứng dụng chạy trên máy cục bộ, chưa triển khai lên Internet.")
    B.p("**Các chức năng của ứng dụng (Hình " + str(R("web1")) + " - " + str(R("web5")) + "):**", keep_next=True, indent=False, left=1.27)
    B.bul("**Chọn mô hình:** Logistic Regression, Multinomial Naïve Bayes, SVM tuyến tính hoặc Random Forest.")
    B.bul("**Chọn cách xử lý emoji:** (I) bỏ emoji, (II) thay bằng tên mô tả có sẵn, (III) thay bằng từ cảm xúc EMOJI-SENT.")
    B.bul("**Nhập bình luận** (có thể chứa emoji) hoặc chọn câu mẫu; bấm “Phân tích cảm xúc”.")
    B.bul("**Kết quả hiển thị:** nhãn dự đoán và độ tin cậy; xác suất ba lớp; văn bản sau khi xử lý emoji; và **bảng so sánh ba cách xử lý emoji** cho cùng bình luận.")
    B.bul("**Thẻ “Kết quả mô hình”:** bảng Accuracy, Macro-F1 của 12 mô hình và ma trận nhầm lẫn của mô hình được chọn.")
    B.fig(SS / "web1_giao_dien.png", "Trang web thực nghiệm", "web1", width=14.0)
    B.fig(SS / "web2_nhap_binh_luan.png", "Chọn mô hình, cách xử lý emoji và nhập bình luận có chứa emoji", "web2", width=14.0)
    B.p("**Ví dụ 1: emoji làm thay đổi dự đoán (Hình " + str(R("web3")) + ").** Với bình luận “@united we landed 😊” và mô hình Logistic Regression, cách xử lý III (EMOJI-SENT) đổi emoji 😊 thành từ “happy”, mô hình dự đoán **Tích cực** với xác suất 82,8% (tiêu cực 2,6%, trung lập 14,6%). Bảng so sánh cho thấy cách II (tên mô tả “smiling_face”) vẫn dự đoán Tích cực nhưng chỉ 50,9% (trung lập 44,6%); còn cách I (bỏ emoji) chuyển thành **Trung lập** (63,6%), vì phần chữ “we landed” không có từ cảm xúc nào. Đây là minh họa trực quan cho kết quả thống kê ở Bảng " + str(R("tab_emo")) + ": emoji mang thông tin cảm xúc mà phần chữ không có.")
    B.fig(SS / "web3_ket_qua_tich_cuc.png", "Kết quả dự đoán cho bình luận mang cảm xúc tích cực (Logistic Regression, cách III)", "web3", width=15.0)
    B.p("**Ví dụ 2: emoji không làm đổi dự đoán (Hình " + str(R("web4")) + ").** Với bình luận “@united you lost my bag again :( 😡” và mô hình SVM, cả ba cách xử lý đều dự đoán **Tiêu cực**, vì phần chữ “lost bag” đã đủ mang tính tiêu cực; emoticon “:(” và emoji 😡 được chuyển thành “sad” và “angry” chỉ củng cố thêm. Hai ví dụ cho thấy tác động của emoji phụ thuộc vào việc phần chữ đã đủ rõ cảm xúc hay chưa, phù hợp với kết quả tổng thể là mức tăng Accuracy toàn tập nhỏ (0,3–0,5 điểm) nhưng lớn hơn nhiều trên tập con tweet có emoji.")
    B.fig(SS / "web4_ket_qua_tieu_cuc.png", "Kết quả dự đoán cho bình luận mang cảm xúc tiêu cực (SVM tuyến tính, cách III)", "web4", width=15.0)
    B.fig(SS / "web5_ket_qua_mo_hinh.png", "Thẻ “Kết quả mô hình”: Accuracy của 12 mô hình và ma trận nhầm lẫn", "web5", width=15.0)
    B.p("Các kết quả trong Hình " + str(R("web3")) + " đến Hình " + str(R("web5")) + " là ảnh chụp thật từ ứng dụng đang chạy với mô hình đã huấn luyện ở Mục 5.3; hai câu ví dụ do em tự soạn, chỉ để minh họa và không thay thế đánh giá thống kê ở Mục 5.4.")

    # ------------------------------------------------------------------ 6
    B.h(1, "6. Kết luận")
    B.p("Phân tích cảm xúc là một lĩnh vực quan trọng trong xử lý ngôn ngữ tự nhiên, đặc biệt khi dữ liệu người dùng trên các nền tảng trực tuyến ngày càng phong phú và có nhiều emoji. Trong bài này, em đã trình bày bài toán phân tích cảm xúc cho đánh giá người dùng có chứa emoji dựa trên hai bài báo^[1]^ và^[2]^, đồng thời **tự chạy thực nghiệm bằng Python** trên bộ dữ liệu Twitter US Airline Sentiment gồm 14.640 tweet với bốn mô hình học máy (Multinomial Naïve Bayes, Logistic Regression, SVM, Random Forest), hai loại đặc trưng (TF-IDF, Word2Vec), sáu cấu hình xử lý emoji và cân bằng dữ liệu, lặp lại 4 lần chia ngẫu nhiên. Ngoài ra, em xây dựng trang web thực nghiệm bằng Flask (Mục 5.5) để nhập bình luận có emoji, chọn mô hình, chọn cách xử lý emoji và so sánh dự đoán.")
    B.p("Kết quả cho thấy: (1) Emoji mang thông tin cảm xúc có ích: khi chuyển emoji thành từ, Accuracy trên các tweet có emoji tăng khoảng 6–9 điểm phần trăm (Logistic Regression từ 61,7% lên 71,0%), nhưng vì chỉ khoảng 6% tweet có emoji nên Accuracy toàn tập chỉ tăng 0,3–0,5 điểm. (2) Từ điển cảm xúc tự xây và tên mô tả có sẵn cho kết quả tương đương nhau. (3) Mức Accuracy cao nhất của em là 78,2%, thấp hơn nhiều so với 85% (Random Forest) và 92% (BERT) của bài^[1]^; mức tăng lớn mà bài^[1]^ quy cho emoji không được tái hiện, trong khi một quy trình SMOTE trước khi chia tập (rò rỉ dữ liệu) cho Random Forest 88,0%, gần với con số của bài^[1]^. (4) SMOTE cải thiện mạnh Naïve Bayes và Macro-F1 nhưng có thể làm giảm Accuracy của SVM.")
    B.p("Hạn chế: BERT chưa được chạy trong môi trường thực hiện; từ điển EMOJI-SENT do em tự xây dựng; chỉ một bộ dữ liệu tiếng Anh thuộc lĩnh vực hàng không; chưa tối ưu siêu tham số. Hướng phát triển: chạy BERT-base bằng tập tin bert_finetune.py trên GPU và đối chiếu với kết quả ở trên; dùng Emoji Sentiment Ranking^[4]^ làm từ điển có kiểm chứng; mở rộng sang dữ liệu đa miền và tiếng Việt (ví dụ qua PhoBERT^[13]^ hoặc học chuyển giao đa ngôn ngữ như bài^[2]^ đề cập); và chú ý đến thiên lệch, công bằng khi triển khai thực tế.")

    # ------------------------------------------------------------------ 7
    B.h(1, "7. Tài liệu tham khảo")
    refs = [
        "Khan, A., Majumdar, D., & Mondal, B. (2025). Sentiment analysis of emoji fused reviews using machine learning and BERT. __Scientific Reports__, 15, 7538. https://doi.org/10.1038/s41598-025-92286-0",
        "Alahmadi, K., Alharbi, S., Chen, J., & Wang, X. (2025). Generalizing sentiment analysis: a review of progress, challenges, and emerging directions. __Social Network Analysis and Mining__, 15, 45. https://doi.org/10.1007/s13278-025-01461-8",
        "Crowdflower (2015). __Twitter US Airline Sentiment__. Kaggle. https://www.kaggle.com/crowdflower/twitter-airline-sentiment",
        "Kralj Novak, P., Smailović, J., Sluban, B., & Mozetič, I. (2015). Sentiment of emojis. __PLOS ONE__, 10(12), e0144296. https://doi.org/10.1371/journal.pone.0144296",
        "Go, A., Bhayani, R., & Huang, L. (2009). Twitter sentiment classification using distant supervision. __CS224N Project Report__, Stanford. http://help.sentiment140.com/home",
        "Barbieri, F., et al. (2018). SemEval 2018 Task 2: Multilingual emoji prediction. __Proceedings of the 12th International Workshop on Semantic Evaluation (SemEval-2018)__.",
        "Barbieri, F., Camacho-Collados, J., Espinosa Anke, L., & Neves, L. (2020). TweetEval: Unified benchmark and comparative evaluation for tweet classification. __Findings of EMNLP 2020__. arXiv:2010.12421.",
        "Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. __Journal of Artificial Intelligence Research__, 16, 321–357.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. __Advances in Neural Information Processing Systems__, 30, 5998–6008.",
        "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. __Proceedings of NAACL-HLT 2019__, 4171–4186.",
        "Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. arXiv:1301.3781.",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. __Journal of Machine Learning Research__, 12, 2825–2830.",
        "Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. __Findings of the Association for Computational Linguistics: EMNLP 2020__, 1037–1042.",
        "Nguyen, K. V., Nguyen, V. D., Nguyen, P. X. V., Truong, T. T. H., & Nguyen, N. L.-T. (2018). UIT-VSFC: Vietnamese students’ feedback corpus for sentiment analysis. __2018 10th International Conference on Knowledge and Systems Engineering (KSE)__, 19–24.",
        "Cortes, C., & Vapnik, V. (1995). Support-vector networks. __Machine Learning__, 20(3), 273–297.",
        "Breiman, L. (2001). Random forests. __Machine Learning__, 45(1), 5–32.",
        "Bird, S., Klein, E., & Loper, E. (2009). __Natural Language Processing with Python__. O’Reilly Media.",
        "Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. __Journal of Machine Learning Research__, 18(17), 1–5.",
        "Pallets (n.d.). __Flask documentation__. https://flask.palletsprojects.com",
    ]
    for i, t in enumerate(refs, 1):
        par = B.doc.add_paragraph()
        par.paragraph_format.left_indent = Cm(1.27)
        par.paragraph_format.first_line_indent = Cm(-1.0)
        par.paragraph_format.space_after = Pt(3)
        par.paragraph_format.line_spacing = 1.15
        B.runs(par, f"[{i}] " + t, size=12.5)


# ============================================================================ DỰNG 3 LƯỢT
def make(labels, pages, toc, figs, tabs):
    B = Builder(labels=labels, pages=pages, toc=toc)
    B.figs_prev, B.tabs_prev = figs, tabs
    cover(B)
    front_matter(B, pages)
    content(B)
    B.save(DOCX)
    return B


def to_pdf():
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(DOCX)], check=True, capture_output=True, timeout=300)
    return DOCX.with_suffix(".pdf")


def page_texts(pdf):
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    out = []
    for i in range(1, n + 1):
        t = subprocess.run(["pdftotext", "-layout", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True, text=True).stdout
        out.append([re.sub(r"\s+", " ", l).strip() for l in t.splitlines()])
    return out


def locate(pdf, toc, figs, tabs):
    pages = {}
    texts = page_texts(pdf)
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    body = next((pi for pi, ls in enumerate(texts, 1) if "1. Giới thiệu" in ls), 1)
    for pi, lines in enumerate(texts, 1):
        if pi < body:
            continue
        for li, l in enumerate(lines):
            if re.search(r"\.{5,}|(\. ){5,}", l):
                continue
            for lv, h in toc:
                if ("h", h) in pages:
                    continue
                if l == norm(h) or (li + 1 < len(lines) and l + " " + lines[li + 1] == norm(h)):
                    pages[("h", h)] = pi
            m = re.match(r"^(Hình|Bảng) (\d+):", l)
            if m and (m.group(1), int(m.group(2))) not in pages:
                pages[(m.group(1), int(m.group(2)))] = pi
    return pages, len(texts)


if __name__ == "__main__":
    B = make({}, {}, [], [], [])  # lượt 0: thu thập nhãn, mục lục
    B = make(B.new_labels, {}, B.toc, B.figs, B.tabs)  # lượt 1: có mục lục (số trang tạm)
    pdf = to_pdf()
    pages, npg = locate(pdf, B.toc, B.figs, B.tabs)
    B = make(B.new_labels, pages, B.toc, B.figs, B.tabs)  # lượt 2: số trang thật
    pdf = to_pdf()
    pages2, npg = locate(pdf, B.toc, B.figs, B.tabs)
    diff = {k: (pages.get(k), v) for k, v in pages2.items() if pages.get(k) != v}
    if diff:  # lượt 3 nếu số trang còn lệch
        print("lệch, dựng lại:", len(diff))
        B = make(B.new_labels, pages2, B.toc, B.figs, B.tabs)
        pdf = to_pdf()
        pages3, npg = locate(pdf, B.toc, B.figs, B.tabs)
        print("còn lệch:", {k: (pages2.get(k), v) for k, v in pages3.items() if pages2.get(k) != v})
    missing = [h for lv, h in B.toc if ("h", h) not in pages2] + [("Hình", n) for n, _ in B.figs if ("Hình", n) not in pages2] + [("Bảng", n) for n, _ in B.tabs if ("Bảng", n) not in pages2]
    print("PDF:", pdf, "| số trang:", npg, "| không tìm thấy:", missing)
