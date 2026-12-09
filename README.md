# Phân tích cảm xúc đánh giá người dùng có chứa emoji
Học phần Nhập môn học máy - Nguyễn Thị Thu Phương (4651130021), GVHD TS. Lê Quang Hùng.

## Cấu trúc
- data/Tweets.csv - bộ dữ liệu Twitter US Airline Sentiment
- src/ - mã nguồn (config, emoji_dict, preprocess, run_experiments, dataset_stats, aggregate_results, train_models, demo_predict, bert_finetune)
- webapp/ - ứng dụng web Flask (app.py, templates/, static/)
- results/ - kết quả thực nghiệm (JSON, CSV), nhật ký
- figures/, screenshots/, report/ - hình, ảnh chụp và tập lệnh dựng báo cáo
- docs/ - báo cáo DOCX và PDF

## Cách chạy
1. `pip install -r requirements.txt` và tải dữ liệu NLTK (punkt, punkt_tab, stopwords, wordnet).
2. `python src/dataset_stats.py` - thống kê dữ liệu
3. `python src/run_experiments.py` - chạy thực nghiệm (tham số hạt giống xem src/config.py)
4. `python src/aggregate_results.py` - tổng hợp bảng và biểu đồ
5. `python src/train_models.py` (~1 phút) - tạo models/models.joblib cho web
6. `python webapp/app.py` rồi mở http://127.0.0.1:5000
7. `python src/demo_predict.py` - dự đoán thử bình luận mới
8. BERT (cần GPU, chưa chạy trong báo cáo): `python src/bert_finetune.py --variant sent`

## Chạy web bằng Visual Studio Code
1. Mở thư mục dự án (File > Open Folder), cài extension Python.
2. Mở Terminal: `pip install -r requirements.txt` và tải dữ liệu NLTK (punkt, punkt_tab, stopwords, wordnet).
3. Nhấn F5 (chọn "Chay web (Flask)"): lần đầu sẽ tự huấn luyện mô hình (~1 phút), sau đó mở http://127.0.0.1:5000.
