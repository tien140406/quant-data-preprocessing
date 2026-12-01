# Data Preprocessing Project

- **Họ tên:** Trần Minh Tiến
- **MSSV:** 24127130

## Chủ đề
- **Phần (a) – Time Series (tài chính):** giá đóng cửa và volume hằng ngày của BTC-USD, ETH-USD, SPY, GLD, AAPL, NVDA (2018-01-01 → 2025-12-31), tải bằng `yfinance`.
- **Phần (b) – Text:** IMDB 50K Movie Reviews (HuggingFace `stanfordnlp/imdb`), phân loại cảm xúc pos/neg.

## Cấu trúc
| Đường dẫn | Nội dung |
|---|---|
| `book/02_preprocessing.ipynb` | Time series: gap imputation, kiểm định tính dừng, phân rã |
| `book/03_temporal.ipynb` | Time series: EDA, feature, anomaly, forecasting, Granger |
| `book/06_text.ipynb` | Text: EDA, chuẩn hóa, tokenization, stop words, stemming, vector hóa, embeddings |
| `book/report.md` | Phân tích so sánh và thảo luận |
| `data/raw`, `data/processed` | Dữ liệu tải về / kết quả trung gian (không đưa vào git) |

## Build
Yêu cầu **Python 3.12** (`gensim` chưa có bản dựng sẵn cho Python 3.14).
```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter-book build book
# HTML nằm ở book/_build/html; xuất bản: ghp-import -n -p -f book/_build/html
```
- Notebook đã lưu sẵn kết quả; `execute_notebooks: auto` chỉ chạy lại notebook chưa có kết quả. Để chạy lại toàn bộ, đổi thành `force` trong `book/_config.yml` (mất khoảng 15–20 phút, cần mạng).
- Đường dẫn dài trên Windows có thể làm `gensim` lỗi khi import; hãy đặt môi trường ảo ở đường dẫn ngắn.

## Dữ liệu và tài nguyên ngoài
- Giá cổ phiếu/crypto: Yahoo Finance qua `yfinance` (tự tải vào `data/raw/` khi chạy notebook).
- IMDB: https://huggingface.co/datasets/stanfordnlp/imdb (tự tải khi chạy notebook).
- Mô hình embedding: `sentence-transformers/all-MiniLM-L6-v2` (tự tải khi chạy).
- Thư viện: statsmodels, arch, scikit-learn, nltk, gensim, HuggingFace tokenizers/datasets.
- Đề bài: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/

## Quy ước thí nghiệm
- Time series: chia train/test **theo thời gian**; mọi feature tại thời điểm `t` chỉ dùng dữ liệu đến `t`.
- Text: các thí nghiệm có mô hình dùng mẫu phân tầng 20.000 review (train) và 5.000 (test), seed cố định; bộ vector hóa nằm trong Pipeline để tránh rò rỉ giữa các fold.
