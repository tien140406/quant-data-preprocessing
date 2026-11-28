# Data Preprocessing Project

- **Họ tên:** <điền>
- **MSSV:** <điền>

## Chủ đề
- **Phần (a) – Time Series:** giá đóng cửa/volume hằng ngày của BTC-USD, ETH-USD, SPY, GLD, AAPL, NVDA (2018-01-01 → 2025-12-31), tải bằng `yfinance`.
- **Phần (b) – Text:** IMDB 50K Movie Reviews (HuggingFace `stanfordnlp/imdb` hoặc Kaggle), phân loại cảm xúc pos/neg.

## Build
```bash
pip install -r requirements.txt
jupyter-book build book
# kết quả: book/_build/html  ->  đẩy lên GitHub Pages (ghp-import -n -p -f book/_build/html)
```

## Dữ liệu
- Không lưu dữ liệu thô trong repo. Notebook tự tải về `data/raw/` (yfinance, `datasets`).
- Kết quả trung gian lưu ở `data/processed/`.

## Tài nguyên ngoài
- yfinance, HuggingFace datasets (IMDB), NLTK, statsmodels, scikit-learn.
- Đề bài: https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/
