# Báo cáo so sánh và thảo luận

> **Bản nháp.** Các con số lấy từ kết quả đã chạy trong ba notebook. Hãy đọc lại, kiểm chứng và viết lại bằng lời của bạn trước khi nộp.

Thiết lập chung: mọi thí nghiệm dùng seed cố định; các thí nghiệm có mô hình chỉ chạy một lần chia (hoặc một lần CV 5-fold), nên chênh lệch nhỏ hơn độ lệch chuẩn không được xem là khác biệt thật.

## 1. Time Series (BTC, ETH, SPY, GLD, AAPL, NVDA, 2018–2025)

### 1.1 Điền khuyết
Xóa ngẫu nhiên 5% điểm của BTC (146 điểm) rồi điền lại:

| Phương pháp | MAE | RMSE | Ljung-Box p |
|---|---|---|---|
| linear | 670 | 1063 | 0.14 |
| cubic spline | 730 | 1158 | 0.58 |
| forward fill | 924 | 1507 | 0.28 |
| đa thức local bậc 3 | 979 | 1525 | 0.012 |
| đa thức local bậc 2 | 982 | 1532 | 0.013 |

Nội suy tuyến tính tốt nhất. Giá BTC gần với bước đi ngẫu nhiên nên khoảng trống ngắn không có đường cong để bắt. Đa thức local có residual còn tự tương quan (p ≈ 0.01), tức bỏ sót cấu trúc. Hạn chế: chỉ xóa điểm lẻ (MCAR) và một seed; khoảng trống dài liên tiếp chưa được thử.

### 1.2 Tính dừng
Giá thô và log giá của BTC cùng giá thô SPY **không dừng** (ADF p ≈ 0.83–0.99, KPSS p = 0.01). Log return, sai phân bậc 1 và Box-Cox kèm sai phân đều **dừng** ở cả ADF, PP và KPSS. Vì vậy các mô hình phía sau làm việc trên return, không phải giá.

### 1.3 Phân rã
Phần dư / phương sai: giá BTC chỉ 0.1–0.3% (do xu hướng chi phối, không phải mùa vụ), còn volume ETH 11–17%, nơi mùa vụ tuần thật sự có mặt. Multiplicative nhỉnh hơn additive trên volume (0.113 so với 0.127), hợp lý vì biên độ tăng theo mức volume. Lưu ý: chỉ số của mô hình nhân phải đưa về đơn vị gốc mới so sánh được.

### 1.4 Anomaly
| Phương pháp | Số điểm cờ | COVID | Luna | FTX |
|---|---|---|---|---|
| Z-score | 50 | có | có | có |
| Isolation Forest (cửa sổ 7 ngày) | 30 | có | không | không |
| STL + MAD | 284 | có | có | có |

Độ trùng (Jaccard) giữa các cặp chỉ 0.05–0.16: ba phương pháp định nghĩa "bất thường" khác nhau. STL + MAD bắt được cả ba sự kiện nhưng cờ ~10% chuỗi, nên độ bao phủ cao không đồng nghĩa chính xác. Số điểm cờ của Isolation Forest (30, khoảng 1%) do tham số `contamination=0.01` đặt trước, nên không so sánh trực tiếp với hai phương pháp còn lại. Nó bỏ sót Luna và FTX chủ yếu vì tham số này quá thấp: khi tăng lên 0.02 thì bắt được FTX, lên 0.05 thì bắt được cả Luna (thử nghiệm bổ sung, chưa đưa vào notebook).

### 1.5 Dự báo và rò rỉ dữ liệu
Chia 80/20 theo thời gian. Mục tiêu `return` ngày mai: Random Forest MAE 0.01697, không tốt hơn baseline trung bình (0.01688). Mục tiêu `|return|` ngày mai: Random Forest MAE 0.01203, tốt hơn baseline trung bình (0.01469) và baseline "hôm qua" (0.01593), nhờ volatility clustering (feature quan trọng nhất là `std30`).

Một bài học rò rỉ: bản đầu dùng thành phần `seasonal` của STL fit trên toàn chuỗi, làm Random Forest có vẻ thắng baseline ở mục tiêu return (MAE 0.01638). Bỏ feature đó thì mô hình thua (0.01747). Thành phần phân rã đưa vào feature phải tính chỉ từ quá khứ.

### 1.6 Granger
Ở ngưỡng Bonferroni 0.01 có 5 cạnh: AAPL→NVDA, AAPL→SPY, SPY→AAPL, SPY→NVDA, BTC→ETH. Đây là khả năng dự báo, không phải nhân quả. Nhóm cổ phiếu Mỹ liên kết với nhau có thể do yếu tố thị trường chung (giả thuyết, chưa kiểm chứng). Cạnh BTC→ETH cần thận trọng vì dữ liệu căn theo ngày chứng khoán giao dịch.

## 2. Text (IMDB 50K, cảm xúc pos/neg)

### 2.1 EDA và chuẩn hóa
Độ dài hai lớp gần như bằng nhau (229.5 và 232.8 từ trung bình). Mann-Whitney cho p = 0.029 nhưng chênh lệch ~1%: có ý nghĩa thống kê, ý nghĩa thực tế rất nhỏ. Độ dốc Zipf −1.14. Từ vựng giảm từ 243.886 xuống 77.433 sau chuẩn hóa, giảm mạnh nhất ở bước bỏ số và ký tự đặc biệt.

### 2.2 Tokenization
| Cách | Vocab | OOV test | Độ dài token TB |
|---|---|---|---|
| Word (NLTK) | 38.124 | 1.9% | 4.34 |
| Sentence | 60.664 | 98.1% | 104.9 |
| Character | 28 | 0% | 1.0 |
| BPE (8000) | 7.887 | 0% | 3.77 |

Token càng dài thì càng thưa. BPE cho vocab nhỏ hơn word ~5 lần mà không có OOV.

### 2.3 Stop words, stemming
- Naive Bayes 5-fold: giữ nguyên 0.8416, bỏ stop words 0.8546, bỏ stop words nhưng giữ phủ định 0.8548. Bỏ stop words giúp ~1.3 điểm (std ≈ 0.004); giữ phủ định không giúp thêm.
- Logistic Regression 5-fold: không xử lý 0.8853, Porter 0.8838, Snowball 0.8841, WordNet 0.8840. Chênh lệch nhỏ hơn độ lệch chuẩn (~0.002), tức không có khác biệt đáng kể, dù collision rate khác nhau nhiều (0%, 28.6%, 41.8%, 9.0%).

### 2.4 Vector hóa
Cosine trong lớp xấp xỉ giữa lớp (ví dụ BoW 0.527 và 0.523) và silhouette gần 0 (0.001–0.031): hai lớp cảm xúc chồng lên nhau trong không gian không giám sát, dù bộ phân loại có giám sát đạt ~88%. Sparsity 99.2–99.7%; thêm n-gram làm tăng số chiều (16.815 → 103.036) nhưng không cải thiện silhouette.

### 2.5 Sentence embeddings
Linear SVM: TF-IDF toàn văn 0.8858, MiniLM 0.7958. Khoảng cách phần lớn đến từ việc MiniLM chỉ đọc 128 token đầu: TF-IDF chỉ nhìn 100 từ đầu đạt 0.8125, gần với MiniLM. K-Means của cả hai gần mức ngẫu nhiên (0.53 và 0.58).

## 3. Hạn chế và bài học
- Các thí nghiệm mô hình dùng một seed và mẫu con; các chênh lệch nhỏ chưa được kiểm chứng bằng lặp nhiều seed hoặc walk-forward.
- Time series: chưa thử khoảng trống dài; ngưỡng MAD (5) của anomaly chọn tay; Granger chưa căn lại múi giờ giữa crypto và chứng khoán.
- Text: Word2Vec trung bình bị từ phổ biến chi phối; so sánh embedding chịu ảnh hưởng của độ dài cắt văn bản.
- Bài học chung: kiểm tra rò rỉ dữ liệu, kiểm tra điều kiện thí nghiệm có công bằng không, và phân biệt ý nghĩa thống kê với ý nghĩa thực tế trước khi kết luận.
