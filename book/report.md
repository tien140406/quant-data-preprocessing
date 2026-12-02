# Báo cáo so sánh và thảo luận

## 0. Tóm tắt

- **Time series (BTC, ETH, SPY, GLD, AAPL, NVDA):** giá không dừng nhưng log return dừng; return gần như nhiễu trắng nên khó dự đoán hướng đi, nhưng độ lớn biến động (|return|) dự đoán được nhờ volatility clustering.
- **Text (IMDB 50K):** chuẩn hóa giảm mạnh từ vựng; bỏ stop words giúp Naive Bayes khoảng 1.3 điểm; stemming/lemmatization không cải thiện; TF-IDF có giám sát đạt khoảng 88%, trong khi các lớp cảm xúc chồng lên nhau trong không gian không giám sát.
- **Ba bài học chung:** (1) kỹ thuật đơn giản thường không thua kỹ thuật phức tạp; (2) mọi so sánh phải công bằng về điều kiện thí nghiệm; (3) phải kiểm tra rò rỉ dữ liệu và phân biệt ý nghĩa thống kê với ý nghĩa thực tế.

Thiết lập chung: mọi thí nghiệm dùng seed cố định; các thí nghiệm có mô hình chỉ chạy một lần chia (hoặc một lần CV 5-fold), nên chênh lệch nhỏ hơn độ lệch chuẩn không được xem là khác biệt thật.

## 1. Time Series (2018–2025)

### 1.1 Điền khuyết
Xóa ngẫu nhiên 5% điểm của BTC (146 điểm) rồi điền lại và so với giá thật:

| Phương pháp | MAE | RMSE | Ljung-Box p |
|---|---|---|---|
| linear | 670 | 1063 | 0.14 |
| cubic spline | 730 | 1158 | 0.58 |
| forward fill | 924 | 1507 | 0.28 |
| đa thức local bậc 3 | 979 | 1525 | 0.012 |
| đa thức local bậc 2 | 982 | 1532 | 0.013 |

Nội suy tuyến tính cho sai số nhỏ nhất. Điều này phù hợp với việc giá BTC không dừng và gần với bước đi ngẫu nhiên, nên với khoảng trống ngắn thì nối thẳng hai đầu là đủ. Đa thức local có p ≈ 0.01 (< 0.05), tức residual còn tự tương quan và bỏ sót cấu trúc. Cubic spline có p cao nhất nhưng sai số lớn hơn linear, cho thấy MAE/RMSE (độ lớn sai số) và Ljung-Box (cấu trúc còn lại) là hai tiêu chí độc lập. Hạn chế: chỉ xóa điểm lẻ (MCAR), một seed; khoảng trống dài liên tiếp chưa được thử.

### 1.2 Tính dừng
Giá thô và log giá của BTC cùng giá thô SPY **không dừng** (ADF p ≈ 0.83–0.99, KPSS p = 0.01) do có xu hướng nên trung bình thay đổi theo thời gian. Log return, sai phân bậc 1 và Box-Cox kèm sai phân đều **dừng** ở cả ADF, PP và KPSS. Log hoặc Box-Cox một mình chỉ ổn định phương sai, không bỏ được xu hướng; cần thêm sai phân. Vì vậy các bước sau làm việc trên return, không phải giá.

### 1.3 Phân rã
Tỉ lệ phương sai phần dư:

| Chuỗi | additive | multiplicative | STL |
|---|---|---|---|
| BTC giá | 0.0009 | 0.0009 | 0.0029 |
| ETH volume | 0.127 | 0.113 | 0.171 |

Phần dư của giá BTC rất nhỏ nhưng chủ yếu do xu hướng chi phối phương sai, nên không kết luận được rằng giá BTC có mùa vụ tuần. Volume ETH có mùa vụ tuần thật: xu hướng và mùa vụ giải thích khoảng 83–89% biến động. Multiplicative nhỉnh hơn additive trên volume (0.113 so với 0.127), gợi ý biên độ mùa vụ tăng theo mức volume. STL cho phần dư lớn hơn, có thể do `robust=True` làm cú sốc ở lại phần dư (chưa kiểm chứng trực tiếp); đó là tính chất ta cần để bắt anomaly. Chỉ số của mô hình nhân phải đưa về đơn vị gốc mới so sánh được.

### 1.4 EDA và đặc trưng
Log return dao động quanh 0, thấp nhất −0.465 (12/03/2020). PACF chỉ vượt ngưỡng ở lag 1 và 2 (cùng lag 31, 33 nhiều khả năng do ngẫu nhiên), tương quan lớn nhất khoảng 0.05, nên return gần như nhiễu trắng. Độ lệch chuẩn trượt 30 ngày từ 0.0089 đến 0.1036, tức mức biến động thay đổi hơn 11 lần theo thời gian (volatility clustering). Bảng đặc trưng có 17 cột (1 return + 16 feature) trên 2920 ngày; các feature sin/cos có mean ≈ 0, std ≈ 0.707 (= 1/√2) và min/max ≈ ±1 đúng lý thuyết.

### 1.5 Anomaly
| Phương pháp | Số điểm cờ | COVID | Luna | FTX |
|---|---|---|---|---|
| Z-score (vượt 3 độ lệch chuẩn) | 50 (1.7%) | có | có | có |
| Isolation Forest (cửa sổ 7 ngày) | 30 (≈ 1%) | có | không | không |
| STL + MAD (> 5 MAD) | 284 (9.7%) | có | có | có |

Độ trùng Jaccard giữa các cặp chỉ 0.05–0.16: mỗi phương pháp định nghĩa "bất thường" khác nhau. Z-score cờ nhiều hơn khoảng 6 lần mức 0.27% của phân phối chuẩn (khoảng 8 ngày), cho thấy return có đuôi dày. STL + MAD bắt cả ba sự kiện nhưng cờ gần 10% chuỗi do ngưỡng chọn tay, nên độ bao phủ cao không đồng nghĩa chính xác. Số điểm cờ của Isolation Forest do tham số `contamination=0.01` đặt trước nên không so trực tiếp với hai phương pháp còn lại; nó bỏ sót Luna và FTX chủ yếu vì tham số này quá thấp (thử bổ sung ngoài notebook: `contamination` = 0.02 bắt được FTX, 0.05 bắt được cả Luna).

### 1.6 Dự báo và rò rỉ dữ liệu
Chia 80/20 theo thời gian, Random Forest, so với baseline:

| Mục tiêu | Random Forest MAE | Baseline | Kết luận |
|---|---|---|---|
| return ngày mai | 0.01697 | trung bình train 0.01688 | không thắng |
| \|return\| ngày mai | 0.01203 | trung bình 0.01469; hôm qua 0.01593 | thắng khoảng 18% và 25% |

Hướng đi của giá khó đoán, phù hợp với PACF gần nhiễu trắng. Độ lớn biến động đoán được vì biến động đến theo từng đợt; feature quan trọng nhất là `std30` (0.204).

Bài học rò rỉ: bản đầu dùng thành phần `seasonal` của STL tính trên toàn chuỗi, làm Random Forest có vẻ thắng baseline ở mục tiêu return (MAE 0.01638). Bỏ feature đó thì mô hình thua (0.01747). Thành phần này có tương quan −0.17 với return ngày mai vì STL đã dùng thông tin của các ngày sau. Mọi feature tại thời điểm t chỉ được dùng dữ liệu đến t.

### 1.7 Granger
Ở ngưỡng Bonferroni 0.01 (cho 5 lag) có 5 cạnh: SPY→AAPL, SPY→NVDA, AAPL→NVDA, AAPL→SPY, BTC→ETH. Đây là khả năng dự báo, không phải nhân quả: nhóm cổ phiếu Mỹ gắn chặt với nhau (SPY là quỹ chỉ số chứa AAPL và NVDA), nên liên hệ có hướng có thể do yếu tố chung hoặc quan hệ hai chiều (giả thuyết, chưa kiểm chứng riêng). Cạnh BTC→ETH cần thận trọng vì crypto giao dịch 24/7 còn dữ liệu căn theo ngày chứng khoán. Chưa hiệu chỉnh cho 30 cặp kiểm định nên một số cạnh có thể là ngẫu nhiên.

## 2. Text (IMDB 50K, cảm xúc pos/neg)

### 2.1 EDA và chuẩn hóa
Độ dài hai lớp gần như bằng nhau (229.5 và 232.8 từ trung bình, phân phối lệch phải). Mann-Whitney cho p = 0.029 nhưng chênh lệch chỉ khoảng 1.4%: có ý nghĩa thống kê, ý nghĩa thực tế rất nhỏ. Từ phổ biến của hai lớp gần giống nhau (movie, film, one, like); khác biệt nằm ở từ cảm xúc (bad ở neg; great, well, love ở pos). TTR theo review 0.658 và 0.652; độ dốc Zipf −1.14, gần lý thuyết.

Pipeline chuẩn hóa giảm từ vựng từ 243.886 xuống 77.433; bước giảm nhiều nhất là bỏ số và ký tự đặc biệt (205.601 → 77.433) vì dấu câu dính vào từ.

### 2.2 Tokenization
| Cách | Vocab | OOV test | Độ dài token TB |
|---|---|---|---|
| Word (NLTK) | 38.124 | 1.9% | 4.34 |
| Sentence | 60.664 | 98.1% | 104.9 |
| Character | 28 | 0% | 1.0 |
| BPE (8000) | 7.887 | 0% | 3.77 |

Token càng dài thì càng thưa và càng dễ OOV. BPE cho vocab nhỏ hơn word khoảng 5 lần mà không có OOV nhờ chia từ hiếm thành mảnh quen.

### 2.3 Stop words, stemming
| Biến thể | Naive Bayes 5-fold | | Biến thể | Logistic Regression 5-fold |
|---|---|---|---|---|
| giữ nguyên | 0.8416 | | không xử lý | 0.8853 |
| bỏ stop words | 0.8546 | | Porter | 0.8838 |
| bỏ stop words, giữ phủ định | 0.8548 | | Snowball | 0.8841 |
| | | | WordNet | 0.8840 |

Bỏ stop words giúp khoảng 1.3 điểm (std ≈ 0.004); giữ từ phủ định không giúp thêm. MI trung bình rất nhỏ và gần như không đổi nên không dùng được để kết luận. Stemming/lemmatization không có khác biệt đáng kể (chênh lệch nhỏ hơn độ lệch chuẩn khoảng 0.002), dù collision rate khác nhau nhiều (0%, 28.6%, 41.8%, 9.0%): với 20.000 review mô hình đã thấy đủ dạng từ.

### 2.4 Vector hóa
Cosine trong lớp xấp xỉ giữa lớp (ví dụ BoW 0.527 và 0.523) và silhouette gần 0 (0.001–0.031): hai lớp cảm xúc chồng lên nhau trong không gian không giám sát, dù bộ phân loại có giám sát đạt khoảng 88%. Cảm xúc là tín hiệu tinh tế còn cấu trúc chính của dữ liệu là chủ đề phim. Sparsity 99.2–99.7%; thêm n-gram làm tăng số chiều (16.815 → 103.036) nhưng không cải thiện silhouette. Word2Vec trung bình có cosine rất cao giữa mọi cặp review, có thể do từ phổ biến chi phối (chưa kiểm chứng).

### 2.5 Sentence embeddings
| | Linear SVM | K-Means acc |
|---|---|---|
| TF-IDF toàn văn | 0.8858 | 0.5337 |
| MiniLM (128 token) | 0.7958 | 0.5845 |
| TF-IDF (100 từ đầu) | 0.8125 | — |

Khoảng cách phần lớn đến từ việc MiniLM chỉ đọc 128 token đầu: khi TF-IDF cũng chỉ nhìn 100 từ đầu thì đạt 0.8125, gần với MiniLM. K-Means của cả hai gần mức ngẫu nhiên.

## 3. So sánh hai phần và bài học chung

| Chủ đề | Time series | Text |
|---|---|---|
| Kỹ thuật đơn giản có thắng không | linear thắng đa thức và spline | không xử lý không thua stemming/lemmatization |
| Ý nghĩa thống kê và thực tế | Z-score nhiều gấp 6 lần chuẩn nhưng chỉ 1.7% | Mann-Whitney p = 0.029 nhưng chênh 1.4% |
| So sánh phải công bằng | Isolation Forest bị `contamination` chi phối | MiniLM bị cắt 128 token |
| Rò rỉ dữ liệu | STL toàn chuỗi làm feature | Vectorizer đặt trong Pipeline để tránh rò rỉ giữa các fold |
| Có giám sát và không giám sát | đoán được độ lớn biến động nhưng không đoán được hướng đi (return) | phân loại đạt khoảng 88% nhưng silhouette gần 0 |

Điểm chung: một kỹ thuật tiền xử lý không tự động tốt hơn; giá trị của nó phụ thuộc mô hình và bài toán, và phải được kiểm chứng bằng chỉ số có baseline, không chỉ bằng cảm giác.

## 4. Hạn chế
- Các thí nghiệm mô hình dùng một seed và mẫu con; chênh lệch nhỏ chưa được kiểm chứng bằng lặp nhiều seed hoặc walk-forward.
- Time series: chưa thử khoảng trống dài; ngưỡng 5 MAD của anomaly chọn tay; Granger chưa hiệu chỉnh cho 30 cặp và chưa căn lại múi giờ giữa crypto và chứng khoán; thử nghiệm `contamination` chưa nằm trong notebook.
- Text: các giải thích về phủ định (Naive Bayes) và Word2Vec chưa được kiểm chứng; so sánh embedding chịu ảnh hưởng của độ dài cắt văn bản.
