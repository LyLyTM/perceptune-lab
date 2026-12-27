# perceptune-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **tìm chương
trình đồ họa trên biên Pareto latency–chất lượng cảm nhận: tách tìm cấu
trúc khỏi tìm tham số thắng/thua ở đâu, metric proxy lệch làm mất bao
nhiêu hypervolume, và bao nhiêu phản hồi cặp của người dùng đủ để học
lại metric** — lấy cảm hứng từ paper *PercepTune: Human-Perception-Guided
Code Search for Graphics Programming* (Ethan Chen, Frank Yang, Jiwon
Chang, Alexandre Chapiro, Yuhao Zhu, arXiv:2612.40376, nộp 24/12/2026,
https://arxiv.org/abs/2612.40376).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập hệ thống PercepTune (LLM tìm cấu trúc, ưu tiên
> expected improvement, học metric cảm nhận) hay nghiên cứu chủ quan
> của tác giả — abstract không công bố số liệu định lượng, chỉ nói
> chương trình của PercepTune được người tham gia ưa thích hơn
> black-box coding agent và LLM evolutionary search ở mức có ý nghĩa
> thống kê. Ba kỹ thuật abstract nêu được lab kiểm tra định tính bằng
> một không gian chương trình tự hình thức hoá, mọi tham số ghi rõ
> trong code.

## Mô hình

- 6 cấu trúc chương trình × 8 cấu hình tham số = 48 chương trình.
  Mỗi chương trình có latency exact và 3 đặc trưng chất lượng
  (độ sắc nét, ổn định thời gian, không răng cưa); đặc trưng bão hoà
  theo tham số về trần riêng của từng cấu trúc:
  `trần · (1/10 + 9/10 · rate·j/(1+rate·j))`.
- **Chất lượng cảm nhận thật** là tổng có trọng số ẩn
  (1/2, 1/3, 1/6); **metric proxy** kiểu PSNR nặng độ sắc nét
  (4/5, 1/10, 1/10). Mọi chiến lược được chấm bằng hypervolume exact
  của biên Pareto nó trả về dưới metric **thật** (điểm tham chiếu
  latency 20, chất lượng 0; oracle HV = 11,4216).
- Chiến lược: random (kỳ vọng exact qua ô lưới), greedy hypervolume,
  round-robin cấu trúc, tách cấu trúc–tham số (probe mọi cấu trúc ở
  một tham số, giữ top-m, greedy trong đó; probe tính vào ngân sách),
  bonus khám phá cho cấu trúc chưa đánh giá, greedy theo chi phí biên
  dịch. Học metric: 28 trọng số ứng viên trên simplex bước 1/6 (gồm
  trọng số thật), so sánh cặp nhiễu lật với xác suất flip, liệt kê
  exact mọi dãy kết quả 2^n, chọn biên theo MAP hoặc tối đa kỳ vọng
  posterior.

## Phát hiện chính (exact)

- **Biên thật 16/48 điểm, một cấu trúc chiếm trọn đoạn rẻ.** Cả 8
  cấu hình của A (raster-lite) nằm trên biên; đuôi chất lượng thuộc
  C7, B5–B7, D5–D7, F7. E (fast-saturate) không có điểm biên nào và
  bỏ E mất đúng 0 hypervolume — nhưng giá trị Shapley của E là
  1,6207 (nó thay thế được các cấu trúc khác trong tập con), trong
  khi leave-one-out lớn nhất là A (0,6185). Đo đóng góp cấu trúc
  bằng một con số duy nhất là tự lừa mình theo hai hướng ngược nhau.
  Tập con tốt nhất: B một mình 10,0163 (87,7% oracle), A+D 11,1250,
  A+B+F 11,3475, 5 cấu trúc (trừ E) đạt oracle.
- **Metric proxy xếp hạng rất giống thật mà vẫn mất 6,57%
  hypervolume.** Kendall tau proxy–thật = 79/94 ≈ 0,840 (1038 cặp
  thuận, 90 cặp nghịch), nhưng biên proxy bỏ trọn đuôi C7/D5–D7/F7
  và giữ B4 vốn bị trội dưới metric thật: HV thật 10,6709 so oracle
  11,4216. Census 66 trọng số thật trên simplex bước 1/10: chỉ 3/66
  cho regret 0, regret tương đối trung bình 14,11%, tệ nhất 29,94%
  tại trọng số (0, 3/5, 2/5). Tương quan xếp hạng cao không bảo vệ
  được đuôi Pareto — nơi proxy và thật bất đồng chính là nơi biên
  sống.
- **Ngân sách đánh giá không cứu được metric sai.** Greedy theo
  metric thật: ngân sách 4 đã đạt 10,8838 (95,3% oracle), 8 đạt
  11,2715, 16 đạt oracle; random kỳ vọng chỉ 7,8452 / 8,7517 /
  9,4072 ở cùng ngân sách. Greedy theo proxy bão hoà ở đúng trần
  metric 10,6709 từ ngân sách 12 — đánh giá thêm 4 hay 12 chương
  trình nữa cho thêm đúng 0. Khi trần là metric, mua thêm compute
  là đốt tiền; phải mua phản hồi.
- **Tách cấu trúc–tham số thua tìm chung, và điểm probe quyết định
  mức thua.** Ngân sách 12, metric thật: greedy chung 11,3842,
  round-robin 11,0503, tách probe j=3 giữ top-2 chỉ 10,5674. Census
  probe: j=2/top-2 tốt nhất trong họ tách (10,8881) vẫn thua
  round-robin; probe j=0/top-1 thảm hoạ 7,3764 (ở tham số 0 mọi cấu
  trúc đều ở 1/10 trần nên thứ hạng probe gần như vô nghĩa), giữ
  top-3 cứu lên 10,4488. Tách chỉ an toàn khi giữ đủ cấu trúc —
  mà giữ đủ thì gần như không tiết kiệm nữa.
- **Bonus khám phá cấu trúc chưa thử làm hại dưới metric proxy.**
  Cộng bonus β cho cấu trúc chưa đánh giá vào điểm greedy: β=0 cho
  HV thật 10,6163 ở ngân sách 8; β=1/20 đã tụt 10,5467, β=1/4 còn
  10,3780, và không β nào trong lưới {0, 1/20, 1/10, 1/4, 1/2, 1, 2}
  thắng β=0 ở ngân sách 6/8/12. Ưu tiên "vùng chưa khám phá" chỉ
  tốt khi thước đo vùng đó không lệch hệ thống.
- **Bốn so sánh cặp của người dùng gần như xoá regret metric.**
  Không phản hồi (dùng proxy): regret 0,7508. Phản hồi không nhiễu:
  2 cặp → HV 11,2526, 4 cặp → đúng oracle. Nhiễu lật 1/10: 4 cặp
  HV kỳ vọng 11,3739 (regret 0,0477, giảm ~15,7 lần), 8 cặp
  11,3990, 12 cặp 11,4035; nhiễu 1/4: 12 cặp vẫn 11,3476. Chọn biên
  theo kỳ vọng posterior thắng MAP ở ít phản hồi (4 cặp: 11,4169 so
  11,3739) và hoà ở 12 cặp. Lưu ý MAP không đơn điệu theo số cặp
  (8→10 cặp tụt 11,3990 → 11,3957): thêm một cặp kém thông tin có
  thể kéo MAP sang ứng viên tệ hơn.
- **Cặp so sánh trong cùng cấu trúc chứa đúng 0 thông tin metric.**
  Tham số cao hơn trội mọi đặc trưng nên cả 28 trọng số ứng viên đều
  đồng ý — hỏi người dùng so hai cấu hình của cùng một chương trình
  là phí phản hồi. Cặp xuyên cấu trúc gần biên mới tách ứng viên:
  B7–C7 chia 14/28 (thông tin tối đa) dù proxy và thật đồng ý người
  thắng; các cặp proxy sai người thắng (B7–D7, A7–C7, D7–F7…) là
  nơi phản hồi sửa metric.
- **Regret proxy dồn ở đuôi chất lượng cao, không ở vùng latency
  chặt.** Chọn chương trình tốt nhất dưới trần latency: proxy chọn
  đúng ở trần 3/4/5/8/10, sai ở trần 6 (regret chất lượng 0,0177),
  12 (0,0684) và 20 (0,0851, chọn B7 thay F7). Thiết bị yếu bị giới
  hạn latency thì proxy đủ dùng; bán chất lượng tối đa thì không.
- **Greedy theo gain/chi phí biên dịch chỉ thắng ở một ngân sách.**
  Chi phí biên dịch lần đầu 1–6 theo cấu trúc cộng 1 mỗi đánh giá:
  gain/chi phí thắng gain thuần ở ngân sách chi phí 12 (10,9597 so
  10,8431) nhưng thua ở 8, 16, 24 và hoà ở 32 — chuẩn hoá chi phí
  tránh được cấu trúc đắt F ở ngân sách giữa, nhưng ở ngân sách lớn
  nó trì hoãn đúng điểm đuôi F7 làm nên biên.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 23 test
python3 benchmarks/run_benchmarks.py       # 10 bảng exact, ~20 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact rational simulation of perception-guided graphics program search
(6 structures × 8 parameter settings, hidden perceptual weights vs a
sharpness-heavy proxy metric), inspired by PercepTune
(arXiv:2612.40376, abstract only). Findings: the proxy ranking
correlates strongly with the truth (Kendall tau 0.840) yet its Pareto
frontier loses 6.57% hypervolume by dropping the quality tail; greedy
search under the proxy saturates at that metric ceiling from budget 12
while true-metric greedy reaches the oracle at 16; structure/parameter
decoupling never beats joint greedy and collapses when probing at
parameter 0 (7.3764 vs 11.3842); exploration bonuses for unevaluated
structures only hurt under a biased metric; and four noisy pairwise
human comparisons cut metric regret ~15.7×, while within-structure
comparisons carry exactly zero information about the metric weights.
