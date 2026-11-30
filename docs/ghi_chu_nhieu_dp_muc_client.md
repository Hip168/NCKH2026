# Ghi chú — Nhiễu trong DP mức client (z, C, m)

> Ngày ghi: 30/11/2026. Nguồn: nhánh `dao/b8-bo-co-dinh-dp`, kết quả B8 (`results/b8_bo_co_dinh/`).
> Code: `scripts/09_ibm_fl_dp.py` (dòng 356–359), `src/fraudfl/privacy.py` (hàm `noise_multiplier`, `add_server_noise`).

## 1. Công thức nhiễu

**Độ lệch chuẩn nhiễu cộng vào mỗi tham số = z × C ÷ m**

Cách DP-FedAvg (McMahan và cộng sự, 2018) tạo ra công thức này:

1. **Client tính cập nhật:** Δ_k = w_k − w (mô hình sau khi học tại client trừ mô hình chung).
2. **Cắt (clip):** Δ_k ← Δ_k × min(1, C / ‖Δ_k‖). Sau bước này, không client nào kéo mô hình đi xa hơn C,
   nên độ nhạy của tổng là C.
3. **Server cộng nhiễu Gauss vào tổng:** Σ Δ_k + N(0, (z·C)²) cho từng tham số.
4. **Lấy trung bình trên m client:** chia cả tổng lẫn nhiễu cho m → nhiễu còn **z·C/m** mỗi tham số.

Thay số B8 (khớp với log `nhiễu/tham số`):

| | z | C | m | z × C ÷ m |
|---|---|---|---|---|
| ε = 8 | 3,50 | 0,35 | 27 | 0,045 |
| ε = 1 | 12,81 | 0,35 | 27 | 0,166 |

## 2. Số nào chọn, số nào tính

**Chỉ z phụ thuộc ε.** C và m là thiết kế thí nghiệm, giữ nguyên ở mọi mức ε.

| Ký hiệu | Là gì | Lấy từ đâu | B8 |
|---|---|---|---|
| C | Ngưỡng cắt độ dài cập nhật | Tự chọn (`--clip`), dò ở giai đoạn 22 | 0,35 |
| m | Số client mỗi vòng | Tự chọn (`--clients-per-round`), mặc định lấy tất cả | 27 |
| z | Hệ số nhiễu | **Tính ra từ ε** | 3,50 (ε=8); 12,81 (ε=1) |

### z được tính như thế nào

```python
q = m_round / K                                              # 27/27 = 1
z = noise_multiplier(eps, sample_rate=q, steps=args.rounds)  # Opacus get_noise_multiplier
```

Opacus tìm **z nhỏ nhất** sao cho sau T vòng tổng ngân sách riêng tư vẫn ≤ ε:

**z = f(ε, δ, q, T)**

| Đầu vào | B8 | Ảnh hưởng tới z |
|---|---|---|
| ε | 8 hoặc 1 | ε nhỏ → z lớn |
| δ | 10⁻⁵ (cố định trong code) | δ nhỏ → z lớn |
| q = m / K | 27/27 = 1 (không lấy mẫu con) | q lớn → z lớn |
| T (số vòng) | 30 | T lớn → z lớn |

C không có trong công thức của z. m chỉ ảnh hưởng gián tiếp qua q.

## 3. Vai trò của C và m

- **m:** tăng m thì nhiễu chia cho số lớn hơn, nhưng nếu K không đổi thì q tăng, kéo z tăng theo.
  Cách duy nhất thật sự giảm nhiễu là **có nhiều client (K lớn)**. Với 27 nước thì không làm được.
- **C:** nhiễu tỷ lệ với C, nhưng tín hiệu cũng bị cắt về tối đa C, nên tỷ lệ nhiễu/tín hiệu **gần như không phụ thuộc C**.
  C chỉ quyết định cắt nhiều hay ít:
  - C nhỏ: cắt mạnh, cập nhật bị méo.
  - C lớn: cắt ít, nhưng nhiễu lớn theo.

## 4. Vì sao 27 client làm DP mức client rất đắt

- Tín hiệu: trung bình các Δ_k, độ dài tối đa C (không phụ thuộc m).
- Nhiễu: cả vector (d tham số) dài khoảng z·C·√d / m.

**Nhiễu / tín hiệu ≈ z × √d ÷ m**

Ví dụ minh hoạ với d = 10.000 (chưa đếm số tham số thật của MLP):

| | z | m | Nhiễu / tín hiệu |
|---|---|---|---|
| Đề tài, ε = 1 | 12,8 | 27 | ≈ 47 lần |
| Kiểu McMahan 2018 (z giả định ~1) | ~1 | ~5.000 | ≈ 0,02 lần |

→ Ở ε = 1 với 27 nước, nhiễu lấn át tín hiệu, nên mô hình chung chỉ còn PR-AUC 0,002 (1% gộp chung).
Lúc dùng 802 ngân hàng làm client (giai đoạn 32), cùng ε = 1 vẫn giữ được 86% so với FL không DP.

## 5. Muốn giảm nhiễu thì làm gì

- **Giữ ε, giảm z:** chạy ít vòng hơn (T nhỏ), hoặc lấy mẫu ít client mỗi vòng (q nhỏ) — chỉ có lợi khi có nhiều client.
- **Đổi loại DP:** DP mức giao dịch (DP-SGD trong từng nước, B9) ở ε = 1 đạt khoảng 75% gộp chung (mới 3 fold).
  Phải ghi rõ nó bảo vệ **từng giao dịch**, không phải **cả một nước**.
- **Chấp nhận ε lớn hơn:** ε = 1 là mức khắt khe; nhiều hệ thống thực tế nằm ở 1 < ε ≤ 10
  (theo hướng dẫn "How to DP-fy ML", Ponomareva và cộng sự, 2023 — cần kiểm lại nguồn trước khi trích dẫn).

## 6. Ngưỡng ε thường dùng

ε là **ngân sách riêng tư**: ε càng nhỏ thì kẻ tấn công càng khó biết một client (hoặc một giao dịch) có nằm trong dữ
liệu huấn luyện hay không. Người ta chọn ε trước, rồi mới tính độ nhiễu z từ ε (mục 2).

### Ba bậc (Ponomareva và cộng sự, "How to DP-fy ML", JAIR 77, 2023 — Google Research) ✅ đã kiểm chứng

| Bậc | ε | Đánh giá của tác giả |
|---|---|---|
| 1 | **ε ≤ 1** | Bảo vệ hình thức mạnh, nhưng thường làm giảm hiệu năng lớn với mô hình lớn, có thể không khả thi |
| 2 | **ε ≤ 10** | "Hợp lý" — mục tiêu được dùng rộng rãi trong thực tế dù chưa có văn bản chuẩn nào quy định |
| 3 | ε > 10 | Yếu; riêng DP chưa đủ chứng minh ẩn danh, cần thêm kiểm toán riêng tư thực nghiệm |

Tác giả khuyên chọn bậc thấp nhất (ε nhỏ nhất) mà bài toán còn làm được.

### Ví dụ thực tế ✅ đã kiểm chứng

| Hệ thống | Loại DP | ε (và δ) | Ghi chú |
|---|---|---|---|
| Abadi và cộng sự, CCS 2016 (bài gốc DP-SGD), MNIST | Mức bản ghi | ε = 0,5 / 2 / 8, δ = 10⁻⁵ | Độ chính xác test 90% / 95% / 97% |
| McMahan và cộng sự, ICLR 2018 (DP-FedAvg, mô hình ngôn ngữ) | **Mức người dùng (giống DP mức client)** | ε = 4,6, δ = 10⁻⁹ | 763.430 người dùng, **trung bình 5.000 người/vòng**, 4.980 vòng; đạt bằng mô hình không DP. Nếu có 10⁸ người dùng thì ε giảm còn 1,2 |
| Google Gboard (Xu và cộng sự, ACL Industry 2023) | DP-FL mức người dùng | Báo theo **ρ-zCDP với ρ ∈ (0,3; 2)**, không báo ε trực tiếp | Hơn 15 mô hình chạy thật; mọi mô hình ngôn ngữ dự đoán từ tiếp theo của Gboard nay đều có DP |
| Apple (tài liệu "Differential Privacy Overview") | Local DP | QuickType ε = 8 (2 lần gửi/ngày); Emoji ε = 4 (1 lần/ngày); Safari ε = 4–8 tuỳ phiên bản tài liệu | Ngân sách làm mới mỗi ngày; nhóm nghiên cứu độc lập (arXiv 1709.02753) ước tính tổng tới ~16/ngày trên macOS 10.12 |
| Điều tra dân số Mỹ 2020 (dữ liệu phân vùng bầu cử) | DP trung tâm | **Tổng ε = 19,61** (17,14 cho dữ liệu người + 2,47 cho dữ liệu nhà ở) | Bản thử tháng 4/2021 dùng ε = 12,2; được nâng lên để giảm nhiễu |

### Rút ra cho đề tài

- Các hệ thống thật chủ yếu nằm ở **ε ≈ 4–8 cho từng tính năng** (bậc 2); có hệ thống vượt 10 (Điều tra dân số Mỹ: 19,61).
- **Ví dụ DP mức client duy nhất đạt ε nhỏ (McMahan 2018, ε = 4,6) cần trung bình 5.000 client mỗi vòng.**
  Muốn xuống ε ≈ 1 thì cần cỡ 10⁸ người dùng. Đề tài chỉ có 27 nước → ε ≤ 1 mức client gần như không thể đạt
  với hiệu năng tốt; đây là giới hạn của phương pháp, không phải lỗi cài đặt.
- ε = 8 của đề tài ngang mức Apple dùng cho QuickType và nằm trong bậc 2 theo Google.

### Hệ số nhiễu z đi kèm

- DP-SGD mức bản ghi (dữ liệu hàng triệu dòng): z thường khoảng 0,5–2 (kinh nghiệm chung, chưa trích nguồn cụ thể).
- DP-FL mức người dùng: z vừa phải nhưng có hàng nghìn client mỗi vòng nên nhiễu bị pha loãng (McMahan 2018: 5.000/vòng).
- Đề tài (27 client, 30 vòng, q = 1): ε = 8 → z = 3,5; ε = 1 → z = 12,8.

### Nguồn

- Ponomareva và cộng sự (2023). How to DP-fy ML. JAIR 77:1113–1201. https://arxiv.org/abs/2303.00654 ;
  blog: https://research.google/blog/making-ml-models-differentially-private-best-practices-and-open-challenges/
- Abadi và cộng sự (2016). Deep Learning with Differential Privacy. ACM CCS, 308–318. https://arxiv.org/abs/1607.00133
- McMahan, Ramage, Talwar, Zhang (2018). Learning Differentially Private Recurrent Language Models. ICLR.
  https://arxiv.org/abs/1710.06963
- Xu và cộng sự (2023). Federated Learning of Gboard Language Models with Differential Privacy. ACL Industry, 629–639.
  https://aclanthology.org/2023.acl-industry.60
- Apple. Differential Privacy Overview. https://www.apple.com/privacy/docs/Differential_Privacy_Overview.pdf ;
  Tang và cộng sự (2017). Privacy Loss in Apple's Implementation of DP on MacOS 10.12. https://arxiv.org/abs/1709.02753
- U.S. Census Bureau (09/06/2021). Census Bureau Sets Key Parameters to Protect Privacy in 2020 Census Results.
  https://www.census.gov/newsroom/press-releases/2021/2020-census-key-parameters.html

### Áp vào đề tài

- Mục tiêu **ε ≤ 1** thuộc bậc 1, khắt khe hơn mặt bằng thực tế.
- ε = 8 đang dùng thuộc bậc 2, cùng vùng với các hệ thống thực tế.
- **ε mức client và ε mức giao dịch không cùng nghĩa:** cùng con số ε = 1, mức client che cả một nước, mức giao dịch
  chỉ che từng giao dịch (bảo vệ yếu hơn). Báo cáo phải ghi rõ loại.
- Gợi ý trình bày: báo cáo theo nhiều mức (ε = 1 / 4 / 8) để hội đồng thấy đánh đổi riêng tư – hiệu năng,
  thay vì chỉ một ngưỡng duy nhất.

## 7. So với mục tiêu Slide 10 (FL + DP ≥ 85% gộp chung, ε ≤ 1)

Bộ Kết hợp (48 cột), gộp chung PR-AUC = 0,343 → cần ≥ 0,292.

| Cách | PR-AUC | % gộp chung | Đạt? |
|---|---|---|---|
| FL + DP ε = 1 mức client + trộn | 0,170 | 50% | Chưa đạt |
| FL + DP ε = 1 mức giao dịch + trộn (B9, 3 fold) | 0,258 | 75% | Chưa đạt, thiếu ~10 điểm |
| FL + DP ε = 8 + tinh chỉnh | 0,261 | 76% | Chưa đạt (ε = 8 > 1) |
