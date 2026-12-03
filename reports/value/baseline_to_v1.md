# Báo cáo Lesson Learned: `VDN Baseline (Chị Kim Anh) → VDN v1`

> Tài liệu này đi theo đúng trình tự 2 pha bắt buộc của [WORKFLOW.md](../../WORKFLOW.md): **Phần A** chẩn đoán lỗi của bản Baseline chị Kim Anh và lập kế hoạch sửa tối giản trước khi chạy; **Phần B** đối chiếu kết quả thực tế sau khi chạy xong `VDN v1` và chỉ ra nút thắt mới ($P_1^*$) cho vòng `v1 → v2` sạch.

---

# PHẦN A — TRƯỚC KHI CHẠY `VDN v1`: Phân tích lỗi Baseline chị Kim Anh & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `value-based-baseline` (TA Nguyễn Kim Anh) → `VDN v1` (`vdn_v1`)
- **Trục sửa ở `v1`:** Hạ tầng song song hóa + Ổn định Replay Buffer & Mục tiêu TD cho off-policy VDN *(giữ nguyên 100% kiến trúc `AgentQ`, phép trộn `vdn_mix`, đầu ra `QToLogits(25.0)`, đối thủ `100% RandomPolicy` và tham số thưởng để có biến kiểm soát sạch)*
- **Notebook `v1`:** [A_value_based_v1.ipynb](../../notebooks/value/A_value_based_v1.ipynb) (`a-value-based-ver1`)
- **Trạng thái:** `KEEP` *(đã chạy xong và làm nền hạ tầng ổn định cho các bản Value-Based sạch tiếp theo)*

## 2. Hiện trạng của Baseline chị Kim Anh *(từ độ đo sẵn có trong `value-based-baseline (2).ipynb`)*

### 2.1. Nhật ký huấn luyện gốc
- **Phần cứng & tốc độ:** chạy `1` bàn cờ đơn trên GPU `Tesla T4` (`torch 2.11.0+cu130`), chia giờ `25 phút Easy + 30 phút Hard` (tổng `3,301.1 giây`):
  - `Easy`: `199,489 steps` (`~133.1 steps/s`), `49,735+` updates (`batch_size=8`, `replay_size=512`). Đạt `win10 = 1.00` lần đầu tại `9,000 steps` (`eps = 0.829`), nhưng sau đó mất ổn định nặng: **`83/191` mốc (`43.5%`) tụt xuống dưới `1.00`**, sập tới `win10 = 0.10` tại `65k–67k` và `136k–137k steps`, TD loss vọt lên đỉnh `0.6372` (`step 61k`).
  - `Hard`: `243,765 steps` (`~135.5 steps/s`), `60,735+` updates. Đạt `win10 = 1.00` lần đầu tại `17,000 steps` (`eps = 0.677`), nhưng **`105/227` mốc (`46.3%`) tụt xuống dưới `1.00`**, sập kéo dài ở `win10 = 0.10 – 0.20` (`70k–110k steps`, `death10` nhảy tới `16.2%` ở `120k`), TD loss vọt `5` lần `≥ 0.05` (đỉnh `0.3215` ở `44k`, `0.2031` ở `220k`).
- **Tổng trải nghiệm thu được:** `443,254 steps` trong toàn bộ `55` phút.

### 2.2. Kết quả đánh giá chính thức Subtask A (Cell 19) & Quy đổi Subtask B ($S_B$)

Theo công thức điểm Subtask B $s_e = 0.8\,\mathbb{I}[\Delta N_e > 0] + 0.4\,\mathbb{I}[\Delta N_e = 0] + 0.1 + 0.1\,\frac{\Delta N_e}{81}$, kỳ vọng $S_B$ tính trực tiếp từ tỷ lệ thắng/hòa và hiệu số kill–death là:
$$S_B = 0.8 \cdot \text{win} + 0.4 \cdot \text{draw} + 0.1 + 0.1 \cdot \frac{\text{kill\_pct} - \text{death\_pct}}{100}$$

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `85.8%` | `0.8%` | `106.92` | `500` | `0.985` |
| `easy_to_easy` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `10.1%` | `100.0%` | `0.10` | `66` | `0.010` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `72.6%` | `5.0%` | `14.48` | `500` | `0.968` |
| `hard_to_hard` | `base_policy` | `0.0%` | `2.0%` | `98.0%` | `0.9%` | `95.4%` | `0.01` | `360` | `0.014` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `71.6%` | `1.0%` | `70.68` | `500` | `0.971` |
| `easy_to_hard` | `base_policy` | *(chưa ghi)* | — | — | — | — | — | — | — |

*(Ghi chú: output Cell 19 trong `value-based-baseline (2).ipynb` chỉ in 5 dòng đầu nên dòng `easy_to_hard` vs `base_policy` chưa có số liệu lưu sẵn.)*

## 3. Phân tích lỗi của Baseline chị Kim Anh *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn từ bảng trên & log train):**
  1. **Chính sách off-policy sập lặp đi lặp lại ngay trước `Random`:** Sau khi đạt `win10 = 1.00`, có tới `43.5%` số mốc ở `Easy` (`83/191`) và `46.3%` số mốc ở `Hard` (`105/227`) rơi ngược xuống dưới `1.00` (tụt tận `win10 = 0.10`), đi kèm các gai TD loss nhảy vọt `> 1,000×` lên `0.32 – 0.64`.
  2. **Chưa dứt điểm sạch quân `Random`:** Dù thắng `100%` theo điểm số, cả 3 bài đánh `Random` đều kéo dài hết trọn `500` lượt mà chỉ diệt được `71.6% – 85.8%` quân địch.
  3. **Thua trắng trước `base_policy`:** Cả `E→E` và `H→H` đều đạt `0.0%` thắng (`K/D = 0.01 – 0.10`, $S_B = 0.010 – 0.014$).

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_0^*$):**
  1. **Số đo bất thường:** `win10` sập từ `1.00 → 0.10` ngay sau mốc `50k steps` (khi `eps` vừa hạ về `0.05`), cùng các gai TD loss `0.32 – 0.64`.
  2. **$\rightarrow$ Trạng thái học của mô hình:** Mạng $Q$ liên tục **quên sạch kỹ năng vừa học (`catastrophic forgetting`)** — cứ sau vài nghìn bước ổn định là vài batch cập nhật lệch hướng lại kéo chính sách sụp đổ ngay trước `Random`.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra trong code Baseline Cell 13 ($P_0^*$ — Bất ổn Replay Buffer siêu nhỏ & Nhiễu mục tiêu TD):**
     - **(a) Replay Buffer quá nhỏ & tương quan mẫu cực nặng (`replay_size = 512`, `1` env, `batch_size = 8`):** Do lưu ảnh `float16` cho cả `x` và `xn` trong `deque` tốn RAM nên bản gốc phải bóp dung lượng sổ nhớ xuống đúng `512` bước — vừa vặn **~1 ván `500` lượt**. Khi `eps` chạm `0.05`, toàn bộ `512` mẫu gần như trùng lặp một quỹ đạo; chỉ cần vài mini-batch `8` mẫu có phương sai cao làm lệch $Q$, agent đi sai đường và lập tức ghi đè toàn bộ `512` ô nhớ bằng trải nghiệm tệ, tạo thành vòng xoáy sập chính sách.
     - **(b) Sai lệch mục tiêu Bellman tích tụ:** cập nhật cứng `target_every = 150` gây nhảy bậc target; gán `ends = float(finished)` cắt luôn bootstrap tại bước giới hạn thời gian `500` (ép nhầm $Q(s_{500}) = 0$ dù trên bàn cờ còn `> 70` quân sống); thế năng `phi = x[..., 3].sum((1, 2))` không chặn cận trên; lịch `epsilon_decay_steps = 50_000` khóa cứng theo số bước thay vì tỷ lệ đồng hồ $\rho$.
  4. **Kiểm tra loại trừ *(Vì sao ở `v1` chưa đổi kiến trúc `QMIX`/`ResConv`, thưởng hay đối thủ?)*:** Khi chính sách VDN off-policy đang tự sập `win10: 1.0 → 0.1` trên nền buffer `512` bước trước đối thủ `Random` đơn giản nhất, mọi thay đổi phức tạp hơn (như `QMIX`, Self-Play hay sửa reward) sẽ bị trộn lẫn công/tội với bất ổn tối ưu hóa. Bắt buộc phải làm sạch nền Replay + TD target trước để thấy đúng giới hạn thật của VDN chuẩn.

- **Thí nghiệm kiểm chứng tối thiểu:** Không cần — log Cell 15 của bản gốc (sập `win10` xuống `0.10` sau mốc `50k` và các gai loss `0.32 – 0.64`) đã xác nhận trực tiếp cả hai điểm nghẽn của $P_0^*$.

## 4. Kế hoạch sửa tối giản cho `VDN v1`

- **Biến kiểm soát giữ nguyên 100% từ Baseline:** Giữ nguyên kiến trúc `AgentQ` CNN (`Conv 7→32→32→256→21`), phép trộn `vdn_mix`, đóng gói `QToLogits(25.0)`, đối thủ train (`100% RandomPolicy`), tham số thưởng (`step_reward=0.0`, `dead_penalty=-1.0`, `attack_penalty=-0.02`, `approach_coef=0.05`) và trần tổng giờ ~`55` phút.
- **Nâng cấp mục tiêu nhắm thẳng $P_0^*$:**
  1. *Phá tương quan & mở rộng Replay không tràn RAM:* Chạy `FastVecEnv` `4` bàn cờ song song qua `mp.Pipe` (khóa `OMP_NUM_THREADS=1`, nén ảnh `uint8`) kết hợp `Uint8RingBuffer` lưu được **`40,000` bước** (gấp **`78×`** baseline) trong **`< 4.5 GB` RAM**, phân bổ lại giờ `15p Easy + 40p Hard` cho bản đồ `Hard` đa dạng hơn.
  2. *Ổn định cập nhật TD off-policy:* Tăng `batch_size = 32` (`4×`), `updates_per_train = 2`, đổi hard target copy sang cập nhật mềm **Polyak** (`polyak_tau = 0.005`), lọc bỏ bước cắt thời gian `500` trong `sample_nstep` (chỉ đặt `disc = 0` khi kết thúc thật `true_term`), chặn thế năng $\Phi(o) = \min(\#\text{enemy}, 5)/5 \in [0, 1]$, và đồng bộ lịch `epsilon_decay_rho = 0.60` + `LR decay` tuyến tính (`1.0 → 0.15`) theo đồng hồ thực.
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):** Mở rộng Replay Buffer lên `40,000` bước từ `4` env song song phá vỡ tương quan chuỗi thời gian (giả định i.i.d. trong DQN/VDN) và ngăn vòng xoáy quên bài khi $\epsilon$ giảm thấp. Kết hợp mini-batch `32`, cập nhật mềm Polyak ($\tau = 0.005$) và lọc chuẩn bước truncation `500` giữ mục tiêu Bellman $y_t$ biến thiên mượt, giúp quá trình hồi quy $Q_{\text{tot}}$ hội tụ ổn định.
- **Dự đoán kiểm chứng được (Falsifiable) trước khi bấm chạy:**
  - *Tiêu chí `KEEP`:* Xóa sổ hoàn toàn hiện tượng sập chính sách sau khi hội tụ (`win` giữ ổn định `1.00`, không còn các nhịp tụt về `0.10–0.20`), TD loss trên `Hard` giữ ổn định `< 0.05`, lượng mẫu TD cập nhật trên `Hard` tăng rõ rệt, và tỷ lệ hạ `Random` vượt rõ mức `71.6% – 85.8%` của baseline.
  - *Tiêu chí `REVERT`:* Nếu vẫn sập `win < 0.50` sau khi đạt `1.00`, loss tiếp tục nổ `> 0.1`, hoặc buffer tràn RAM / chạy chậm hơn baseline → quay lại kiểm tra `Uint8RingBuffer` và `FastVecEnv`.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_baseline_to_v1.diff.md](../../diffs/value_baseline_to_v1.diff.md) *(`7` cells code: `Cell 4, 9, 11, 13, 15, 17, 21`, `+544 / -156` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `VDN v1`: So sánh với Baseline chị Kim Anh & Bài học

## 5. So sánh thực tế `VDN v1` vs `Baseline chị Kim Anh`

### 5.1. So sánh hiệu suất & độ ổn định huấn luyện

| Chỉ số huấn luyện | Baseline chị Kim Anh | `VDN v1` (thực chạy) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| Thời gian train (`Easy / Hard` & tổng) | `1499.0s / 1799.0s` (`3301.1s`) | `898.1s / 2398.0s` (`3301.8s`) | Đều ≤ `55` phút |
| Dung lượng Replay Buffer | `512 steps` (~1 ván) | **`40,000 steps`** (`< 4.5 GB` RAM) | **Gấp `78×`** |
| Số bước `Easy / Hard` (tổng) | `199,489 / 243,765` (`443,254`) | `130,608` (`145 sps`, `358` ván) / **`328,000`** (`137 sps`, `666` ván) (`458,608`) | `Hard` **`+34.6%`** |
| Lượt chuyển TD đã học trên `Hard` (`upd × batch`) | `60,735 × 8 ≈ 486K` | **`40,752 × 32 ≈ 1.30M`** *(Easy: `512K` vs `398K`)* | **`2.68×` trên Hard** |
| Số mốc sập `win < 1.0` sau khi đạt `1.0` lần đầu | `Easy`: `83/191` (**`43.5%`**, min `0.10`)<br>`Hard`: `105/227` (**`46.3%`**, min `0.10`) | `Easy`: **`0/111` (`0.0%`)**<br>`Hard`: **`0/307` (`0.0%`)** | **Triệt tiêu `100%` sập** |
| Số gai TD loss `≥ 0.05` | `Easy`: `4` lần (`max 0.6372`)<br>`Hard`: `5` lần (`max 0.3215`) | `Easy`: `1` lần cuối (`0.1073`)<br>`Hard`: **`0` lần (`max 0.0058`)** | Loss Hard giảm **`>55×`** |

### 5.2. So sánh đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`) & $S_B$

| Bài kiểm tra | Đối thủ | Baseline *(Win / Kill / Death / K/D / Len / $S_B$)* | `VDN v1` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :--- | :--- | :---: |
| `easy_to_easy` | `random` | `100.0% / 85.8% / 0.8% / 106.92 / 500 / 0.985` | `100.0% / 94.6% / 1.7% / 54.75 / 500.0 / 0.993` | Kill **`+8.8%`**, `+0.008 S_B` |
| `easy_to_easy` | `base_policy` | `0.0% / 10.1% / 100.0% / 0.10 / 66 / 0.010` | `0.0% / 0.4% / 99.3% / 0.00 / 319.1 / 0.001` | Sống lâu hơn (`319` vs `66`), nhưng Kill còn `0.4%` |
| `hard_to_hard` | `random` | `100.0% / 72.6% / 5.0% / 14.48 / 500 / 0.968` | `100.0% / 97.5% / 3.9% / 24.99 / 491.7 / 0.994` | Kill **`+24.9%`**, `+0.026 S_B` |
| `hard_to_hard` | `base_policy` | `0.0% (2% draw) / 0.9% / 95.4% / 0.01 / 360 / 0.014` | `0.0% / 0.8% / 83.1% / 0.01 / 409.3 / 0.018` | Giảm chết `-12.3%`, vẫn chỉ `0.8%` Kill |
| `easy_to_hard` | `random` | `100.0% / 71.6% / 1.0% / 70.68 / 500 / 0.971` | `100.0% / 78.8% / 3.9% / 20.08 / 500.0 / 0.975` | Kill **`+7.2%`**, `+0.004 S_B` |
| `easy_to_hard` | `base_policy` | *(chưa ghi trong bản gốc)* | `0.0% (2% draw) / 1.3% / 89.8% / 0.01 / 275.0 / 0.019` | Vẫn gần như không hạ được địch (`1.3%`) |

![Đường cong huấn luyện VDN v1](../../runs/value_v1/vdn_v1_training_curves.png)

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP`)

- **Đối chiếu với Phần A:** Đạt trọn vẹn các tiêu chí sửa $P_0^*$:
  - Triệt tiêu `100%` hiện tượng sập `win` sau hội tụ (`0/418` mốc tụt dưới `1.00`, thay vì `188/418` mốc sập ở baseline).
  - TD loss trên `Hard` giữ cực êm (`max 0.0058`, không còn một gai nào `≥ 0.05`); tổng lượng mẫu TD đã học trên `Hard` tăng **`2.68×`** (`1.30M` vs `486K`).
  - Tỷ lệ hạ `Random` tăng đều cả 3 bài (`+8.8%` ở `E→E`, `+24.9%` ở `H→H`, `+7.2%` ở `E→H`).
- **Ghi nhận thẳng thắn về giới hạn còn lại:** Trước `base_policy`, `VDN v1` vẫn thắng `0.0%` và chỉ hạ được `0.4% – 1.3%` quân địch — kém xa `MAPPO v1` (`34.1% – 76.4%` kill) dù cả hai đều train cùng đối thủ `Random`, cùng kiến trúc CNN cơ bản và cùng tham số thưởng `dead=-1.0`.
- **Chốt:** **`KEEP`** — dùng `A_value_based_v1.ipynb` làm nền hạ tầng off-policy sạch và ổn định cho chuỗi cải tiến 1 đòn bẩy từ `v2` trở đi.

## 7. Vấn đề mới lộ ra ở `VDN v1` ($P_1^*$) & Bài học gửi thầy

Tại sao chạy cùng đối thủ `Random`, cùng CNN và cùng phần thưởng như `MAPPO v1`, mà `VDN v1` không sập replay nữa nhưng vẫn gần như **không biết đánh địch** (`0.4% – 1.3%` kill vs `base_policy`, mất `500` lượt mới dọn gần xong `Random`)? Đối chiếu nhật ký `vdn_v1_*_history.jsonl` và quan sát trực tiếp 6 replay GIF trong `results (2).zip` cho ra đúng 1 chuỗi DFS rõ ràng:

- **Chuỗi DFS 1 mạch từ số liệu & replay `VDN v1`:**
  1. **Số đo bất thường của `v1`:**
     - Gặp `Random`, `VDN v1` kéo dài **`492 – 500` lượt** (`15×` chậm hơn `33` lượt của `MAPPO v1`), gặp `base_policy` chỉ hạ **`0.4% – 1.3%`** (`red_kills = 0` trong cả 3 replay vs Base).
     - Nghịch lý rõ rệt trong `vdn_v1_easy_history.jsonl`: tại `step 40,000` (`eps = 0.501`), quân ta diệt `100% Random` chỉ trong **`170.4` lượt** (`kill = 99.9%`); nhưng khi `eps` giảm xuống `0.05` (`80k → 130k steps`), `mean_len` lại **phình ngược lên `500.0` lượt** và `kill` rơi về `91% – 95%`! Tức chính sách greedy thực tế tệ hơn khi còn pha `50%` hành động ngẫu nhiên.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ (quan sát trực tiếp replay GIF của `vdn_v1`):**
     - Trên `Hard` (cả vs `Random` lẫn vs `Base`), ngay từ đầu ván có **`~25–27` lính hàng sau quay ngược ra bám chết dọc tường trái (`x = 0`) suốt 500 lượt không hề tham chiến** (trận `Hard vs Base` còn sống `27` quân ở lượt `500` nhưng `red_kills = 0`!). Toán tiền tuyến trên `Hard vs Random` sau khi quét xong cũng kẹt dọc tường phải (`x = 44`) bỏ mặc `3` quân `Random` còn sống giữa sân.
     - Trên `Easy vs Random`, `~65` lính tụm cục đứng yên ngay vùng Đỏ trung tâm suốt `~400` lượt cuối dù vẫn còn `3` quân địch chạy bên ngoài; khi gặp `base_policy`, lính bị áp sát và quét sạch mà gần như không phản công trúng.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_1^*$ — Sụp đổ phân bổ công trạng trên 81 quân / "Hội chứng lính lười — Lazy Agent" của VDN thuần):**
     Trong `VDN v1`, toàn bộ thưởng của `81` quân bị gộp về 1 vô hướng đội $R_{\text{team},t} = \frac{1}{81}\sum_{j=1}^{81} m_{j,t}\,r_{j,t}$ và hồi quy qua tổng $Q_{\text{tot}} = \frac{1}{81}\sum_{j=1}^{81} m_{j,t}\,Q_\theta(o_{j,t}, a_{j,t})$, dẫn tới gradient cập nhật cho mỗi lính $i$ chỉ là:
     $$\frac{\partial \mathcal{L}_{\text{VDN}}}{\partial Q_\theta(o_{i,t}, a_{i,t})} = -\frac{1}{81}\,\delta_t = -\frac{1}{81^2}\sum_{j=1}^{81}\Big(r_{j,t} + \gamma\, m'_{j,t} Q_{\bar{\theta}}(o'_{j,t}, a^*_j) - Q_\theta(o_{j,t}, a_{j,t})\Big)$$
     Khác với `MAPPO v1` (mỗi lính nhận trực tiếp $r_{i,t}$ cá nhân với tỷ lệ tín hiệu/nhiễu `1:1`), VDN thuần trên 81 quân mắc đồng thời hai bệnh:
     - **(i) Pha loãng tín hiệu `80:1`:** Một phát chém trúng hay giết `Random` của riêng lính $i$ làm $R_{\text{team},t}$ nhích lên rất nhỏ, bị nhấn chìm hoàn toàn dưới phương sai thưởng/phạt của `80` đồng đội khác trong cùng bước.
     - **(ii) Không gian nghiệm rỗng 80 chiều ("Lazy Agent", Sunehag et al., 2018):** Hàm mất mát VDN chỉ ràng buộc *tổng* $\sum_j Q_j$ chứ không ràng buộc từng $Q_i$. Các lính hàng sau không thấy địch nhưng thấy tường trái lặp đi lặp lại trong vùng nhìn; khi tiền tuyến diệt `Random` tạo $R_{\text{team},t} > 0$, nhóm lính đứng yên ở tường trái vẫn được chia đều TD dương mà không chịu rủi ro mất `-1.0`. Dưới `argmax` khi `eps → 0.05`, chiến thuật bám tường/tụm cục trở thành điểm cân bằng lười biếng ổn định (khi `eps = 0.50`, nhiễu ngẫu nhiên còn đẩy lính rời tường dọn sân trong `170` lượt; khi `eps = 0.05`, lính đông cứng trên tường suốt `500` lượt).
  4. **Kiểm tra loại trừ *(Vì sao phải tháo nút $P_1^*$ trước Self-Play, QMIX hay Action Masking?)*:**
     - *Chưa nên bật Self-Play trước:* Khi `VDN v1` còn chưa tự gắn được hành động tấn công với phần thưởng ngay trước `Random` (`0.4%` kill vs `base`, 1/3 quân bám tường), tự đấu với chính nó chỉ sinh ra 2 đội cùng bám tường và càng tăng nhiễu chéo trong $R_{\text{team},t}$.
     - *Khóa nút đánh trượt (`Action Masking`) chưa trị tận gốc:* Lính bám tường hay tụm cục đang chọn các hành động *di chuyển/đứng yên hợp lệ*, không chỉ do đánh trượt vào không khí.
     - *Thay ngay `QMIX` khi chưa có neo cá nhân:* `QMIX` cũng chỉ học từ duy nhất 1 vô hướng $R_{\text{team},t}$, nên không tự giải quyết được pha loãng tín hiệu `80:1` ở giai đoạn đầu nếu từng $Q_i$ chưa có tín hiệu thưởng cá nhân dẫn đường.

- **Đề xuất hướng mở tiếp theo cho `value-v2` sạch (1 đòn bẩy duy nhất nhắm thẳng $P_1^*$):** Trục **(D) Tối ưu hóa / Phân bổ công trạng** — bật **loss phụ trợ cá nhân (`aux_iql_coef = 0.2`)** ngay trên nền `VDN v1`:
  $$\mathcal{L} = \mathcal{L}_{\text{VDN}} + \lambda_{\text{aux}}\,\mathcal{L}_{\text{IQL}}, \qquad \lambda_{\text{aux}} = 0.2$$
  *(tức "Van #2" trong [PLAN.md](../../PLAN.md): tận dụng thẳng đầu ra $Q_\theta(o_{i,t}, a_{i,t})$ đã tính sẵn, không thêm forward pass, giữ nguyên 100% `AgentQ`, `vdn_mix`, `RandomPolicy`, thưởng `v1`).* Khi từng $Q_i$ vừa khớp tổng $Q_{\text{tot}}$ vừa chịu neo hồi quy trực tiếp về $r_{i,t} + \gamma\,Q_{\bar{\theta}}(o'_{i,t}, a^*_i)$, lính bám tường không còn được hưởng ké thưởng của tiền tuyến mà buộc phải tiến lên tham chiến và dứt điểm địch trước khi sang `v3` (Self-Play PFSP) và `v4` (`QMIX`).
  *(Ghi chú: trong repo hiện có sẵn bản `qmix_v2` được chạy trước khi khóa [WORKFLOW.md](../../WORKFLOW.md) nên đã gộp 6 thay đổi cùng lúc; team cần thống nhất chốt dứt điểm `value-v2` sạch 1 đòn bẩy từ nền `VDN v1`.)*

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Replay buffer quá nhỏ (`512` bước) là nguyên nhân trực tiếp gây sập chính sách off-policy:** Chuyển sang `Uint8RingBuffer` `40,000` bước (`< 4.5 GB` RAM) + Polyak + lọc bước cắt `500` xóa sạch `100%` lần sập `win` (`0/418` vs `188/418` ở baseline).
2. **Đối chứng cùng điều kiện (`MAPPO v1` vs `VDN v1`) phơi bày trực tiếp nút thắt công trạng của Value-Based ở quy mô 81 quân:** Cùng train `Random`, cùng CNN, cùng thưởng `dead=-1.0`, `MAPPO v1` dọn sạch `Random` trong `33` lượt và hạ `76.4% base_policy`, trong khi `VDN v1` mất `500` lượt và chỉ hạ `< 1.3%` do pha loãng `1/81` và hội chứng *Lazy Agent* bám tường.
3. **Không sao chép mù quáng trình tự sửa giữa 2 họ thuật toán:** `MAPPO v1` đã qua bài toán công trạng nên `v2` đi thẳng sang Self-Play; ngược lại `VDN v1` kẹt trước ở phân bổ công trạng cá nhân nên bắt buộc phải tháo nút neo công trạng ($\mathcal{L}_{\text{IQL}}$) trước khi nâng lên Self-Play hay `QMIX`.
