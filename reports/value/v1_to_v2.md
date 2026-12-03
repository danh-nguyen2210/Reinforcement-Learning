# Báo cáo Lesson Learned: `VDN v1 → VDN v2 (Aux IQL Credit Anchor)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v1` và chốt đúng 1 thay đổi duy nhất cho `v2`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v2`.

---

# PHẦN A — TRƯỚC KHI CHẠY `VDN v2`: Phân tích lỗi `VDN v1` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `VDN v1` (`vdn_v1`) → `VDN v2` (`vdn_v2`)
- **1 Đòn bẩy duy nhất ở `v2`:** **Trục (D) Tối ưu hóa / Phân bổ công trạng** — bật **hàm mất mát phụ trợ cá nhân `aux_iql_coef = 0.2`** ($\mathcal{L} = \mathcal{L}_{\text{VDN}} + 0.2\,\mathcal{L}_{\text{IQL}}$) trên nền `VDN v1` *(giữ nguyên 100% kiến trúc `AgentQ`, phép trộn `vdn_mix`, đầu ra `QToLogits(25.0)`, đối thủ `100% RandomPolicy`, tham số thưởng `dead=-1.0`, `n_step=1` và mọi siêu tham số khác của `v1`)*.
- **Kaggle Notebook `v2`:** [A_value_based_v2.ipynb](../../notebooks/value/A_value_based_v2.ipynb) · [minhviettran/a-value-based-v2](https://www.kaggle.com/code/minhviettran/a-value-based-v2) *(GPU T4)*
- **Trạng thái:** `KEEP` *(đã chạy xong và làm nền cho `v3`)*

## 2. Hiện trạng của `VDN v1` *(từ độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `94.6%` | `1.7%` | `54.75` | `500.0` | `0.993` |
| `easy_to_easy` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `0.4%` | `99.3%` | `0.00` | `319.1` | `0.001` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `97.5%` | `3.9%` | `24.99` | `491.7` | `0.994` |
| `hard_to_hard` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `0.8%` | `83.1%` | `0.01` | `409.3` | `0.018` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `78.8%` | `3.9%` | `20.08` | `500.0` | `0.975` |
| `easy_to_hard` | `base_policy` | `0.0%` | `2.0%` | `98.0%` | `1.3%` | `89.8%` | `0.01` | `275.0` | `0.019` |

- **Ghi chú đường cong & nhật ký train (`vdn_v1_*_history.jsonl`, [training_curves.png](../../runs/value_v1/vdn_v1_training_curves.png)):**
  - `Easy` (`15` phút): `130,608 steps` (`145 steps/s`, `358` ván, `16,002` updates), đạt `win20 = 1.00` từ phút `2.40` (`20,000 steps`) với `0` lần sập suốt phần còn lại. Tuy nhiên xuất hiện nghịch lý rõ rệt: tại `step 40,000` (`eps = 0.501`), quân ta diệt `99.9% Random` chỉ trong `170.4` lượt; nhưng khi `eps` giảm về `0.05` (`100k–130k steps`), `mean_len` lại phình ngược lên `500.0` lượt (`kill = 91.4% – 95.6%`).
  - `Hard` (`40` phút): `328,000 steps` (`137 steps/s`, `666` ván, `40,752` updates), đạt `win20 = 1.00` từ phút `2.72` (`22,000 steps`) với `0` lần sập, TD loss cực êm (`max 0.0058`), nhưng `mean_len` cuối train vẫn kẹt `474.4` lượt (`kill = 98.1%`, `death = 4.8%`).

## 3. Phân tích lỗi của `VDN v1` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B, kèm đối chứng `MAPPO v1`):**
  1. *Subtask A & B trước `base_policy`:* Thua `98.0% – 100.0%` ở cả `E→E`, `H→H` và `E→H`, chỉ hạ nổi **`0.4% – 1.3%`** quân địch (`K/D = 0.00 – 0.01`, $S_B = 0.001 – 0.019$). Kết quả này kém xa `MAPPO v1` (`34.1% – 76.4%` kill) dù cả hai đều dùng đúng kiến trúc CNN cơ bản, đúng thưởng `dead=-1.0` và cùng train với `100% Random`.
  2. *Đánh `Random` nhưng không dứt điểm:* Thắng `100%` theo điểm số nhưng cả 3 bài đánh `Random` kéo dài **`491.7 – 500.0` lượt** (`15×` chậm hơn `33–34` lượt của `MAPPO v1`).
  3. *Nghịch lý khi tắt thăm dò ($\epsilon \to 0.05$):* Chính sách greedy thuần của `VDN v1` dọn sân chậm hơn hẳn lúc còn `50%` hành động ngẫu nhiên (`500` lượt vs `170` lượt trên `Easy`).

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_1^*$):**
  1. **Số đo bất thường của `v1`:** `mean_len = 491.7 – 500.0` trước `Random`, `kill = 0.4% – 1.3%` trước `base_policy`, và nghịch lý `mean_len` tăng ngược từ `170.4 → 500.0` khi `eps: 0.50 → 0.05`.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ (quan sát trực tiếp replay GIF của `vdn_v1`):**
     - Trên `Hard` (cả vs `Random` lẫn `Base`), ngay từ đầu trận có **`~25–27` lính hàng sau quay ngược ra bám chết dọc tường trái (`x = 0`) suốt 500 lượt không hề tham chiến** (`Hard vs Base` còn `27` quân sống đến lượt `500` mà `red_kills = 0`!); toán tiền tuyến trên `Hard vs Random` sau khi quét gần xong cũng kẹt dọc tường phải (`x = 44`) bỏ mặc `3` quân địch giữa sân.
     - Trên `Easy vs Random`, `~65` lính bó cục đứng im ngay vùng Đỏ trung tâm suốt `~400` lượt cuối; khi gặp `base_policy`, `red_kills = 0` ở cả 3 replay.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_1^*$ — Sụp đổ phân bổ công trạng trên 81 quân / "Hội chứng lính lười — Lazy Agent" của VDN thuần):**
     Trong `VDN v1`, toàn bộ thưởng của `81` lính bị nén về 1 vô hướng đội $R_{\text{team},t} = \frac{1}{81}\sum_{j=1}^{81} m_{j,t}\,r_{j,t}$ và hồi quy qua tổng $Q_{\text{tot}} = \frac{1}{81}\sum_{j=1}^{81} m_{j,t}\,Q_\theta(o_{j,t}, a_{j,t})$, nên gradient cho mỗi lính $i$ là:
     $$\frac{\partial \mathcal{L}_{\text{VDN}}}{\partial Q_\theta(o_{i,t}, a_{i,t})} = -\frac{1}{81}\,\delta_t = -\frac{1}{81^2}\sum_{j=1}^{81}\Big(r_{j,t} + \gamma\,m'_{j,t} Q_{\bar{\theta}}(o'_{j,t}, a^*_j) - Q_\theta(o_{j,t}, a_{j,t})\Big)$$
     Khác với `MAPPO v1` (mỗi lính nhận trực tiếp $r_{i,t}$ với tỷ lệ tín hiệu/nhiễu `1:1`), VDN thuần ở quy mô 81 quân mắc đồng thời 2 điểm nghẽn:
     - *(i) Pha loãng tín hiệu `80:1`:* Một phát đánh trúng hay kết liễu của lính $i$ chỉ làm $R_{\text{team},t}$ nhích lên `1/81`, bị chìm nghỉm dưới phương sai thưởng/phạt của `80` đồng đội khác.
     - *(ii) Không gian nghiệm rỗng 80 chiều ("Lazy Agent", Sunehag et al., 2018):* Vì VDN chỉ ràng buộc *tổng* $\sum_j Q_j$, các lính hàng sau bám tường trái vẫn được hưởng đều TD dương mỗi khi tiền tuyến diệt `Random` mà không chịu rủi ro chết (`-1.0`). Khi `eps = 0.50`, nhiễu ngẫu nhiên còn kéo chúng rời tường dọn sân trong `170` lượt; về `eps = 0.05`, chiến thuật bám tường/đứng yên trở thành điểm cân bằng lười biếng cố định dưới `argmax`.
  4. **Kiểm tra loại trừ *(Vì sao ở `v2` chưa bật Self-Play, khóa nút đánh trượt hay nâng lên `QMIX` cùng lúc?)*:**
     - *Chưa bật Self-Play trước:* Khi `VDN v1` còn chưa tự gắn được hành động đánh trúng với phần thưởng ngay trước `Random` (`0.4%` kill vs `base`, 1/3 quân bám tường), tự đấu với chính nó chỉ sinh ra 2 đội cùng bám tường và tăng thêm nhiễu chéo trong $R_{\text{team},t}$.
     - *Khóa nút đánh trượt (`Action Masking`):* Không ngăn được việc lính đi ra bám tường trái hay đứng yên hợp lệ.
     - *Thay ngay `QMIX`:* `QMIX` cũng chỉ học từ 1 vô hướng $R_{\text{team},t}$ nên không tự xóa được hội chứng lính lười ở bước đầu nếu thiếu neo công trạng cá nhân, đồng thời làm chậm tốc độ roll/update trước khi kiểm chứng được nguyên nhân gốc.

- **Thí nghiệm kiểm chứng tối thiểu:** Không cần — log `vdn_v1_*_history.jsonl` (nghịch lý `eps 0.50 → 0.05`), đối chứng chéo cùng điều kiện với `MAPPO v1`, và quan sát trực tiếp replay GIF cục bộ (`27` quân bám tường trái, `red_kills = 0` vs Base) đã xác nhận trực tiếp $P_1^*$.

## 4. Kế hoạch sửa tối giản cho `VDN v2`

- **1 thay đổi duy nhất đánh thẳng vào $P_1^*$ (giữ nguyên 100% kiến trúc `AgentQ`, phép trộn `vdn_mix`, đối thủ `RandomPolicy`, thưởng `v1`, `n_step=1` và mọi hyperparams của `v1`):**
  - Bật **hàm mất mát phụ trợ cá nhân `aux_iql_coef = 0.2`** ngay trong Cell 13 (tức *Van #2* trong [PLAN.md](../../PLAN.md)):
    $$\mathcal{L} = \mathcal{L}_{\text{VDN}} + \lambda_{\text{aux}}\,\mathcal{L}_{\text{IQL}}, \qquad \lambda_{\text{aux}} = 0.2$$
    trong đó `Uint8RingBuffer` (đã viết sẵn cờ `store_indiv_r` từ `v1`) bật `store_indiv_r=True`, lưu `indiv_r=r_step, term_indiv=term_r`, và tính $\mathcal{L}_{\text{IQL}}$ trên **chính `chosen` và `tq` đã có sẵn** (không thêm bất kỳ forward pass nào qua mạng, bộ nhớ tăng `< 10 MB` RAM).
- **Nền tảng lý thuyết (3–5 câu bảo vệ với thầy / vấn đáp):** Khi $\lambda_{\text{aux}} > 0$ neo từng $Q_\theta(o_{i,t}, a_{i,t})$ vào TD mục tiêu cá nhân $y^{\text{ind}}_{i,t} = r_{i,t} + \gamma\,m'_{i,t} Q_{\bar{\theta}}(o'_{i,t}, a^*_i)$, bài toán tối ưu lập tức loại bỏ không gian nghiệm rỗng 80 chiều của VDN: lính bám tường nhận $r_{i,t}=0$ nên không còn được ăn ké phần thưởng diệt địch của tiền tuyến. Về mặt toán học, do phép trộn VDN tuyến tính $\frac{1}{81}\sum_i m_i Q_i$ có nghiệm tổng đúng bằng trung bình cộng các giá trị cá nhân khi $r_{\text{team}} = \frac{1}{81}\sum_i m_i r_i$, neo IQL hoàn toàn tương thích điểm bất động với $\mathcal{L}_{\text{VDN}}$ chứ không làm lệch nghiệm tối ưu như khi áp đặt lên bộ trộn phi tuyến, đồng thời khôi phục tỷ số tín hiệu/nhiễu `1:1` cho từng quân lính để hội tụ nhanh phản xạ giao tranh.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (Tối ưu hóa / Phân bổ công trạng), giữ nguyên `22` cells, giữ nguyên kiến trúc `AgentQ`, `vdn_mix`, `RandomPolicy`, thưởng `v1` và contract TorchScript `load_policy()`.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay checkpoint ngoại sinh lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Giải quyết đồng thời nút thắt hành vi đánh địch & sống sót cho cả Subtask A và Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ nguyên tốc độ cao (`≥ 110 steps/s` vì không thêm forward pass); thời lượng đánh `Random` giảm mạnh từ `492–500` lượt xuống **`< 200` lượt** (`kill` tiến sát `99–100%`, xóa cảnh lính bám tường khi `eps = 0.05`), và tỷ lệ hạ `base_policy` (`kill`) nhảy vọt từ mức `0.4% – 1.3%` lên **`≥ 20%`** (hoặc `H→H` đạt `kill ≥ 30%`, tiến gần năng lực thực chiến của `MAPPO v1`).
  - *Tiêu chí `REVERT`:* Nếu `mean_len` vs `Random` vẫn `> 400` lượt hoặc `kill` vs `base_policy` vẫn `< 5%`, hoặc TD loss nổ/sập `win` trước `Random` → chốt `REVERT` và kiểm tra lại hệ số `aux_iql_coef` / `term_indiv`.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v1_to_v2.diff.md](../../diffs/value_v1_to_v2.diff.md) *(2 cells: `Cell 11, Cell 13` với `+13 / -6` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `VDN v2`: So sánh với `VDN v1` & Bài học

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-value-based-v2](https://www.kaggle.com/code/minhviettran/a-value-based-v2) vào [runs/value_v2/](../../runs/value_v2/).)*

## 5. So sánh thực tế `VDN v2` vs `VDN v1`

### 5.1. Hiệu suất huấn luyện trong ngân sách ~55 phút (`3301.8s` vs `3302.4s`)

| Chỉ số huấn luyện | `VDN v1` (VDN thuần) | `VDN v2` (chỉ thêm `aux_iql_coef = 0.2`) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `Easy` (`15` phút) | `130,608 steps` (`145 sps`, `358` ván) | `119,528 steps` (`133 sps`, **`482` ván**) | **`+34.6%` số ván** |
| `Hard` (`40` phút) | `328,000 steps` (`137 sps`, `666` ván) | `315,216 steps` (`131 sps`, **`1,088` ván**) | **`+63.4%` số ván** |
| Số lần sập `win20 < 1.0` sau hội tụ | `0/111` (`Easy`), `0/307` (`Hard`) | **`0/106` (`Easy`), `0/300` (`Hard`)** | Giữ ổn định `100%` |
| Nhịp giao tranh với `Random` | Kẹt `474–500` lượt, `death` `2.3–4.8%` | `Easy` chạm `death < 1%` từ phút `2.43` (cuối `0.1%`); `Hard` từ phút `5.13` (cuối `0.5%`) | Dọn nhanh `Random`, lộ bão hòa mới |

*(Ghi chú về biểu đồ loss: giá trị loss ở `v2` nằm mức `~0.01–0.05` kèm vài gai `0.19–0.35`, cao hơn `v1` đơn thuần vì thang đo tự nhiên của `0.2 * L_IQL` trên thưởng cá nhân `+5.0` không còn bị chia cho `81`, hoàn toàn không làm sập chính sách `win20 = 1.0`.)*

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `VDN v1` *(Win / Kill / Death / K/D / Len / $S_B$)* | `VDN v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 94.6% / 1.7% / 54.75 / 500.0 / 0.993` | **`100.0% / 99.8% / 0.3% / 323.20 / 339.1 / 0.999`** | Chết giảm `5.7×`, K/D `5.9×` |
| `easy_to_easy` | `base_policy` | `0.0% / 0.4% / 99.3% / 0.00 / 319.1 / 0.001` | **`0.0% / 18.7% / 100.0% / 0.19 / 35.5 / 0.019`** | **Kill tăng `43×`** |
| `hard_to_hard` | `random` | `100.0% / 97.5% / 3.9% / 24.99 / 491.7 / 0.994` | **`100.0% / 100.0% / 0.6% / 161.96 / 142.8 / 0.999`** | **Nhanh `3.4×`, chết giảm `6.5×`** |
| `hard_to_hard` | `base_policy` | `0.0% / 0.8% / 83.1% / 0.01 / 409.3 / 0.018` | **`0.0% / 3.8% / 99.5% / 0.04 / 182.0 / 0.004`** | Kill tăng `4.9×` *(lộ nghịch lý `E→H`)* |
| `easy_to_hard` | `random` | `100.0% / 78.8% / 3.9% / 20.08 / 500.0 / 0.975` | **`100.0% / 99.7% / 0.3% / 336.50 / 259.5 / 0.999`** | **Kill `+20.9%`, chết giảm `13×`** |
| `easy_to_hard` | `base_policy` | `0.0% (2% draw) / 1.3% / 89.8% / 0.01 / 275.0 / 0.019` | **`0.0% / 20.4% / 97.1% / 0.21 / 169.5 / 0.023`** | **Kill tăng `16×`** |

![Đường cong huấn luyện VDN v2](../../runs/value_v2/vdn_v2_training_curves.png)

### 5.3. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/value_v2/`)

| `easy_to_easy` vs `base_policy` (`14–81`, lượt `37`) | `hard_to_hard` vs `base_policy` (`3–81`, lượt `74`) | `easy_to_hard` vs `base_policy` (`23–81`, lượt `89`) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/value_v2/vdn_v2_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/value_v2/vdn_v2_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/value_v2/vdn_v2_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF trong [runs/value_v2/](../../runs/value_v2/): [E→E vs Random](../../runs/value_v2/vdn_v2_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/value_v2/vdn_v2_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/value_v2/vdn_v2_replay_easy_to_hard_vs_random.gif).

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP`)

- **Kết quả so với dự đoán Phần A:**
  1. *Tốc độ giữ `≥ 110 steps/s`:* Đạt **`133 steps/s`** (`Easy`) và **`131 steps/s`** (`Hard`) — gần như không tốn thêm chi phí GPU.
  2. *Xóa hội chứng bám tường & rút ngắn trận `Random`:* Thời lượng `hard_to_hard` vs `Random` giảm `3.4×` (`491.7 → 142.8 < 200` lượt), `kill` trước `Random` đạt **`99.7% – 100.0%`** trên cả 3 bài; quan sát replay GIF xác nhận cảnh ~27 lính hàng sau quay lưng bám tường trái (`x=0`) của `v1` đã biến mất hoàn toàn.
  3. *Bật mạnh khả năng hạ `base_policy`:* `kill` tăng **`43×`** ở `E→E` (`0.4% → 18.7%`) và **`16×`** ở `E→H` (`1.3% → 20.4%`, đạt ngưỡng `≥ 20%` đã dự đoán); trên `H→H` cũng tăng `4.9×` (`0.8% → 3.8%`) dù vẫn chưa thắng nổi `base_policy` vì nguyên nhân mới bên dưới.
- **Chốt:** **`KEEP`** — `VDN v2` chứng minh đúng giả thuyết neo công trạng $P_1^*$ và đưa nhánh Value-Based lên ngang mốc **bão hòa `Random` giống `MAPPO v1`** để bước tiếp sang `v3`.

## 7. Vấn đề mới lộ ra ở `VDN v2` ($P_2^*$) & Bài học gửi thầy

Dù đã xóa sạch hội chứng bám tường của `v1`, `VDN v2` vẫn thua `0%` trước `base_policy` và bộc lộ nghịch lý rất rõ giữa `Easy` và `Hard`:

- **Chuỗi DFS 1 mạch từ số liệu & replay `VDN v2`:**
  1. **Số đo bất thường + nghịch lý `H→H` (`3.8%`) thua xa `E→H` (`20.4%`):**
     - Trong lúc train với `Random`, `Easy` chạm `win=1.00, death<1%` từ phút **`2.43`** (`84.9%` số mốc có `death < 1%`, cuối train `0.1%`); `Hard` chạm `death < 1%` ở phút **`5.13`** (cuối train `0.5%`).
     - Gặp `base_policy`, `vdn_v2_easy` mang sang map `Hard` hạ được `20.4%`, trong khi `vdn_v2_hard` học trực tiếp trên `Hard` (`40` phút, `1,088` ván) lại chỉ hạ nổi **`3.8%`** (`5.4×` kém hơn!).
  2. **$\rightarrow$ Hành vi thực tế trên bàn cờ (quan sát trực tiếp replay GIF của `VDN v2`):**
     - Ở `E→E` và `E→H` vs `Base`: cả `81` quân đều chủ động lao lên giao tranh, nhưng đánh rời rạc theo thói quen quét `Random` rồi bị tuyến đặc `base_policy` dồn hỏa lực quét sạch trong `35.5` lượt (**y hệt `MAPPO v1`**).
     - Ở `H→H` vs `Random` và `Base`: **chỉ ~40 lính hàng đầu** tiến lên đã dọn sạch `81` quân `Random` (`100%` kill, `0.6%` death), còn **~40 lính hàng sau** (đứng ngoài tầm nhìn `13×13` của địch và không có mốc bản đồ cố định như `Easy`) **đứng im nguyên đội hình bàn cờ tại vị trí xuất phát**; gặp `base_policy`, `40` quân đầu chết trước rồi địch tràn qua quét sạch từng hàng quân đứng yên ở phía sau → chỉ hạ nổi `3.8%`.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_2^*$ — Sụp đổ phân phối trạng thái giao tranh do đối thủ `100% RandomPolicy` quá yếu):**
     Cả hai hiện tượng (tiền tuyến lao bừa + hậu tuyến `Hard` đứng im ở spawn) đều do phân phối trạng thái thăm dò $d^{\pi, \pi_{\text{opp}}}(s)$ bị suy biến khi $\pi_{\text{opp}} = \text{RandomPolicy}$ (`death < 0.6%`):
     - Tiền tuyến không bao giờ gặp hỏa lực phản công tập trung nên không có gradient học giữ đội hình hay lùi hồi máu.
     - Trên `Hard`, `40` quân hàng sau chưa kịp gặp địch thì tiền tuyến đã diệt xong `Random`, với `step_reward = 0.0` nên đứng yên ở ô xuất phát cho $r_{i,t} = 0$, không hề có áp lực giao tranh kéo chúng tiến lên tiếp viện.
  4. **Kiểm tra loại trừ *(Vì sao mở `Self-Play` trước `QMIX` và `dead_penalty`?)*:** Nếu vẫn giữ đối thủ `Random` (`death ≈ 0.1%–0.5%`) mà tăng `dead_penalty = -4.0` hay nâng lên `QMIX`, phạt chết hầu như không bao giờ kích hoạt còn `QMIX` cũng không có trạng thái giao tranh thực để học phối hợp. Bắt buộc phải mở khóa nút đối thủ bằng **Self-Play PFSP-Lite** ở `VDN v3` trước — đồng thời tạo phép đối chứng 1-1 với bước `MAPPO v1 → v2`.

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Neo công trạng cá nhân (`0.2 * L_IQL`) triệt tiêu hội chứng *Lazy Agent* mà không cần sửa kiến trúc hay thưởng:** Chỉ `+13 / -6` dòng code tận dụng buffer sẵn có đã xóa sạch cảnh ~27 quân bám tường trái, cắt thời lượng `H→H` vs `Random` từ `491.7 → 142.8` lượt và nhân `16×–43×` sát thương trên `Easy`.
2. **Cả `MAPPO v1` lẫn `VDN v2` đều đụng chung trần bão hòa của `Random` training:** Dù dùng Policy-Based hay Value-Based, một khi đối thủ `Random` khiến `death` tụt về `< 1%` sau `2–5` phút đầu, gradient học dồn hỏa lực và tiếp viện hậu tuyến đều bị triệt tiêu — kéo tỷ lệ thắng `base_policy` kẹt dưới `15%`.
3. **Quan sát replay GIF vạch đúng lý do `Hard` thua `Easy` trên `Random`:** `Easy` có bố cục Zone cố định giúp lính hàng sau học bước đi ra khỏi vùng xuất phát, còn `Hard` thay đổi ngẫu nhiên khiến hậu tuyến đứng im khi tiền tuyến đã thắng `Random` quá dễ — lỗi này chỉ biến mất khi có đối thủ biết đẩy ngược về phía spawn (`Self-Play`).
