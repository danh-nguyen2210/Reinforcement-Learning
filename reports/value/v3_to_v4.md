# Báo cáo Lesson Learned: `VDN v3 → QMIX v4 (Monotonic Global-State Mixing)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v3` và chốt đúng 1 thay đổi duy nhất cho `v4`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v4`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v4`: Phân tích lỗi `VDN v3` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `VDN v3` (`vdn_v3`) → `QMIX v4` (`qmix_v4`)
- **1 Đòn bẩy duy nhất ở `v4`:** **Trục (C) Kiến trúc bộ trộn giá trị (`CTDE Value Factorization`)** — nâng cấp từ phép cộng tuyến tính mù trạng thái `vdn_mix` sang **mạng trộn đơn điệu bất biến hoán vị `QMIXMixer`** điều kiện hóa trên trạng thái toàn cục thu gọn `(9, 9, 7)` `uint8` *(giữ nguyên 100% kiến trúc `AgentQ`, đầu ra `QToLogits(25.0)`, hệ số `aux_iql_coef = 0.2`, đối thủ `Self-Play PFSP-Lite`, tham số thưởng `dead=-1.0`, `n_step=1` và mọi siêu tham số của `v3`)*.
- **Kaggle Notebook `v4`:** [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb) · [minhviettran/a-value-based-v4](https://www.kaggle.com/code/minhviettran/a-value-based-v4) *(GPU T4)*
- **Trạng thái:** `KEEP` *(tăng mạnh Mean Win `42.0% → 78.0%` và Mean $S_B$ `0.419 → 0.754`; lộ điểm nghẽn riêng ở `H→H` làm đầu vào cho `v5`)*

## 2. Hiện trạng của `VDN v3` *(từ độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.8%` | `0.0%` | `1616.00` | `306.4` | `1.000` |
| `easy_to_easy` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `32.2%` | `99.2%` | `0.32` | `336.4` | `0.033` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `4050.00` | `68.4` | `1.000` |
| `hard_to_hard` | `base_policy` | **`86.0%`** | `0.0%` | `14.0%` | `93.4%` | `64.7%` | `1.44` | `359.3` | **`0.817`** |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `98.2%` | `0.0%` | `3976.00` | `326.2` | `0.998` |
| `easy_to_hard` | `base_policy` | **`40.0%`** | `2.0%` | `58.0%` | `57.4%` | `78.0%` | `0.74` | `406.0` | **`0.407`** |

- **Ghi chú đường cong & nhật ký train (`vdn_v3_*_history.jsonl`, [training_curves.png](../../runs/value_v3/vdn_v3_training_curves.png)):**
  - `Easy` (`15` phút): `125,232 steps` (`139 steps/s`, `450` ván, `15,376` updates), mở Self-Play tại `step 14,000` (`phút 1.77`, `win20 = 1.00, kill20 = 97.8%`). Sau khi `eps` giảm cố định về `0.05` (`step 77,000`), `win20` từng leo lên đỉnh **`0.80`** (`kill 74.4%, death 49.7%`) tại `step 116,000`, nhưng dao động tụt về **`0.50`** (`kill 57.6%`) ngay lúc hết giờ tại `step 125,000`.
  - `Hard` (`40` phút): `304,144 steps` (`127 steps/s`, `1,022` ván, `37,752` updates), mở Self-Play tại `step 24,000` (`phút 3.00`, `win20 = 1.00, kill20 = 95.9%`). Suốt `16` phút cuối khi `eps = 0.05` (`steps 185k → 304k`), `win20` dao động liên tục `0.80 ↔ 0.30` và dừng ở `0.60` (`kill 69.8%, death 54.4%`).

## 3. Phân tích lỗi của `VDN v3` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B, kèm đối chứng `MAPPO v2`):**
  1. *Khoảng cách có đối chứng trước `MAPPO v2`:* Dù dùng chung 100% mạng CNN cục bộ (`7→32→32→256→21`), chung thưởng `dead_penalty = -1.0`, chung cơ chế `Self-Play PFSP-Lite` và chung ngân sách `15p + 40p`, `VDN v3` đạt `0.0% / 86.0% / 40.0%` thắng `base_policy` (`death = 99.2% / 64.7% / 78.0%`), vẫn thấp hơn rõ so với `MAPPO v2` (`100.0% / 100.0% / 94.0%` thắng, `death = 33.5% / 48.8% / 38.0%`).
  2. *Nghịch lý đảo chiều `E→H` (`40.0%`) > `E→E` (`0.0%`):* Cùng một file trọng số `vdn_v3_easy.pt` đem sang bản đồ `Hard` ngẫu nhiên thắng `40.0%` `base_policy`, nhưng đánh trên bản đồ `Easy` cố định lại thắng `0.0%` (`kill 32.2%`).
  3. *Dao động chính sách cuối Self-Play dù `eps = 0.05` cố định:* Cả `Easy` (`0.80 → 0.50` trong `9k` bước cuối) lẫn `Hard` (`0.80 ↔ 0.30` suốt `16` phút cuối) đều không giữ được mặt bằng hội tụ êm như `MAPPO v2`.

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_3^*$):**
  1. **Số đo bất thường & đối chứng:** Khoảng cách với `MAPPO v2` trong cùng điều kiện thực nghiệm + nghịch lý `vdn_v3_easy.pt` thắng `40.0%` ở `Hard` nhưng `0.0%` ở `Easy` + dao động `win20` cuối Self-Play.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ (quan sát replay GIF `vdn_v3` và cấu trúc `zones.py`):**
     - Trong `zones.py`, bản đồ `Easy` đặt cố định 1 ô `red_zone` `7×7` (`0.0` hồi máu) chắn ngay chính tâm bản đồ `(19..25)`. Ở replay `E→E` vs `Base`, cả `81` lính Đỏ của `VDN v3` dồn đặc vào đứng giữa ô `red_zone` trung tâm đó, trong khi `base_policy` dừng ngay mép ngoài vùng thường (`+0.1` hồi máu/lượt) bắn tỉa và bọc sườn Nam (`24–81`). Khi sang `Hard`, các ô đỏ rải ngẫu nhiên không khóa cứng ở tâm nên chính mạng đó thắng ngay `40.0%`.
     - Trên cả `Easy` lẫn `Hard`, khi mặt trận tách làm 2–3 cụm cách nhau `> 13` ô (ngoài tầm nhìn `13×13`), các cụm quân lẻ lao đổi mạng thiếu điều tiết toàn cục (`death = 64.7% – 99.2%`).
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_3^*$ — Phép cộng đồng nhất của `VDN` mù trạng thái toàn cục $s_t$):**
     Khác biệt thông tin duy nhất lúc train giữa `MAPPO v2` và `VDN v3` là `MAPPO v2` có `CentralCritic` đọc trạng thái toàn cục thu gọn `downsample_state(env.state())` kích thước `(9, 9, 7)`, còn `VDN v3` bỏ trống `env.state()` (`store_state = False`) và ép:
     $$Q_{\text{tot}}^{\text{VDN}}(\mathbf{o}_t, \mathbf{a}_t) = \frac{1}{N}\sum_{i=1}^{N} m_{i,t}\,Q_\theta(o_{i,t}, a_{i,t}), \qquad N = 81$$
     - *(i) Thiếu đường cơ sở trạng thái toàn cục $V(s_t)$:* Trong Self-Play (`death20 = 38.6% – 96.9%`), mỗi khi một cánh quân ngoài tầm nhìn `13×13` thắng lớn hoặc vỡ trận làm $R_{\text{team},t}$ nhảy vọt, `VDN` không có $V(s_t)$ để hấp thụ phần giá trị thuộc về cục diện toàn bản đồ nên dội thẳng phương sai ngoài tầm nhìn vào $Q_\theta(o_{i,t}, a_{i,t})$ cục bộ — gây dao động `argmax` ở cuối Self-Play (`0.80 → 0.50`).
     - *(ii) Trọng số biên cố định ($\frac{\partial Q_{\text{tot}}}{\partial Q_i} \equiv \frac{1}{N}$):* `VDN` chia trọng số ngang nhau cho một lính dồn bừa vào ô `red_zone` trung tâm khi thế trận toàn sân bất lợi và một lính giữ sườn có lợi.
     - *(iii) Phê biện thiết kế QMIX ngây thơ (tránh bẫy lệch hoán vị trên lưới ẩn danh):* Trong `env.py`, `env.state()` là lưới không gian ẩn danh `(45, 45, 7)` không gắn thứ tự định danh `agent_0..80`. Nếu dùng Hypernetwork kiểu `SMAC` (`Linear(state_dim, 81 * 32)`), mạng trộn sẽ gán trọng số khác nhau theo chỉ số slot `i = 0..80` dù các lính đồng nhất và đổi chỗ liên tục sau lượt 40. Do đó, `QMIXMixer` phải thiết kế **đối xứng hoán vị (permutation-equivariant)**: ghép đặc trưng toàn cục $g_t = \phi(s_t)$ với ngữ cảnh cục bộ tắt gradient $\text{sg}(h_{i,t})$ của từng lính để sinh trọng số không âm $W_{1,i,:} \ge 0$, bảo toàn tuyệt đối định lý đơn điệu `IGM` ($\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$) lẫn tính bất biến hoán vị của đội hình 81 quân.
  4. **Kiểm tra loại trừ *(Vì sao nâng `VDN → QMIX` ở `v4` thay vì đổi `dead_penalty = -4.0`?)*:**
     - `MAPPO v2` đã chứng minh ngay ở `dead_penalty = -1.0` vẫn đạt `100% / 100% / 94%` khi có `(9, 9, 7)` global state; hơn nữa thực nghiệm nhánh Policy vừa cho thấy đẩy `dead_penalty = -4.0` quá gắt có thể làm lính nhát giao tranh và tụt tỷ lệ thắng nếu chưa kiểm soát tốt tín hiệu giá trị. Nâng `VDN → QMIX` ngay trên nền `v3` vừa giải quyết đúng gốc rễ thiếu $s_t$, vừa hoàn thành phép đối chứng khoa học 1 biến `VDN vs QMIX` đúng tên nhánh đồ án.

- **Thí nghiệm kiểm chứng tối thiểu:** Không cần chạy probe phụ — đối chứng trực tiếp `VDN v3` vs `MAPPO v2` (chung 100% CNN, thưởng và Self-Play, chỉ khác `(9, 9, 7)` global state) cùng nghịch lý `E→H` (`40%`) vs `E→E` (`0%`) trên cấu trúc `zones.py` đã cô lập trực tiếp $P_3^*$.

## 4. Kế hoạch sửa tối giản cho `QMIX v4`

- **1 thay đổi duy nhất đánh thẳng vào $P_3^*$ (giữ nguyên 100% `AgentQ`, `QToLogits(25.0)`, `aux_iql_coef = 0.2`, `Self-Play PFSP-Lite`, thưởng `dead=-1.0` và mọi hyperparams của `v3`):**
  - Bật lưu trạng thái toàn cục thu gọn `(9, 9, 7)` `uint8` trong `_pack_state` và `Uint8RingBuffer` (`store_state=True`, lượng hóa `100×` **không mất mát** trên ô trung bình `5×5` chỉ tốn **`22.7 MB` RAM** và giảm `25×` dung lượng truyền `mp.Pipe` mỗi bước so với bản đồ `45×45`).
  - Thay hàm `vdn_mix` bằng mạng trộn đơn điệu đối xứng hoán vị **`QMIXMixer`** (kèm `target_mixer` cập nhật Polyak `tau = 0.005`):
    $$\tilde{q}_{i,t} = \frac{m_{i,t}\,Q_\theta(o_{i,t}, a_{i,t})}{N}, \qquad g_t = \phi_{\text{CNN}}(s_t) \in \mathbb{R}^{128}$$
    $$W_{1,i,:}(s_t, \bar{h}_{i,t}) = \text{softplus}\!\Big(f_{W_1}\big([g_t, \text{sg}(h_{i,t})]\big)\Big) \ge 0, \qquad W_2(s_t) = \text{softplus}\!\big(f_{W_2}(g_t)\big) \ge 0$$
    $$Q_{\text{tot}}^{\text{QMIX}}(s_t, \mathbf{q}_t, \mathbf{m}_t) = \text{ELU}\!\left(\sum_{i=1}^{N} \tilde{q}_{i,t}\,W_{1,i,:} + b_1(g_t)\right) W_2(s_t) + V(g_t)$$
    trong đó bias tầng cuối của $f_{W_1}, f_{W_2}$ được hiệu chuẩn tại $b_0 = \ln(e^{1/\sqrt{d_{\text{mix}}}} - 1)$ ($d_{\text{mix}} = 32$) và $V(g_t) = 0$ lúc khởi tạo để tại bước `0` đạo hàm biên $\sum_{h=1}^{32} W_{1,i,h} W_{2,h} = 1.0 \implies \frac{\partial Q_{\text{tot}}}{\partial Q_i} \approx \frac{m_{i,t}}{N}$ khớp êm tuyệt đối với thang đo của `VDN` và `0.2 * L_IQL`.
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):** Theo định lý *Individual-Global-Max (IGM)* của QMIX (Rashid et al., ICML 2018), vì $W_1 \ge 0, W_2 \ge 0$, hàm kích hoạt `ELU` đồng biến thực sự và $\text{sg}(h_{i,t})$ không phụ thuộc vào hành động đang chọn $a_{i,t}$, đạo hàm riêng $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$ luôn không âm nên nghiệm cực đại toàn cục $\arg\max_{\mathbf{a}} Q_{\text{tot}}$ phân rã chính xác thành từng `argmax` cục bộ $\arg\max_{a_i} Q_\theta(o_{i,t}, a_i)$ lúc thi đấu độc lập (`CTDE`). Số hạng $V(g_t)$ hấp thụ phương sai phần thưởng từ các cánh quân ngoài tầm nhìn `13×13` để ổn định đường cong Self-Play, trong khi $W_{1,i,:}(g_t, \text{sg}(h_{i,t}))$ cho phép hạ trọng số các quân dồn sai vào `red_zone` và tăng trọng số các mũi bọc sườn theo cục diện toàn sân một cách bất biến với thứ tự đánh số 81 quân.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (Kiến trúc bộ trộn `VDN → QMIX`), giữ nguyên `22` cells, giữ nguyên kiến trúc & số tham số của `AgentQ`, giữ nguyên `aux_iql_coef = 0.2`, `Self-Play PFSP-Lite`, thưởng `v3` và contract TorchScript `load_policy()`.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay checkpoint ngoại sinh lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Giảm dao động Q cuối Self-Play và nâng đồng thời tỷ lệ thắng lẫn hiệu số sống sót $\Delta N$ cho cả Subtask A và Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Tốc độ thu thập vẫn giữ cao (`≥ 100 steps/s` nhờ nén trạng thái `(9, 9, 7)` `uint8`); giữ `100%` thắng `Random`; vượt `VDN v3` về điểm trung bình 3 bài vs `base_policy` (`Mean Win > 42.0%` và `Mean S_B > 0.419`), đặc biệt phá vỡ mốc `0.0%` của `easy_to_easy` vs `base_policy` và giữ/nâng `hard_to_hard` (`≥ 86%` hoặc giảm `death < 64.7%` kéo $S_B > 0.817$).
  - *Tiêu chí `REVERT`:* Nếu tốc độ tụt sâu làm thiếu bước học, hoặc `hard_to_hard` tụt mạnh dưới `75%` mà `easy_to_easy` vẫn `0.0%` (`Mean S_B ≤ 0.419` của `v3`) → chốt `REVERT` về `VDN v3` và kiểm tra độ lệch giữa `L_QMIX` phi tuyến với neo tuyến tính `aux_iql_coef`.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v3_to_v4.diff.md](../../diffs/value_v3_to_v4.diff.md) *(2 cells: `Cell 11, Cell 13` với `+60 / -21` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `QMIX v4`: So sánh với `VDN v3` & Giải phẫu chi tiết ca thua

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-value-based-v4](https://www.kaggle.com/code/minhviettran/a-value-based-v4) vào [runs/value_v4/](../../runs/value_v4/).)*

## 5. So sánh thực tế `QMIX v4` vs `VDN v3`

### 5.1. Hiệu suất huấn luyện trong ngân sách ~55 phút (`3302.1s` vs `3303.1s`)

| Chỉ số huấn luyện | `VDN v3` (`vdn_mix`, không lưu state) | `QMIX v4` (`QMIXMixer` + `(9, 9, 7)` `uint8`) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `Easy` (`15` phút) | `125,232 steps` (`139 sps`, `450` ván, `15,376` upd) | **`121,488 steps` (`135 sps`, `463` ván, `14,876` upd)** | Giữ trọn tốc độ (`-2.9%` sps) |
| `Hard` (`40` phút) | `304,144 steps` (`127 sps`, `1,022` ván, `37,752` upd) | **`315,920 steps` (`132 sps`, `1,477` ván, `39,126` upd)** | **`+3.9%` bước, `+44.5%` số ván** *(nhờ giảm 25× IPC Pipe)* |
| Đỉnh Self-Play trên `Hard` | `win20 = 0.80` (`kill 85.8%, death 39.3%` tại `174k`) | **`win20 = 0.95` (`kill 96.3%, death 21.5%` tại `step 274k`)** | Đỉnh cao nhất từ `v1..v4`, sau đó trượt ở `282k–304k` |
| Trung bình 3 bài vs `base_policy` | **Mean Win `42.0%`** · **Mean $S_B = 0.419$** | **Mean Win `78.0%`** · **Mean $S_B = 0.754$** | **Win `+36.0%`, $S_B$ `+0.335` (`+80%` tương đối)** |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `VDN v3` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 99.8% / 0.0% / 1616.00 / 306.4 / 1.000` | **`100.0% / 99.6% / 0.0% / 1613.00 / 312.5 / 1.000`** | Giữ tuyệt đối `100.0%` |
| `easy_to_easy` | `base_policy` | `0.0% / 32.2% / 99.2% / 0.32 / 336.4 / 0.033` | **`100.0% / 98.6% / 47.8% / 2.06 / 178.2 / 0.951`** | **Win `+100.0%`, K/D `6.4×`, $S_B$ `+0.918`** |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4050.00 / 68.4 / 1.000` | **`100.0% / 100.0% / 0.1% / 810.00 / 56.0 / 1.000`** | **Nhanh kỷ lục `56.0` lượt** |
| `hard_to_hard` | `base_policy` | `86.0% / 93.4% / 64.7% / 1.44 / 359.3 / 0.817` | **`46.0% / 68.6% / 69.6% / 0.99 / 428.6 / 0.467`** | **Thua `54.0%` (`-40.0%` Win)** *(giải phẫu kỹ ở mục 7)* |
| `easy_to_hard` | `random` | `100.0% / 98.2% / 0.0% / 3976.00 / 326.2 / 0.998` | **`100.0% / 98.9% / 0.0% / 4007.00 / 325.9 / 0.999`** | Giữ tuyệt đối `100.0%` |
| `easy_to_hard` | `base_policy` | `40.0% (2% draw) / 57.4% / 78.0% / 0.74 / 406.0 / 0.407` | **`88.0% / 92.8% / 51.9% / 1.79 / 323.3 / 0.845`** | **Win `+48.0%`, K/D `2.4×`, $S_B$ `+0.438`** *(vượt cả `v3_hard`!)* |

![Đường cong huấn luyện QMIX v4](../../runs/value_v4/qmix_v4_training_curves.png)

### 5.3. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/value_v4/`)

| `easy_to_easy` vs `base_policy` (**thắng `81–31`**, lượt `81`) | `hard_to_hard` vs `base_policy` (thắng sát nút `81–59`, lượt `479`) | `easy_to_hard` vs `base_policy` (**thắng áp đảo `81–26`**, lượt `152`) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/value_v4/qmix_v4_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/value_v4/qmix_v4_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/value_v4/qmix_v4_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF trong [runs/value_v4/](../../runs/value_v4/): [E→E vs Random](../../runs/value_v4/qmix_v4_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/value_v4/qmix_v4_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/value_v4/qmix_v4_replay_easy_to_hard_vs_random.gif).

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP`)

- **Kết quả so với dự đoán Phần A:**
  1. *Tốc độ giữ `≥ 100 steps/s`:* Đạt **`135 steps/s`** (`Easy`) và **`132 steps/s`** (`Hard` — nhanh hơn cả `127 steps/s` của `VDN v3` nhờ thu gọn `env.state()` từ `45×45×7` về `9×9×7` ngay tại worker trước khi qua `mp.Pipe`, và nhanh gấp **`4.4×`** so với bản nháp `qmix` cũ `30 steps/s`).
  2. *Phá vỡ triệt để nút thắt `Easy` & nâng tổng điểm toàn cục:* `easy_to_easy` vọt từ **`0.0% → 100.0%`** ($S_B$: `0.033 → 0.951`), `easy_to_hard` vọt từ **`40.0% → 88.0%`** ($S_B$: `0.407 → 0.845` — một mình mạng `qmix_v4_easy.pt` chỉ học 15 phút trên `Easy` đã thắng `base_policy` trên `Hard` cao hơn cả `vdn_v3_hard.pt` học 40 phút!). Tính chung 3 bài vs `base_policy`, `Mean Win` tăng mạnh từ **`42.0% → 78.0%`** và `Mean S_B` tăng từ **`0.419 → 0.754`**.
  3. *Điểm nghẽn lộ ra ở `hard_to_hard`:* Trái ngược với `qmix_v4_easy.pt` (`88.0%` trên `Hard`), mạng `qmix_v4_hard.pt` sau khi chạm đỉnh kỷ lục `win20 = 0.95, death20 = 21.5%` ở `step 274,000` lại trượt ở cuối buổi train và tụt xuống **`46.0%` thắng / `54.0%` thua** trước `base_policy`.
- **Chốt:** **`KEEP`** — Kiến trúc `QMIXMixer` chứng minh sức mạnh vượt trội (`Mean Win +36.0%`, `Mean S_B +0.335`, giải sạch bài `E→E` lên `100%` và `E→H` lên `88%` với tốc độ `132–135 steps/s`). Giữ nguyên khung `QMIX v4` làm nền và giải quyết trực tiếp căn bệnh làm `qmix_v4_hard` thua `54%` ở mục 7 dưới đây.

## 7. Giải phẫu chi tiết trường hợp bị thua của `QMIX v4` ($P_4^*$) & Bài học gửi thầy

Trong `QMIX v4` có 2 nơi còn xuất hiện ván thua trước `base_policy`: **ca thua chính ở `hard_to_hard` (`54.0%` thua — `27/50` ván)** và **ca thua phụ ở `easy_to_hard` (`12.0%` thua — `6/50` ván)**. Giải mã trực tiếp lưới `45×45` từng khung hình GIF trên cùng `EVAL_SEED = 2026_12_16`, chạy forward trực tiếp trọng số `qmix_v4_hard_state.pt` vs `qmix_v4_easy_state.pt` trên `215` trạng thái giáp lá cà thực tế và đối chiếu mã C++ `GridWorld.cc` cho thấy toàn bộ cơ chế thua theo 1 chuỗi nhân quả duy nhất:

### 7.1. Giải phẫu 3 giai đoạn vỡ trận của `qmix_v4_hard` (`54.0%` thua ở `H→H` dù `qmix_v4_easy` thắng `88.0%` trên chính 50 map đó)

1. **Giai đoạn I (`Lượt 0 → 20`) — Lao thẳng chính diện tốc độ tối đa vào rọ lõm thay vì bọc sườn nghiêng:**
   - Đo trực tiếp hành động tại `lượt 0` (cùng đội hình xuất phát `81` quân):
     - `qmix_v4_easy.pt` (`88%` thắng `Hard`): di chuyển **chậm và chéo Đông-Nam** với vector bước trung bình `(+0.48, +0.44)` (`32` quân đi `(1,0)`, `25` quân đi `(1,1)`, `12` quân đi `(-1,1)` — do trên `Easy` học vòng qua ô `red_zone` `7×7` cố định ở tâm). Nhờ đó cả `81` quân nén thành 1 mũi dùi đặc (`spread = 7.1`) đánh thốc vào **cánh Nam** của `base_policy` với ưu thế quân số cục bộ **`20.8` đồng đội vs `14.7` địch (`1.41 : 1`)** trong tầm nhìn `13×13`.
     - `qmix_v4_hard.pt` (`46%` thắng / `54%` thua): do `Hard` rải ngẫu nhiên các ô màu đối xứng dọc trục `y` (`E[y] = 22`), mạng học lao **thẳng tắp hướng Đông** với vector bước trung bình `(+0.99, 0.00)` (`64` quân đi `(1,0)`, `8` quân phóng nhanh `(2,0)`, trong khi `9` quân hậu tuyến vung đòn đánh gió `ATK(1,1)` làm đội hình bị kéo giãn). Khối tiên phong đâm sầm vào chính giữa vòng cung lõm của `81` quân `base_policy` (tại `lượt 20`: `38/74` quân Đỏ kẹt cứng trong `red_zone` `0` hồi máu, đối mặt thế bất lợi cục bộ **`24.6` đồng đội vs `25.4` địch**).
2. **Giai đoạn II (`Lượt 12 → 44`) — "Bẫy thả diều 1 bước" (Premature Kiting) gây hiệu ứng rút lui dây chuyền (Domino Rout):**
   - Chạy trực tiếp trọng số trên `215` trạng thái giáp lá cà (`khoảng cách = 1`, địch đứng sát cạnh trong ô `3×3`) trích từ trận `H→H`:
     - Khi máu còn đầy (`my_hp = 0.88`, đồng đội `21.4 > 20.4` địch), cả hai mạng đều ra đòn đánh (`~86–90%`).
     - Nhưng ngay khi ăn `1–2` đòn đầu ở tâm vòng cung làm **`my_hp` tụt xuống `~0.62`** (`24.6` đồng đội vs `25.4` địch): **`qmix_v4_easy` vẫn tiếp tục dồn sát thương (`69.8%` đánh trúng hợp lệ)** để đổi mạng phá vỡ hàng đầu địch (`lượt 44` diệt `40` quân Xanh, còn `56` Đỏ vs `41` Xanh); trái lại **`qmix_v4_hard` tụt tỷ lệ đánh trúng xuống chỉ còn `41.9%`** (đánh gió chỉ `1.7%` — chứng tỏ *Action Masking* không cứu được lỗi này!), còn **`49.2%` số lượt quay đầu nhảy lùi `MOVE(-2, 0)` (`22.3%`) hoặc lách dọc (`26.9%`)**!
   - **Đối chiếu mã nguồn C++ `GridWorld.cc` (dòng `480–513` vs `612–625`):** Trong engine MAgent2, toàn bộ `attack_buffer` được xử lý **TRƯỚC** `move_buffers` trong cùng một lượt `step()`. Tức là khi lính tiền tuyến của `qmix_v4_hard` chọn nhảy lùi `MOVE(-2, 0)` thay vì đánh trả, **nó vẫn bị lính `base_policy` chém trúng nguyên sát thương ở ô cũ trước khi kịp lùi**, vừa mất máu miễn phí vừa bỏ lỡ `+0.18` sát thương trả đòn và cơ hội kết liễu `+5.0`! Hệ quả là chỉ từ `lượt 12 → 44`, `qmix_v4_hard` **chết `32` quân nhưng chỉ diệt được `10` quân địch (`49` Đỏ vs `71` Xanh — tỷ lệ đổi mạng thảm hại `1 : 3.2`)**, kéo theo hàng thứ hai rơi vào thế `2v6` và kích hoạt tiếp `MOVE(-2, 0)` tạo thành phản ứng dây chuyền vỡ trận!
3. **Giai đoạn III (`Lượt 44 → 478`) — Tản mát ra rìa tường và bị săn lẻ:**
   - Khi vỡ khối (`49 vs 71`), phép thử `Alone empty field (0v0)` chỉ ra lính cô lập của `qmix_v4_hard` có xu hướng trôi về góc Đông-Bắc `MOVE(+1, -1)` (ngược với `qmix_v4_easy` gom về góc Nam), làm quân sống sót văng tứ tán dọc tường Bắc và tường Đông (`spread` phình từ `7.0 → 17.3`, `13/22` quân cuối trận đứng trơ trọi `≤ 1` đồng đội trong tầm nhìn), để khối đặc của `base_policy` đi quét lẻ dẫn tới `54.0%` ván thua (`mean_len = 428.6` lượt).
   - *(Ghi chú thêm về `12.0%` ván thua phụ của `easy_to_hard`: trên `1,209` khung hình tiếp cận ở khoảng cách `2..6` ô chưa chạm mặt, `qmix_v4_easy` tốn `23.2%` số lượt đánh gió `AIR_ATK` làm khựng nhịp xung phong, cộng với việc chỉ quen né tâm `Easy` nên khi `Hard` ngẫu nhiên sinh ô `red_zone` lớn chặn đúng cánh Nam thì thiệt hồi máu ở ~6/50 ván).*

### 7.2. Gốc rễ toán / RL ($P_4^*$) — Cận thị chân trời TD 1 bước (`n_step = 1`) kích hoạt ảo giác lùi bước trong Self-Play dài hạn

- **Vì sao cả 4 mô hình `n_step = 1` đều định giá `Q(MOVE(-2, 0)) > Q(ATK)` khi `my_hp ≤ 0.6`, và nặng nhất trên `QMIX Hard` (`margin = -0.90` ở `my_hp = 0.3`)?**
  Trong MAgent2 Battle-Zones, một quân địch đầy máu (`1.0` HP) cần **5 đòn chém** (`0.2` HP/đòn) mới gục: 4 đòn đầu chỉ thưởng ròng `+0.18` (`+0.0022` trên `team_r`), còn đòn thứ 5 mới nổ **`KILL_REWARD = +5.0` (lớn gấp `28×`)**.
  Khi dùng mục tiêu TD **1 bước (`n_step = 1`)**:
  $$y^{(1)}_t = r_t + \gamma\,Q_{\text{tot}}^{\text{target}}(s_{t+1}, \mathbf{q}_{t+1}), \qquad y^{\text{ind}, (1)}_{i,t} = r_{i,t} + \gamma\,m'_{i,t+1} Q_{\bar{\theta}}(o'_{i,t+1}, a^*_i)$$
  - Nếu lính tiền tuyến (`my_hp = 0.6`) chọn **`ATK`** ở lượt $t$: nó chỉ nhận `+0.18` thưởng tức thời (`+0.0022` ở `team_r`), rồi phải bootstrap ngay từ trạng thái $o'_{i,t+1}$ vẫn đứng sát mặt `2–3` quân địch với `my_hp = 0.4` (mang nguy cơ chết `-1.0` ở lượt sau trước khi kịp thấy phần thưởng `+5.0` ở lượt $t+2, t+3$).
  - Nếu nó chọn **nhảy lùi `MOVE(-2, 0)`** ở lượt $t$: sang ngay lượt $t+1$, quan sát $o'_{i,t+1}$ của nó biến thành "hậu tuyến an toàn không có địch cạnh bên" nên mạng `target` lập tức chấm $Q_{\bar{\theta}}(o'_{\text{safe}}) \approx +3.85$ cao vọt hơn đứng tiền tuyến (`+2.09`), **che khuất hoàn toàn hậu quả xảy ra ở lượt $t+1, t+2$** là đồng đội bị bỏ rơi bên cạnh bị chém chết (`-1.0`) và quân địch hồi lại máu (`+0.1/+0.2` mỗi lượt)!
  - Trong `40` phút Self-Play trên `Hard` (`39,126` updates), khi đối đầu các bản sao lao thẳng chính diện (`snap_253k, snap_281k`), trò nhấp nhả `MOVE(-2, 0)` vô tình dụ được các bản sao tự đấu lao lẻ (đẩy `win20` nội bộ lên `0.95` ở `step 274k` rồi lắc vòng xoáy chiến thuật ở `282k–315k`), nhưng khi gặp `base_policy` tiến lên đồng khối không mắc bẫy thì sụp đổ thành Domino Rout (`54%` thua).
- **Định hướng 1 đòn bẩy duy nhất cho `QMIX v5` (Trục D — Mở chân trời TD `n_step = 1 → 3` ngay trong `Uint8RingBuffer.sample_nstep` đã có sẵn):**
  Thay đúng 1 tham số `n_step = 1 → 3` ($y^{(3)}_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \gamma^3 Q_{\text{tot}}^{\text{target}}(s_{t+3}, \mathbf{q}_{t+3})$):
  1. Đưa trực tiếp phần thưởng dồn đam kết liễu **`+5.0`** trong cửa sổ 3 lượt vào tổng thưởng thật $r_t + \gamma r_{t+1} + \gamma^2 r_{t+2}$ thay vì bị chặn bởi sai số bootstrap 1 bước.
  2. Phá tan "ảo giác trốn về tuyến sau an toàn": nếu lính tiền tuyến nhảy lùi `MOVE(-2, 0)` ở lượt $t$ bỏ mặc đồng đội chết ở lượt $t+1, t+2$, khoản phạt chết `-1.0/81` của đồng đội và sự áp sát tiếp theo của tuyến địch ở $t+3$ nằm **ngay trong chuỗi thưởng thật 3 bước** của `loss_qmix`!
  3. Không tốn thêm bộ nhớ hay forward pass mạng (`giữ nguyên tốc độ ~130 steps/s` và 100% kiến trúc `QMIX v4`).

### 7.3. Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **`QMIX` bất biến hoán vị trên lưới `(9, 9, 7)` giải quyết dứt điểm bài toán mù bản đồ của `VDN` mà không mất tốc độ:** Thu gọn trạng thái toàn cục ngay trước `mp.Pipe` giúp `QMIX v4` chạy `132–135 steps/s` (nhanh hơn cả `VDN v3`), kéo `easy_to_easy` từ `0.0% → 100.0%` và `easy_to_hard` từ `40.0% → 88.0%`.
2. **Chỉ số thắng nội bộ Self-Play (`win20 = 0.95`) có thể che giấu chiến thuật khai thác phi bắc cầu (Kiting Exploit):** Trong game đồng thời nhiều tác tử, do `attack` xử lý trước `move` (`GridWorld.cc`), thói quen nhảy lùi khi `HP ≤ 0.62` thắng được bản sao tự đấu lao thẳng nhưng lại thua vỡ trận (`10` kills vs `32` deaths sau `44` lượt) trước đối thủ giữ khối kỷ luật như `base_policy`.
3. **Phân tích hành động trực tiếp trên trọng số bác bỏ giả thuyết sai trước khi tốn 1 giờ GPU:** Đo trực tiếp trên `215` trạng thái giáp lá cà chứng minh `qmix_v4_hard` trượt sát thương không phải vì đánh vào ô trống (`AIR_ATK` chỉ `1.7%`, nên *Action Masking* sẽ thất bại) mà vì `49.2%` chọn bước lùi hợp lệ do cận thị `n_step = 1` — chỉ thẳng đòn bẩy `n_step = 3` cho `QMIX v5`.
