# Báo cáo Lesson Learned: `VDN v3 → QMIX v4 (Monotonic Global-State Mixing)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v3` và chốt đúng 1 thay đổi duy nhất cho `v4`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v4`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v4`: Phân tích lỗi `VDN v3` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `VDN v3` (`vdn_v3`) → `QMIX v4` (`qmix_v4`)
- **1 Đòn bẩy duy nhất ở `v4`:** **Trục (C) Kiến trúc bộ trộn giá trị (`CTDE Value Factorization`)** — nâng cấp từ phép cộng tuyến tính mù trạng thái `vdn_mix` sang **mạng trộn đơn điệu bất biến hoán vị `QMIXMixer`** điều kiện hóa trên trạng thái toàn cục thu gọn `(9, 9, 7)` `uint8` *(giữ nguyên 100% kiến trúc `AgentQ`, đầu ra `QToLogits(25.0)`, hệ số `aux_iql_coef = 0.2`, đối thủ `Self-Play PFSP-Lite`, tham số thưởng `dead=-1.0`, `n_step=1` và mọi siêu tham số của `v3`)*.
- **Kaggle Notebook `v4`:** [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb) · [minhviettran/a-value-based-v4](https://www.kaggle.com/code/minhviettran/a-value-based-v4) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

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

# PHẦN B — SAU KHI CHẠY XONG `QMIX v4`: So sánh với `VDN v3` & Bài học

*(Đang chờ chạy `a-value-based-v4` trên Kaggle. Sau khi có kết quả mới lưu log nhẹ vào `runs/value_v4/` và điền Phần B.)*

## 5. So sánh thực tế `QMIX v4` vs `VDN v3`

| Bài kiểm tra | Đối thủ | `VDN v3` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 99.8% / 0.0% / 1616.00 / 306.4 / 1.000` | | |
| `easy_to_easy` | `base_policy` | `0.0% / 32.2% / 99.2% / 0.32 / 336.4 / 0.033` | | |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4050.00 / 68.4 / 1.000` | | |
| `hard_to_hard` | `base_policy` | `86.0% / 93.4% / 64.7% / 1.44 / 359.3 / 0.817` | | |
| `easy_to_hard` | `random` | `100.0% / 98.2% / 0.0% / 3976.00 / 326.2 / 0.998` | | |
| `easy_to_hard` | `base_policy` | `40.0% (2% draw) / 57.4% / 78.0% / 0.74 / 406.0 / 0.407` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `QMIX v4` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_4^*$) lộ ra từ `v4` *(đầu vào cho `v4 → v5`)*:** *(Điền sau khi đọc log & `results_A.json` của `v4`)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
