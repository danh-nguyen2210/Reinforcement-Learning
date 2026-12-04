# Báo cáo Lesson Learned: `QMIX v4 (sau v5 REVERT) → QMIX v6 (Scale-Balanced QMIX & Annealed Aux-IQL)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do `QMIX v5` (`n_step = 3`, xem [v4_to_v5.md](v4_to_v5.md)) đã chốt **`REVERT`**, phiên bản **`QMIX v6` nhánh trực tiếp từ nền chuẩn `QMIX v4` (`KEEP`, `n_step = 1`, [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb))**. **Phần A** được hoàn thành đầy đủ (kèm bảng kiểm toán lý thuyết 5 cổng Kill-Gate) trước khi bấm chạy Kaggle; **Phần B** để trống chờ kết quả thực tế từ `a-value-based-v6`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v6`: Giải phẫu bản chất lỗi `QMIX v4` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản kế thừa thực tế:** `QMIX v4` (`qmix_v4`, `KEEP`) → `QMIX v6` (`qmix_v6`) *(bỏ qua nhánh nhiễu `v5` `n_step = 3` đã `REVERT`)*
- **1 Đòn bẩy duy nhất ở `v6`:** **Trục (D) Tối ưu hóa & Cân bằng đạo hàm phân bổ công trạng (`Scale-Balanced QMIX Objective`)** — khôi phục cân bằng đạo hàm `1 : 1` giữa `QMIXMixer` và `AgentQ` bằng cách: (i) chuẩn hóa `hyper_v(g)` và `hyper_b1(g)` cùng thang `1 / N` với `q_norm` để chặn hiện tượng `V(g)` cướp tín hiệu toàn cục `81×`; (ii) đặt ngưỡng Huber `beta = 1.0 / N` trong `loss_qmix` để xóa độ nén bậc hai `1 / N^2 = 1 / 6,561`; và (iii) hạ tuyến tính hệ số phụ cá nhân `aux_iql_coef: 0.20 → 0.03` theo `rho: 0 → 0.60` *(giữ nguyên 100% kiến trúc `AgentQ`, `QToLogits(25.0)`, `n_step = 1`, đối thủ `Self-Play PFSP-Lite`, tham số thưởng `dead = -1.0` và mọi siêu tham số khác của `v4`)*.
- **Kaggle Notebook `v6`:** [A_value_based_v6.ipynb](../../notebooks/value/A_value_based_v6.ipynb) · [minhviettran/a-value-based-v6](https://www.kaggle.com/code/minhviettran/a-value-based-v6) *(GPU T4)*
- **Trạng thái:** `Running` *(sau khi chạy xong đổi thành `KEEP` hoặc `REVERT`)*

## 2. Hiện trạng của nền `QMIX v4` (`KEEP`) *(từ độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.6%` | `0.0%` | `1613.00` | `312.5` | `1.000` |
| `easy_to_easy` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `98.6%` | `47.8%` | `2.06` | `178.2` | **`0.951`** |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `810.00` | `56.0` | `1.000` |
| `hard_to_hard` | `base_policy` | `46.0%` | `0.0%` | **`54.0%`** | `68.6%` | `69.6%` | `0.99` | `428.6` | `0.467` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `98.9%` | `0.0%` | `4007.00` | `325.9` | `0.999` |
| `easy_to_hard` | `base_policy` | **`88.0%`** | `0.0%` | `12.0%` | `92.8%` | `51.9%` | `1.79` | `323.3` | **`0.845`** |

- **Ghi chú đường cong, nhật ký train (`qmix_v4_*_history.jsonl`) & bằng chứng đối chứng từ `v3` / `v5`:**
  - `Easy` (`15` phút, `121,488 steps`, `135 steps/s`): giải sạch bài `E→E` (`100.0%` Win) và kéo `E→H` zero-shot lên `88.0%` (`K/D 1.79`).
  - `Hard` (`40` phút, `315,920 steps`, `132 steps/s`, `1,477` ván): từ phút `24 → 40` (`eps = 0.05`), `loss` đi ngang rất thấp (`0.017 – 0.020` `[M]`) nhưng đánh chính thức `H→H` lại tụt xuống **`46.0%` Win** — thấp hơn **`-40.0%`** so với chính bản tiền nhiệm `VDN v3` không có bộ trộn trạng thái (`86.0%` Win `[M]`)!
  - Ở `QMIX v5` (`n_step = 3`, `REVERT`), dù tỷ lệ chém cận chiến tăng `43.3% → 75.2%` và `kill_pct` tăng `68.6% → 87.1%` `[M]`, tỷ lệ thắng `H→H` **vẫn dậm chân đúng `46.0%`** (`death = 83.8%` `[M]`), chứng minh lỗi gốc sâu hơn nhiều so với độ dài chân trời `n_step` hay nút đánh trượt.

## 3. Phân tích bản chất lỗi của `QMIX v4` *(Hợp nhánh triệu chứng → Chuỗi DFS đến tận gốc phương trình)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  1. *Nghịch lý tụt lùi `VDN v3 → QMIX v4` riêng trên `Hard`:* Lắp `QMIXMixer` đọc bản đồ `(9, 9, 7)` giúp `Easy` vọt `0% → 100%` và `Easy→Hard` vọt `40% → 88%`, nhưng lại làm `Hard→Hard` rơi từ **`86.0%` (`VDN v3`) xuống `46.0%` (`QMIX v4` & `QMIX v5`)** `[M]`.
  2. *Subtask B ($\Delta N$):* Trên `Hard`, quân Đỏ mất máu quá nhanh ở pha chạm mặt đầu tiên (`death = 69.6%` ở `v4`, `83.8%` ở `v5`, so với `48.8%` của `MAPPO v2` `[M]`).

- **Chuỗi suy luận nhân quả 1 mạch (DFS bóc trần nút thắt gốc $P_5^*$):**
  1. **Số đo trực tiếp bên trong trọng số `.pt` và ảnh giải phẫu bàn cờ (`EVAL_SEED = 2026_12_16`):**
     - **Mù hoàn toàn vùng địa hình (`Zone Blindness`):** Đo chuẩn L2 tầng tích chập đầu tiên (`net.0.weight` `[M]`) cho thấy trọng số đọc 2 kênh `red_zone` (`0.920` ở `v4_hard`, `0.977` ở `v5_hard`) và `green_zone` (`0.933` ở `v4_hard`, `0.928` ở `v5_hard`) **teo nhỏ hơn cả mức khởi tạo ngẫu nhiên Kaiming (`~1.23` `[G]`)**! Trên bàn cờ `H→H` (`lượt 12 → 20`), cả `81` quân Đỏ bó thành một khối hẹp (`y_std = 5.6` `[M]`) **bước thẳng vào đứng gọn bên trong ô `red_zone` (`0.0` hồi máu)** ở giữa sân, trong khi `base_policy` dừng ngay mép ngoài trên nền trắng (`+0.1` hồi máu/lượt) bắn tỉa vào!
     - **Hội chứng "Né địch đầy máu, rình cướp Last-Hit, sứt máu lùi đè đồng đội":** Quét trực tiếp `qmix_v4_hard_state.pt` trên tuyến giáp lá cà (`[M]`): trước hàng địch đầy máu (`opp_hp = 1.0`), mạng chấm đòn đánh hợp lệ **âm nặng `Q(ATK) = -1.10`**, thấp hơn cả bước lùi `Q(MV(-1, 0)) = -0.32` `[M]`; chỉ khi địch đã sứt máu xuống `opp_hp = 0.6 → 0.2`, `Q(ATK)` mới nhảy dựng **`+8.6` điểm lên `+7.54`** `[M]`. Khi máu bản thân giảm về `0.62`, `49.2%` hàng đầu quay đầu lùi `[M]`, đẩy đồng đội phía sau chịu phạt chết `-1.0` thay.
  2. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_5^*$ — Lệch thang đạo hàm `1 / 6,561` + Hiện tượng `V(g)` cướp tín hiệu toàn cục `81×` khi xuất độc lập `AgentQ`):**
     Trong mô hình CTDE của `QMIX`, lúc train có cả `AgentQ + QMIXMixer`, nhưng lúc thi đấu (`save_policy`) **bộ trộn `QMIXMixer` bị vứt bỏ hoàn toàn, chỉ giữ lại `AgentQ`**. Trong [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb), hai lỗi tỷ lệ chồng lên nhau đã cắt đứt `>96%` đường truyền tri thức từ `QMIXMixer` xuống `AgentQ`:
     - **(a) Nén bậc hai `1 / 81^2 = 1 / 6,561` làm nhánh cá nhân `0.2 * L_IQL` lấn át `L_QMIX` gấp `~26 lần`:**
       Việc chia `team_r` cho `N = 81` (`dòng 757`) **và** chia tiếp `agent_q` cho `N = 81` (`dòng 286`) bên trong `F.smooth_l1_loss(q_total, td_target, beta=1.0)` (`|δ_tot| ≈ 0.03 << 1.0` `[M]`, rơi trọn vào miền bậc hai `0.5 * δ^2` `[G]`) làm đạo hàm đội truyền về mỗi $Q_{b,i}$ bị nén đi $1 / 81^2 = 1 / 6561$:
       $$\left|\frac{\partial \mathcal{L}_{\text{QMIX}}}{\partial Q_{b,i}}\right| \approx \frac{w_i}{6561\,B}|\Delta_{\text{team}}| \quad \ll \quad \left|\frac{\partial (0.2\,\mathcal{L}_{\text{IQL}})}{\partial Q_{b,i}}\right| \approx \frac{0.2}{50\,B}|\delta^{\text{ind}}_{b,i}| \approx \frac{26.2}{6561\,B}|\delta^{\text{ind}}_{b,i}|$$
       Dưới luật thưởng độc quyền Last-Hit trong `Map.cc:284` `[G]`/`[M]` (4 nhát đầu `+0.18`, nhát thứ 5 ăn trọn `+5.0`, chết `-1.0`), một người lính tiền tuyến hy sinh (`-1.0`) để đồng đội hạ địch (`+5.0`, đội lãi ròng **`+4.0`**) lại nhận tổng đạo hàm **âm** trên nút `ATK`: `-0.0040` (phạt cá nhân `0.2 * L_IQL`) `+ 0.0006` (thưởng đội `L_QMIX`) `= -0.0034 < 0` `[M]`! Mạng `AgentQ` thực chất bị ép học thành **96% `IQL` cá nhân ích kỷ** suốt 55 phút.
     - **(b) `hyper_v(g)` cướp tín hiệu toàn cục gấp `81 lần` (`State-Value Hijack`):**
       Trong `QMIXMixer.forward` (`dòng 286–288`), `q_norm = agent_q / 81.0` có đạo hàm $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \sim \frac{1}{81}$, nhưng số hạng cộng thêm `+ self.hyper_v(g)` đọc bản đồ `(9, 9, 7)` lại **không chia `81`** ($\frac{\partial Q_{\text{tot}}}{\partial V(g)} = 1$)! Ở `VDN v3` không có `V(g)` nên tổng `agent_q` buộc phải gánh kết quả đội (`86.0%` trên `Hard`). Sang `QMIX v4` trên `Hard` (`39,126` updates qua `1,477` bản đồ ngẫu nhiên `[M]`), `V(g)` cập nhật nhanh gấp **`81 lần`** `AgentQ` nên tự đọc quân số và `red_zone` trên `state9` để khớp sạch `td_target` (`loss = 0.020`), giữ toàn bộ hiểu biết địa hình nằm chết bên trong `V(g)` (thứ bị vứt đi lúc `save_policy`!) và bỏ mặc `AgentQ` mù vùng Đỏ (`norm = 0.920` `[M]`).
  3. **Kiểm tra loại trừ *(Vì sao bác bỏ `Invalid-Action Masking` đơn lẻ ở vòng `v6`?)*:**
     - Đối chứng thực nghiệm từ nhánh Policy: `MAPPO v2` **không hề có Action Masking** vẫn đạt **`100.0% / 100.0% / 94.0%`** trước `base_policy` `[M]`.
     - Trên trọng số `qmix_v4_hard`, ngay cả khi khóa 100% nút đánh gió và đâm tường, trước địch `1.0 HP` mạng vẫn chọn bước di chuyển hợp lệ `MV(-1, 0) = -0.32` thay vì chém `-1.10` `[M]`, và vẫn mù `red_zone` (`0.920`). Hơn nữa ở `MAPPO v4`, gắn mặt nạ cứng khi chưa xử lý cấu trúc đầu ra còn gây *Hard-Mask Shortcut Collapse* làm rơi `focus_lowHP` từ `84.0% → 50.5%` `[M]` (trong khi `qmix_v4_hard` hiện đang đạt `focus_lowHP = 100.0% (200/200)` `[M]`). Do đó phải sửa đúng gốc phân bổ đạo hàm `QMIX` trước tiên.

## 4. Kế hoạch sửa tối giản cho `QMIX v6`

- **1 thay đổi duy nhất đánh thẳng vào $P_5^*$ (trên nền [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb), giữ nguyên `n_step = 1`, `AgentQ`, `QToLogits(25.0)`, `PFSP-Lite` và hàm thưởng):**
  1. **Cân bằng tốc độ học `1 : 1` trong `QMIXMixer.forward` (Cell 11):** Nhân cả `self.hyper_b1(g)` và `self.hyper_v(g)` với `inv_n = 1.0 / float(N)` cùng thang với `q_norm = (agent_q * alive_mask) * inv_n`:
     $$Q_{\text{tot}}(s_t, \mathbf{q}_t) = \text{ELU}\!\left(\sum_{i=1}^{N} \frac{m_{i,t} Q_{i,t}}{N} W_{1,i,:} + \frac{b_1(g_t)}{N}\right) W_2(g_t) + \frac{V(g_t)}{N}$$
     Khi đó $\frac{\partial Q_{\text{tot}}}{\partial V(g)} = \frac{1}{N}$ ngang khít với $\frac{\partial Q_{\text{tot}}}{\partial Q_i} = \frac{m_i w_{\text{eff}, i}}{N}$, triệt tiêu hoàn toàn đường tắt để `V(g)` tự khớp một mình và ép tín hiệu vùng địa hình / phối hợp đội đi xuyên vào `AgentQ`.
  2. **Khôi phục thang đạo hàm bất biến quy mô cho `loss_qmix` & hạ dần bánh phụ `aux_iql` (Cell 13):**
     - Đặt `beta = 1.0 / float(N)` trong hàm SmoothL1 của PyTorch (theo định nghĩa chính xác của PyTorch $\text{SmoothL1}_\beta(d) = \frac{0.5 d^2}{\beta}$ khi $|d| < \beta$ `[G]`, ta có đồng nhất thức đại số $\text{SmoothL1}(q_{\text{tot}}, y_{\text{tot}}, \beta = 1/N) \equiv \frac{1}{N}\text{SmoothL1}(N q_{\text{tot}}, N y_{\text{tot}}, \beta = 1.0)$):
       $$\mathcal{L}_{\text{QMIX}} = \text{SmoothL1}\!\left(Q_{\text{tot}},\, y_{\text{tot}};\, \beta = \frac{1}{N}\right) \implies \frac{\partial \mathcal{L}_{\text{QMIX}}}{\partial Q_{b,i}} = \frac{m_{b,i} w_{\text{eff}, i}}{N B}\,\text{clip}\!\big(N(Q_{\text{tot}, b} - y_{\text{tot}, b}),\, -1,\, 1\big)$$
       Đạo hàm mỗi tác tử tăng đúng **`81 lần`** ở miền sai số nhỏ và khớp tỷ lệ **`1 : 1`** với $\frac{\partial \mathcal{L}_{\text{IQL}}}{\partial Q_{b,i}} = \frac{m_{b,i}}{\bar{M} B}\,\text{clip}(\delta^{\text{ind}}_{b,i}, -1, 1)$ mà không nổ norm khi có nhiều mạng hạ gục.
     - Giảm tuyến tính `aux_iql_coef` từ **`0.20 → 0.03`** theo tiến độ `rho: 0.0 → 0.60` (đồng bộ với lịch hạ `epsilon: 1.0 → 0.05`): giữ nguyên sức bật `0.20` ở đầu buổi train để phá bệnh lười `Lazy Agent` trước `Random`, sau đó trao **`~95%` quyền điều khiển** cho lợi ích toàn đội `QMIX` trong pha Self-Play (chỉ giữ sàn `0.03` làm phanh cá nhân chống đánh gió `-0.02` trong không gian rỗng 80 chiều).

- **Nền tảng lý thuyết (3–5 câu bảo vệ với thầy / vấn đáp):**
  Trong học tăng cường đa tác tử `CTDE` quy mô lớn ($N = 81$), việc chuẩn hóa kép cả phần thưởng đội lẫn giá trị tác tử cho $N$ bên trong hàm mất mát bậc hai ($\beta = 1$) làm suy giảm đạo hàm đội theo tỷ lệ $O(1/N^2)$, trong khi số hạng giá trị trạng thái không chuẩn hóa $V(s_t)$ lại cập nhật với biên độ $O(1)$ nhanh gấp $N$ lần mạng cục bộ `AgentQ`. Hệ quả là `V(s_t)` hấp thụ toàn bộ giá trị địa hình toàn cục trong lúc train rồi bị loại bỏ lúc xuất chính sách phi tập trung, để lại `AgentQ` bị chi phối bởi mục tiêu cá nhân `IQL` dẫn tới cân bằng ích kỷ (né mở giao tranh trên địch đầy máu và rút lui sớm). Chuẩn hóa đồng nhất $1/N$ cho toàn bộ các nhánh của `QMIXMixer` kết hợp ngưỡng Huber $\beta = 1/N$ và lịch giảm dần `aux_iql` khôi phục tính bất biến theo quy mô $N$, đảm bảo mọi lợi thế chiến thuật toàn đội đều được chưng cất trực tiếp vào mạng thực thi cục bộ `AgentQ`.

- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục duy nhất (Tối ưu hóa / Cân bằng đạo hàm mục tiêu `QMIX`), giữ nguyên `22` cells và contract TorchScript `load_policy()` `(N, 13, 13, 7) → (N, 21)`.
  - [x] Không dùng `base_policy_hard.pt` hay `heuristic_policy*.pt` lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p` (chỉ thêm phép nhân vô hướng `inv_n`, giữ nguyên `~132–135 steps/s`).
  - [x] Giải quyết đồng thời yêu cầu thắng trận (Subtask A) và nâng tỷ lệ đổi mạng dương $\Delta N > 0$ (Subtask B) bằng cách đảo dấu đạo hàm pha tiên phong đổi mạng từ `-0.0034` sang `+0.0117 > 0`.

- **Tự rà soát & Các phương án đã bác bỏ ngay trên lý thuyết (Bước 3.5 — xem [pre-train-theoretical-audit](../../.agents/skills/pre-train-theoretical-audit/SKILL.md)):**

  | Ý tưởng nháp | Kill-Gate vi phạm | Bằng chứng lý thuyết / tính toán (`[G]`/`[M]`) | Quyết định |
  | :--- | :--- | :--- | :--- |
  | Mở rộng chân trời `n_step = 3` không hiệu chỉnh off-policy (`v5`) | Gate 2 & Gate 4 (Nhiễu gán công trạng xuyên bước) | Với 81 quân khám phá $\epsilon=0.05$ ($(0.95)^{162}=0.025\%$ `[G]`), thưởng hạ gục `+5.0` ở bước $t+2$ rò rỉ về hành động đánh gió bước $t$, làm nổ `AIR_ATK` `21×` và sập `E→E` `100% → 5%` `[M]`. | **KILLED** |
  | Chỉ gắn `Invalid-Action Masking` đơn lẻ lên `AgentQ` | Gate 2 & Gate 5 (Không chạm gốc Nash ích kỷ + nguy cơ Shortcut Collapse) | `MAPPO v2` không Mask vẫn thắng `100%` `[M]`; trên `qmix_v4_hard` gặp địch `1.0 HP`, hành động lùi hợp lệ `MV(-1,0) = -0.32` vẫn cao hơn `ATK = -1.10` `[M]` và `Conv1` vẫn mù `red_zone` (`0.920`); gắn Hard Mask thô từng làm `policy-v4` sập `focus_lowHP` `84% → 50.5%` `[M]`. | **KILLED** |
  | Xóa hẳn `aux_iql_coef = 0.0` ngay từ bước `0` | Gate 2 & Gate 3 (Không gian nghiệm rỗng 80 chiều — *Lazy Agent*) | Đã kiểm chứng thực nghiệm ở `VDN v1`: gộp 81 quân thành 1 vô hướng ngay từ pha `Random` khiến 1/3 quân bám chết tường trái ăn ké, `kill` vs `base_policy` tụt về `0.4%–1.3%` `[M]`. | **KILLED** |
  | Nhân thêm `float(N)` bên ngoài `F.smooth_l1_loss(..., beta=1/N)` | Gate 3 (Phóng đại quá đà đạo hàm `81×`) | Hàm `smooth_l1_loss(d, beta=1/N)` của PyTorch đã có sẵn mẫu số `0.5 * d^2 / (1/N)` `[G]` (đạo hàm $\text{clip}(N d, -1, 1)$); nhân thêm `N` ở ngoài sẽ làm nổ đạo hàm lên `N^2` (`2.5` mỗi batch, lệch `81×` so với `loss_iql`). | **KILLED** |
  | Chọn lưu `best_model` theo đỉnh `max(win20)` trong Self-Play | Gate 4 (Phương sai mẫu nhị thức quá lớn) | Sai số chuẩn 95% của 20 ván tự đấu đối xứng ($p=0.5$) là $\pm 1.96\sqrt{0.25/20} = \pm 21.9\%$ `[G]` — chọn `max` tất yếu bốc nhầm gai mayẫu nhiên sớm khi `lr` và `eps` chưa hạ nhiệt. | **KILLED** |
  | **`Scale-Balanced QMIX` (`inv_n` trên `hyper_v/b1` + `beta = 1/N` + hạ tuyến tính `aux_iql: 0.20 → 0.03`)** | **Đạt trọn Gates 1–5** | Giữ nguyên TorchScript `(N,13,13,7)→(N,21)` & `100%` `focus_lowHP` (Gates 1, 5); đảo dấu pha tiên phong đổi mạng `-0.0034 → +0.0117 > 0` (Gate 2); cân bằng đạo hàm `3.86e-4` vs `2.89e-4` (`~1:1`) và tốc độ `V(g)` vs `Q_i` (`1:1`), `0` chi phí GPU phụ (Gate 3); hội tụ tĩnh ở `40%` thời gian cuối với `aux_iql=0.03, eps=0.05` (Gate 4). | **KEPT** |

- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ tốc độ cao (`≥ 120 steps/s`) và `100%` thắng `Random`; **kéo `hard_to_hard` vs `base_policy` bứt phá từ `46.0%` của `QMIX v4` lên vùng `≥ 80%`** (khôi phục và vượt mốc `86.0%` của `VDN v3`), đồng thời giữ vững nền mạnh `easy_to_easy` và `easy_to_hard` để nâng tổng điểm trung bình vượt rõ **`Mean Win > 78.0%`** và **`Mean S_B > 0.754`** của `QMIX v4` (chuẩn L2 kênh vùng màu trên `Conv1` tăng vượt mức khởi tạo `> 1.25`).
  - *Tiêu chí `REVERT`:* Nếu việc giảm `aux_iql` về `0.03` làm tăng lỗi đánh gió dọc đường gây tụt `Mean Win ≤ 78.0%` hoặc `Mean S_B ≤ 0.754` so với `QMIX v4` → chốt `REVERT` về `QMIX v4` và kiểm tra kết hợp khóa không gian hành động hợp lệ có bảo toàn cấu trúc mục tiêu.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v4_to_v6.diff.md](../../diffs/value_v4_to_v6.diff.md)

---

# PHẦN B — SAU KHI CHẠY XONG `QMIX v6`: So sánh với `QMIX v4` & Bài học

*(Chỉ điền phần này sau khi Kaggle `minhviettran/a-value-based-v6` chạy xong và đã trích xuất kết quả nhẹ vào `runs/value_v6/`.)*

## 5. So sánh thực tế `QMIX v6` vs `QMIX v4` (`KEEP`)

| Bài kiểm tra | Đối thủ | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v6` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | `100.0% / 98.6% / 47.8% / 2.06 / 178.2 / 0.951` | | |
| `hard_to_hard` | `base_policy` | `46.0% / 68.6% / 69.6% / 0.99 / 428.6 / 0.467` | | |
| `easy_to_hard` | `base_policy` | `88.0% / 92.8% / 51.9% / 1.79 / 323.3 / 0.845` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(chờ kết quả Kaggle)*
- **Chốt:** *(chờ kết quả Kaggle)*

## 7. Vấn đề mới lộ ra ở `QMIX v6` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_6^*$):** *(chờ kết quả Kaggle)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(chờ kết quả Kaggle)*
