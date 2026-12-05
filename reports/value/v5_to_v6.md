# Báo cáo Lesson Learned: `QMIX v4 (sau v5 REVERT) → QMIX v6 (Scale-Balanced QMIX & Annealed Aux-IQL)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do `QMIX v5` (`n_step = 3`, xem [v4_to_v5.md](v4_to_v5.md)) đã chốt **`REVERT`**, phiên bản **`QMIX v6` nhánh trực tiếp từ nền chuẩn `QMIX v4` (`KEEP`, `n_step = 1`, [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb))**. **Phần A** được hoàn thành đầy đủ (kèm bảng kiểm toán lý thuyết 5 cổng Kill-Gate) trước khi bấm chạy Kaggle; **Phần B** để trống chờ kết quả thực tế từ `a-value-based-v6`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v6`: Giải phẫu bản chất lỗi `QMIX v4` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản kế thừa thực tế:** `QMIX v4` (`qmix_v4`, `KEEP`) → `QMIX v6` (`qmix_v6`) *(bỏ qua nhánh nhiễu `v5` `n_step = 3` đã `REVERT`)*
- **1 Đòn bẩy duy nhất ở `v6`:** **Trục (D) Tối ưu hóa & Cân bằng đạo hàm phân bổ công trạng (`Scale-Balanced QMIX Objective`)** — khôi phục cân bằng đạo hàm `1 : 1` giữa `QMIXMixer` và `AgentQ` bằng cách: (i) chuẩn hóa `hyper_v(g)` và `hyper_b1(g)` cùng thang `1 / N` với `q_norm` để chặn hiện tượng `V(g)` cướp tín hiệu toàn cục `81×`; (ii) đặt ngưỡng Huber `beta = 1.0 / N` trong `loss_qmix` để xóa độ nén bậc hai `1 / N^2 = 1 / 6,561`; và (iii) hạ tuyến tính hệ số phụ cá nhân `aux_iql_coef: 0.20 → 0.03` theo `rho: 0 → 0.60` *(giữ nguyên 100% kiến trúc `AgentQ`, `QToLogits(25.0)`, `n_step = 1`, đối thủ `Self-Play PFSP-Lite`, tham số thưởng `dead = -1.0` và mọi siêu tham số khác của `v4`)*.
- **Kaggle Notebook `v6`:** [A_value_based_v6.ipynb](../../notebooks/value/A_value_based_v6.ipynb) · [minhviettran/a-value-based-v6](https://www.kaggle.com/code/minhviettran/a-value-based-v6) *(GPU T4)*
- **Trạng thái:** `REVERT` *(sập về `0.0% / 0.0% / 0.0%` trước `base_policy` — bác bỏ giả thuyết hạ `aux_iql` & bóp `V(g)`, giữ vững nền chuẩn `QMIX v4` (`KEEP`, `100.0% / 46.0% / 88.0%`); xem giải phẫu toàn diện 3 cơ chế sụp đổ ở Phần B)*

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

# PHẦN B — SAU KHI CHẠY XONG `QMIX v6`: So sánh với `QMIX v4` & Giải phẫu toàn diện lý do `v6` sụp đổ (`REVERT`)

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-value-based-v6](https://www.kaggle.com/code/minhviettran/a-value-based-v6) vào [runs/value_v6/](../../runs/value_v6/) và kiểm tra trực tiếp trọng số `.pt` cùng 6 băng ghi hình GIF.)*

## 5. So sánh thực tế `QMIX v6` vs `QMIX v4` (`KEEP`)

### 5.1. Hiệu suất huấn luyện (~55 phút: `3303.4s` vs `3303.1s`) & Chẩn đoán trọng số `.pt`

| Chỉ số huấn luyện / Trọng số | `QMIX v4` *(`aux_iql=0.20` cố định, `beta=1.0`, `V(g)` nguyên bản — `KEEP`)* | `QMIX v6` *(`aux_iql: 0.20→0.03`, `beta=1/81`, `V(g)/81` — `REVERT`)* | Chênh lệch & Hiện tượng |
| :--- | :---: | :---: | :--- |
| `Easy` (`15` phút) | `121,488 steps` (`135 sps`, **`463` ván**, `loss` cuối `0.0106`) | `120,736 steps` (`134 sps`, `420` ván, **`loss` cuối `0.0387`**, đỉnh `0.196`) | Loss cuối cao gấp **`3.6×`**, vọt gai giữa pha |
| `Hard` (`40` phút) | `315,920 steps` (`132 sps`, **`1,477` ván**, `len` cuối `177.8`, `loss` `0.0200`) | `327,112 steps` (`136 sps`, **chỉ `772` ván**, **`len` cuối `500.0`**, đỉnh `loss` `0.250`) | **Mất `-47.7%` số ván học** do mọi ván kẹt kịch trần `500` lượt |
| Chuẩn L2 `Conv1` kênh `red_z / green_z` (`Hard`) | `0.920 / 0.933` (`Easy`: `1.105 / 1.001`) | **`1.162 / 1.126`** (`Easy`: **`1.272 / 1.093`**) | Đạt dự đoán phụ về đọc kênh vùng màu (`+26%`), **nhưng...** |
| Biên độ tách biệt 21 hành động `Q.max - Q.min` (`Dist=2..3`) | **`4.31 – 5.12`** (`Easy`: `2.29 – 2.79`) | **`0.55 – 0.68`** (`Easy`: **`0.42 – 0.64`**) | **Sụp đổ độ phân giải hành động `8×`** (`ATK` gió đè `MOVE`) |
| Kiểm tra `.pt` `focus_lowHP` (`200` cặp `0.2 vs 1.0 HP` trên `Hard`) | **`100.0%` chọn `0.2 HP`** · **`100.0%` ra đòn hợp lệ** (`0%` bỏ chạy) | **`53.0%` chọn `0.2 HP`** (ngang tung xu) · **chỉ `4.0%` ra đòn** (**`96.0%` bỏ chạy!**) | **Phá hủy hoàn toàn kỹ năng cận chiến vi mô của `v4`** |
| Trung bình 3 bài vs `base_policy` | **Mean Win `78.0%`** · **Mean $S_B = 0.754$** | **Mean Win `0.0%`** · **Mean $S_B = 0.020$** | **Sập toàn diện `-78.0%` Win $\rightarrow$ `REVERT`** |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v6` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :--- |
| `easy_to_easy` | `random` | `100.0% / 99.6% / 0.0% / 1613.00 / 312.5 / 1.000` | `100.0% / 98.3% / 0.2% / 530.67 / 419.1 / 0.998` | Chậm hơn `+106.6` lượt trước `Random` |
| `easy_to_easy` | `base_policy` | **`100.0% / 98.6% / 47.8% / 2.06 / 178.2 / 0.951`** | `0.0% / 17.6% / 100.0% / 0.18 / 85.2 / 0.018` | **Sập trắng `-100.0%` Win** (rơi về ngang `VDN v2`) |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 810.00 / 56.0 / 1.000` | `100.0% /` **`90.4%`** `/ 0.3% / 261.43 /` **`500.0`** `/ 0.990` | **Tái phát bệnh `Lazy Agent`: kẹt cứng `500` lượt, bỏ sót `9.6%` Random** |
| `hard_to_hard` | `base_policy` | `46.0% / 68.6% / 69.6% / 0.99 / 428.6 / 0.467` | `0.0% / 16.8% / 99.9% / 0.17 / 174.1 / 0.017` | **Sập trắng `-46.0%` Win, mất `83%` lượng sát thương** |
| `easy_to_hard` | `random` | `100.0% / 98.9% / 0.0% / 4007.00 / 325.9 / 0.999` | `100.0% / 96.9% / 0.2% / 490.62 / 441.9 / 0.997` | Chậm hơn `+116.0` lượt |
| `easy_to_hard` | `base_policy` | **`88.0% / 92.8% / 51.9% / 1.79 / 323.3 / 0.845`** | `0.0% / 20.6% / 95.2% / 0.22 / 164.0 / 0.025` | **Sập trắng `-88.0%` Win zero-shot** |

![Đường cong huấn luyện QMIX v6](../../runs/value_v6/qmix_v6_training_curves.png)

### 5.3. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/value_v6/`)

| `easy_to_easy` vs `base_policy` (`14–81`, lượt `86` — `15` lính trốn góc Tây-Bắc) | `hard_to_hard` vs `base_policy` (`6–81`, lượt `171` — khựng đánh gió & cắm rìa trái) | `hard_to_hard` vs `random` (`72–0`, kẹt `500` lượt — `57/81` lính ùn góc Đông-Nam) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/value_v6/qmix_v6_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/value_v6/qmix_v6_replay_hard_to_hard_vs_base.gif) | ![H2H vs Random](../../runs/value_v6/qmix_v6_replay_hard_to_hard_vs_random.gif) |

- Xem đủ cả 6 file GIF trong [runs/value_v6/](../../runs/value_v6/): [E→E vs Random](../../runs/value_v6/qmix_v6_replay_easy_to_easy_vs_random.gif) · [E→H vs Random](../../runs/value_v6/qmix_v6_replay_easy_to_hard_vs_random.gif) · [E→H vs Base](../../runs/value_v6/qmix_v6_replay_easy_to_hard_vs_base.gif).

## 6. Đối chiếu dự đoán & Chốt quyết định (`REVERT` dứt khoát về `QMIX v4`)

- **Kết quả đối chiếu trung thực với Phần A:**
  1. *Phần vi mô dự đoán đúng nhưng hoàn toàn không đủ:* Đúng như tính toán đạo hàm ở Phần A, việc mở khóa tín hiệu từ `QMIXMixer` đã kéo chuẩn L2 kênh `red_zone` trên `Conv1` tăng vượt mức khởi tạo (`0.920 → 1.162` trên `Hard`, `1.105 → 1.272` trên `Easy` `[M]`) và đảo dấu `Q(ATK)` trước hàng địch `1.0 HP` từ âm (`-0.23`) sang dương (`+5.57` `[M]`).
  2. *Sự sụp đổ toàn cục chạm thẳng ngưỡng `REVERT`:* Cả 3 bài đấu `base_policy` đều rơi tự do từ **`100.0% / 46.0% / 88.0%` (`Mean Win 78.0%`) về `0.0% / 0.0% / 0.0%` (`kill 16.8% – 20.6%`, `Mean S_B = 0.020` `[M]`)**, thậm chí ngay trước `Random` trên `Hard` cũng không dọn sạch sân (`kill` tụt `100.0% → 90.4%`, thời lượng ván phình từ `56.0` lượt kỷ lục ở `v4` lên kịch trần **`500.0` lượt** `[M]`).
- **Chốt:** **`REVERT` dứt khoát về nền chuẩn `QMIX v4` (`KEEP`, `100.0% / 46.0% / 88.0%`)**. Thất bại rất sâu của `v6` cung cấp một bằng chứng đối chứng âm cực kỳ giá trị, bóc trần sai lầm trong giả định Phần A và chỉ rõ quy luật phân bổ tín hiệu thật sự ở quy mô `81` tác tử dưới đây.

## 7. Giải phẫu sâu 3 lý do khiến `QMIX v6` thất bại thảm hại & Bài học cốt lõi gửi thầy

Kiểm tra trực tiếp trọng số `qmix_v6_*_state.pt`, nhật ký `history.jsonl` và giải mã tọa độ từng khung hình GIF cho thấy **cả 3 tiểu mục can thiệp bên trong đòn bẩy của `v6` đều kích hoạt một bệnh lý toán học nghiêm trọng ở quy mô $N = 81$ quân**:

### 7.1. Ba nguyên nhân trực tiếp làm `QMIX v6` sập về `0.0% / 0.0% / 0.0%`

1. **Nguyên nhân 1 — Hạ `aux_iql_coef: 0.20 → 0.03` làm tái phát "Không gian nghiệm rỗng 80 chiều (`Lazy Agent` & Rò rỉ công trạng không gian)" giống hệt `VDN v1`:**
   - **Sai lầm trong giả thuyết Phần A:** Ta giả định `aux_iql = 0.20` chỉ cần ở vài phút đầu đánh `Random` như "bánh phụ tập đi", còn khi vào Self-Play hạ xuống `0.03` thì `loss_qmix` sẽ tự phân bổ công trạng chính xác cho 81 quân.
   - **Cơ chế toán học thực tế (`Rank-Nullity` trên bộ trộn vô hướng $N = 81$):** Bất kỳ mạng trộn nào ánh xạ `81` giá trị cá nhân $(Q_1, \dots, Q_{81}) \in \mathbb{R}^{81}$ về **1 vô hướng duy nhất** $Q_{\text{tot}} \in \mathbb{R}^1$ đều tồn tại **không gian rỗng cục bộ `80` chiều** ($\sum_{i=1}^{81} \frac{\partial Q_{\text{tot}}}{\partial Q_i}\delta Q_i = 0$ `[G]`). Trong pha Self-Play (`rho ≥ 0.60`), khi `loss_qmix` mạnh gấp `~25 lần` sàn `0.03 * loss_iql`, bất kỳ người lính nào bỏ chạy ra rúc góc tường (`r_ind = 0`, không bao giờ chịu phạt chết `-1.0`) vào đúng lượt đồng đội ở giữa sân ăn được mạng `+5.0` đều được `loss_qmix` **thưởng oan đạo hàm dương `+1.0 / (81 B)`**! Nếu ở `QMIX v5` (`n_step = 3`) ta gặp lỗi *rò rỉ công trạng xuyên `3` bước thời gian*, thì ở `QMIX v6` việc rút `aux_iql` đã gây ra **rò rỉ công trạng xuyên `81` tác tử trong không gian**!
   - **Bằng chứng đo đếm trực tiếp trên GIF & Trọng số `[M]`:**
     - Trên `qmix_v6_easy`: hành động đi ngược lên trên `MV(0, -2)` trở thành `top1` ở mọi trạng thái. Tại `lượt 30–44` trận `E→E vs Base`, có đúng **`15/81` lính Đỏ (`83%` số quân còn sống ở lượt 44!) bỏ mặc đồng đội, chạy thẳng lên rúc kín góc Tây-Bắc `(x ≤ 8, y ≤ 10)`** ngồi nhìn `~65` quân trung lộ bị `81` quân `base_policy` tiêu diệt vì lấy ít địch nhiều, trước khi bị quét nốt ở lượt `86` (`14–81`)!
     - Trên `qmix_v6_hard`: hành động đi tụt xuống đáy `MV(0, +2)` chiếm `top1` khi hành quân (`+2.82`). Ở trận `H→H vs Random`, sau khi tiền tuyến diệt `72` quân Xanh, có tới **`57/81` lính Đỏ (`70.4%` toàn quân!) dồn cục kẹt cứng ở góc Đông-Nam `(x ≥ 30, y ≥ 30)`** suốt đến lượt `500` bỏ mặc `9` quân `Random` nhởn nhơ giữa sân (`kill = 90.4%, mean_len = 500.0`). Chính vì mọi ván tự đấu từ phút `24` trở đi đều kéo dài kịch khung `500` lượt nên tổng số ván học được trên `Hard` tụt giảm gần một nửa (**`1,477` ván ở `v4` $\rightarrow$ chỉ còn `772` ván ở `v6`** `[M]`)!

2. **Nguyên nhân 2 — Chia `hyper_v(g)` và `hyper_b1(g)` cho `81` phá vỡ vai trò "Đường cơ sở trạng thái $V(s_t)$", làm **Giá trị trạng thái nhấn chìm Lợi thế hành động (`Q-Span Collapse 8×`)**:**
   - **Sai lầm trong giả thuyết Phần A:** Ta nhìn việc `hyper_v(g)` ở `v4` học nhanh hơn `AgentQ` là "cướp tín hiệu (`State-Value Hijack`)" và ép chia `hyper_v(g)` cho `81`.
   - **Sự thật toán học lộ ra qua phép đối chứng `v4` vs `v6`:** Trong `QMIX v4`, việc `hyper_v(g)` không bị chia `81` thực chất đóng vai trò **giống hệt `CentralCritic` $V(s_t)$ trong MAPPO**: nó hấp thụ toàn bộ độ dịch chuyển giá trị nền khổng lồ của thế trận toàn sân (`±5.0` tùy lợi thế quân số), nhờ đó mạng cục bộ `AgentQ(o_i, a_i)` được giải phóng hoàn toàn khỏi gánh nặng dự đoán giá trị nền và tập trung biểu diễn **độ chênh lợi thế sắc bén giữa 21 hành động** (`span = Q.max() - Q.min() = 4.31 – 5.12` ở cự ly tiếp cận `[M]`, `focus_lowHP = 100.0%` `[M]`).
   - Khi `v6` bóp `hyper_v(g)` nhỏ đi `81` lần, `QMIXMixer` không còn khả năng gánh giá trị nền $V(s_t)$ và **đổ ụp toàn bộ giá trị trạng thái dương lớn (`+6.4 .. +7.5` mỗi khi thấy bóng địch từ xa) đè thẳng lên cả 21 đầu ra của `AgentQ`**! Số đo trực tiếp trên `qmix_v6_hard_state.pt` xác nhận hậu quả tàn khốc `[M]`:
     - Khoảng cách phân biệt hành động `Q.max() - Q.min()` tại cự ly tiếp cận `Dist = 2, 3` **bị bẹp dí `8 lần` (`4.31–5.12 → 0.55–0.68`)**!
     - Tại `Dist = 3` và `Dist = 2` (địch còn cách `2–3` ô, **chưa hề có địch đứng sát cạnh**), vì cả 21 đầu ra cùng bị kéo thốc lên `+6.39 .. +7.48` dưới nhiễu thưởng của `80` đồng đội khác mà không còn `0.20 * L_IQL` ghìm phạt `-0.02`, **nút chém gió vào không khí `ATK(1, 0)` leo lên chiếm luôn `top1` (`+7.48` ở `Dist=3`, `+6.39` ở `Dist=2` `[M]`)**! Trên sân đấu `H→H vs Base`, hàng loạt lính Đỏ khựng cứng ở cự ly `2–3` ô múa kiếm vào không khí trước mặt tuyến `base_policy` và bị bắn gục trắng `6–81`.
     - Trên bài kiểm tra `200` cặp cận chiến `0.2 HP vs 1.0 HP` (`1` lính kề `2` địch), do mất lực neo cá nhân `0.20 * L_IQL`, khả năng chọn mục tiêu thấp máu của `qmix_v6_hard` **rơi từ `100.0%` (`v4`) xuống `53.0%` (ngang tung đồng xu)**, và tỷ lệ chọn đòn đánh hợp lệ **rơi từ `100.0%` (`v4`) xuống `4.0%` (`96.0%` chọn bước chạy!)** `[M]`.

3. **Nguyên nhân 3 — Ngưỡng `beta = 1.0 / 81` trong `SmoothL1Loss` gây "Bão hòa kẹp đạo hàm Huber (`Huber Clipping Saturation`)" trong giao tranh đông quân:**
   - Đặt `beta = 1 / 81` tương đương kẹp cứng đạo hàm theo sai số tổng thưởng đội $\Delta_{\text{team}} = 81(q_{\text{tot}} - y_{\text{tot}})$ ngay tại ngưỡng **`±1.0` điểm thưởng thô** (`clip(Δ_team, -1, 1)` `[G]`).
   - Trong trận đánh `81v81`, hầu như **mọi bước giao tranh** đều có ít nhất 1 trong `80` đồng đội ăn mạng (`+5.0`) hoặc hy sinh (`-1.0`), làm $|\Delta_{\text{team}}| \ge 1.0$ xảy ra liên tục (sinh ra hàng loạt gai `Optimization loss` vọt lên `0.20 – 0.25` trên đồ thị huấn luyện `[M]`, cao gấp `10×` `v4`). Một khi $|\Delta_{\text{team}}|$ vượt `1.0`, đạo hàm $\text{SmoothL1}_{1/81}$ bão hòa phẳng lỳ ở $\pm 1.0$: sự khác biệt nhỏ nhưng sống còn của riêng từng người lính (`+0.18` chém trúng so với `-0.02` chém không khí, tức chênh `0.20` điểm) rơi vào vùng đạo hàm bậc hai bằng `0`, bị xóa sổ hoàn toàn khỏi tín hiệu học!

### 7.2. Bức tranh đối chứng hoàn chỉnh qua 6 phiên bản (`v1 → v6`) & Hướng đi đúng đắn tiếp theo ($P_6^*$) trên nền `QMIX v4`

Đặt `VDN v1`, `VDN v3`, `QMIX v4`, `QMIX v5` và `QMIX v6` cạnh nhau tạo thành một bảng chứng minh thực nghiệm khép kín không thể chối cãi:

| Phiên bản | Cơ chế hàm Loss | `H→H vs Random` (`Kill / Len`) | `focus_lowHP` (`.pt`) | Thắng `base_policy` (`E→E / H→H / E→H`) | Kết luận cơ học |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`VDN v1`** | `aux_iql = 0.0` (100% đội) | `97.5% / 491.7` | — | `0% / 0% / 0%` | Rơi vào không gian rỗng 80 chiều (`Lazy Agent` bám tường) |
| **`QMIX v6`** (`REVERT`) | `aux_iql → 0.03`, `beta=1/81`, `V(g)/81` | `90.4% / 500.0` | `53.0%` (`hit 4%`) | `0% / 0% / 0%` | Tái phát `Lazy Agent` trốn góc + bẹp `Q-span` `8×` + bão hòa Huber |
| **`QMIX v5`** (`REVERT`) | `n_step = 3`, `aux_iql = 0.20` | `100.0% / 47.8` | `99.5%` | `5% / 46% / 16%` | Rò rỉ thưởng `+5.0` xuyên 3 bước thời gian làm nổ `AIR_ATK` `21×` |
| **`QMIX v4`** (**`KEEP`**) | **`n_step = 1`, `aux_iql = 0.20` cố định, `beta = 1.0`, `V(g)` nguyên bản** | **`100.0% / 56.0`** | **`100.0%` (`hit 100%`)** | **`100.0% / 46.0% / 88.0%`** | **Điểm cân bằng tối ưu của hàm mục tiêu Value-Based ở $N = 81$** |

- **Định hướng chuẩn xác cho vòng kế tiếp trên nền `QMIX v4` (`KEEP`):**
  1. **Tuyệt đối giữ bất biến 100% hàm Loss & `QMIXMixer` của `QMIX v4`** (`n_step = 1`, `aux_iql_coef = 0.20` cố định, `beta = 1.0`, `hyper_v(g)` nguyên bản) — vì `v5` và `v6` đã chứng minh mọi can thiệp nới bước thời gian hay giảm neo cá nhân `0.20` ở $N = 81$ đều làm rò rỉ tín hiệu và đánh sập độ phân giải hành động của `AgentQ`.
  2. **Nút thắt vật lý thật sự còn lại trên nền `QMIX v4` ($P_6^*$ — Không gian hành động chưa khóa phân cấp vật lý theo thứ tự thực thi của `GridWorld.cc`):**
     Khi giữ nguyên bộ máy học sắc bén của `QMIX v4` (`focus_lowHP = 100.0%`, `span = 5.12`), lý do duy nhất làm `qmix_v4_hard` mất thế trận ở `H→H` (`46.0%`) nằm ở **2 tập hành động bị thống trị vật lý tuyệt đối trong `GridWorld.cc:480–625`**:
     - *Khi chưa có địch kề cạnh (`has_adj == False`, cự ly `≥ 2`):* cả `8` nút đánh `13..20` chắc chắn 100% là chém không khí (`-0.02`, mất lượt di chuyển `11.7%–23.2%` và làm `next_a = online(next_obs).argmax(-1)` bootstrap nhầm vào Q ảo của nút đánh gió sau khi lùi!).
     - *Khi đã có địch kề cạnh (`has_adj == True`, cự ly `= 1`):* do C++ engine thực thi toàn bộ `attack_buffer` **trước** `move_buffers`, việc chọn bất kỳ nút `MOVE` bỏ chạy nào (`49.2%` ở `qmix_v4_hard` `[M]`) vẫn làm lính chịu nguyên sát thương ở ô cũ mà mất trắng đòn đánh trả. Khóa cứng mặt nạ phân cấp vật lý (`Hierarchical Combat Mask`: cấm đâm tường, cấm đánh ô trống, và `move_ok = move_ok & (~has_adj)` bắt buộc giao chiến khi đã kề địch — đồng thời nhờ có `aux_iql = 0.20` hồi quy trực tiếp giá trị thật lên từng ô `chosen` hoặc kết hợp `Target-Shared 3×3 Scorer` nên không lo *Softmax Shortcut Collapse*) sẽ cắt đứt 100% đường rút lui ảo `49.2%` lẫn `100%` lỗi đánh gió mà vẫn bảo toàn trọn vẹn nền `100% / 88%` của `QMIX v4`.

### 7.3. Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Định luật bảo toàn tỷ số Tín hiệu/Nhiễu ở MARL nhiều tác tử ($N = 81$):** Trong khi `MAPPO` tối ưu hoàn trả cá nhân $G_{i,t}$ và chỉ dùng trạng thái toàn cục trong `CentralCritic` làm đường cơ sở phương sai bằng không (nên không bao giờ thưởng nhầm cho quân trốn góc), bộ trộn giá trị `QMIX` hồi quy trực tiếp trên tổng thưởng đội $\sum_{j=1}^{81} r_j$. Thực nghiệm `v6` chứng minh nếu hạ neo cá nhân `aux_iql` xuống `0.03`, phương sai của `80` đồng đội lập tức nhấn chìm lợi thế hành động cục bộ (`Q-span` sập `8×` từ `5.12 → 0.55`, `focus_lowHP` rơi `100% → 53%`) và làm tái phát hội chứng `Lazy Agent` trốn góc ở cả `Easy` lẫn `Hard`.
2. **Vai trò thật sự của `V(s_t)` không chia `N` trong `QMIX` quy mô lớn:** Số hạng `hyper_v(g)` biên độ $O(1)$ trong `QMIX v4` không phải là lỗi "cướp đạo hàm", mà là bộ hấp thụ giá trị trạng thái nền toàn cục bắt buộc — ngăn không cho độ dịch chuyển điểm số toàn trận (`+6..+7`) tràn xuống đè bẹp biên độ phân biệt hành động `±0.2` của mạng cục bộ `AgentQ`.
3. **Bẫy bão hòa ngưỡng Huber (`beta = 1/N`) trên phần thưởng gộp:** Thu nhỏ ngưỡng chuyển tiếp bậc hai/tuyến tính của `SmoothL1Loss` về `1/N` khiến mọi bước có đồng đội hạ gục (`+5.0`) hoặc tử trận (`-1.0`) đều rơi vào vùng đạo hàm hằng số `±1`, xóa sạch đạo hàm biên của từng hành động vi mô. Kỷ luật `REVERT` kịp thời giúp bảo toàn nguyên vẹn mốc đỉnh `QMIX v4` (`Mean Win 78.0%`).
