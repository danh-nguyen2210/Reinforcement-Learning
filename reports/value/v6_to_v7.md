# Báo cáo Lesson Learned: `QMIX v4 (sau v5, v6 REVERT) → QMIX v7 (Physical Invalid-Action Masking for QMIX)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do cả `QMIX v5` (`n_step = 3`, xem [v4_to_v5.md](v4_to_v5.md)) và `QMIX v6` (`hạ aux_iql + bóp V(g)`, xem [v5_to_v6.md](v5_to_v6.md)) đều đã chốt **`REVERT`**, phiên bản **`QMIX v7` nhánh trực tiếp từ nền chuẩn `QMIX v4` (`KEEP`, `100.0% / 46.0% / 88.0%`, [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb))**, giữ bất biến **100%** hàm mục tiêu (`n_step = 1`, `aux_iql_coef = 0.20` cố định, `beta = 1.0`) và kiến trúc `QMIXMixer` nguyên bản. **Phần A** được hoàn thành đầy đủ (kèm bảng kiểm toán lý thuyết 5 cổng Kill-Gate) trước khi đẩy Kaggle; **Phần B** để trống chờ kết quả thực tế từ `a-value-based-v7`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v7`: Đúc kết từ `v4/v5/v6` & Kế hoạch sửa có kiểm soát chặt

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản kế thừa thực tế:** `QMIX v4` (`qmix_v4`, `KEEP`) → `QMIX v7` (`qmix_v7`) *(bỏ qua 2 nhánh đối chứng âm `v5, v6` đã `REVERT`)*
- **1 Đòn bẩy duy nhất ở `v7`:** **Trục (C) Mặt nạ hành động hợp lệ vật lý (`Physical Invalid-Action Masking`) cho Q-Learning** — tích hợp hàm kiểm tra vật lý `valid_mask(obs)` trực tiếp trong `AgentQ` (khóa các bước đâm tường `Map.cc:455`, bước nhảy 2 ô xuyên tường biên `Map.cc:147`, bước đâm vào ô đang có địch `Map.cc:319`, và 8 nút đánh vào ô trống không có địch `Map.cc:229`; luôn bảo toàn `stay (0, 0)` hợp lệ), áp dụng đồng bộ tại **4 điểm**: (1) chính sách xuất `QToLogits`, (2) chọn hành động tham lam & khám phá $\epsilon$-greedy đồng đều chỉ trên tập hợp lệ cho cả đội Đỏ lẫn kho đối thủ `pool`, và (3) toán tử cực đại mục tiêu Double-Q `next_a = online.masked_q(no).argmax(-1)`, trong khi **tuyệt đối không gán `-1e9` vào `q_all` thô của `loss_qmix / loss_iql` và tuyệt đối không khóa cưỡng bức `& (~has_adj)`** *(giữ nguyên 100% thân `AgentQ`, `QMIXMixer`, `n_step = 1`, `aux_iql_coef = 0.20`, `beta = 1.0`, `PFSP-Lite` và hàm thưởng của `v4`)*.
- **Kaggle Notebook `v7`:** [A_value_based_v7.ipynb](../../notebooks/value/A_value_based_v7.ipynb) · [minhviettran/a-value-based-v7](https://www.kaggle.com/code/minhviettran/a-value-based-v7) *(GPU T4)*
- **Trạng thái:** `Running` *(sau khi chạy xong đổi thành `KEEP` hoặc `REVERT`)*

## 2. Hiện trạng của nền chuẩn `QMIX v4` (`KEEP`) & Khoanh vùng từ 3 thực nghiệm đối chứng

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.6%` | `0.0%` | `1613.00` | `312.5` | `1.000` |
| `easy_to_easy` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `98.6%` | `47.8%` | `2.06` | `178.2` | **`0.951`** |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `810.00` | `56.0` | `1.000` |
| `hard_to_hard` | `base_policy` | `46.0%` | `0.0%` | **`54.0%`** | `68.6%` | `69.6%` | `0.99` | `428.6` | `0.467` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `98.9%` | `0.0%` | `4007.00` | `325.9` | `0.999` |
| `easy_to_hard` | `base_policy` | **`88.0%`** | `0.0%` | `12.0%` | `92.8%` | `51.9%` | `1.79` | `323.3` | **`0.845`** |

- **Khoanh vùng hoàn chỉnh từ 3 phép thử nghiệm đã chạy (`v5`, `v6` nhánh Value & `v4`, `v6` nhánh Policy):**
  - `value-v5` (`n_step = 3` $\to$ `5% / 46% / 16%` `[M]`) chứng minh **bắt buộc giữ `n_step = 1`** để tránh rò rỉ thưởng `+5.0` xuyên bước thời gian.
  - `value-v6` (`aux_iql → 0.03, beta = 1/81, V(g)/81` $\to$ `0% / 0% / 0%` `[M]`) chứng minh **bắt buộc giữ nguyên 100% hàm Loss của `QMIX v4` (`aux_iql = 0.20` cố định, `beta = 1.0`, `V(g)` nguyên bản)** để duy trì `focus_lowHP = 100.0%` và biên độ phân giải hành động `Q-span = 4.31 – 5.12` `[M]`.
  - Đối chứng chéo từ nhánh Policy: mặt nạ vật lý thuần ở `policy-v4` đưa tỷ lệ thắng lên **`100.0% / 100.0% / 100.0%`** (`wasted_adj` tự giảm `13.64% → 0.05%` `[M]`), trong khi mặt nạ cưỡng bức `move_ok & (~has_adj)` ở `policy-v6` lại gây thế gườm nhau đứng im ở cự ly `2` suốt `491.8` lượt (`kill` trên `Hard` sụt còn `19.0%` `[M]`).

## 3. Phân tích lỗi còn lại của `QMIX v4` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  - *Subtask A:* `QMIX v4` đã giải sạch `E→E` (`100.0%`) và đạt `88.0%` ở `E→H` (còn rơi `12.0%`), nhưng riêng `H→H` dừng ở `46.0%` thắng (`54.0%` thua, kéo dài `428.6` lượt `[M]`).
  - *Subtask B ($\Delta N$):* Tỷ lệ tử trận khi đụng độ `base_policy` còn ở mức `47.8% – 69.6%` (`K/D = 0.99` ở `H→H` `[M]`).

- **Chuỗi suy luận nhân quả 1 mạch (DFS khẳng định nút thắt gốc $P_6^*$ trên nền `QMIX v4`):**
  1. **Số đo bất thường trực tiếp trên `qmix_v4` (`[M]`):**
     - Suốt giai đoạn hành quân tiếp cận ở cự ly `2..6` ô (`72.1%` thời lượng trước cận chiến), có tới **`11.7%` lính `qmix_v4_hard` và `23.2%` lính `qmix_v4_easy` đứng khựng tại chỗ vung kiếm đánh vào không khí (`AIR_ATK`)** mỗi lượt (ngay tại `lượt 0` xuất phát đã có `9/81` lính đánh gió `ATK(1, 1)` `[M]`).
     - Khi giáp mặt ở cự ly `1` với `my_hp ≈ 0.62`, `49.2%` hàng đầu của `qmix_v4_hard` chọn bước nhảy lùi về cự ly `2..3` (`[M]`).
  2. **$\rightarrow$ Hành vi thực tế gây thua trên bàn cờ:**
     - Do `11.7%–23.2%` quân khựng lại chém không khí dọc đường, đội hình `81` quân bị kéo giãn, hàng đầu lao vào vòng cung của `base_policy` lẻ tẻ trước khi hàng sau kịp tới.
     - Trong kho tự đấu `pool`, các bản sao đối thủ cũng tự khựng `11%–23%` dọc đường thay vì giữ khối kỷ luật như `base_policy`, làm chiến thuật nhấp lùi `MOVE(-2, 0)` thắng ảo nội bộ (`win20 = 0.95` `[M]`) nhưng vỡ trận trước khối đặc của `base_policy`.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_6^*$ — Ô nhiễm 3 tầng từ các hành động bất khả thi vật lý trong Q-Learning):**
     Khác với Policy Gradient, việc không khóa các hành động bất khả thi vật lý (đâm tường, đâm vào ô địch `OP_COLLIDE`, đánh vào ô trống không có địch) gây ra **3 lỗi cộng hưởng** ngay trong vòng lặp `QMIX v4`:
     - **(a) Sai lệch mục tiêu *Double-Q Phantom Bootstrap*:** Khi lính tiền tuyến nhảy lùi từ cự ly `1` về cự ly `2..3` (quanh mình không còn địch sát cạnh, cả 8 nút đánh `13..20` đều vô hiệu), toán tử chọn hành động kế tiếp `next_a = online(next_obs).argmax(-1)` không có mặt nạ nên **chọn nhầm vào Q ảo của nút đánh gió** (`Q(ATK_air) = +3.69 > Q(MOVE) = +3.68` đo được trực tiếp trên `qmix_v4_hard` `[M]`), thổi phồng giả tạo giá trị của bước nhảy lùi!
     - **(b) Lãng phí `38.1%` ngân sách khám phá $\epsilon$-greedy:** Ở `>90%` số bước chưa giáp lá cà, lấy mẫu đồng đều trên `21` nút ném thẳng `8/21 = 38.1%` lượt khám phá vào các cú chém không khí vô nghĩa.
     - **(c) Suy yếu kho đối thủ Self-Play `pool`:** Đối thủ tự đấu bị khựng dọc đường nên không tạo được áp lực khối đặc để trừng phạt thói quen nhảy lùi như cách `MAPPO v4` đã làm (`wasted_adj: 13.64% → 0.05%` `[M]`).
  4. **Kiểm tra loại trừ:**
     - *Loại trừ sửa hàm Loss / `n_step`:* Đã bác bỏ thực nghiệm ở `v5` và `v6`.
     - *Loại trừ khóa cưỡng bức `move_ok & (~has_adj)`:* Thực nghiệm `policy-v6` vừa chứng minh cấm di chuyển khi kề địch biến bước vào cự ly `1` thành án tử không lối thoát, khiến hai đội đứng gườm nhau ở cự ly `2` suốt `491.8` lượt (`kill` tụt xuống `19.0%` `[M]`).

## 4. Kế hoạch sửa có kiểm soát chặt cho `QMIX v7`

- **1 thay đổi duy nhất đánh thẳng vào $P_6^*$ (trên nền [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb)):**
  1. **Xây dựng mặt nạ vật lý chính xác tuyệt đối theo mã nguồn C++ (`Map.cc:147, 229, 319, 455` `[G]`/`[M]`) trong `AgentQ` (Cell 11):**
     - `move_ok`: ô đích không có tường (`wall[move_idx] < 0.5`), ô trung gian của 4 bước nhảy đôi `(0,±2), (±2,0)` không có tường biên (`wall[move_mid_idx] < 0.5` — bắt buộc vì `Map::extract_view` tại `Map.cc:147` không điền `wall = 1` cho tọa độ ngoài bàn cờ `x = -1, 45` khi đứng sát tường `x = 1, 43` `[M]`), và ô đích không bị quân địch chiếm giữ (`enemy[move_idx] < 0.5`, vốn luôn va chạm mất lượt tại `Map.cc:319` `[G]`); hợp tuyển `| self.stay_mask` để hành động đứng yên `(0, 0)` **luôn luôn hợp lệ**, đảm bảo $\sum_{a} \text{valid}(o, a) \ge 1$ với mọi đầu vào.
     - `atk_ok`: chỉ bật `True` cho hướng đánh `13 + k` có quân địch thực sự tại ô kề cạnh (`enemy[atk_idx] > 0.5`, khớp `Map::get_attack_obj` tại `Map.cc:229` `[G]`).
  2. **Kiểm soát bất biến Q-Learning tại 4 điểm nối (Cell 11 & Cell 13):**
     - **Điểm 1 — Giữ nguyên Q thô trong hàm Loss:** `online.q_and_feat(ob)` và `target.q_and_feat(no)` giữ nguyên giá trị hữu hạn từ `self.net` (tuyệt đối **không** trộn `-1e9` vào `chosen` hay `tq` để không bao giờ gây nổ `SmoothL1Loss`).
     - **Điểm 2 — Lấy mẫu $\epsilon$-greedy đồng đều đúng trên tập `valid` (`_eps_greedy_valid`):** Cả đội Đỏ (`online`), bản sao mới nhất (`oid == -1`) lẫn kho lịch sử (`pool[oid]`) đều lấy `greedy = masked_q(obs).argmax(-1)` và khi khám phá chỉ bốc đồng đều trong các ô `valid == True` (`u = np.where(valid, rng.random(...), -1.0); u.argmax(-1)` — xác suất chọn ô bất hợp lệ bằng **`0.000%` tuyệt đối** `[G]`).
     - **Điểm 3 — Khóa mặt nạ trong mục tiêu Double-Q:** `next_a = online.masked_q(no_flat).reshape(bsize, N, -1).argmax(dim=-1)` xóa sạch 100% *Phantom Air-Attack Bootstrap*.
     - **Điểm 4 — Khóa mặt nạ trong `QToLogits` khi xuất TorchScript (`save_policy`):** `q = self.q.masked_q(obs).float()`, đảm bảo chính sách thi đấu độc lập đạt `0.00%` đánh gió và `0.00%` đâm tường trên mọi kích thước lô `N ∈ {1, 17, 81}`.

- **Nền tảng lý thuyết (3–5 câu bảo vệ với thầy / vấn đáp):**
  Trong Q-learning đa tác tử (`VDN/QMIX`), toán tử cực đại hóa $\max_{a'} Q(o', a')$ trong mục tiêu Bellman đặc biệt nhạy cảm với sai số ước lượng dương trên các hành động bất khả thi chưa được thăm đủ (*overestimation bias on invalid actions*), làm thổi phồng giá trị giả tạo của các trạng thái rút lui. Việc áp đặt mặt nạ hành động hợp lệ vật lý đồng bộ trên cả thu thập dữ liệu $\epsilon$-greedy, kho đối thủ tự đấu `PFSP` và toán tử lựa chọn Double-Q thu hẹp miền tối ưu về đúng tích Descartes các hành động khả thi mà không làm thay đổi cấu trúc phần thưởng của trò chơi. Đặc biệt, khác với Policy Gradient (`softmax` chỉ học hiệu số tương đối gây *Shortcut Collapse* trên 8 cột đánh khi che `-1e8`), nhánh `0.20 * L_IQL` trong `QMIX` hồi quy trực tiếp giá trị vô hướng tuyệt đối của từng đòn đánh lên phần thưởng thật (`+5.18` khi kết liễu `0.2 HP` so với `+0.18` trên `1.0 HP`), nên bảo toàn nguyên vẹn khả năng ưu tiên mục tiêu thấp máu.

- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục duy nhất (Mặt nạ hành động vật lý cho `AgentQ`), giữ nguyên `22` cells, giữ nguyên 100% hàm Loss & `QMIXMixer` của `QMIX v4`, và bảo toàn contract TorchScript `load_policy()` `(N, 13, 13, 7) → (N, 21)`.
  - [x] Không dùng `base_policy_hard.pt` hay `heuristic_policy*.pt` lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p` (phép lọc chỉ số `index_select` trên `169` phần tử tốn `< 0.2 ms`, giữ nguyên tốc độ `~130+ steps/s`).
  - [x] Nâng đồng thời tỷ lệ thắng Subtask A và hiệu số sống sót $\Delta N$ cho Subtask B trên cả `Easy` lẫn `Hard`.

- **Tự rà soát & Các phương án đã bác bỏ ngay trên lý thuyết (Bước 3.5 — xem [pre-train-theoretical-audit](../../.agents/skills/pre-train-theoretical-audit/SKILL.md)):**

  | Ý tưởng nháp | Kill-Gate vi phạm | Bằng chứng lý thuyết / tính toán (`[G]`/`[M]`) | Quyết định |
  | :--- | :--- | :--- | :--- |
  | Gán thẳng `masked_fill(~valid, -1e8)` vào đầu ra của `AgentQ.forward` như `MAPPO v4` mà không lọc `rng_a` | Gate 1 & Gate 3 (Nổ hàm mất mát `+1e8` & cụt đạo hàm) | Nếu hành động ngẫu nhiên `ac` rơi vào ô `~valid`, `chosen = q_all.gather(-1, ac)` nhận giá trị `-1e8`, làm `SmoothL1Loss` nổ vọt lên `10^8` với đạo hàm bằng `0` `[G]`. | **KILLED** |
  | Khóa cưỡng bức phân cấp `move_ok & (~has_adj)` (cấm di chuyển khi đang kề địch) | Gate 2 (Biến dạng cân bằng Nash ở cự ly `2`) | Thực nghiệm `policy-v6` (`runs/policy_v6/results_A.json` `[M]`) chứng minh khóa chết ở cự ly `1` làm 2 đội sợ tiếp chiến, đứng gườm nhau ở cự ly `2` suốt `491.8` lượt (`kill` trên `Hard` sụt còn `19.0%`, `E→H` tụt `100% → 82%`). | **KILLED** |
  | Bỏ kiểm tra ô trung gian `move_mid_idx` trên các bước nhảy 2 ô `(0,±2), (±2,0)` | Gate 1 (Sai lệch vật lý biên bản đồ C++ `Map.cc:147`) | Trong `Map::extract_view` (`Map.cc:147` `[M]`), vòng lặp chỉ quét `0 ≤ x ≤ w-1`; khi lính đứng ở `x = 1`, ô ngoài biên `x = -1` có `wall = 0.0` dù `Map::is_blank_area` (`Map.cc:455`) chặn cứng — bắt buộc kiểm tra `move_mid_idx` tại `x = 0` (`wall = 1.0`). | **KILLED** |
  | Can thiệp lại vào `n_step` (`v5`) hoặc giảm `aux_iql_coef` / bóp `V(g)` (`v6`) | Gate 4 & Gate 5 (Đã bác bỏ thực nghiệm) | `v5` sập `Easy` xuống `5%` `[M]`; `v6` sập cả 3 bài về `0%` và làm rơi `focus_lowHP` `100% → 53%` `[M]`. | **KILLED** |
  | **`Physical Invalid-Action Masking` tách biệt `masked_q` / `q_and_feat` + `_eps_greedy_valid` trên nền nguyên bản `QMIX v4`** | **Đạt trọn Gates 1–5** | Khớp `100%` vật lý `Map.cc` & giữ luôn `≥ 1` hành động hợp lệ (`stay`) cho mọi batch `N ∈ {1,17,81}` (Gate 1); xóa `Phantom Bootstrap` & nâng chất lượng `pool` tự đấu mà không gây gườm cự ly `2` (Gate 2); bảo toàn hồi quy vô hướng tuyệt đối `aux_iql = 0.20` tránh *Shortcut Collapse* và không bao giờ vướng `-1e9` vào `chosen/tq` (Gates 3, 4, 5). | **KEPT** |

- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ tốc độ cao (`≥ 115 steps/s`) và `100%` thắng `Random`; xóa sạch `0.00%` lỗi đánh gió/đâm tường lúc thi đấu; giữ vững `easy_to_easy` ở vùng đỉnh (`95%–100%`), nâng `easy_to_hard` (`≥ 88%`) và **kéo `hard_to_hard` vs `base_policy` bật mạnh từ `46.0%` của `QMIX v4` lên `≥ 75%–85%`**, đưa cả **`Mean Win > 78.0%`** lẫn **`Mean S_B > 0.754`** vượt kỷ lục hiện tại của nhánh Value-Based.
  - *Tiêu chí `REVERT`:* Nếu `Mean Win ≤ 78.0%` hoặc `Mean S_B ≤ 0.754` của `QMIX v4` (hoặc xuất hiện suy giảm `focus_lowHP < 75%` trên `.pt`) → chốt `REVERT` về `QMIX v4` và ghép nhánh `Target-Shared 3×3 Attack Scorer` (~2K tham số).
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v4_to_v7.diff.md](../../diffs/value_v4_to_v7.diff.md)

---

# PHẦN B — SAU KHI CHẠY XONG `QMIX v7`: So sánh với `QMIX v4` & Bài học

*(Chỉ điền phần này sau khi Kaggle `minhviettran/a-value-based-v7` chạy xong và đã trích xuất kết quả nhẹ vào `runs/value_v7/`.)*

## 5. So sánh thực tế `QMIX v7` vs `QMIX v4` (`KEEP`)

| Bài kiểm tra | Đối thủ | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v7` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | `100.0% / 98.6% / 47.8% / 2.06 / 178.2 / 0.951` | | |
| `hard_to_hard` | `base_policy` | `46.0% / 68.6% / 69.6% / 0.99 / 428.6 / 0.467` | | |
| `easy_to_hard` | `base_policy` | `88.0% / 92.8% / 51.9% / 1.79 / 323.3 / 0.845` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(chờ kết quả Kaggle)*
- **Chốt:** *(chờ kết quả Kaggle)*

## 7. Vấn đề mới lộ ra ở `QMIX v7` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_7^*$):** *(chờ kết quả Kaggle)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(chờ kết quả Kaggle)*
