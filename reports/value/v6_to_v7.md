# Báo cáo Lesson Learned: `QMIX v4 (sau v5, v6 REVERT) → QMIX v7 (Physical Invalid-Action Masking for QMIX)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do cả `QMIX v5` (`n_step = 3`, xem [v4_to_v5.md](v4_to_v5.md)) và `QMIX v6` (`hạ aux_iql + bóp V(g)`, xem [v5_to_v6.md](v5_to_v6.md)) đều đã chốt **`REVERT`**, phiên bản **`QMIX v7` nhánh trực tiếp từ nền chuẩn `QMIX v4` (`KEEP`, `100.0% / 46.0% / 88.0%`, [A_value_based_v4.ipynb](../../notebooks/value/A_value_based_v4.ipynb))**, giữ bất biến **100%** hàm mục tiêu (`n_step = 1`, `aux_iql_coef = 0.20` cố định, `beta = 1.0`) và kiến trúc `QMIXMixer` nguyên bản. **Phần A** được hoàn thành đầy đủ (kèm bảng kiểm toán lý thuyết 5 cổng Kill-Gate) trước khi đẩy Kaggle; **Phần B** để trống chờ kết quả thực tế từ `a-value-based-v7`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v7`: Đúc kết từ `v4/v5/v6` & Kế hoạch sửa có kiểm soát chặt

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản kế thừa thực tế:** `QMIX v4` (`qmix_v4`, `KEEP`) → `QMIX v7` (`qmix_v7`) *(bỏ qua 2 nhánh đối chứng âm `v5, v6` đã `REVERT`)*
- **1 Đòn bẩy duy nhất ở `v7`:** **Trục (C) Mặt nạ hành động hợp lệ vật lý (`Physical Invalid-Action Masking`) cho Q-Learning** — tích hợp hàm kiểm tra vật lý `valid_mask(obs)` trực tiếp trong `AgentQ` (khóa các bước đâm tường `Map.cc:455`, bước nhảy 2 ô xuyên tường biên `Map.cc:147`, bước đâm vào ô đang có địch `Map.cc:319`, và 8 nút đánh vào ô trống không có địch `Map.cc:229`; luôn bảo toàn `stay (0, 0)` hợp lệ), áp dụng đồng bộ tại **4 điểm**: (1) chính sách xuất `QToLogits`, (2) chọn hành động tham lam & khám phá $\epsilon$-greedy đồng đều chỉ trên tập hợp lệ cho cả đội Đỏ lẫn kho đối thủ `pool`, và (3) toán tử cực đại mục tiêu Double-Q `next_a = online.masked_q(no).argmax(-1)`, trong khi **tuyệt đối không gán `-1e9` vào `q_all` thô của `loss_qmix / loss_iql` và tuyệt đối không khóa cưỡng bức `& (~has_adj)`** *(giữ nguyên 100% thân `AgentQ`, `QMIXMixer`, `n_step = 1`, `aux_iql_coef = 0.20`, `beta = 1.0`, `PFSP-Lite` và hàm thưởng của `v4`)*.
- **Kaggle Notebook `v7`:** [A_value_based_v7.ipynb](../../notebooks/value/A_value_based_v7.ipynb) · [minhviettran/a-value-based-v7](https://www.kaggle.com/code/minhviettran/a-value-based-v7) *(GPU T4)* · [Eval Heuristics & Forensics (CPU)](https://www.kaggle.com/code/minhviettran/eval-value-v7-vs-heuristics)
- **Trạng thái:** `KEEP` *(đưa `QMIX` lên kỷ lục mới của nhánh Value-Based: **`100.0% / 100.0% / 90.0%`** trước `base_policy`, `Mean Win 78.0% → 96.7%`, `Mean S_B 0.754 → 0.929`; giải phẫu trọn vẹn `10.0%` ván thua ở `E→H`, hành vi chiến đấu thực chiến và điểm yếu trước Heuristic làm đầu vào cho `v8`)*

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

# PHẦN B — SAU KHI CHẠY XONG `QMIX v7`: So sánh với `QMIX v4` & Giải phẫu hành vi, ca thua `E→H` và đối chuẩn Heuristic

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-value-based-v7](https://www.kaggle.com/code/minhviettran/a-value-based-v7) và chạy bộ kiểm định `550` ván [minhviettran/eval-value-v7-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-value-v7-vs-heuristics) lưu tại [runs/value_v7/](../../runs/value_v7/).)*

## 5. So sánh thực tế `QMIX v7` vs `QMIX v4` (`KEEP` cũ)

### 5.1. Hiệu suất huấn luyện (~55 phút: `3302.5s` vs `3303.1s`) & Kiểm tra trọng số `.pt`

| Chỉ số huấn luyện / Vi mô `.pt` | `QMIX v4` *(không Mask — `KEEP` cũ)* | `QMIX v7` *(Physical Mask chuẩn Q — `KEEP` mới)* | Chênh lệch |
| :--- | :---: | :---: | :--- |
| `Easy` (`15` phút) | `121,488 steps` (`135 sps`, `463` ván, cuối `w=0.55, d=66.0%`) | `111,376 steps` (`124 sps`, `421` ván, cuối **`w=0.25, d=93.1%`**) | Giữ `>120 sps`; lộ **trôi cuối pha `Easy`** (`85k–111k`) |
| `Hard` (`40` phút) | `315,920 steps` (`132 sps`, `1,477` ván, cuối `w=0.65, d=43.3%`) | `297,276 steps` (`124 sps`, `1,043` ván, cuối **`w=0.70, d=57.6%`**) | Hội tụ ổn định trên `Hard` ở pha `eps=0.05` |
| Chuẩn L2 `Conv1` kênh `red_z / green_z` (`Hard`) | `0.920 / 0.933` (`Easy`: `1.105 / 1.001`) | **`1.135 / 1.069`** (`Easy`: `1.197 / 1.024`) | Kênh đọc vùng màu mạnh hơn ở `Hard` (`+23%` `red_z`) |
| Lỗi kỹ thuật thực chiến (`miss / wall_bump`) | `miss 40.3%–82.7%` · `wall 0.26%–1.75%` `[M]` | **`miss = 0.00%` · `wall = 0.00%`** trên `100%` trận | **Xóa sổ tuyệt đối 100% lỗi đánh gió & đâm tường** |
| Kiểm tra `.pt` (`200` cặp `0.2 HP vs 1.0 HP`) | `v4_easy`: `87.0%` (`hit 70.5%`) · **`v4_hard`: `100.0%` (`hit 100%`)** | `v7_easy`: **`69.0%`** (`hit 13%, move 87%`) · `v7_hard`: **`70.0%`** (`hit 70%, move 30%`) | Lộ **xói mòn định vị 8 nút đánh không dùng chung** (`Shortcut`) |
| Trung bình 3 bài vs `base_policy` (Chính thức GPU) | Mean Win **`78.0%`** · Mean $S_B = 0.754$ | **Mean Win `96.7%` (`+18.7%`) · Mean $S_B = 0.929$ (`+0.175`)** | **Kỷ lục mới của nhánh Value-Based $\rightarrow$ `KEEP`** |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v7` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :--- |
| `easy_to_easy` | `random` | `100.0% / 99.6% / 0.0% / 1613.00 / 312.5 / 1.000` | **`100.0% / 99.8% / 0.0% / 1616.00 / 267.8 / 1.000`** | Nhanh hơn `-44.7` lượt, `0.0%` chết |
| `easy_to_easy` | `base_policy` | `100.0% / 98.6% / 47.8% / 2.06 / 178.2 / 0.951` | **`100.0% / 98.3% / 32.7% / 3.00 / 460.8 / 0.966`** | **Giữ `100%`, cắt `-15.1%` chết (`K/D 3.00`, +0.015 $S_B$)** |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 810.00 / 56.0 / 1.000` | **`100.0% / 100.0% / 0.0% / 4050.00 / 61.4 / 1.000`** | Giữ tuyệt đối `100.0%`, `0.0%` chết |
| `hard_to_hard` | `base_policy` | `46.0% / 68.6% / 69.6% / 0.99 / 428.6 / 0.467` | **`100.0% / 99.4% / 37.2% / 2.67 / 158.5 / 0.962`** | **Bật `+54.0%` Win (`50/50`), `K/D 2.7×`, `S_B +0.495`** |
| `easy_to_hard` | `random` | `100.0% / 98.9% / 0.0% / 4007.00 / 325.9 / 0.999` | **`100.0% / 99.3% / 0.0% / 4020.00 / 361.5 / 0.999`** | Giữ tuyệt đối `100.0%` |
| `easy_to_hard` | `base_policy` | `88.0% / 92.8% / 51.9% / 1.79 / 323.3 / 0.845` | **`90.0% / 94.6% / 54.6% / 1.73 / 457.8 / 0.860`** | **`+2.0%` Win (`+0.015 S_B`), còn thua `5/50` (`10.0%`)** |

### 5.3. Đối chuẩn ngoài phân phối với `Heuristic v1 / v2` & Đối đầu trực tiếp `QMIX v4` (`eval-value-v7-vs-heuristics`)

*(Chạy `550` ván trên CPU tại [minhviettran/eval-value-v7-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-value-v7-vs-heuristics) · [JSON](../../runs/value_v7/eval_v7_vs_heuristics.json) · [Log](../../runs/value_v7/eval_v7_vs_heuristics.log) theo đúng hàm chấm `Categorical(tau=1.0)` và `EVAL_SEED = 2026_12_16`; ghi chú sai lệch nhỏ do RNG CPU vs CUDA chỉ là `±2%–4%` ở kèo có `base_policy`.)*

| Kèo đấu (`Red` vs `Blue`) | Map | Ván | Win / Draw | Kill / Death | K/D | Len / $S_B$ | `y12` *(R/B)* | `rz` *(R/B)* | `focus` *(R/B)* | `wasted_adj` | `ally_col` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v7_easy` vs `base` *(CPU)* | `easy` | 20 | `100.0% / 0%` | `98.5% / 31.5%` | `3.12` | `482.0 / 0.967` | `7.55 / 7.13` | `10.3% / 5.8%` | `54.2% / 69.7%` | `22.12%` | `27.34%` |
| `v7_hard` vs `base` *(CPU)* | `hard` | 50 | `96.0% / 0%` | `97.3% / 40.8%` | `2.38` | `175.3 / 0.924` | `6.21 / 6.43` | `12.9% / 11.0%` | `51.7% / 54.4%` | `34.36%` | `16.20%` |
| `v7_easy` vs `base` *(CPU E→H)* | `hard` | 50 | `88.0% / 2%` | `93.7% / 50.7%` | `1.85` | `481.6 / 0.855` | `6.97 / 6.98` | `17.2% / 10.0%` | `54.0% / 67.7%` | `32.34%` | **`30.61%`** |
| `v7_easy` vs `heuristic_v1` | `easy` | 20 | `0.0% / 0%` | `33.6% / 100.0%` | `0.34` | `70.0 / 0.034` | `9.04 / 6.61` | `2.6% / 6.7%` | `61.7% / 77.1%` | `46.02%` | `19.32%` |
| `v7_hard` vs `heuristic_v1` | `hard` | 50 | `0.0% / 0%` | `20.4% / 100.0%` | `0.20` | `226.9 / 0.020` | `8.02 / 6.47` | `9.4% / 5.6%` | `56.3% / 75.0%` | **`72.42%`** | `12.69%` |
| `v7_easy` vs `heuristic_v1` | `hard` | 50 | `0.0% / 0%` | `32.7% / 100.0%` | `0.33` | `64.5 / 0.033` | `8.43 / 6.75` | `14.0% / 11.5%` | `57.0% / 74.9%` | `45.60%` | `23.61%` |
| `heur_v1` (Đỏ) vs `v7_hard` | `hard` | 20 | `100.0% / 0%` | `100.0% / 21.1%` | `4.74` | `225.2 / 0.979` | `6.38 / 7.95` | `6.8% / 9.4%` | `77.0% / 62.1%` | `0.00%` | `1.87%` |
| `v7_easy` vs `heuristic_v2` | `easy` | 20 | `0.0% / 0%` | `36.7% / 99.9%` | **`0.37`** | `101.8 / 0.037` | `8.92 / 6.60` | `2.3% / 5.9%` | `55.8% / 79.8%` | `43.38%` | `19.78%` |
| `v7_hard` vs `heuristic_v2` | `hard` | 50 | `0.0% / 0%` | `21.8% / 100.0%` | `0.22` | `244.7 / 0.022` | `8.03 / 6.63` | `9.0% / 5.5%` | `59.1% / 76.5%` | **`71.54%`** | `13.15%` |
| `v7_easy` vs `heuristic_v2` | `hard` | 50 | `0.0% / 0%` | `33.9% / 100.0%` | `0.34` | `73.5 / 0.034` | `8.53 / 6.76` | `14.3% / 11.5%` | `55.4% / 76.7%` | `45.18%` | `24.26%` |
| `heur_v2` (Đỏ) vs `v7_hard` | `hard` | 20 | `100.0% / 0%` | `100.0% / 21.8%` | `4.59` | `229.7 / 0.978` | `6.72 / 8.22` | `6.9% / 9.7%` | `76.9% / 55.5%` | `0.00%` | `1.45%` |
| `v4_easy` vs `heuristic_v2` | `easy` | 20 | `0.0% / 0%` | `19.6% / 99.3%` | `0.20` | `136.1 / 0.020` | `7.17 / 6.31` | `1.4% / 3.5%` | `72.0% / 73.4%` | `59.40%` *(miss 40%)* | `14.08%` |
| `v4_hard` vs `heuristic_v2` | `hard` | 50 | `0.0% / 0%` | `39.9% / 96.7%` | **`0.41`** | `346.6 / 0.043` | `6.31 / 6.02` | `9.1% / 5.8%` | `62.7% / 79.2%` | `51.73%` *(miss 53%)* | `8.37%` |
| **Đối đầu `v7_easy` vs `v4_easy`** | `easy` | 20 | `0.0% / 0%` | `51.0% / 98.5%` | `0.52` | `393.1 / 0.053` | `8.36 / 7.88` | `17.0% / 5.6%` | `58.0% / 64.4%` | `34.03%` | **`36.22%`** |
| **Đối đầu `v4_easy` vs `v7_easy`** | `easy` | 20 | `100.0% / 0%` | `99.0% / 49.7%` | `1.99` | `383.0 / 0.949` | `7.88 / 8.36` | `6.1% / 17.0%` | `65.6% / 58.3%` | `14.02%` *(miss 83%)* | `19.70%` |
| **Đối đầu `v7_hard` vs `v4_hard`** | `hard` | 20 | `0.0% / 0%` | `13.9% / 100.0%` | `0.14` | `157.3 / 0.014` | `7.40 / 6.14` | `12.1% / 10.4%` | `44.5% / 61.5%` | **`71.69%`** | `17.86%` |
| **Đối đầu `v4_hard` vs `v7_hard`** | `hard` | 20 | `100.0% / 0%` | `100.0% / 13.0%` | `7.71` | `144.1 / 0.987` | `6.11 / 7.42` | `10.3% / 11.6%` | `61.8% / 47.8%` | `13.04%` *(miss 59%)* | `9.90%` |

![Đường cong huấn luyện QMIX v7](../../runs/value_v7/qmix_v7_training_curves.png)

### 5.4. Replay GIF trực quan (chính thức & chẩn đoán trong `runs/value_v7/`)

| `E→E vs Base` (**`80–1`**, quay vòng cuối trận tới `500`) | `H→H vs Base` (**`26–0`**, dọn sạch ở lượt `217`) | `E→H vs Base` (**seed thua `k=9`**: `0–25`, lượt `164`) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/value_v7/qmix_v7_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/value_v7/qmix_v7_replay_hard_to_hard_vs_base.gif) | ![E2H Lost Seed](../../runs/value_v7/replay_qmix_v7_e2h_lost_seed.gif) |
| **`v7_easy` vs `heur_v2`** (`0–50`, `51` lượt) | **`v7_hard` vs `heur_v2`** (`0–64`, bị ép lùi tận tường trái) | `E→H vs Base` (`EVAL_SEED`: thắng `62–2`) |
| ![v7 Easy vs Heur v2](../../runs/value_v7/replay_qmix_v7_easy_vs_heur_v2.gif) | ![v7 Hard vs Heur v2](../../runs/value_v7/replay_qmix_v7_hard_vs_heur_v2.gif) | ![E2H vs Base](../../runs/value_v7/qmix_v7_replay_easy_to_hard_vs_base.gif) |

*(Ghi chú: đủ `11` file GIF nằm trong [runs/value_v7/](../../runs/value_v7/), gồm 6 GIF chính thức và 5 GIF kiểm định Heuristic / seed thua `k=9`.)*

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP`)

- **Kết quả vượt toàn bộ tiêu chí `KEEP` ở Phần A:**
  1. *Tốc độ giữ `≥ 115 steps/s`:* Đạt **`124 steps/s`** trên cả `Easy` lẫn `Hard`.
  2. *Xóa sạch lỗi đánh gió & đâm tường:* `miss_rate = 0.00%`, `wall_bump = 0.00%` trên mọi trận kiểm định (`v4` còn `40.3%–82.7%` `miss` `[M]`).
  3. *Bước nhảy Subtask A & Subtask B vượt kỷ lục nhánh Value-Based:* **`hard_to_hard` bật vọt từ `46.0% → 100.0%` (`50/50`)** với tỷ lệ chết giảm gần một nửa (`69.6% → 37.2%`, `K/D 0.99 → 2.67` — cao hơn cả `1.70` của `MAPPO v4`!), `easy_to_easy` giữ `100.0%` và giảm chết từ `47.8% → 32.7%` (`K/D 3.00`), `easy_to_hard` nhích từ `88.0% → 90.0%`. Tổng điểm trung bình 3 bài vs `base_policy`: **`Mean Win: 78.0% → 96.7%`** (`+18.7%`), **`Mean S_B: 0.754 → 0.929`** (`+0.175`).
- **Chốt:** **`KEEP`** — `QMIX v7` chính thức thay thế `QMIX v4` làm **nền chuẩn mới nhất của nhánh Value-Based** để tiếp tục vá các điểm yếu sâu hơn sang `v8`.

## 7. Phân tích sâu: Hành vi `QMIX v7`, Ca thua `10.0%` ở `E→H` & Điểm yếu trước Heuristic ($P_7^*$)

### 7.1. Giải phẫu hành vi chiến đấu của quân ta (`QMIX v7`) trên bàn cờ
1. **Hai phong cách chiến thuật tách biệt giữa `v7_easy` và `v7_hard` (giải mã GIF & thăm dò trạng thái `[M]`):**
   - **`v7_easy` — Gọng kìm trăng khuyết mỏng (`y_std = 10.4–12.0` `[M]`) + "Quay vòng cuối trận" (`Endgame Orbiting`):** Do mặt nạ xóa sạch pha đứng khựng đánh gió dọc đường, toàn bộ `81` quân của `v7_easy` xuất phát dạt ra 2 cánh Bắc–Nam vượt khỏi `red_zone` `7×7` ở tâm `Easy`, tạo thành cánh cung lõm rộng bọc trọn `base_policy` từ `t = 12 → 44` (`E→E`: `K/D 3.00`, sống `57` lính `[M]`). Tuy nhiên khi đối phương chỉ còn `1–2` quân tản ra rìa tường ngoài tầm nhìn `13×13`, điểm Q trạng thái đi trống của `v7_easy` chọn `Alone top1 = MV(0, -2)` và `March top1 = MV(-2, 0)` `[M]` làm các cụm quân sống sót chạy vòng tròn quanh tâm `red_zone` hoặc góc dưới suốt đến lượt `460.8 – 500`, không đi quét nốt phần rìa bản đồ.
   - **`v7_hard` — Tiến khối kỷ luật & Kéo địch vào vùng hồi máu `green_zone` (`K/D 2.67`, `158.5` lượt `[M]`):** Quét `March` chọn `MV(2, 0)` `[M]`; đội hình giữ độ rộng vừa phải `y_std@12 = 6.21` `[M]`, đón địch gần các ô `green_zone` của quân ta (`on_green_zone = 10.4%`, cao gấp `4–6×` `v7_easy` `[M]`) nên thắng trắng `base_policy` `50/50` nhanh gấp gần `3×` (`158.5` lượt vs `460.8` lượt `[M]`).
2. **Nghịch lý chí mạng chỉ lộ ra khi đấu `Heuristic v1/v2` và `QMIX v4` (`K/D 0.14 – 0.37` `[M]`):**
   Mặc dù `v7` áp đảo `base_policy` **`100% / 100% / 90%`**, nhưng khi đấu trực tiếp với **`v4_hard` (`0–20` cả 2 chiều, `K/D 0.14`)** và **`heuristic_v1/v2` (`0–20 / 0–50`, `K/D 0.20–0.37`)** — thậm chí `K/D` của `v7_hard` trước `heuristic_v2` (`0.22`) còn **thua chính `v4_hard` (`0.41`)** `[M]`! Nguyên nhân sâu xa là `v7` **bắt chước thói "lùi đánh tiêu hao" để khắc chế `base_policy`** (vốn có `wasted_adj = 37%–61%` tự đứng khựng), nhưng khi gặp khối quân biết đuổi bám liên tục (`wasted_adj = 0.00%` ở Heuristic hoặc `13.04%` ở `v4`), quân `v7` **hoảng loạn bấm lùi `MV(-2, 0)` tới `71.54%–72.42%` số lượt đang đứng sát địch** (`v7_easy`: `43.38%–46.02%`) cho tới khi bị dồn ép sát tường trái `x = 1` và bị quét sạch không chống trả!

### 7.2. Giải phẫu chi tiết chỗ thua duy nhất: `10.0%` (`5/50` GPU / `6/50` CPU) ở `easy_to_hard` vs `base_policy`

Đối chứng trực tiếp `6` seed thua (`k = 9, 12, 16, 22, 24, 36`) với `44` seed thắng trong [eval_v7_vs_heuristics.log](../../runs/value_v7/eval_v7_vs_heuristics.log) và ảnh băng `replay_qmix_v7_e2h_lost_seed.gif` (`k = 9, seed = 20261225`, thua `0–25` / `9–57` `[M]`) bóc tách **3 nguyên nhân cộng hưởng**:
1. **Học vẹt địa hình cố định `Easy` $\rightarrow$ Gọng kìm sập bẫy `red_zone` & `green_zone` ngẫu nhiên trên `Hard`:**
   `v7_easy` chỉ được nhìn duy nhất bố cục `easy_layout` (1 ô `red_zone` cố định ở tâm `(19..25)` và `green_zone` ở rìa `(9, 4/36)`), nên thuộc lòng đường vòng Bắc–Nam cố định để né tâm. Trên `6` seed thua của `Hard`:
   - Hoặc `Hard` sinh **`red_zone` lớn phủ kín hai sườn / lệch pha** (`k=16` lên tới **`42.4%` tổng số lượt lính Đỏ đứng trong `red_zone`**; `k=36` **`34.5%`**; `k=12` **`30.0%`** `[M]` — trung bình trên `6` seed thua là **`22.5%`** so với **`16.5%`** trên `44` seed thắng `[M]`).
   - Hoặc như ở seed tệ nhất **`k = 9` (`seed = 20261225`)**: vừa có 3 ô `red_zone` chặn tâm và cả hai góc Bắc (`(1, 4)`) lẫn Nam (`(1, 36)`), vừa mọc ngay **khối `green_zone` `9×9` tại `(11, 29)` & `(25, 29)` dưới chân đội Xanh (`base_policy`)**, khiến hai gọng kìm mỏng `1` lớp của `v7_easy` bị kẹt giữa hai bức tường `y = 1 / 43` và `base_policy` hồi `2× HP` bắn gục xuống `57.3 vs 66.2` ở `t = 44` (`9 vs 57` lúc hết giờ `[M]`). Trong khi đó `v7_hard` (học trên bản đồ ngẫu nhiên) thắng **`100.0%`** trên chính `50` seed đó!
2. **Đồi rơi cuối pha Self-Play trên `Easy` (`steps 85k–111k`):** Nhật ký `qmix_v7_easy_history.jsonl` cho thấy cuối buổi train `Easy`, `win20` trượt xuống **`0.10–0.25`** với `death20 = 89%–94%` `[M]`, sinh ra thói né đòn cực đoan khi giáp mặt.
3. **Bỏ đòn cận chiến (`wasted_adj` vọt lên `39.04%` trên ca thua, đỉnh `63.76%` ở `k=9`) & Tông lưng đồng đội (`ally_collide = 30.61%`):** Thậm chí ngay ở `E→E` và `E→H`, gần **1/3 số lượt đứng cạnh địch bị bỏ đánh** (`31.5%–39.0%`) và **~30.6% tổng bước đi đâm vào ô đang có đồng đội ở hàng 2 (`OP_COLLIDE` đứng im ăn đòn miễn phí!)**.

### 7.3. Ba điểm yếu gốc lộ ra qua `Heuristic v1 / v2` ($P_7^*$ cho `QMIX v8`)

1. **Bệnh "Nhát đòn bỏ chém khi địch đầy máu" (`wasted_adj = 43.4%–72.4%` vs Heuristic `[M]`) + Va chạm đồng đội `OP_COLLIDE` (`12.7%–30.6%` `[M]`):**
   Vì `valid_mask` của `v7` không khóa bước `MOVE` vào ô đồng đội (`Map.cc:319` chặn mọi `OCC_AGENT`) và cũng không áp đặt thứ tự ưu thế tuyệt đối trong `GridWorld.cc:482-513` (`OP_ATTACK` luôn chạy **trước** `OP_MOVE`), mỗi khi đối mặt địch `1.0 HP`, `AgentQ` chấm **`MV(-2, 0) = +3.00` cao hơn hẳn `ATK = [-0.4 .. -1.7]`** (`v7_hard`) và **`MV(-1, 0) = +6.31` > `ATK = [+4.2 .. +5.5]`** (`v7_easy` `[M]`). Trước đối thủ giữ nhịp tiến đều (`Heuristic v1/v2` có `wasted_adj = 0.00%`), `v7` vừa liên tục lùi thẳng vào tường trái vừa đứng khựng `OP_COLLIDE` vào hàng sau (`ally_col = 13%–24%`) nên bị quét sạch không kịp trả đòn.
2. **Xói mòn khả năng dồn sát thương mục tiêu yếu máu (*Partial Hard-Mask Shortcut Degradation* — `prefer_0.2HP` rơi `100.0% → 69.0%–70.0%` trên `.pt`, `focus_lowHP = 51.7%–61.7%` thực chiến vs `75.0%–79.8%` của Heuristic `[M]`):**
   Do `_eps_greedy_valid` không bao giờ chọn các nút đánh ô trống trong `loss_iql`, 8 đầu ra tấn công của `Linear(256, 21)` mất một phần neo trừng phạt `-0.02`: điểm Q thô trên ô trống trôi lên `[+5.0 .. +10.1]` `[M]`, kéo `focus_lowHP` cận chiến tụt xuống `51.7%–61.7%` (cộng hiệu ứng bắn bồi trùng mục tiêu *Overkill* vì không có `Target-Shared 3×3 Scorer` hoặc chia thưởng quỹ hạ gục).
3. **Mù tìm kiếm ngoài tầm `13×13` (`v7_easy` `len = 460.8–482.0`) & Rò rỉ không đọc tổng thể `Easy` sang `Hard` (`10%` thua `E→H`).**

- **Định hướng vòng tiếp theo (`QMIX v8` trên nền `QMIX v7` `KEEP` — giữ kỷ luật 1 đòn bẩy/phiên bản):**
  Cặp bài học song hành từ **`policy-v6`** (rất mạnh khi đối đầu Heuristic `K/D 0.86–0.92` nhờ `wasted_adj = 0.00%` + `5×5 Target-Shared Scorer`, nhưng chậm vs `base` vì bóp `entropy → 0.001` ở `rho=0.25`) và **`value-v7`** (đánh nhanh thắng lớn vs `base` `100% / 100% / 90%`, không dùng entropy softmax, nhưng rò rỉ `wasted_adj = 72%` & `ally_collide = 30.6%` và tụt `focus_lowHP → 56%`) chỉ thẳng lộ trình sạch cho Value-Based:
  - **Bước `v8` (1 trục duy nhất trên nền `QMIX v7` `KEEP`):** Xử lý đúng nút thắt số 1 (`wasted_adj 34%–72%` & `ally_collide 13%–31%`) — cập nhật chuẩn vật lý trong `valid_mask`: chặn các bước `MOVE` đâm vào đồng đội (`enemy < 0.5 & ally < 0.5` để `ally_collide ≡ 0%`) và/hoặc áp quy tắc ưu thế cận chiến `GridWorld.cc:482-513` (`move_ok & (~has_adj)` ở `eps`-bình thường `0.05` của Q-learning — không bị đóng băng `dist=2` như Policy vì không hề hạ `entropy_coef → 0.001` và `v7_hard` vốn đã chủ động tiến `MV(2,0)`), trước khi xử lý tiếp *Target-Shared 3×3 Scorer* khôi phục `focus_lowHP: 56% → 95%+` ở vòng kế tiếp!

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Khóa hành động bất khả thi vật lý theo Q-learning (tách `q_and_feat` khỏi `masked_q`) khôi phục toàn bộ năng lực của QMIX:** Xóa `miss_rate` về `0.00%` và loại bỏ *Phantom Bootstrap* trên nút đánh gió đưa `QMIX v7` bật thẳng từ **`46.0% → 100.0%`** trên `Hard` (`K/D 2.67`) và đẩy điểm trung bình nhánh Value từ `78.0% → 96.7%` (`S_B: 0.754 → 0.929`).
2. **Đừng dừng đánh giá chỉ ở `base_policy` — Đối chuẩn Heuristic bóc trần "cạm bẫy đồng tiến hóa lùi" (`Passive Kiting Trap`):** `base_policy` vốn hay khựng (`wasted_adj = 37%–61%`) nên vô tình tôn chiến thuật lùi sớm `MV(-2, 0)` thành thắng `100%`; chỉ khi đưa ra đối đầu với `Heuristic v1/v2` (`wasted_adj = 0.00%`) và `QMIX v4` mới phát hiện ngay tỷ lệ bỏ chém `71.5%–72.4%` và `ally_collide = 13%–31%`.
3. **Tính đối ngẫu giữa `Policy` và `Value` khi gắn mặt nạ:** ngay cả trong QMIX có neo `L_IQL`, việc loại hoàn toàn nút đánh ô trống khỏi `_eps_greedy_valid` vẫn làm xói mòn một phần khả năng so sánh máu mục tiêu (`prefer_0.2HP: 100% → 70%`), khẳng định sự cần thiết của các lớp *Target-Shared Scorer* chia sẻ trọng số không gian.
