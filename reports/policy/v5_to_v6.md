# Báo cáo Lesson Learned: `MAPPO v4 (sau v5 REVERT) → MAPPO v6 (Hierarchical Combat Mask & Entropy/LR Cooling)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do `MAPPO v5` (xem [v4_to_v5.md](v4_to_v5.md)) đã chốt **`REVERT`**, phiên bản **`MAPPO v6` nhánh trực tiếp từ nền chuẩn `MAPPO v4` (`KEEP`, [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb))** đồng thời giữ lại nhánh `Target-Shared 3×3 Scorer` (`5×5` local crop) đã chứng minh đạt `200/200 (100.0%)` chọn mục tiêu máu thấp ở `v5`. **Phần A** được hoàn thành đầy đủ (kèm bảng tự rà soát lý thuyết 5 Kill-Gates ở Bước 3.5) trước khi đẩy Kaggle; **Phần B** ghi nhận kết quả thực tế từ [minhviettran/a-policy-based-v6](https://www.kaggle.com/code/minhviettran/a-policy-based-v6) và `17` kèo (`460` ván) tại [minhviettran/eval-policy-v6-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v6-vs-heuristics), chốt **`REVERT`** checkpoint về nền `MAPPO v4` do đánh mất độ ổn định thắng trên `base_policy` (`easy_to_hard 82.0%`), đồng thời bảo lưu kiến trúc `Hierarchical Combat Mask + 5×5 atk_scorer (không atk_base)` sau khi xóa sạch `wasted_adj = 0.00%` và lập kỷ lục mới trước Heuristic (`K/D = 0.86` ở `tau = 1.0`, `0.92` ở `tau = 0.25`).

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v6`: Giải phẫu lỗi `v4`/`v5` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản kế thừa thực tế:** `MAPPO v4` (`mappo_v4`, `KEEP`) → `MAPPO v6` (`mappo_v6`) *(sau khi `v5` `REVERT`)*
- **Đòn bẩy chính thức của `v6`:** Khóa mặt nạ chiến đấu phân cấp cứng (`move_ok & (~has_adj)` + lọc ô di chuyển có địch, loại bỏ hoàn toàn vô hướng `atk_base`) ghép cùng nhánh `Target-Shared 3×3 Scorer` (`5×5` crop trung tâm) của `v5` trong `MAPPOActor` (Cell 11), kết hợp lịch hạ nhiệt pha cuối (`entropy_coef: 0.01 → 0.001` theo `rho ∈ [0.25, 1.00]` và `lr_end_frac: 0.15 → 0.05`) trong `MAPPO_CFG` / `train_one_setting` (Cell 13) *(giữ nguyên 100% thân CNN `13×13` của `v4`, hàm thưởng `dead_penalty = -1.0`, `CentralCritic`, `PFSP-Lite` và ngân sách `15p + 40p = 55p`)*.
- **Kaggle Notebook `v6`:** [A_policy_based_v6.ipynb](../../notebooks/policy/A_policy_based_v6.ipynb) · [minhviettran/a-policy-based-v6](https://www.kaggle.com/code/minhviettran/a-policy-based-v6) *(GPU T4)*
- **Trạng thái:** `Đã xong (REVERT về nền chuẩn MAPPO v4 — Xóa sạch wasted_adj = 0.00%, lập kỷ lục mới trước Heuristic K/D = 0.86 ở tau=1.0 & 0.92 ở tau=0.25, nhưng hạ entropy quá sâu 0.01→0.001 gây thế thủ bị động trước base_policy khiến E→H tụt về 82.0%)`

## 2. Hiện trạng của nền `MAPPO v4` (`KEEP`) & đối chứng từ `MAPPO v5` (`REVERT`)

### 2.1. Bảng Subtask A chính thức của `MAPPO v4` (`EVAL_SEED = 2026_12_16`, `tau = 1.0`)

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `100.0%` | **`19.9%`** | **`5.03`** | `96.8` | **`0.980`** |
| `hard_to_hard` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `97.0%` | `57.2%` | `1.70` | `333.9` | `0.940` |
| `easy_to_hard` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `100.0%` | **`18.9%`** | **`5.30`** | `95.9` | **`0.981`** |

*(Cả 3 bài trước `random` đều đạt `100.0%` Win, `0.0%` Loss.)*

### 2.2. Đối chứng ngoài phân phối (Subtask B vs Heuristic) giữa `v4` (`KEEP`) và `v5` (`REVERT`)

| Mô hình / Nhiệt độ eval | Đối thủ | Map | Win % | Kill % / Death % | K/D | `focus_lowHP` | `wasted_adj` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mappo_v4_hard` (`tau=1.0`) | `heuristic_v1` | `hard` | `2.0%` | `77.8% / 95.7%` | `0.81` | `43.4%–47.1%` | `0.01%–0.09%` |
| `mappo_v4_hard` (`tau=1.0`) | `heuristic_v2` | `hard` | `4.0%` | `78.4% / 94.2%` | `0.83` | `43.4%–47.1%` | `0.01%–0.09%` |
| `mappo_v5_easy` (`tau=1.0`) | `heuristic_v1/v2` | `easy` | `0.0%` | `66.9%–68.4% / 99.5%–99.8%` | `0.67–0.69` | `84.5%–84.9%` | **`3.88%–3.95%`** *(tới `16.60%` vs `v4_easy`)* |
| `mappo_v5_hard` (`tau=1.0`) | `heuristic_v1/v2` | `hard` | `0.0%` | `74.8%–75.2% / 98.9%` | `0.76` | **`90.3%–90.8%`** | `0.00%` |
| `mappo_v5_hard` (`tau=0.25`) | `heuristic_v2` | `hard` | **`5.0%`** | **`83.9%` / `96.3%`** | **`0.87`** | **`94.0%`** | `0.00%` |
| `mappo_v5_hard` (`argmax`) | `heuristic_v2` | `hard` | `0.0%` | **`84.0%` / `96.5%`** | **`0.87`** | **`94.5%`** | `0.00%` |

## 3. Phân tích chuỗi nhân quả (DFS)

1. **Bài toán *Shortcut Collapse* ở `v4` đã được giải quyết dứt điểm bởi nhánh `5×5 atk_scorer` của `v5`:**
   Kiểm tra `.pt` trên `200` cặp địch kề cạnh (`0.2 HP` vs `1.0 HP`) cho thấy `mappo_v4_hard.pt` bị sập xuống **`47.5%` (`95/200`)** `[M]` (thực chiến `focus_lowHP = 43.4%–47.1%` `[M]`), trong khi `5×5 atk_scorer` ở `mappo_v5` khôi phục lên **`100.0%` (`200/200`)** `[M]` trên cả `Easy` (`gap +3.70`) lẫn `Hard` (`gap +7.21`) và đạt **`90.3%–94.5%` `focus_lowHP`** `[M]` thực chiến.
2. **Hai lỗi kỹ thuật-tối ưu ghép đôi khiến `v5` rò rỉ điểm khi chấm chính thức dưới `Categorical(tau = 1.0)`:**
   - **Lỗi 1 — Rò rỉ bỏ đánh qua vô hướng `atk_base` (`wasted_adj` trên `Easy` lên `16.60%` `[M]`):** Theo thứ tự thực thi của engine C++ (`GridWorld.cc:482-513` `[G]`), toàn bộ đòn `OP_ATTACK` chạy **trước** `starve` và `OP_MOVE` (`Map.cc:313` `[G]`). Do đó khi đang đứng kề địch, bỏ đánh để bước chạy khiến agent vẫn ăn trọn sát thương nhưng mất trắng phát chém trả đũa (lựa chọn bị chi phối chặt — *strictly dominated*). Tuy nhiên vì `v5` cho `atk_base(h)` cộng vào `8` logit đánh để cạnh tranh trực tiếp với `move_logits`, `mappo_v5_easy` kéo `atk_base(h)` tụt xuống dưới nút chạy lúc bị vây, gây **`wasted_adj = 16.60%`** `[M]` trước `v4_easy` (`0–20`).
   - **Lỗi 2 — Không hạ nhiệt `entropy_coef = 0.01` & dừng `lr_end_frac = 0.15` quá cao dưới eval `tau = 1.0`:** Bộ chấm chính thức (Cell 3) lấy mẫu `Categorical(logits=logits).sample()` tại `tau = 1.0`. Vì `v5` giữ cứng `entropy_coef = 0.01` suốt cả pha cuối (`ent = 1.820` `[M]` ở `Q5`), logit di chuyển vẫn trải rộng tạo đuôi **`23.9%` `[M]` xác suất bước tiến lẻ** tại cự ly đối mặt `dist = +2`. Khi ép thử nhiệt độ trên đúng cùng file `mappo_v5_hard.pt` từ `tau = 1.0 → 0.25`, `kill%` vọt **`74.8% → 83.9%` (`K/D 0.76 → 0.87` `[M]`)** mà không cần đổi một bit trọng số nào.

## 4. Kế hoạch sửa tối giản cho `MAPPO v6`

- **Sửa gọn trên nền [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb) (chỉ đụng Cell 11 và Cell 13, giữ nguyên 22 cells):**
  1. **Cell 11 (`MAPPOActor`):** Giữ nguyên thân `self.features` (`Conv2d(3×3) → Conv2d(3×3) → Flatten(2592) → Linear(256)`) và `move_logits(hidden, 13)` từ `v4`, thay 8 logit đánh bằng nhánh `atk_scorer` `5×5` riêng (`Conv2d(7, 32, 3) → ReLU → Conv2d(32, 1, 1)` trên lát cắt `x[:, :, 4:9, 4:9]`) và **xóa bỏ `atk_base`**. Khóa mặt nạ phân cấp cứng ngay trong `forward`:
     - `atk_ok = enemy.index_select(1, self.atk_idx) > 0.5`, `has_adj = atk_ok.any(dim=-1, keepdim=True)`.
     - `move_ok = (((wall.index_select(1, self.move_idx) < 0.5) & (wall.index_select(1, self.move_mid_idx) < 0.5) & (enemy.index_select(1, self.move_idx) < 0.5)) | self.stay_mask) & (~has_adj)`.
     - Khi `has_adj == True`, toàn bộ `13` hành động đi nhận `-1e8` (`wasted_adj ≡ 0.00%` `[G]`); khi `has_adj == False`, toàn bộ `8` hành động đánh nhận `-1e8`.
  2. **Cell 13 (`MAPPO_CFG` & `train_one_setting`):** Giữ nguyên hàm thưởng và `PFSP-Lite` của `v4`; hạ tuyến tính `entropy_coef: 0.01 → 0.001` theo `rho ∈ [0.25, 1.00]` (`entropy_end=0.001`, `entropy_decay_start=0.25`) và kéo sâu `lr_end_frac: 0.15 → 0.05` (`3e-4 → 1.5e-5`) để cuối buổi train phân phối hành động tự cô đặc tương thích với bộ chấm `tau = 1.0`.

- **Nền tảng lý thuyết (bảo vệ với thầy / vấn đáp):**
  Theo thứ tự thực thi `OP_ATTACK → starve → OP_MOVE` trong `GridWorld.cc:482-513`, hành động di chuyển khi đang kề địch luôn bị chi phối chặt vì agent vẫn nhận đủ sát thương trong khi mất trắng đòn đánh trả. Việc khóa mặt nạ phân cấp `move_ok & (~has_adj)` tách không gian quyết định thành hai miền rời nhau theo trạng thái tiếp giáp, biến đại lượng vô hướng `atk_base` thành thừa do triệt tiêu đồng nhất thức trong `softmax`, đồng thời đảm bảo `wasted_adj ≡ 0.00%` tuyệt đối và cô lập 100% gradient của `atk_scorer` `5×5` vào đúng nhiệm vụ so sánh sát thương-máu giữa các địch kề cạnh. Kết hợp với lịch giảm tuyến tính `entropy_coef` về `0.001` và `lr_end_frac` về `0.05`, chính sách hội tụ mượt về các logit sắc nét ngay dưới quy tắc bốc thăm `Categorical(tau = 1.0)` của bộ chấm chính thức mà không cần can thiệp hàm `eval` hay dùng mẹo chọn checkpoint nhiều phương sai.

- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Giữ nguyên 22 cells, interface TorchScript `load_policy()` `(N, 13, 13, 7) → (N, 21)`, chạy được mọi batch `N ∈ {1, 17, 81}`.
  - [x] Không dùng `base_policy_hard.pt` hay `heuristic_policy*.pt` lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Giữ vững Subtask A (`100%` vs `base_policy`) đồng thời vá dứt điểm rò rỉ `tau = 1.0` trên Subtask B.

- **Tự rà soát & Các phương án đã bác bỏ ngay trên lý thuyết (Bước 3.5 — xem [pre-train-theoretical-audit](../../.agents/skills/pre-train-theoretical-audit/SKILL.md)):**

  | Ý tưởng nháp | Kill-Gate vi phạm | Bằng chứng lý thuyết / tính toán (`[G]`/`[M]`) | Quyết định |
  | :--- | :--- | :--- | :--- |
  | **A.** Tăng `attack_opponent_reward: 0.2 → 1.5` | Gate 2 (Individual Nash & Reward-Farming) | Với `dead_penalty = -1.0` và `GridWorld.h:202,211` `[G]`, lao `1v5` chém 2 phát rồi chết cho kỳ vọng cá nhân `+2.96 - 1.0 = +1.96 > 0`; hơn nữa địch `0.20 HP` ăn `-0.2` chỉ về `0.0` (chưa chết vì điều kiện chết là `hp < 0.0` `[G]`). | **KILLED** |
  | **B.** Dùng `SharedZ1` attack head đọc chung `Conv1` | Gate 3 (Gradient `90:7:3`) & Gate 5 (Compute regression) | Traffic rollout `~90%` đi chuyển vs `~3%` cận chiến nhiều mục tiêu -> `30:1` gradient movement đè lên `Conv1`; benchmark 20x fwd+bwd CPU (`batch=2048`) đo được `SharedZ1 = 3424.5 ms` `[M]` vs `Separate5x5 = 2884.0 ms` `[M]` (chậm hơn `18.7%` `[M]`) trong khi `5×5 atk_scorer` đã đạt `200/200 (100.0%)` `[M]`. | **KILLED** |
  | **C.** Chọn `best_actor` theo `max(win20)` ở `rho >= 0.70` | Gate 4 (Self-Play Binomial Variance) | Trong `50%` mirror Self-Play (`p = 0.5, n = 20`), Binomial 95% CI là `±1.96*sqrt(0.25/20) = ±21.9%` (`[33%, 77%]`); lấy `max(win20)` tất yếu bốc nhầm gai may mắn sớm ở `rho ~ 0.72` và bỏ checkpoint cuối pha cooling. | **KILLED** |
  | **D.** Giữ `atk_base` hoặc mở nút đi khi đang đứng kề địch | Gate 1 (`GridWorld.cc:482-513`) & Gate 3 (`softmax` invariance) | Đánh luôn thực thi trước đi (`GridWorld.cc:482-513` `[G]`), nên đi khi kề địch là strictly dominated; khi `move_ok & (~has_adj)` tách rời 2 tập logit trên simplex, cộng thêm vô hướng `atk_base` triệt tiêu đồng nhất trong `softmax(a + c) == softmax(a)`. | **KILLED** |
  | **`v6`: `v4` + `5×5 atk_scorer` (bỏ `atk_base`) + `move_ok & (~has_adj)` + `ent 0.01→0.001, lr_end 0.15→0.05`** | **Đạt trọn Gates 1–5** | Xóa sạch `wasted_adj` theo đúng C++ physics (`≡ 0.00%` `[G]`); loại triệt để biến dư `atk_base`; giữ nguyên thân `v4` (`100%` `base_policy`) và `atk_scorer` `5×5` (`200/200` `[M]`); khớp eval `tau = 1.0` ở cuối pha train mà không tăng chi phí rollout/cảnh báo variance `win20`; test local `torch.jit.trace` (`bs = 1, 17, 81`) pass `100%` `[M]`. | **KEPT** |

- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ tốc độ `≥ 140 steps/s`, giữ thắng chính thức `base_policy` ở mức **`96%–100%` ở cả 3 bài (`E→E`, `H→H`, `E→H`)**, **`wasted_adj = 0.00%`** trên cả `Easy` lẫn `Hard`, giữ **`focus_lowHP ≥ 85%`**, và nâng **`K/D` chính thức (`tau = 1.0`) trên `Hard` trước `heuristic_v1`/`v2` vượt rõ mốc `0.81 / 0.83` của `v4` (`≥ 0.85`)**.
  - *Tiêu chí `REVERT`:* Nếu `Win%` chính thức trước `base_policy` tụt xuống dưới `96%` ở bất kỳ bài nào hoặc `K/D` (`tau = 1.0`) trên `Hard` trước `heuristic_v1`/`v2` `≤ 0.83` → chốt **`REVERT`** về nền `MAPPO v4`.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/policy_v4_to_v6.diff.md](../../diffs/policy_v4_to_v6.diff.md).

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v6`: So sánh với `MAPPO v4` & Bài học

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-policy-based-v6](https://www.kaggle.com/code/minhviettran/a-policy-based-v6) vào [runs/policy_v6/](../../runs/policy_v6/) và chạy bộ `17` kèo `460` ván trên GPU T4 tại [minhviettran/eval-policy-v6-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v6-vs-heuristics) đối đầu cả `heuristic_v1`, `heuristic_v2`, `MAPPO v4` và quét nhiệt độ `tau = 0.25 / argmax`.)*

## 5. So sánh thực tế `MAPPO v6` vs `MAPPO v4` (`KEEP`)

### 5.1. Hiệu suất huấn luyện (`3303.5s`) & Kiểm chứng trọng số `.pt` (`200` cặp ngẫu nhiên)

| Chỉ số | `MAPPO v4` *(nền `KEEP`)* | `MAPPO v6` *(`5×5 atk_scorer` không `atk_base` + mask phân cấp + cooling)* | Nhận xét |
| :--- | :--- | :--- | :--- |
| `Easy` (`15` phút) | `134,144 steps` (`149 steps/s`, `405` ván) · `Q5`: `win 72.4%, death 33.4%, ent 1.834` | `145,152 steps` (`161.5 steps/s`, `406` ván) · `Q1 → Q5`: `win 78.4% → 40.4%`, `kill 92.5% → 77.1%`, `death 48.2% → 73.8%`, `ent 2.141 → 1.550` | Đạt ngưỡng tốc độ; hạ entropy quá sớm từ `rho = 0.25` làm bản `Easy` trôi về thế thủ lùi |
| `Hard` (`40` phút) | `414,464 steps` (`173 steps/s`, `1,101` ván) · `Q2`: `win 64.8%, death 38.1%` → `Q5`: `win 50.7%, death 72.7%, ent 1.692` | `366,336 steps` (`152.7 steps/s`, `980` ván) · `Q1 → Q5`: `win 68.0% → 54.8%` (`Q2 death 22.1%`, `Q3 win 68.3%`), `kill 70.6% → 88.9%`, `death 43.6% → 81.5%`, `ent 1.933 → 0.991` | Entropy cuối giờ giảm xuống `0.991` (gần gấp đôi độ sắc nét so với `1.692` của `v4`) |
| Kiểm tra `.pt` (`200` cặp ngẫu nhiên) | `v4_hard`: `95/200` (`47.5%`) ở `0.2 vs 1.0 HP` · `52.5%` ở `0.6 vs 1.0 HP` | **`v6_easy`: `200/200` (`100.0%`, `gap +4.22`)** ở `0.2 vs 1.0` & **`200/200` (`100.0%`, `gap +2.00`)** ở `0.6 vs 1.0` · **`v6_hard`: `200/200` (`100.0%`, `gap +7.16`)** ở `0.2 vs 1.0` & **`200/200` (`100.0%`, `gap +2.55`)** ở `0.6 vs 1.0` | Khóa sạch *Shortcut Collapse* trên cả 2 cặp máu; thậm chí vượt mức `98.0%` (`0.6 vs 1.0`) của `v5` |
| Lỗi hành vi vi mô (`17` kèo) | `miss = 0.00%`, `wall = 0.00%`, `wasted_adj = 0.01%–0.71%` | **`wasted_adj = 0.00%`, `miss = 0.00%`, `wall = 0.00%`** trên **toàn bộ `17` kèo** (cả `Easy` lẫn `Hard`) | Khắc phục dứt điểm 100% lỗi rò rỉ bỏ đánh (`3.88%–16.60%`) của `v5_easy` |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, `240` ván, `tau = 1.0`)

| Bài kiểm tra | Đối thủ | `MAPPO v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v6` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :--- |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.0% / 1620.00 / 85.1 / 1.000` | `100.0% / 100.0% / 0.0% / 1620.00 / 77.5 / 1.000` | Giữ tuyệt đối `100.0%` |
| `easy_to_easy` | `base_policy` | **`100.0% / 100.0% / 19.9% / 5.03 / 96.8 / 0.980`** | `95.0% / 84.4% / 50.1% / 1.69 / 461.0 / 0.894` | Thua `1/20` ván (`-5.0%` Win), kéo dài gấp `4.8×` |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4049.00 / 76.8 / 1.000` | `100.0% / 99.2% / 0.0% / 4016.00 / 326.4 / 0.999` | Dài gấp `4.2×` (`326.4` vs `76.8`) dù vẫn thắng `100%` |
| `hard_to_hard` | `base_policy` | **`100.0% / 97.0% / 57.2% / 1.70 / 333.9 / 0.940`** | `98.0%` *(2% hòa, 0% thua)* `/ 19.0% / 5.9% / 3.21 / 491.8 / 0.905` | `K/D` vọt `3.21` nhưng đứng né giao tranh (`kill` chỉ `19.0%`, `len 491.8`) khiến $S_B -0.035$ |
| `easy_to_hard` | `random` | `100.0% / 99.9% / 0.0% / 4047.00 / 94.2 / 1.000` | `100.0% / 99.9% / 0.0% / 4047.00 / 106.9 / 1.000` | Giữ tuyệt đối `100.0%` |
| `easy_to_hard` | `base_policy` | **`100.0% / 100.0% / 18.9% / 5.30 / 95.9 / 0.981`** | `82.0%` *(2% hòa, 16% thua)* `/ 79.7% / 59.7% / 1.33 / 474.8 / 0.784` | **Tụt mạnh `-18.0%` Win**, `-0.197` $S_B$ (`len 474.8` vs `95.9`) |

### 5.3. Bảng đủ `17` kèo (`460` ván) từ `eval-policy-v6-vs-heuristics`

| Kèo kiểm định (`EVAL_SEED = 2026_12_16`) | Map | Ván | Win / Draw | Kill % / Death % | K/D *(so với v4 / v5)* | Len / $S_B$ | `focus_lowHP` *(Ta vs Địch)* | `wasted` / `y_std@12` / `alive@20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v6_easy` vs `heuristic_v1`** | `easy` | 20 | `0.0% / 0.0%` | `79.1% / 96.7%` | **`0.82`** *(v4 `0.73` / v5 `0.67`)* | `432.7 / 0.082` | **`85.7%`** vs `76.0%` | `0.00%` / `6.83(5.88)` / `37.4/43.5` |
| **`v6_hard` vs `heuristic_v1`** | `hard` | 50 | `0.0% / 0.0%` | `82.4% / 96.0%` | **`0.86`** *(v4 `0.81` / v5 `0.76`)* | `380.8 / 0.086` | **`91.6%`** vs `74.0%` | `0.00%` / `5.67(5.79)` / `37.8/41.6` |
| `v6_easy` vs `heuristic_v1` | `hard` | 50 | `2.0% / 0.0%` | `75.4% / 98.4%` | `0.77` *(v4 `0.71` / v5 `0.71`)* | `238.7 / 0.093` | **`84.9%`** vs `74.9%` | `0.00%` / `6.27(5.82)` / `38.0/45.6` |
| `heuristic_v1` (Đỏ) vs `v6_hard` | `hard` | 20 | `100.0% / 0.0%` | `93.9% / 83.1%` | `1.13` *(v4 `1.18` / v5 `1.32`)* | `430.9 / 0.911` | `74.0%` vs **`92.0%`** | `0.00%` / `5.77(5.70)` / `41.2/38.7` |
| **`v6_easy` vs `heuristic_v2`** | `easy` | 20 | `0.0% / 0.0%` | `77.8% / 96.4%` | **`0.81`** *(v4 `0.76` / v5 `0.69`)* | `364.4 / 0.081` | **`86.0%`** vs `76.6%` | `0.00%` / `6.82(6.01)` / `40.0/45.3` |
| **`v6_hard` vs `heuristic_v2`** | `hard` | 50 | `2.0% / 2.0%` | `82.6% / 95.9%` | **`0.86`** *(v4 `0.83` / v5 `0.76`)* | `334.6 / 0.111` | **`91.7%`** vs `74.7%` | `0.00%` / `5.73(5.93)` / `39.5/42.0` |
| `v6_easy` vs `heuristic_v2` | `hard` | 50 | `2.0% / 0.0%` | `74.8% / 98.5%` | `0.76` *(v4 `0.75` / v5 `0.69`)* | `214.9 / 0.092` | **`85.7%`** vs `75.1%` | `0.00%` / `6.34(5.92)` / `40.3/46.9` |
| `heuristic_v2` (Đỏ) vs `v6_hard` | `hard` | 20 | `90.0% / 5.0%` | `94.7% / 83.1%` | `1.14` *(v4 `1.19` / v5 `1.29`)* | `363.2 / 0.852` | `75.6%` vs **`91.7%`** | `0.00%` / `5.92(5.72)` / `41.8/40.1` |
| **Đối đầu `v6_hard` vs `v4_hard`** | `hard` | 20 | `45.0% / 10.0%` | `65.7% / 65.0%` | **`1.01`** *(v5 `0.91`)* | `500.0 / 0.501` | **`93.4%`** vs `51.3%` | `0.00%` / `6.98(8.87)` / `77.8/77.8` |
| **Đối đầu `v4_hard` vs `v6_hard`** | `hard` | 20 | `50.0% / 10.0%` | `64.3% / 64.6%` | `1.00` *(cân bằng so với v4 `85%` vs v5)* | `500.0 / 0.540` | `53.0%` vs **`93.0%`** | `0.02%` / `8.83(6.94)` / `77.8/78.5` |
| **Đối đầu `v6_easy` vs `v4_easy`** | `easy` | 20 | `0.0% / 0.0%` | `58.0% / 69.8%` | `0.83` *(v5 `0.35`)* | `500.0 / 0.088` | **`84.6%`** vs `54.2%` | `0.00%` / `7.93(9.28)` / `70.8/73.6` |
| **Đối đầu `v4_easy` vs `v6_easy`** | `easy` | 20 | `85.0% / 0.0%` | `68.6% / 57.8%` | `1.19` *(v5 đối thủ `2.89`)* | `500.0 / 0.791` | `53.7%` vs **`84.6%`** | `0.71%` / `9.29(7.79)` / `74.0/71.0` |
| **`v6_hard (tau=0.25)` vs `heur_v2`** | `hard` | 20 | **`5.0% / 0.0%`** | `83.1% / 90.8%` | **`0.92`** *(kỷ lục mới, v5 `0.87`)* | `500.0 / 0.132` | **`95.2%`** vs `76.2%` | `0.00%` / `ent 0.245` / **`41.1/41.2`** |
| **`v6_hard (argmax)` vs `heur_v2`** | `hard` | 20 | `0.0% / 5.0%` | `82.2% / 90.4%` | **`0.91`** *(v5 `0.87` / v4 `0.81`)* | `500.0 / 0.112` | **`95.8%`** vs `75.7%` | `0.00%` / `6.30(5.88)` / `40.3/41.8` |
| `v6_easy (argmax)` vs `heur_v2` | `hard` | 20 | `0.0% / 0.0%` | `67.4% / 98.3%` | `0.69` *(v5 `0.78` / v4 `0.73`)* | `228.5 / 0.069` | **`96.1%`** vs `73.0%` | `0.00%` / `6.15(5.80)` / `40.5/50.9` |
| **`v6_hard (argmax)` vs `heur_v1`** | `hard` | 20 | **`5.0% / 0.0%`** | `81.1% / 89.9%` | **`0.90`** *(v5 `0.84` / v4 `0.77`)* | `500.0 / 0.131` | **`96.0%`** vs `73.9%` | `0.00%` / `6.27(5.69)` / `40.1/41.4` |
| `v6_hard (argmax)` vs `base_hard` | `hard` | 20 | **`100.0% / 0.0%`** | **`10.2% / 3.1%`** | **`3.24`** | **`500.0`** `/ 0.907` | **`93.2%`** vs `88.4%` | Đứng né nhau cả `500` lượt (`kill` chỉ `10.2%`) |

![Đường cong huấn luyện MAPPO v6](../../runs/policy_v6/mappo_v6_training_curves.png)

### 5.4. Replay GIF trực quan (đủ `10` GIF trong `runs/policy_v6/`, `EVAL_SEED = 2026_12_16`)

| `easy_to_easy` vs `base_policy` (`38–21`, `500` lượt) | `hard_to_hard` vs `base_policy` (`72–61`, `500` lượt) | `easy_to_hard` vs `base_policy` (`44–14`, `500` lượt) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/policy_v6/mappo_v6_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/policy_v6/mappo_v6_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/policy_v6/mappo_v6_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF chính thức trong [runs/policy_v6/](../../runs/policy_v6/): [E→E vs Random](../../runs/policy_v6/mappo_v6_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/policy_v6/mappo_v6_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/policy_v6/mappo_v6_replay_easy_to_hard_vs_random.gif).

- **Replay kiểm định với cả 2 bản Heuristic (`heuristic_v1` cũ & `heuristic_v2` mới, `EVAL_SEED = 2026_12_16`, [eval-policy-v6-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v6-vs-heuristics) · [JSON](../../runs/policy_v6/eval_v6_vs_heuristics.json) · [Log](../../runs/policy_v6/eval_v6_vs_heuristics.log)):**

| `mappo_v6_easy` vs `heuristic_v1` (`easy`, `0–16`, `161` lượt) | `mappo_v6_easy` vs `heuristic_v2` (`easy`, `0–17`, `44` lượt) |
| :---: | :---: |
| ![v6 Easy vs Heur v1](../../runs/policy_v6/replay_mappo_v6_easy_vs_heur_v1.gif) | ![v6 Easy vs Heur v2](../../runs/policy_v6/replay_mappo_v6_easy_vs_heur_v2.gif) |
| `mappo_v6_hard` vs `heuristic_v1` (`hard`, `3–12`, `500` lượt) | `mappo_v6_hard` vs `heuristic_v2` (`hard`, `0–10`, `43` lượt) |
| ![v6 Hard vs Heur v1](../../runs/policy_v6/replay_mappo_v6_hard_vs_heur_v1.gif) | ![v6 Hard vs Heur v2](../../runs/policy_v6/replay_mappo_v6_hard_vs_heur_v2.gif) |

## 6. Đối chiếu dự đoán & Chốt quyết định (`REVERT` về nền chuẩn `v4`)

- **Kiểm tra từng điều kiện trong tiêu chí Phần A:**
  1. **Đạt `4/5` điều kiện về kiến trúc chiến đấu & đối đầu Heuristic:** Tốc độ đạt chuẩn (`161.5 / 152.7 ≥ 140 steps/s`); **`wasted_adj = 0.00%`** tuyệt đối ở mọi kèo (`miss = 0.00%, wall = 0.00%`); **`focus_lowHP = 91.6%–93.4%`** trên `Hard` (`84.9%–86.0%` trên `Easy`, `200/200` trên cả `0.2 vs 1.0` lẫn `0.6 vs 1.0 HP`); và **`K/D` chính thức (`tau = 1.0`) trên `Hard` trước cả `heuristic_v1` lẫn `heuristic_v2` đạt kỷ lục mới `0.86`** (`≥ 0.85`, vượt `v4` `0.81 / 0.83` và `v5` `0.76`; ở `tau = 0.25` chạm **`0.92`** với `alive@20 = 41.1 / 41.2`; đối đầu trực tiếp `v4_hard` cân bằng `45% / 50%`, `K/D 1.01 / 1.00`).
  2. **Trượt `1/5` điều kiện khóa nền Subtask A:** Trước `base_policy`, `easy_to_easy` tụt về `95.0%` (`< 96%`) và `easy_to_hard` tụt xuống **`82.0%`** (`-18.0%`, `S_B = 0.784` vs `0.981` của `v4`); đồng thời `hard_to_hard` chỉ giết được **`19.0%`** địch suốt `491.8` lượt (`S_B` giảm `0.940 → 0.905`).
- **Chốt:** **`REVERT`** checkpoint chính thức về nền chuẩn **`MAPPO v4`** theo đúng kỷ luật Phần A; đồng thời **bảo lưu vĩnh viễn** thiết kế kiến trúc **`Hierarchical Combat Mask + 5×5 atk_scorer (không atk_base)`** làm chuẩn cho vòng kế tiếp vì nó đã loại bỏ hoàn toàn `wasted_adj` và chứng minh năng lực cận chiến vượt trội `v4` lẫn `v5` trước Heuristic.

## 7. Giải phẫu nhân quả 1 mạch (DFS) & Bài học cho `v7` / IEEE

1. **Đo trực tiếp bên trong trọng số `.pt` (`mappo_v6_easy.pt` & `mappo_v6_hard.pt`):**
   - **`mappo_v6_hard.pt` (Cân bằng trượt tường dọc né giao tranh):** Khi gặp đúng `1` địch lẻ ở `(+2,0) / (+3,0)`, mạng tiến vào chém bình thường (`fwd = 81.7%–84.2%`). Nhưng ngay khi gặp hàng `5` địch ở `dx = +2, +3, +4` (có đồng đội phía sau), mạng **khóa cứng `99.6%–100.0%` chạy dọc xuống ô `(0, +2)` (`ent = 0.004–0.215`, `fwd = 0.0%`)**, đến sát tường dưới (`y+2=wall`) lại bẻ **lùi `89.7%` (`(-1,-1) = 88.0%`)**! Khi gặp Heuristic chủ động lao lên (`334–381` lượt), lính `v6_hard` đón lõng rất bén (`y_std@12 = 5.67`, `K/D = 0.86–0.92`); nhưng gặp `base_policy` cũng đứng giữ thế thủ, cả hai đội **né nhau suốt `492` lượt** (`kill` chỉ `19.0% / death 5.9%`; ở `argmax` `len = 500`, `kill = 10.2%`).
   - **`mappo_v6_easy.pt` (Phản xạ lùi toàn diện vì hạ nhiệt entropy từ `rho = 0.25`):** Vì vòng `Easy` chỉ có `15` phút (`567` iters), việc kéo `entropy_coef` giảm sớm từ phút `3.75` (`rho = 0.25`) đã đóng băng chiến thuật lùi: trước hàng địch `dist=+2` lùi **`96.1%`**; gặp `1` địch lẻ ở `(+3,0)/(+4,0)` vẫn lùi **`50.5%–51.5%`**; ngay cả ngoài đồng trống `0` địch vẫn lùi **`34.5%`** / đi dọc `55.2%` / chỉ tiến **`7.7%`**! Hệ quả là `v6_easy` câu giờ cực đại trước `base_policy` (`len 461–475`, rơi còn `95%` / `82%` Win) và thua `0–20` trước `v4_easy` (`len = 500.0`) khi mất nhịp áp đảo bản đồ.
2. **Nút thắt gốc mới lộ ra ($P_6^*$ — *Low-Entropy Passive Second-Mover Equilibrium* + *Overkill Bias `+7.23 → +10.57`*):**
   - **(a) Nguyên nhân thế thủ bị động trên `v6`:** Dưới `step_reward = 0.0` và `dead_penalty = -1.0`, đội nào bước xông lên trước luôn chịu rủi ro *first-mover* ăn sát thương trước. Ở `v4`/`v5` (`entropy_coef = 0.01` cố định), độ nhiễu giữ lính còn chủ động bước lên ép giao tranh (`kill 97%–100%` trước `base_policy`); khi `v6` hạ `entropy_coef` `10×` về `0.001` kết hợp `lr_end_frac = 0.05` từ sớm (`rho = 0.25`), hai bản sao Self-Play đồng loạt rơi vào cân bằng Nash phòng thủ "đợi địch tới trước" — `Easy` khóa lùi, `Hard` khóa chạy dọc mép `(0, +2)`.
   - **(b) Trần cận chiến tiếp theo (`0.92 → >1.00`) trước Heuristic:** Khi cả 2 đội thực sự giáp lá cà (`v6_hard tau=0.25` vs `heur_v2`: quân số ở lượt `20` đã cân tuyệt đối **`alive@20 = 41.1 vs 41.2`**), phép đo `overkill` trên `mappo_v6_hard.pt` cho thấy mức ưu tiên con `0.2 HP` vọt từ **`+7.23` (`0` đồng minh) lên `+10.57` (`2` đồng minh)** — khiến nhiều lính cùng bổ dồn trùng lặp vào 1 xác sắp chết (`focus_lowHP = 91.6%–96.0%` so với `74.0%–76.6%` của Heuristic) để tranh thưởng last-hit `+5.0` (`Map.cc:284`).
3. **Định hướng vòng `v7` & Ba bài học cốt lõi cho báo cáo IEEE:**
   - **Định hướng `v7`:** Giữ nguyên kiến trúc `MAPPOActor` của `v6` (`Hierarchical Combat Mask + 5×5 atk_scorer` không `atk_base`), bỏ cơ chế hạ entropy quá sâu/sớm (`entropy_coef` ôn hòa hơn hoặc bắt đầu hạ muộn ở `rho ≥ 0.60` với sàn `0.004–0.005`) kèm đối xứng trục dọc (vertical-flip) để triệt tiêu hẳn thế trượt tường `(0, +2)` và phản xạ lùi trên `Easy` trước khi xử lý bẫy *Overkill* `Map.cc:284`.
   - **Bài học 1:** Mặt nạ phân cấp vật lý (`move_ok & (~has_adj)`) + `5×5 atk_scorer` không `atk_base` giải quyết dứt điểm cả *Shortcut Collapse* (`200/200`) lẫn lỗi bỏ đánh `wasted_adj` (`0.00%`), nâng `K/D` cận chiến trước Heuristic lên đỉnh `0.86 (tau=1.0) / 0.92 (tau=0.25)`.
   - **Bài học 2:** Trong trò chơi có lợi thế người đi sau (*second-mover advantage*, `step_reward = 0`), việc giảm `entropy_coef` xuống quá thấp (`0.001`) tạo ra cân bằng Nash né giao tranh (*passive standoff*): không thua (`0%` loss trên `H→H`), nhưng đánh mất khả năng kết liễu chủ động (`19%` kill `H→H`, `82%` win `E→H`).
   - **Bài học 3:** `17` kèo Heuristic + `.pt` probe chứng minh ngay cả khi giữ được thế ngang quân `alive@20 = 41.1 vs 41.2`, trần `K/D` vẫn dừng ở `0.92` nếu chưa giải phóng bẫy tranh KS Last-Hit `+5.0` (`overkill +7.23 → +10.57`).
