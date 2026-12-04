# Báo cáo Lesson Learned: `MAPPO v4 (sau v5 REVERT) → MAPPO v6 (Hierarchical Combat Mask & Entropy/LR Cooling)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do `MAPPO v5` (xem [v4_to_v5.md](v4_to_v5.md)) đã chốt **`REVERT`**, phiên bản **`MAPPO v6` nhánh trực tiếp từ nền chuẩn `MAPPO v4` (`KEEP`, [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb))** đồng thời giữ lại nhánh `Target-Shared 3×3 Scorer` (`5×5` local crop) đã chứng minh đạt `200/200 (100.0%)` chọn mục tiêu máu thấp ở `v5`. **Phần A** được hoàn thành đầy đủ (kèm bảng tự rà soát lý thuyết 5 Kill-Gates ở Bước 3.5) trước khi đẩy Kaggle; **Phần B** để trống chờ kết quả thực tế từ `a-policy-based-v6`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v6`: Giải phẫu lỗi `v4`/`v5` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản kế thừa thực tế:** `MAPPO v4` (`mappo_v4`, `KEEP`) → `MAPPO v6` (`mappo_v6`) *(sau khi `v5` `REVERT`)*
- **Đòn bẩy chính thức của `v6`:** Khóa mặt nạ chiến đấu phân cấp cứng (`move_ok & (~has_adj)` + lọc ô di chuyển có địch, loại bỏ hoàn toàn vô hướng `atk_base`) ghép cùng nhánh `Target-Shared 3×3 Scorer` (`5×5` crop trung tâm) của `v5` trong `MAPPOActor` (Cell 11), kết hợp lịch hạ nhiệt pha cuối (`entropy_coef: 0.01 → 0.001` theo `rho ∈ [0.25, 1.00]` và `lr_end_frac: 0.15 → 0.05`) trong `MAPPO_CFG` / `train_one_setting` (Cell 13) *(giữ nguyên 100% thân CNN `13×13` của `v4`, hàm thưởng `dead_penalty = -1.0`, `CentralCritic`, `PFSP-Lite` và ngân sách `15p + 40p = 55p`)*.
- **Kaggle Notebook `v6`:** [A_policy_based_v6.ipynb](../../notebooks/policy/A_policy_based_v6.ipynb) · [minhviettran/a-policy-based-v6](https://www.kaggle.com/code/minhviettran/a-policy-based-v6) *(GPU T4)*
- **Trạng thái:** `Running` *(sau khi chạy xong đổi thành `KEEP` hoặc `REVERT`)*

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

*(Chỉ điền phần này sau khi Kaggle `minhviettran/a-policy-based-v6` chạy xong và đã trích xuất kết quả nhẹ vào `runs/policy_v6/`.)*

## 5. So sánh thực tế `MAPPO v6` vs `MAPPO v4` (`KEEP`)

| Bài kiểm tra | Đối thủ | `MAPPO v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v6` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | `100.0% / 100.0% / 19.9% / 5.03 / 96.8 / 0.980` | | |
| `hard_to_hard` | `base_policy` | `100.0% / 97.0% / 57.2% / 1.70 / 333.9 / 0.940` | | |
| `easy_to_hard` | `base_policy` | `100.0% / 100.0% / 18.9% / 5.30 / 95.9 / 0.981` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(chờ kết quả Kaggle)*
- **Chốt:** *(chờ kết quả Kaggle)*

## 7. Vấn đề mới lộ ra ở `MAPPO v6` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_6^*$):** *(chờ kết quả Kaggle)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(chờ kết quả Kaggle)*
