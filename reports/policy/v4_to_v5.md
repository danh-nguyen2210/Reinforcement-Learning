# Báo cáo Lesson Learned: `MAPPO v4 → MAPPO v5 (Target-Shared Attack Scorer)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi bấm chạy `MAPPO v5` trên Kaggle; **Phần B** ghi nhận kết quả thực tế từ `a-policy-based-v5` và `17` kèo kiểm định `eval-policy-v5-vs-heuristics` (đấu `heuristic_v1`, `heuristic_v2`, đối đầu trực tiếp `MAPPO v4` và quét nhiệt độ `tau = 0.25 / argmax`), chốt **`REVERT`** checkpoint về nền `MAPPO v4` theo đúng tiêu chí định lượng, đồng thời bảo lưu cơ chế `Target-Shared 3×3 Scorer` sau khi đã khôi phục dứt điểm `focus_lowHP` (`45.8% → 90.8%–94.5%`) và nâng trần `argmax K/D` lên `0.87`.
> **Nguyên tắc bảo toàn nền thắng:** `MAPPO v4` đã đạt `100.0% / 100.0% / 100.0%` trước `base_policy`. Do đó `MAPPO v5` nhánh trực tiếp từ [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb), **giữ bất biến 100%** hàm thưởng (`dead_penalty = -1.0`), `Invalid-Action Masking`, `Self-Play PFSP-Lite`, `CentralCritic` và mọi siêu tham số PPO — chỉ phẫu thuật đúng 8 đầu ra tấn công bị *Shortcut Collapse*.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v5`: Phân tích lỗi `MAPPO v4` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v4` (`mappo_v4`, `KEEP`) → `MAPPO v5` (`mappo_v5`)
- **1 Đòn bẩy duy nhất ở `v5`:** **Trục (C) Kiến trúc đầu ra Actor** — thay `8` cột tấn công rời rạc của `Linear(256, 21)` bằng `move_logits = Linear(256, 13)` (giữ nguyên phần di chuyển) + **`atk_base(Linear(256, 1)) + Target-Shared 3×3 Scorer` (`Conv2d(7, 32, 3) → ReLU → Conv2d(32, 1, 1)`) trượt trên lát cắt trung tâm `obs[:, 4:9, 4:9, :]`** *(giữ nguyên thân `Conv2d(3×3) → Flatten(2592) → Linear(256)`, `Invalid-Action Masking`, `dead_penalty = -1.0`, Self-Play PFSP-Lite và hyperparams của `v4`)*.
- **Kaggle Notebook `v5`:** [A_policy_based_v5.ipynb](../../notebooks/policy/A_policy_based_v5.ipynb) · [minhviettran/a-policy-based-v5](https://www.kaggle.com/code/minhviettran/a-policy-based-v5) *(GPU T4)*
- **Trạng thái:** `Đã xong (REVERT về nền chuẩn MAPPO v4 — Đã chứng minh khôi phục focus_lowHP 45.8% → 90.8%–94.5% & nâng trần argmax K/D lên 0.87, nhưng ở tau=1.0 bị rò rỉ bỏ đánh trên Easy & trôi pha cuối Q5)`

## 2. Hiện trạng của `MAPPO v4` *(từ độ đo chính thức + kiểm định ngoài phân phối)*

### 2.1. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván)

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `1620.00` | `85.1` | `1.000` |
| `easy_to_easy` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `100.0%` | **`19.9%`** | **`5.03`** | `96.8` | **`0.980`** |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `4049.00` | `76.8` | `1.000` |
| `hard_to_hard` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `97.0%` | `57.2%` | `1.70` | `333.9` | `0.940` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.9%` | `0.0%` | `4047.00` | `94.2` | `1.000` |
| `easy_to_hard` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `100.0%` | **`18.9%`** | **`5.30`** | `95.9` | **`0.981`** |

### 2.2. Kiểm định ngoài phân phối (Eval-Only) với cả hai bản Heuristic (`heuristic_v1` cũ & `heuristic_v2` mới)

| Kèo đấu (`Red` vs `Blue`) | Map | Ván | Win % | Draw % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mappo_v4_easy` vs `heuristic_v1` | `easy` | 20 | `0.0%` | `0.0%` | `67.5%` | `92.7%` | `0.73` | `500.0` | `0.075` |
| `mappo_v4_hard` vs `heuristic_v1` | `hard` | 50 | **`2.0%`** | `2.0%` | `77.8%` | `95.7%` | **`0.81`** | `355.5` | `0.106` |
| `mappo_v4_easy` vs `heuristic_v1` | `hard` | 50 | `0.0%` | `0.0%` | `65.1%` | `91.7%` | `0.71` | `500.0` | `0.073` |
| `mappo_v4_easy` vs `heuristic_v2` | `easy` | 20 | `0.0%` | `0.0%` | `69.6%` | `91.9%` | `0.76` | `500.0` | `0.078` |
| `mappo_v4_hard` vs `heuristic_v2` | `hard` | 50 | **`4.0%`** | `4.0%` | `78.4%` | `94.2%` | **`0.83`** | `406.6` | `0.132` |
| `mappo_v4_easy` vs `heuristic_v2` | `hard` | 50 | `0.0%` | `0.0%` | `68.4%` | `91.0%` | `0.75` | `500.0` | `0.077` |

- **Ghi chú đường cong & vi mô ([mappo_v4_training_curves.png](../../runs/policy_v4/mappo_v4_training_curves.png), `runs/policy_v4/`):**
  - `Easy` (`15p`): `134,144 steps` (`149 steps/s`, `405` ván), `death%` cuối pha giữ mức thấp `33.4%`. `Hard` (`40p`): `414,464 steps` (`173 steps/s`, `1,101` ván), `death%` xuống đáy `38.1%` quanh `Q2` rồi trôi lên `72.7%` ở `Q5`.
  - Ở tầng hành động vi mô, `v4` đã xóa sạch lỗi kỹ thuật: **`miss_rate = 0.00%`**, **`wall_bump = 0.00%`**, **`wasted_adj = 0.01%–0.09%`**.

## 3. Phân tích lỗi của `MAPPO v4` *(Hợp nhánh triệu chứng → Kiểm chứng phân tách → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  1. Trước `base_policy`, `v4` thắng tuyệt đối **`100% / 100% / 100%`**, nhưng khi đọ khối với `heuristic_v1`/`v2` (có `focus_lowHP = 71.8%–76.5%` và `ent ≈ 0.015`), `v4` chỉ đạt `K/D = 0.81–0.83` (`2%–4%` thắng) dù đến `t = 20` quân số trung lộ còn ngang ngửa (`37` vs `39` ở `v4_hard` vs `heur_v1`).
  2. Trên ảnh GIF và phép kiểm chứng `probe_v4` (`280` ván, xem bảng chi tiết ở [v3_to_v4.md §7.2](v3_to_v4.md)), chỉ số **`focus_lowHP`** (tỷ lệ chém đúng địch có `other_hp` thấp nhất khi đứng sát `≥ 2` địch khác máu, đo trên `> 5,000` lượt cận chiến mỗi cấu hình) của `MAPPO v4` chỉ đạt **`43.4%–47.1%`** ngay cả khi ép tất định `argmax` (kém cả `base_policy` `57.7%–65.5%` và thua xa Heuristic `71.8%–76.5%`).

- **Kiểm tra trực tiếp trọng số `.pt` đã huấn luyện (`200` cặp địch kề cạnh ngẫu nhiên `0.2 HP` vs `1.0 HP`):**

| Mô hình (cùng thân `Conv2d(3×3)`) | Cách xử lý ô trống lúc train | Tỷ lệ chọn `0.2 HP` (`200` cặp) | Logit đánh thô mẫu `(ô 2 = 0.2 HP, ô 7 = 1.0 HP)` |
| :--- | :--- | :---: | :--- |
| **`mappo_v2_hard.pt`** | Không Mask (phạt `-0.02`) | **`84.0%` (`168/200`)** | `[-2.14, 8.37, +22.53, -1.47, 11.82, 0.23, -12.99, +11.17]` *(phân biệt rõ `+22.53` vs `+11.17`)* |
| **`mappo_v4_hard.pt`** | Hard Mask `-1e8` | **`50.5%` (`101/200`)** | `[+24.04, +21.30, +25.01, +41.15, +34.66, +29.80, +45.08, +28.73]` *(bật dương loạn cả 8 ô)* |

- **Chuỗi suy luận nhân quả 1 mạch (DFS khẳng định nút thắt gốc $P_4^*$):**
  1. **Số đo bất thường của `v4`:** Thân mạng `v2` và `v4` hoàn toàn giống hệt nhau (`Conv2d(7,32,3) → Conv2d(32,32,3) → Flatten(2592) → Linear(256)`), nhưng chỉ sau khi bật Hard Mask ở `v4`, khả năng chọn địch `0.2 HP` rơi từ **`84.0% → 50.5%`** và 8 logit tấn công thô đều vọt lên `+21..+45` kể cả trên 6 ô trống.
  2. **$\rightarrow$ Hành vi thực tế khi cận chiến (`t = 12 → 30`):** Khi áp mặt khối địch, mỗi lính tiền tuyến thường kề `2–3` địch khác máu. Thay vì dồn đòn kết liễu con `0.2 HP` như `v2` hay Heuristic, `v4` lại bắn theo độ lệch tĩnh sẵn giữa `8` hướng (`cột 6 = +45.08` đè `cột 2 = +25.01`), để lại nhiều địch sắp chết sống sót bắn trả ở lượt `t+1` (mất lợi thế hủy đòn đánh trả trong `GridWorld.cc:485`) và tích lũy thành thua quân số.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_4^*$ — *Hard-Mask Shortcut Collapse* trên 8 cột tấn công rời rạc):**
     Ở `v2`, chính hình phạt `-0.02` khi chém vào ô trống ép mỗi cột `13 + k` của `Linear(256, 8)` phải giữ dây liên kết không gian tới đúng ô `(6 + dy_k, 6 + dx_k)`. Sang `v4`, `masked_fill(~valid, -1e8)` đặt gradient trên mọi ô trống bằng **`0` tuyệt đối**. Vì ~`70%` số lượt cận chiến chỉ có đúng **`1`** địch đứng cạnh, `Linear(256, 8)` học một **đường tắt lười biếng**: hễ quanh agent có giao tranh thì đẩy đồng loạt cả 8 logit đánh lên `+25..+45` (để thắng nhóm 13 logit đi), giao toàn bộ việc lọc hướng cho mặt nạ `valid`. Hậu quả là 8 cột đánh mất neo định vị tọa độ và trôi lệch bất đối xứng giữa các hướng.
  4. **Kiểm tra loại trừ (đảm bảo không tụt baseline `v4`):**
     - *Loại trừ việc hạ nhiệt độ $\tau$ hay giảm `entropy_coef` trên kiến trúc `v4`:* `probe_v4` chứng minh ngay cả `argmax` vẫn chỉ đạt `44.6%–47.1%` `focus_lowHP` (`K/D 0.77–0.81`).
     - *Loại trừ việc bỏ `Flatten(2592)` trên phần di chuyển:* Test nội suy cho thấy thân CNN `v4` biết lùi giữ khoảng cách `100%` trước tường địch ở `dx = +3` (mức `(-2,0)=48.5%, (-1,0)=18.3%`), và `Flatten(2592)` giữ tầm nhìn đủ rộng `13×13` để đạt `100% / 100% / 100%` trước `base_policy`.

## 4. Kế hoạch sửa tối giản cho `MAPPO v5`

- **1 thay đổi duy nhất đánh thẳng vào $P_4^*$ (trên nền [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb), giữ `dead_penalty = -1.0`, Masking & PFSP-Lite):**
  - Trong `MAPPOActor` (Cell 11), **giữ nguyên 100%** thân `self.features` (`Conv2d(3×3) → Conv2d(3×3) → Flatten(2592) → Linear(256)`) và tách đầu ra làm 2 nhánh trước bước `masked_fill(~valid, -1e8)`:
    1. **Di chuyển (`0..12`):** Giữ nguyên `move_logits = Linear(256, 13)(h)`.
    2. **Tấn công (`13..20`) — `Target-Shared Attack Scorer`:** Dùng **`atk_base = Linear(256, 1)(h)`** (1 giá trị chung cho mọi hướng đánh) cộng với **`a_scores = atk_scorer(x[:, :, 4:9, 4:9])`** với `atk_scorer = Conv2d(7, 32, 3) → ReLU → Conv2d(32, 1, 1)` trượt trên lát cắt trung tâm `5×5×7` rồi trích đúng `8` ô `ATTACK_OFFSETS` (`atk_local_idx`).
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):**
  Phép phân tích trọng số `.pt` chứng minh Hard Mask gây ra hiện tượng *Shortcut Collapse*: 8 cột tấn công rời rạc lợi dụng việc mặt nạ đã che hộ 7 ô trống nên đẩy bias chung lên cao và đánh mất định vị từng ô (`84.0% → 50.5%` chọn địch máu thấp). Khi tách thành tổng `atk_base(h) + atk_scorer(lân cận 3×3 của địch k)`, đại lượng `atk_base(h)` chỉ quyết định việc *đánh vs đi*, còn khi đứng sát `≥ 2` địch kề cạnh thì `atk_base(h)` hoàn toàn triệt tiêu bên trong hàm `softmax`. Điều đó cưỡng bức 100% gradient cận chiến đa mục tiêu cập nhật vào cùng một bộ lọc `3×3` bất biến theo hướng (`chỉ ~2,081 tham số`), đọc trực tiếp `other_hp`, `zone` của địch $k$ ở tâm và số đồng đội vây quanh địch $k$ ở viền, giúp khôi phục khả năng dồn sát thương mà vẫn giữ nguyên `0.00%` đánh trượt và năng lực di chuyển `100%` thắng `base_policy` của `v4`.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (Kiến trúc đầu ra tấn công trong `MAPPOActor`, giữ nguyên 22 cells và contract TorchScript `load_policy()` `(N, 13, 13, 7) → (N, 21)`, batch size bất kỳ nhờ `.flatten(1)`).
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay `heuristic_policy*.pt` lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Bảo toàn toàn bộ phần điều hướng `13×13` của `v4` để giữ kỷ lục Subtask A (`100%` vs `base_policy`) đồng thời bứt phá dồn sát thương cho Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ tốc độ `≥ 140 steps/s`, giữ thắng `base_policy` ở mức **`96%–100%` ở cả 3 bài** (không tụt baseline), đồng thời **tăng tỷ lệ chọn địch máu thấp `focus_lowHP` từ `~46%` của `v4` lên `≥ 70%`** và nâng **`K/D` trên `Hard` trước `heuristic_v1`/`v2` vượt rõ mức `0.81 / 0.83` của `v4`**.
  - *Tiêu chí `REVERT`:* Nếu `Win%` trước `base_policy` tụt xuống dưới `94%` hoặc `K/D` trước `heuristic_v1`/`v2` không vượt qua `0.83` → chốt `REVERT` giữ `v4` làm nền.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/policy_v4_to_v5.diff.md](../../diffs/policy_v4_to_v5.diff.md).

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v5`: So sánh với `MAPPO v4` & Bài học

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-policy-based-v5](https://www.kaggle.com/code/minhviettran/a-policy-based-v5) vào [runs/policy_v5/](../../runs/policy_v5/) và chạy bộ `17` kèo `460` ván trên GPU T4 tại [minhviettran/eval-policy-v5-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v5-vs-heuristics) đối đầu cả `heuristic_v1` (cũ), `heuristic_v2` (mới), `MAPPO v4` và quét nhiệt độ `tau = 0.25 / argmax`.)*

## 5. So sánh thực tế `MAPPO v5` vs `MAPPO v4`

### 5.1. Hiệu suất huấn luyện (~55 phút: `3303.6s`) & Kiểm chứng trọng số `.pt` (`200` cặp ngẫu nhiên)

| Chỉ số | `MAPPO v4` *(8 cột đánh rời rạc)* | `MAPPO v5` *(`atk_base + Target-Shared 3×3 Scorer`)* | Nhận xét |
| :--- | :--- | :--- | :--- |
| `Easy` (`15` phút) | `134,144 steps` (`149 steps/s`, `405` ván) · `Q5`: `win 72.4%, death 33.4%, ent 1.834` | `141,312 steps` (`157 steps/s`, `543` ván) · Đạt đỉnh `Q4` (`win 71.1%, kill 85.0%, death 54.3%`) rồi sụp ở `2.5` phút cuối `Q5` (`win 39.7%, death 77.4%, ent 1.596`) | Rơi đúng nhịp sụp Self-Play ở `Q5` tại giây xuất model |
| `Hard` (`40` phút) | `414,464 steps` (`173 steps/s`, `1,101` ván) · `Q2`: `win 64.8%, death 38.1%` $\to$ `Q5`: `win 50.7%, death 72.7%, ent 1.692` | `353,536 steps` (`147 steps/s`, `917` ván) · Đạt đỉnh `Q2` (`win 68.6%, death 19.9%`) rồi trôi lên `Q4–Q5` (`win 47.9% → 44.4%, death 72.4% → 73.0%, ent 1.820`) | Lặp lại cùng quy luật trôi phong độ `Q2 → Q5` khi xuất mù quáng ở phút 40 |
| Kiểm tra `.pt` (`200` cặp `0.2 HP vs 1.0 HP`) | `v2_hard`: `177/200` (`88.5%`) · `v4_hard`: **`95/200` (`47.5%`)** | **`v5_easy`: `200/200` (`100.0%`, gap `+3.70`)** · **`v5_hard`: `200/200` (`100.0%`, gap `+7.21`)** | Triệt tiêu hoàn toàn *Shortcut Collapse*; cặp sát `0.6 vs 1.0 HP` vẫn đạt **`196/200` (`98.0%`, `gap +2.65`)** so với `52.5%` của `v4` |
| Lỗi kỹ thuật khi đánh vs Heuristic | `miss = 0.00%`, `wall = 0.00%`, `wasted_adj = 0.01%–0.09%` | `v5_hard`: **`miss 0%`, `wall 0%`, `wasted_adj = 0.00%`** · `v5_easy`: `wasted_adj = 3.51%–3.95%` *(tới `16.60%` vs `v4_easy`)* | `v5_easy` học rò rỉ ưu tiên bước trốn trước `move_logits` qua vô hướng `atk_base` |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván)

| Bài kiểm tra | Đối thủ | `MAPPO v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v5` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :--- |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.0% / 1620.00 / 85.1 / 1.000` | `100.0% / 100.0% / 0.0% / 1620.00 / 50.2 / 1.000` | Giữ tuyệt đối `100%`, nhanh hơn (`50.2` vs `85.1`) |
| `easy_to_easy` | `base_policy` | **`100.0% / 100.0% / 19.9% / 5.03 / 96.8 / 0.980`** | `100.0% / 100.0% / 44.8% / 2.23 / 123.4 / 0.955` | Giữ `100%` Win nhưng `death +24.9%`, `K/D -2.80` do sụp `Q5` & `wasted_adj` |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4049.00 / 76.8 / 1.000` | `100.0% / 100.0% / 0.0% / 4050.00 / 80.7 / 1.000` | Giữ tuyệt đối `100%` |
| `hard_to_hard` | `base_policy` | `100.0% / 97.0% / 57.2% / 1.70 / 333.9 / 0.940` | **`100.0% / 100.0% / 51.8% / 1.93 / 105.5 / 0.948`** | **Cải thiện rõ: `kill +3.0%`, `death -5.4%`, `K/D +0.23`, nhanh gấp `3.2×`** |
| `easy_to_hard` | `random` | `100.0% / 99.9% / 0.0% / 4047.00 / 94.2 / 1.000` | `100.0% / 100.0% / 0.0% / 4050.00 / 50.8 / 1.000` | Giữ tuyệt đối `100%`, nhanh gấp `1.8×` |
| `easy_to_hard` | `base_policy` | **`100.0% / 100.0% / 18.9% / 5.30 / 95.9 / 0.981`** | `100.0% / 99.7% / 40.5% / 2.46 / 157.5 / 0.959` | Giữ `100%` Win nhưng `K/D` thấp hơn `v4_easy` |

### 5.3. Kiểm định `17` kèo (`460` ván) với `heuristic_v1` (cũ), `heuristic_v2` (mới), `MAPPO v4` & Chẩn đoán Nhiệt độ

| Kèo kiểm định (`EVAL_SEED = 2026_12_16`) | Map | Ván | Win / Draw | Kill % / Death % | K/D | Len / $S_B$ | `focus_lowHP` *(Ta vs Địch)* | `wasted_adj` / `y_std@12` / `alive@20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v5_easy` vs `heuristic_v1`** | `easy` | 20 | `0.0% / 0.0%` | `66.9% / 99.8%` | `0.67` *(v4 `0.73`)* | `84.8 / 0.067` | **`84.9%`** vs `74.0%` | `wasted 3.95%` / `7.83(5.97)` / `33.1 vs 45.0` |
| **`v5_hard` vs `heuristic_v1`** | `hard` | 50 | `0.0% / 0.0%` | `75.2% / 98.9%` | `0.76` *(v4 `0.81`)* | `219.9 / 0.076` | **`90.8%`** vs `74.9%` | `wasted 0.00%` / `7.78(5.96)` / `35.5 vs 43.6` |
| `v5_easy` vs `heuristic_v1` | `hard` | 50 | `0.0% / 0.0%` | `70.0% / 98.2%` | `0.71` *(v4 `0.71`)* | `296.9 / 0.072` | **`84.2%`** vs `74.2%` | `wasted 3.12%` / `7.72(5.93)` / `33.2 vs 44.4` |
| `heuristic_v1` (Đỏ) vs `v5_hard` | `hard` | 20 | `100.0% / 0.0%` | `99.3% / 75.1%` | `1.32` *(v4 đối thủ `1.18`)* | `201.1 / 0.924` | `75.4%` vs **`89.8%`** | `v5_hard` `K/D ≈ 0.76` |
| **`v5_easy` vs `heuristic_v2`** | `easy` | 20 | `0.0% / 0.0%` | `68.4% / 99.5%` | `0.69` *(v4 `0.76`)* | `178.4 / 0.069` | **`84.5%`** vs `75.3%` | `wasted 3.88%` / `7.84(6.12)` / `34.8 vs 45.2` |
| **`v5_hard` vs `heuristic_v2`** | `hard` | 50 | `0.0% / 0.0%` | `74.8% / 98.9%` | `0.76` *(v4 `0.83`)* | `212.9 / 0.076` | **`90.3%`** vs `75.8%` | `wasted 0.00%` / `7.67(6.03)` / `36.4 vs 43.5` |
| `v5_easy` vs `heuristic_v2` | `hard` | 50 | `0.0% / 0.0%` | `68.3% / 99.0%` | `0.69` *(v4 `0.75`)* | `176.7 / 0.069` | **`84.6%`** vs `74.5%` | `wasted 3.51%` / `7.68(6.00)` / `34.1 vs 45.3` |
| `heuristic_v2` (Đỏ) vs `v5_hard` | `hard` | 20 | `100.0% / 0.0%` | `98.8% / 76.6%` | `1.29` *(v4 đối thủ `1.19`)* | `211.1 / 0.922` | `76.3%` vs **`89.4%`** | `v5_hard` `K/D ≈ 0.78` |
| **Đối đầu `v5_hard` vs `v4_hard`** | `hard` | 20 | `25.0% / 10.0%` | `74.3% / 81.3%` | `0.91` | `500.0 / 0.333` | **`92.2%`** vs `51.9%` | `wasted 0.01%` / `9.14(9.00)` / `79.2 vs 79.7` |
| **Đối đầu `v4_hard` vs `v5_hard`** | `hard` | 20 | **`85.0%` / `0.0%`** | `86.0% / 76.9%` | **`1.12`** | `475.1 / 0.789` | `51.0%` vs **`91.5%`** | `v4` thắng áp đảo `85%` dù `focus` kém `40.5%` |
| **Đối đầu `v5_easy` vs `v4_easy`** | `easy` | 20 | `0.0% / 0.0%` | `34.8% / 99.7%` | `0.35` | `131.7 / 0.035` | **`82.0%`** vs `49.6%` | **`wasted = 16.60%`** *(bỏ đánh khi kề địch)* |
| **Đối đầu `v4_easy` vs `v5_easy`** | `easy` | 20 | **`100.0%` / `0.0%`** | `99.8% / 34.5%` | **`2.89`** | `130.1 / 0.965` | `48.7%` vs **`81.4%`** | `wasted 0.55%` / thắng trắng `20–0` |
| **`v5_hard (tau=0.25)` vs `heur_v2`** | `hard` | 20 | **`5.0%` / `0.0%`** | **`83.9%`** `/ 96.3%` | **`0.87`** *(v4 `0.83`)* | `339.6 / 0.128` | **`94.0%`** vs `79.3%` | **`ent 0.766`**, **`alive@20 = 36.7 vs 38.8`** |
| **`v5_hard (argmax)` vs `heur_v2`** | `hard` | 20 | `0.0% / 0.0%` | **`84.0%`** `/ 96.5%` | **`0.87`** *(v4 `0.81`)* | `340.9 / 0.087` | **`94.5%`** vs `77.8%` | Vượt `v4 argmax` **`+13.3%` kill** (`70.7% → 84.0%`) |
| `v5_easy (argmax)` vs `heur_v2` | `hard` | 20 | `0.0% / 0.0%` | `75.9% / 96.9%` | `0.78` *(v4 `0.73`)* | `385.0 / 0.079` | **`92.4%`** vs `76.3%` | `wasted 1.95%` / `7.96(6.04)` / `32.9 vs 38.8` |
| `v5_hard (argmax)` vs `heur_v1` | `hard` | 20 | `0.0% / 0.0%` | **`81.9%`** `/ 97.3%` | **`0.84`** *(v4 `0.77`)* | `362.7 / 0.085` | **`93.3%`** vs `76.7%` | Vượt `v4 argmax` **`+15.5%` kill** (`66.4% → 81.9%`) |
| `v5_hard (argmax)` vs `base_policy` | `hard` | 20 | **`100.0%` / `0.0%`** | `100.0% / 53.2%` | `1.88` | `108.8 / 0.947` | **`95.3%`** vs `71.0%` | Giữ tuyệt đối `100%` trước `base_policy` |

![Đường cong huấn luyện MAPPO v5](../../runs/policy_v5/mappo_v5_training_curves.png)

### 5.4. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/policy_v5/`)

| `easy_to_easy` vs `base_policy` (`47–0`, `121` lượt) | `hard_to_hard` vs `base_policy` (**`41–0`**, `97` lượt) | `easy_to_hard` vs `base_policy` (`45–0`, `140` lượt) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/policy_v5/mappo_v5_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/policy_v5/mappo_v5_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/policy_v5/mappo_v5_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF trong [runs/policy_v5/](../../runs/policy_v5/): [E→E vs Random](../../runs/policy_v5/mappo_v5_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/policy_v5/mappo_v5_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/policy_v5/mappo_v5_replay_easy_to_hard_vs_random.gif).

- **Replay kiểm định với cả 2 bản Heuristic (`heuristic_v1` cũ & `heuristic_v2` mới, `EVAL_SEED = 2026_12_16`, [eval-policy-v5-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v5-vs-heuristics) · [JSON](../../runs/policy_v5/eval_v5_vs_heuristics.json) · [Log](../../runs/policy_v5/eval_v5_vs_heuristics.log)):**

| `mappo_v5_easy` vs `heuristic_v1` (`easy`, `0–25`, `32` lượt) | `mappo_v5_easy` vs `heuristic_v2` (`easy`, `1–22`, `500` lượt) |
| :---: | :---: |
| ![v5 Easy vs Heur v1](../../runs/policy_v5/replay_mappo_v5_easy_vs_heur_v1.gif) | ![v5 Easy vs Heur v2](../../runs/policy_v5/replay_mappo_v5_easy_vs_heur_v2.gif) |
| `mappo_v5_hard` vs `heuristic_v1` (`hard`, `0–18`, `44` lượt) | `mappo_v5_hard` vs `heuristic_v2` (`hard`, `0–22`, `42` lượt) |
| ![v5 Hard vs Heur v1](../../runs/policy_v5/replay_mappo_v5_hard_vs_heur_v1.gif) | ![v5 Hard vs Heur v2](../../runs/policy_v5/replay_mappo_v5_hard_vs_heur_v2.gif) |

## 6. Đối chiếu dự đoán & Chốt quyết định (`REVERT` về nền chuẩn `v4`)

- **Kiểm tra từng điều kiện trong tiêu chí Phần A:**
  1. *Đạt dự đoán kiến trúc:* Tốc độ giữ trên ngưỡng (`157 / 147 steps/s ≥ 140`), Subtask A thắng tuyệt đối **`100.0% / 100.0% / 100.0%`** trước `base_policy` (riêng `hard_to_hard` tăng từ `K/D 1.70 → 1.93` và rút ngắn `333.9 → 105.5` lượt), và **`focus_lowHP` nhảy vọt từ `45.8%` (`v4`) lên `90.3%–94.5%`** (thậm chí vượt `71.8%–79.3%` của cả hai bản Heuristic và đạt `200/200` cặp tổng hợp).
  2. *Trượt tiêu chí `KEEP` ở cấu hình chấm chính thức (`tau = 1.0`):* Trên kèo chính thức `tau = 1.0`, `mappo_v5_hard` chỉ đạt **`K/D = 0.76`** trước cả `heuristic_v1` và `heuristic_v2` (thấp hơn mốc `0.81 / 0.83` của `v4`) và thua đối đầu trực tiếp `MAPPO v4` (`25%` vs `85%` trên `Hard`, `0–20` trên `Easy`).
- **Chốt:** **`REVERT`** (giữ **`MAPPO v4`** làm mốc chính thức hiện tại theo đúng kỷ luật Phần A; đồng thời **bảo lưu chứng cứ** rằng `Target-Shared 3×3 Scorer` thật sự phá vỡ hoàn toàn nút thắt *Shortcut Collapse* và đẩy trần hiệu năng khi ép nhiệt độ xuống `tau = 0.25 / argmax` lên **`K/D = 0.87`, `84.0%` kill** — vượt xa trần `0.81`, `70.7%` kill của `v4`).

## 7. Giải phẫu nhân quả 1 mạch (DFS): Vì sao `focus_lowHP = 90.8%–94.5%` vẫn thua `v4` ở `tau = 1.0` & chạm trần `0.87`?

1. **Triệu chứng đo được trực tiếp từ thực nghiệm kép (`v5` vs `v4` & `tau = 1.0` vs `0.25 / argmax`):**
   - Trong đối đầu `v5_hard` vs `v4_hard`, dù `v5` đạt `focus_lowHP = 92.2%` so với `51.9%` của `v4`, `v4` vẫn thắng `85%`. Trên `v5_easy` vs `v4_easy`, `v5` thua trắng `0–20` kèm **`wasted_adj = 16.60%`**.
   - Trước `heuristic_v2`, chỉ cần hạ nhiệt độ lấy mẫu ngay trên cùng file `.pt` đóng băng từ `tau = 1.0 → 0.25 / argmax`, tỷ lệ tiêu diệt của `v5_hard` vọt từ **`74.8% → 84.0%` (`+9.2%`)**, `K/D` tăng **`0.76 → 0.87`**, và quân số địch tại lượt `t = 20` bị kéo tụt từ `43.5 → 38.4` (`36.4` Đỏ vs `38.4` Xanh).

2. **Hai lỗi hành vi trực tiếp trên bàn cờ khiến `v5` (`tau = 1.0`) thua `v4`:**
   - **Lỗi 1 — Đứng sát địch nhưng bấm nút bỏ chạy thay vì chém (`atk_base` escape leak trên `v5_easy`):** Trong `GridWorld.cc:482-513`, mọi đòn `OP_ATTACK` luôn thực thi trước `OP_MOVE` — tức khi đã đứng sát cạnh địch, bỏ đánh để bước chạy thì lượt đó vẫn ăn đủ sát thương mà mất trắng phát chém trả đũa. Trên `v4`, `P(move_escape) = 0.0%`; nhưng sang `v5`, khi `mappo_v5_easy.pt` gặp `3–5` địch vây quanh (`my_hp = 0.2..1.0`), điểm vô hướng `atk_base(h)` bị kéo tụt xuống dưới nút chạy vì sợ phạt chết `-1.0`, đẩy `P(move_escape)` lên **`52.8%–80.9%`**. Hậu quả: `v5_easy` bỏ phí tới **`wasted_adj = 16.60%`** lượt cận chiến và thua trắng `0–20` trước `v4_easy` (cộng hưởng thêm cú rơi phong độ `Q4 win 71.1% → Q5 39.7%` ở `2.5` phút cuối).
   - **Lỗi 2 — Đuôi xác suất `23.9%` bước lẻ nộp mạng ở cự ly `2` ô dưới `tau = 1.0` & lưu nhầm model cuối pha `Q5` trên `v5_hard`:** Tại cự ly hai hàng quân đứng cách nhau đúng `2` ô (`dist = +2` — ngoài tầm chém `1` bước nhưng trong tầm nhảy đôi `2` ô của Heuristic), **`v4_hard` lùi giữ cự ly `back = 96.6%` (`(-1,0) = 96.4%`)** chờ địch nhảy vào để phản công; ngược lại, ở `v5_hard`, các trọng số di chuyển `move_logits(256, 13)` tách khỏi nhánh đánh nên chọn **`back = 0.0%`, `stay = 62.0%`, `fwd = 23.9%`** (ở `dist = +3` đi ngang `vert = 72.2%`). Vì Cell 3 giữ `tau = 1.0` cố định và xuất mù mô hình ngay trong vùng trôi phong độ cuối giờ (`Hard Q2: win 68.6%, death 19.9% → Q5: win 44.4%, death 73.0%, ent 1.820`), cứ mỗi lượt có ~1/4 lính hàng đầu bốc trúng bước tiến lẻ lao thẳng vào 3 quân Heuristic (`alive@20: 36.4 vs 43.5`, bị quét sạch ở `t = 42–44`). Chỉ cần siết `tau = 0.25`, đuôi bước lẻ biến mất, `alive@20` cân lại ngay **`36.7 vs 38.8`** và `K/D` bật lên **`0.87`**.

3. **Lỗi 3 — Nút thắt gốc sâu nhất ($P_5^*$) chặn trần `0.87 → >1.00`: Bắn trùng phí đạn `Overkill` do tranh cướp Last-Hit `+5.0` (`Map.cc:284`) + Tản đội hình:**
   - Thử nghiệm `atk_scorer` của `mappo_v5_hard.pt` theo số đồng minh đứng quanh cùng một địch `0.2 HP` (chỉ cần đúng `1` nhát cuối là chết theo `GridWorld.cc:485`) cho thấy chênh lệch logit ưu tiên mục tiêu này tăng từ **`+5.43` (`0` đồng minh) lên `+8.61` (`2` đồng minh)** — kéo `focus_lowHP` thực chiến lên **`94.5%`** (cao hơn hẳn `75.8%–77.8%` của `heuristic_v2`).
   - Nghịch lý ở chỗ `94.5%` cao bất thường đó chính là **bẫy tranh cướp *Last-Hit* cá nhân trong `Map.cc:284`**: vì `r_step = rew_r.copy()` trao trọn `+5.0` cho duy nhất 1 lính tung đòn kết liễu cuối cùng, cả `3–4` lính `v5` đứng cạnh đều tranh nhau bổ trùng vào đúng 1 con `0.2 HP` để KS mạng (`overkill` lãng phí 2–3 nhát chém vào cái xác đã chết, thay vì chia bớt sang con `0.4–1.0 HP` bên cạnh như logic trừ sát thương kỳ vọng `w_allocation` của Heuristic). Kết hợp với độ tản dọc tiếp cận `y_std@12 = 7.67–8.32` (so với `5.84–6.04` của Heuristic do `entropy_coef = 0.01` không hạ nhiệt), quân ta vừa hụt mật độ vừa phí đạn trên mỗi mục tiêu yếu máu.

4. **Kiểm tra loại trừ & Định hướng an toàn cho vòng `v6` (từ nền chuẩn `MAPPO v4` hoặc kế thừa có kiểm soát):**
   - *Nếu chỉ hạ nhiệt độ / giữ checkpoint tốt nhất trên kiến trúc `v4`:* `probe_v4` đã chứng minh `v4` bị trần cứng `focus_lowHP = 46.2%` và `K/D = 0.81–0.83`.
   - *Nếu giữ kiến trúc `Target-Shared 3×3 Scorer` nhưng sửa đúng lỗi `v5`:* Để không bao giờ tụt `base_policy` hay thua `v4` ở `tau = 1.0`, hướng tự nhiên nhất là: (i) khóa cứng phân cấp vật lý ngay trong `forward` (`move_ok = move_ok & (~atk_ok.any(-1, keepdim=True))` để khi đã có địch kề cạnh thì `wasted_adj ≡ 0.00%` tuyệt đối — không còn cửa rò rỉ `atk_base`), đồng thời đưa `entropy_coef` về lịch giảm dần + xuất checkpoint tự đấu đỉnh cao thay vì mù quáng ở giây thứ `55` (vốn hay rơi vào vùng sụp `Q5` như cả `v4` lẫn `v5` đều mắc); và/hoặc giải quyết bài toán chia thưởng hạ gục `Map.cc:284` ở tầng PPO critic/reward thay vì đổi phạt chết như `v3`.

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Chia sẻ trọng số cục bộ trên mục tiêu (`Target-Shared 3×3 Scorer`) phá vỡ hoàn toàn *Shortcut Collapse*:** Chỉ với `~2,081` tham số, nhánh `atk_scorer` đưa tỷ lệ chọn đúng địch máu thấp từ `43.4%–47.1%` (`v4`) và `47.5%` lên `90.3%–94.5%` thực chiến (`200/200` trên cặp `0.2 vs 1.0 HP` và `196/200` trên cặp `0.6 vs 1.0 HP`), vượt cả hai bản Heuristic.
2. **Đơn mục tiêu tối ưu hóa trên `focus_lowHP` không đồng nghĩa với tối ưu cấp đội (*Overkill Trap*):** Trong môi trường last-hit cá nhân (`+5.0`), việc không có cơ chế phân bổ hỏa lực đa tác nhân biến `94.5%` focus thành hiệu ứng *bắn bồi trùng lặp* vào mục tiêu chỉ cần 1 phát, giải thích vì sao `heuristic_v2` giữ `focus ≈ 76%` lại hiệu quả hơn khi cả 2 đội giáp lá cà dày.
3. **Đừng đánh giá một ý tưởng kiến trúc tách rời khỏi sai lệch giữa phân phối huấn luyện (`tau = 1.0, Q5`) và mặt nạ vật lý tối giản:** Cùng một trọng số `mappo_v5_hard.pt` đã nhảy từ `K/D = 0.76 → 0.87` (`+9.2%` kill) chỉ nhờ cắt nhiễu lấy mẫu `tau = 1.0 → 0.25`; còn lỗi thua `0–20` trên `v5_easy` hoàn toàn biến mất nếu mặt nạ vật lý cấm bước đi khi đang kề địch (`OP_ATTACK` luôn chạy trước `OP_MOVE` trong engine).
