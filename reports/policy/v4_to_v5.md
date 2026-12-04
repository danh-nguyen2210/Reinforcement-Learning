# Báo cáo Lesson Learned: `MAPPO v4 → MAPPO v5 (Target-Shared Attack Scorer)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi bấm chạy `MAPPO v5` trên Kaggle; **Phần B** để trống chờ kết quả thực tế từ `a-policy-based-v5`.
> **Nguyên tắc bảo toàn nền thắng:** `MAPPO v4` đã đạt `100.0% / 100.0% / 100.0%` trước `base_policy`. Do đó `MAPPO v5` nhánh trực tiếp từ [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb), **giữ bất biến 100%** hàm thưởng (`dead_penalty = -1.0`), `Invalid-Action Masking`, `Self-Play PFSP-Lite`, `CentralCritic` và mọi siêu tham số PPO — chỉ phẫu thuật đúng 8 đầu ra tấn công bị *Shortcut Collapse*.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v5`: Phân tích lỗi `MAPPO v4` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v4` (`mappo_v4`, `KEEP`) → `MAPPO v5` (`mappo_v5`)
- **1 Đòn bẩy duy nhất ở `v5`:** **Trục (C) Kiến trúc đầu ra Actor** — thay `8` cột tấn công rời rạc của `Linear(256, 21)` bằng `move_logits = Linear(256, 13)` (giữ nguyên phần di chuyển) + **`atk_base(Linear(256, 1)) + Target-Shared 3×3 Scorer` (`Conv2d(7, 32, 3) → ReLU → Conv2d(32, 1, 1)`) trượt trên lát cắt trung tâm `obs[:, 4:9, 4:9, :]`** *(giữ nguyên thân `Conv2d(3×3) → Flatten(2592) → Linear(256)`, `Invalid-Action Masking`, `dead_penalty = -1.0`, Self-Play PFSP-Lite và hyperparams của `v4`)*.
- **Kaggle Notebook `v5`:** [A_policy_based_v5.ipynb](../../notebooks/policy/A_policy_based_v5.ipynb) · [minhviettran/a-policy-based-v5](https://www.kaggle.com/code/minhviettran/a-policy-based-v5) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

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

*(Đang chạy `a-policy-based-v5` trên Kaggle GPU T4. Sau khi chạy xong sẽ kéo kết quả vào `runs/policy_v5/`, đo lại `focus_lowHP` + đấu với `heuristic_v1`/`v2` rồi điền Phần B.)*

## 5. So sánh thực tế `MAPPO v5` vs `MAPPO v4`

| Bài kiểm tra | Đối thủ | `MAPPO v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v5` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.0% / 1620.00 / 85.1 / 1.000` | | |
| `easy_to_easy` | `base_policy` | `100.0% / 100.0% / 19.9% / 5.03 / 96.8 / 0.980` | | |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4049.00 / 76.8 / 1.000` | | |
| `hard_to_hard` | `base_policy` | `100.0% / 97.0% / 57.2% / 1.70 / 333.9 / 0.940` | | |
| `easy_to_hard` | `random` | `100.0% / 99.9% / 0.0% / 4047.00 / 94.2 / 1.000` | | |
| `easy_to_hard` | `base_policy` | `100.0% / 100.0% / 18.9% / 5.30 / 95.9 / 0.981` | | |
| `hard` *(eval ngoài)* | `heuristic_v1` | `2.0% / 77.8% / 95.7% / 0.81 / 355.5 / 0.106` | | |
| `hard` *(eval ngoài)* | `heuristic_v2` | `4.0% / 78.4% / 94.2% / 0.83 / 406.6 / 0.132` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `MAPPO v5` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_5^*$) lộ ra từ `v5`:** *(Điền sau khi có kết quả thực tế)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
