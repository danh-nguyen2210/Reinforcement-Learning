# Báo cáo Lesson Learned: `MAPPO v2 → MAPPO v3 (Sửa dead_penalty: -1.0 → -4.0)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy `MAPPO v3` — tổng hợp hiện trạng `v2`, kết quả phép kiểm chứng phân tách hai giả thuyết trên checkpoint đóng băng, suy luận DFS tìm nút thắt gốc $P_2^*$ và chốt đúng **1 đòn bẩy duy nhất**. **Phần B** ghi nhận kết quả thực tế từ Kaggle `a-policy-based-v3` + kèo kiểm định `eval-policy-v3-vs-heuristic`, chốt **`REVERT`** (quay về nền `MAPPO v2`) và mổ xẻ nguyên nhân từ mã nguồn C++ `GridWorld.cc` / `Map.cc`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v3`: Phân tích lỗi `MAPPO v2` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v2` (`mappo_v2`) → `MAPPO v3` (`mappo_v3`)
- **1 Đòn bẩy duy nhất ở `v3`:** **Trục (A) Hàm thưởng** — đổi `dead_penalty = -1.0 → -4.0` *(giữ nguyên 100% kiến trúc mạng nhẹ, đối thủ Self-Play PFSP-Lite, tỷ lệ ngân sách 15p/40p và siêu tham số PPO của `v2`)*.
- **Kaggle Notebook `v3`:** [A_policy_based_v3.ipynb](../../notebooks/policy/A_policy_based_v3.ipynb) · [minhviettran/a-policy-based-v3](https://www.kaggle.com/code/minhviettran/a-policy-based-v3) *(GPU T4)*
- **Trạng thái:** `Đã xong (REVERT — giữ MAPPO v2 làm nền cho v4)`

## 2. Hiện trạng của `MAPPO v2` *(từ độ đo sẵn có + bài chấm ngoài phân phối)*

### 2.1. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván)

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `1620.00` | `90.8` | `1.000` |
| `easy_to_easy` | `base_policy` | `100.0%` | `0.0%` | `0.0%` | `99.8%` | `33.5%` | `2.98` | `173.6` | `0.966` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `4050.00` | `58.3` | `1.000` |
| `hard_to_hard` | `base_policy` | `100.0%` | `0.0%` | `0.0%` | `94.0%` | `48.8%` | `1.92` | `391.1` | `0.945` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `1012.50` | `100.8` | `1.000` |
| `easy_to_hard` | `base_policy` | `94.0%` | `2.0%` | `4.0%` | `98.6%` | `38.0%` | `2.60` | `177.4` | `0.921` |

### 2.2. Bài kiểm tra ngoài phân phối (Eval-Only) với `heuristic_policy.pt`
Vì `MAPPO v2` đã thắng `base_policy` `100% / 100% / 94%`, nhóm bổ sung đối thủ kiểm định ngoài phân phối `heuristic_policy.pt` (tuyệt đối **không dùng lúc train**) tại [eval-policy-v2-vs-heuristic](https://www.kaggle.com/code/minhviettran/eval-policy-v2-vs-heuristic):

| Kèo đấu (`Red` vs `Blue`) | Map | Số ván | Red Win % | Kill % | Death % | K/D | Mean Len | $S_B$ (Red) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mappo_v2_easy` vs `heuristic_policy` | `easy` | 20 | `0.0%` | `46.7%` | `97.3%` | `0.48` | `295.3` | `0.049` |
| `mappo_v2_hard` vs `heuristic_policy` | `hard` | 50 | `0.0%` | `52.4%` | `92.7%` | `0.57` | `497.1` | `0.060` |
| `mappo_v2_easy` vs `heuristic_policy` | `hard` | 50 | `0.0%` | `49.2%` | `97.6%` | `0.50` | `354.5` | `0.052` |
| `heuristic_policy` vs `mappo_v2_hard` *(đảo phe)* | `hard` | 20 | `100.0%` | `92.5%` | `52.2%` | `1.77` | `500.0` | `0.940` |
| `base_policy_hard` vs `heuristic_policy` *(mốc so)* | `hard` | 20 | `0.0%` | `56.6%` | `100.0%` | `0.57` | `48.8` | `0.057` |

## 3. Phân tích lỗi của `MAPPO v2` *(Hợp nhánh triệu chứng → Kiểm chứng loại trừ → Chuỗi DFS)*

### 3.1. Hợp nhánh triệu chứng từ số liệu và replay GIF
1. **Tổn thất quân số vẫn cao ngay cả trước `base_policy`:** `MAPPO v2` chết tới `33.5%` (`E→E`), `48.8%` (`H→H`) và `38.0%` (`E→H`), đồng thời bản `Hard` (`40p`) tự kéo dài trận lên `391.1` lượt trong khi `entropy` cuối train phình ngược từ `0.927 → 1.527`.
2. **Sụp mặt trận sớm & vỡ đội hình trước `heuristic_policy`:** Trên GIF đối đầu, `heuristic_policy` gom đủ `81` quân thành khối đặc ép thẳng trung lộ; trong khi phía `MAPPO v2` có ~`15–20` quân tách lẻ chạy dạt mép rồi đứng luôn trong ô Đỏ góc bản đồ không tham gia giao tranh, còn tuyến đầu vỡ sạch chỉ sau `20–30` lượt (`K/D ≈ 0.48–0.57`, tuân theo quy luật hỏa lực tập trung Lanchester $N^2$ của `GridWorld::step` vì lính chết trước bị hủy luôn đòn đánh trả).

### 3.2. Thí nghiệm kiểm chứng tối thiểu *(Bắt buộc để phân tách hai giả thuyết đối lập trên `v2`)*
Hai giả thuyết cùng khớp với hình ảnh trên:
- **Giả thuyết A (Thất thoát hành động ở đầu ra):** Lính chết và thua hỏa lực vì chưa khóa nút đánh trượt + bốc mẫu xác suất (`tau=1.0` ở `ent ≈ 1.3–1.5`) gây chém vào không khí / đâm tường.
- **Giả thuyết B (Lệch động cơ chiến thuật từ hàm thưởng):** Lính chủ động đánh liều, thí mạng và bỏ qua cơ hội giữ mạng/dồn hỏa lực vì `dead_penalty = -1.0` quá nhẹ.

Nhóm chạy phép thử chẩn đoán trên chính checkpoint `mappo_v2_hard.pt` & `mappo_v2_easy.pt` đóng băng (**không train lại**, 20 ván/cấu hình tại `EVAL_SEED = 2026_12_16`):

| Cấu hình trên checkpoint `MAPPO v2` đóng băng | Map | Win % | Kill % | Death % | K/D | $S_B$ | `miss_rate` | `wasted_adj` | `wall_bump` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hard_as_is` *(nguyên bản `v2`)* | `hard` | `0.0%` | `55.0%` | `93.5%` | `0.59` | `0.062` | `8.59%` | `13.64%` | `1.65%` |
| `hard_mask_only` *(+Khóa nút trượt)* | `hard` | `0.0%` | `55.5%` | `92.9%` | `0.60` | `0.063` | `0.00%` | `12.52%` | `0.00%` |
| `hard_argmax_only` *(+`argmax`)* | `hard` | `0.0%` | `60.2%` | `91.5%` | `0.66` | `0.069` | `1.79%` | `10.83%` | `8.29%` |
| `hard_mask_argmax` *(+Mask + `argmax`)* | `hard` | `0.0%` | `62.2%` | `91.7%` | `0.68` | `0.070` | `0.00%` | `10.20%` | `0.00%` |
| `easy_mask_argmax` *(+Mask + `argmax`)* | `easy` | `0.0%` | `50.2%` | `95.2%` | `0.53` | `0.055` | `0.00%` | `15.92%` | `0.00%` |
| *(Tham chiếu — `heuristic_policy` phe Blue)* | `hard` | `100%` | `93.5%` | `55.0%` | `1.70` | `0.938` | `0.00%` | `0.00%` | `0.00%` |

*(Trong đó `wasted_adj` = tỷ lệ lượt đứng sát địch mà lính không chọn đánh trúng địch.)*

- **Kết luận loại trừ:** Khóa nút trượt (`miss: 8.59% → 0.00%`) chỉ nhích `K/D` từ `0.59 → 0.60`, và kể cả khi bật cả `Mask + Argmax` thì `K/D` vẫn kẹt ở `0.68` (`hard`) và `0.53` (`easy`), thua `0.0%`. Điều này **loại trừ dứt khoát Giả thuyết A** — thất thoát hành động không phải nguyên nhân chính.

### 3.3. Chuỗi suy luận nhân quả 1 mạch (DFS khẳng định nút thắt gốc $P_2^*$)
1. **Số đo:** Ngay cả khi xóa sạch `miss_rate = 0%` và nhiễu sampling (`argmax`), `MAPPO v2` vẫn chết `91.7%–95.2%` (`K/D 0.53–0.68`) trước `heuristic_policy` và chết `33.5%–48.8%` trước `base_policy`, đồng thời bỏ qua `10.2%–15.9%` cơ hội đánh ngay sát địch.
2. **$\rightarrow$ Hành vi chiến thuật thực tế:** Lính thiếu kỷ luật giữ sinh mạng và đội hình — sẵn sàng tách lẻ lao lên đổi mạng bất chấp bị bao vây hay đứng trên ô Đỏ (`red_zone`).
3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_2^*$ — Hàm thưởng bất đối xứng `6 : 1` đi ngược công thức điểm $S_B$):**
   Kiểm tra `battle_zones/env.py` xác nhận môi trường mặc định đặt `attack_opponent_reward = +0.2` (cộng `0.2` cho mỗi phát đánh trúng) và `attack_penalty = -0.02`, kết hợp thưởng kết liễu `+5.0`. Một lính hạ 1 địch (`5` phát trúng + `1` phát kết liễu) nhận tổng **`+5.88` điểm**, trong khi `dead_penalty` ở `v2` chỉ là **`-1.0`** — lệch gần **`6 : 1`**!
   Dưới tỷ lệ `6 : 1` này, đổi lỗ **4–5 quân mình (`-4.0` đến `-5.0`) lấy 1 quân địch (`+5.88`) vẫn thu về tổng thưởng dương (`+0.88` đến `+1.88`)**. Trong Self-Play, hai đội đều tối ưu hóa mục tiêu thí mạng lấy hạ gục nhanh thay vì giữ quân số $\Delta N$, dẫn tới sụp mặt trận ngay khi gặp đối thủ biết giữ đội hình và dồn hỏa lực.

## 4. Kế hoạch sửa tối giản cho `MAPPO v3`

- **1 thay đổi duy nhất đánh thẳng vào $P_2^*$ (chỉ sửa đúng 1 tham số trong `reward_args`, giữ nguyên mọi thứ khác của `v2`):**
  - Đổi **`dead_penalty = -1.0` → `-4.0`** (giữ nguyên `step_reward = 0.0`, `attack_penalty = -0.02`, mặc định `attack_opponent_reward = +0.2`, kiến trúc mạng nhẹ và Self-Play PFSP-Lite của `v2`).
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):** Với mức hạ 1 địch cho tổng thưởng `+5.88`, đặt `dead_penalty = -4.0` tạo đúng vùng cân bằng lý thuyết cho bài toán sinh tồn: thắng tay đôi không mất quân được **`+5.88`** (khuyến khích dồn hỏa lực & hồi máu ở `green_zone`), đổi ngang `1-đổi-1` vẫn lời nhẹ **`+1.88 > 0`** (giữ nhịp chủ động tấn công, tránh thế bế tắc 2 đội đứng nhìn nhau hòa `500` lượt), còn đổi lỗ `2 quân mình lấy 1 địch` bị lỗ nặng **`-2.12 < 0`** (triệt tiêu chiến thuật lao lên thí mạng). Nhờ đó tín hiệu thưởng RL được căn thẳng với hàm điểm Subtask B phụ thuộc hiệu số quân sống $\Delta N$.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (Hàm thưởng — 1 dòng `dead_penalty = -4.0`), giữ nguyên `22` cells và contract TorchScript `load_policy()`.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay `heuristic_policy.pt` lúc train (`eval-only`); tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Giải quyết đồng thời tổn thất quân số (`death%`) trên Subtask A và khả năng đấu đội hình giữ quân số cho Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ thắng `base_policy` `≥ 94%–100%` (tỷ lệ hòa `< 15%`), đồng thời **giảm rõ rệt `death%` trước `base_policy`** so với `v2` (`33.5% / 48.8% / 38.0%`) kéo theo tăng `K/D` và $S_B$; khi chấm kiểm định lại (eval-only) với `heuristic_policy.pt`, **`K/D` tăng rõ vượt mức `0.59` của `v2`**.
  - *Tiêu chí `REVERT`:* Nếu phạt chết `-4.0` làm 2 đội sợ chết đứng yên câu giờ (`mean_len > 420` kèm `draw > 15%`) và `K/D` không vượt được `v2` → quay lại mức phạt chết nhẹ hơn (`-2.5` hoặc `-3.0`) ở vòng kế tiếp.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/policy_v2_to_v3.diff.md](../../diffs/policy_v2_to_v3.diff.md) *(chỉ đúng 2 cells `11`, `13`, tổng `+4 / -4` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v3`: So sánh với `MAPPO v2` & Bài học

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-policy-based-v3](https://www.kaggle.com/code/minhviettran/a-policy-based-v3) vào [runs/policy_v3/](../../runs/policy_v3/) và chấm đối đầu ngoài phân phối tại [minhviettran/eval-policy-v3-vs-heuristic](https://www.kaggle.com/code/minhviettran/eval-policy-v3-vs-heuristic).)*

## 5. So sánh thực tế `MAPPO v3` vs `MAPPO v2`

### 5.1. Hiệu suất & Động lực huấn luyện (~55 phút: `3305.6s` vs `3304.3s`)

| Chỉ số huấn luyện | `MAPPO v2` (`dead_penalty = -1.0`) | `MAPPO v3` (`dead_penalty = -4.0`) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `Easy` (`15` phút) | `162,304 steps` (`181 steps/s`, `586` ván) | `135,680 steps` (`151 steps/s`, `433` ván) | `-16.4% steps`, ván kéo dài hơn |
| `Hard` (`40` phút) | `430,336 steps` (`179 steps/s`, `2,013` ván) | `352,256 steps` (`147 steps/s`, `1,284` ván) | `-18.1% steps`, ít hơn `729` ván |
| Nhịp giao tranh trên `Hard` | Duy trì `kill 81%–97%`, `ent` cuối `1.527` | Giữa & cuối pha sụt `kill20 = 19.4%–30.4%`, `len → 464`, `ent` bật ngược lên **`2.17–2.39`** | Dao động né giao tranh |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `MAPPO v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v3` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.1% / 1620.00 / 90.8 / 1.000` | `100.0% / 100.0% / 0.0% / 1620.00 / 67.7 / 1.000` | Giữ `100%` |
| `easy_to_easy` | `base_policy` | **`100.0% / 99.8% / 33.5% / 2.98 / 173.6 / 0.966`** | `0.0% / 70.5% / 96.5% / 0.73 / 414.5 / 0.074` | **-100.0% Win, -0.892 $S_B$** |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4050.00 / 58.3 / 1.000` | `100.0% / 99.4% / 0.0% / 4027.00 / 270.7 / 0.999` | Chậm hơn `4.6×` (`271` lượt) |
| `hard_to_hard` | `base_policy` | **`100.0% / 94.0% / 48.8% / 1.92 / 391.1 / 0.945`** | `34.0% / 72.6% / 81.9% / 0.89 / 372.7 / 0.363` | **-66.0% Win, -0.582 $S_B$** |
| `easy_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1012.50 / 100.8 / 1.000` | `100.0% / 100.0% / 0.0% / 4049.00 / 69.2 / 1.000` | Giữ `100%` |
| `easy_to_hard` | `base_policy` | **`94.0% / 98.6% / 38.0% / 2.60 / 177.4 / 0.921`** | `4.0% / 73.4% / 97.0% / 0.76 / 346.6 / 0.108` | **-90.0% Win, -0.813 $S_B$** |

### 5.3. Kiểm định ngoài phân phối với `heuristic_policy.pt` & Đối đầu trực tiếp `v3` vs `v2`

| Kèo đấu (`Red` vs `Blue`, `EVAL_SEED = 2026_12_16`) | Map | Ván | Red Win % | Kill % | Death % | K/D | Mean Len | $S_B$ (Red) | `wasted_adj` (Red) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mappo_v3_easy` vs `heuristic_policy` *(so `v2`: K/D `0.48`)* | `easy` | 20 | `0.0%` | `40.5%` | `100.0%` | `0.40` | `41.0` | `0.040` | `8.79%` |
| `mappo_v3_hard` vs `heuristic_policy` *(so `v2`: K/D `0.57`)* | `hard` | 50 | `0.0%` | `30.5%` | `100.0%` | **`0.30`** | `48.2` | `0.030` | **`26.58%`** |
| `mappo_v3_easy` vs `heuristic_policy` *(so `v2`: K/D `0.50`)* | `hard` | 50 | `0.0%` | `37.9%` | `100.0%` | `0.38` | `40.8` | `0.038` | `8.61%` |
| `heuristic_policy` vs `mappo_v3_hard` *(đảo phe)* | `hard` | 20 | `100.0%` | `100.0%` | `32.5%` | `3.07` | `45.5` | `0.967` | `0.00%` |
| `mappo_v3_hard` vs `mappo_v2_hard` *(trực tiếp)* | `hard` | 20 | `15.0%` | `65.6%` | `97.3%` | `0.67` | `220.9` | `0.188` | `10.09%` |
| `mappo_v2_hard` vs `mappo_v3_hard` *(đảo phe, `5%` hòa)* | `hard` | 20 | **`80.0%`** | `97.7%` | `72.7%` | **`1.34`** | `256.1` | **`0.785`** | `5.63%` |
| `mappo_v3_easy` vs `mappo_v2_easy` *(câu giờ `10%` hòa)* | `easy` | 20 | `65.0%` | `86.5%` | `80.2%` | `1.08` | `479.9` | `0.666` | `1.70%` |

![Đường cong huấn luyện MAPPO v3](../../runs/policy_v3/mappo_v3_training_curves.png)

### 5.4. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/policy_v3/`)

| `easy_to_easy` vs `base_policy` (`1–24`, `500` lượt) | `hard_to_hard` vs `base_policy` (`0–30`, dồn ép sát tường trái) | `easy_to_hard` vs `base_policy` (`4–21`, `500` lượt) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/policy_v3/mappo_v3_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/policy_v3/mappo_v3_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/policy_v3/mappo_v3_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF trong [runs/policy_v3/](../../runs/policy_v3/): [E→E vs Random](../../runs/policy_v3/mappo_v3_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/policy_v3/mappo_v3_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/policy_v3/mappo_v3_replay_easy_to_hard_vs_random.gif).

- **Replay kiểm định ngoài phân phối với `heuristic_policy` & Đối đầu `MAPPO v2` ([eval-policy-v3-vs-heuristic](https://www.kaggle.com/code/minhviettran/eval-policy-v3-vs-heuristic) · [JSON](../../runs/policy_v3/eval_v3_vs_heuristic.json) · [Log](../../runs/policy_v3/eval_v3_vs_heuristic.log)):**

| `mappo_v3_easy` vs `heuristic_v1` (`easy`, `0–43`, `40` lượt) | `mappo_v3_hard` vs `heuristic_v1` (`hard`, `0–59`, `44` lượt — ép tường trái) | `mappo_v3_hard` vs `mappo_v2_hard` (`hard`, `0–35`, `143` lượt) |
| :---: | :---: | :---: |
| ![v3 Easy vs Heuristic](../../runs/policy_v3/replay_mappo_v3_easy_vs_heuristic.gif) | ![v3 Hard vs Heuristic](../../runs/policy_v3/replay_mappo_v3_hard_vs_heuristic.gif) | ![v3 Hard vs v2 Hard](../../runs/policy_v3/replay_mappo_v3_hard_vs_v2_hard.gif) |

## 6. Đối chiếu dự đoán & Chốt quyết định (`REVERT`)

- **Kết quả so với dự đoán Phần A:**
  1. *Trước `base_policy`:* Trái ngược kỳ vọng giảm `death%`, tỷ lệ thắng sụt mạnh từ `100.0% / 100.0% / 94.0%` (`v2`) xuống **`0.0% / 34.0% / 4.0%`**, `death%` vọt lên `96.5% / 81.9% / 97.0%`, và `mean_len` trên `Easy` vọt từ `173.6 → 414.5` lượt do các quân sống sót chạy trốn ra góc phải trên câu giờ tới lượt `500`.
  2. *Trước `heuristic_policy.pt` (eval-only):* `K/D` không tăng qua `0.59` mà **tụt gần một nửa trên `Hard` (`0.57 → 0.30`)** và giảm trên `Easy` (`0.48 → 0.40`), bị quét sạch `100.0%` chỉ trong `41–48` lượt.
  3. *Đối đầu trực tiếp với `MAPPO v2`:* `mappo_v3_hard` thua áp đảo `mappo_v2_hard` ở cả hai chiều sân (`15.0%` thắng khi cầm Đỏ, `15.0%` thắng khi cầm Xanh).
- **Chốt:** **`REVERT`** — bác bỏ đòn bẩy `dead_penalty = -4.0`, giữ **`MAPPO v2` (`dead_penalty = -1.0`)** làm nhánh chuẩn để phát triển **`MAPPO v4`** (đúng kỷ luật [WORKFLOW.md](../../WORKFLOW.md): không chồng thêm patch lên bản suy giảm).

## 7. Giải phẫu nguyên nhân `v3` thất bại & Hướng đi tiếp theo từ nền `MAPPO v2` ($P_3^*$)

### 7.1. Tại sao phép tính `+5.88 - 4.0 = +1.88 > 0` ở Phần A sai trên thực tế? *(Chuỗi DFS từ mã C++ Engine)*
1. **Bằng chứng hành vi trên GIF & độ đo hành động:** Trên mọi GIF đối đầu (`base_policy`, `heuristic_policy`, `mappo_v2_hard`), ngay khi chạm mặt địch ở trung lộ, quân `MAPPO v3` **quay đầu rút chạy lùi thẳng về sát tường biên trái (`x = 1`)** hoặc dạt lên góc bản đồ. Đặc biệt trên `Hard` gặp `heuristic_policy`, tỷ lệ **`wasted_adj` vọt gấp đôi từ `13.64%` (`v2`) lên `26.58%` (`v3`)** — hơn `1/4` số lượt đang đứng sát cạnh địch, lính `v3` không dám đánh mà chọn bước lùi bỏ chạy. Do `GridWorld.cc` (`dòng 482–513`) xử lý **toàn bộ đòn đánh trước bước di chuyển**, quân chọn chạy khi đang kề địch vẫn lãnh đủ `-2.0 HP` sát thương mà mất trắng đòn đánh trả (`0` sát thương), dẫn tới cảnh bị truy sát ép chết sạch bên vách tường trong `48` lượt.
2. **Cơ chế gốc trong mã C++ (`Map.cc:284`) & vòng lặp PPO (`r_step = rew_r.copy()`):**
   Phép cộng `+5.88 - 4.0 = +1.88 > 0` ở Phần A là **kế toán theo tổng cả đội**, nhưng trong `Map.cc:284` và Cell 13 của notebook, phần thưởng đưa vào GAE là **thưởng cá nhân tách rời 100%** (không chia sẻ đồng đội):
   - Cú đánh thứ `1..4` chỉ nhận `+0.18`, còn phần thưởng kết liễu **`+5.0` chỉ trao độc quyền cho đúng 1 lính tung đòn thứ 5 cuối cùng** (`OP_KILL`); ngược lại mức phạt **`-4.0` giáng trọn vẹn vào cá nhân người lính tiên phong hy sinh** (`OP_DIE`).
   - Khi hai hàng quân giáp lá cà, người lính bước lên hàng đầu tiên hứng hỏa lực tập trung nên xác suất chết nhận `-4.0` rất cao, trong khi phần thưởng `+5.0` chủ yếu rơi vào đồng đội đứng hàng hai bắn bồi. Khi nâng `dead_penalty` lên `-4.0`, kỳ vọng lợi tức **cá nhân** của người bước lên tuyến đầu bị âm ($\mathbb{E}[G_i \mid \text{tiến lên}] < 0$), còn chạy trốn ra góc trống có lợi tức bằng `0.0` (`step_reward = 0.0`).
   - Vì cả `81` quân dùng chung một mạng `MAPPOActor`, các trạng thái đứng đầu chiến tuyến bị cập nhật gradient rút lui (**Thế tiến thoái lưỡng nan của lính tiên phong**). Trong Self-Play trên `Hard`, cả hai phe cùng ngại lao vào (`kill20` sụt còn `19.4%–30.4%`, `mean_len → 464`), làm cạn tín hiệu thưởng khiến thành phần `+0.01 * entropy` đẩy `entropy` phình ngược lên `2.17–2.39` ngay đúng lúc xuất checkpoint cuối.

### 7.2. Loại trừ các hướng vá sai & Chốt nút thắt $P_3^*$ cho `MAPPO v2 → MAPPO v4`
Từ kết quả thực nghiệm của cả `v2` lẫn `v3`, ta loại trừ ngay hai lối mòn dễ sập bẫy trước khi sang `v4`:
- *Loại trừ việc hạ nhẹ `dead_penalty` về `-2.5` / `-3.0`:* Chừng nào `+5.0` vẫn là thưởng last-hit cá nhân (`Map.cc:284`), mọi mức tăng phạt chết cá nhân đều đánh thuế trực tiếp lên lính mở giao tranh mà không dạy được kỹ năng chọn mục tiêu thấp máu hay giữ khối đội hình.
- *Loại trừ việc trộn thưởng trung bình toàn đội (`team_spirit` chia 81 quân):* Với `81` quân và tầm nhìn cục bộ `13×13` không có tọa độ toàn cục, cộng thưởng trung bình toàn đội vừa làm nhiễu phương sai `1/81`, vừa thưởng dương oan cho nhóm ~`20` lính đi lạc lên góc phải trên (`x = 43, y = 3`) vì chúng sống lâu không chết và hưởng ké điểm hạ gục của đồng đội ở trung tâm.

**$\rightarrow$ Nút thắt gốc kế tiếp ($P_3^*$) cần mở trên nền `MAPPO v2` cho `MAPPO v4` (Trục C — Kiến trúc đầu ra Actor): Khóa hành động bất khả thi theo vật lý (`Invalid-Action Masking`) trực tiếp trong `MAPPOActor.forward(obs)`.**
- Số đo hành động chỉ ra `mappo_v2_hard` có `adj_opp = 5.57%` — tức trên **`94.43%` tổng số lượt**, toàn bộ `8/21` hành động tấn công đều nhắm vào ô trống không có địch. Do chưa khóa các logit bất khả thi này trong lúc học, `entropy_coef = 0.01` liên tục bơm xác suất vào `8` ô đánh khí (`miss_rate` của `v2` lên tới `8.59%–22.02%`), khiến lính đang hành quân tự khựng lại chém gió làm rách đội hình thành nhiều lớp rời rạc, đồng thời làm loãng gradient học dồn sát thương vào địch thấp máu khi cận chiến (so với `miss_rate = 0.00%`, `wall_bump = 0.00%` của `heuristic_policy.pt`).
- Đưa mặt nạ hợp lệ tính trực tiếp từ kênh tường `obs[..., 0]` và kênh địch kề cạnh `obs[..., 3]` vào thẳng `MAPPOActor.forward(obs)` (trên nền `MAPPO v2`, giữ nguyên `dead_penalty = -1.0` và Self-Play PFSP-Lite) chỉ tốn ~15 dòng trong 1 class, giữ tốc độ `~180 steps/s`, tự đóng gói gọn vào `.pt` TorchScript và đảm bảo `0.00%` đánh trượt / đâm tường ngay cả khi trình chấm của thầy lấy mẫu `Categorical(logits).sample()`.

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Khác biệt sống còn giữa Hàm thưởng Đội và Động cơ Cá nhân trong MARL dùng chung tham số:** Một tỷ lệ thưởng–phạt hợp lý ở cấp toàn đội (`+5.88` giết vs `-4.0` chết `> 0`) vẫn tạo ra cân bằng rút lui thụ động ở cấp cá nhân khi phần thưởng kết liễu chỉ trao cho người tung đòn cuối còn hình phạt chết dồn hết cho lính tiên phong.
2. **Giá trị của kỷ luật Single-Delta + `REVERT`:** Nhờ chỉ đổi đúng 1 số (`dead_penalty: -1.0 → -4.0`) trên nền `v2`, nhóm lập tức cô lập được nguyên nhân suy giảm (`100% → 0%/34%/4%`), chứng minh thực nghiệm giả thuyết sai chỉ sau 1 lần chạy và quay về nền `MAPPO v2` sạch sẽ thay vì mò mẫm sửa chồng nhiều thứ.
3. **Kết hợp độ đo vĩ mô + giải phẫu hành động vi mô (`wasted_adj`, `miss_rate`):** Nhìn riêng `win%` chỉ biết `v3` yếu hơn `v2`, nhưng đo tỷ lệ bỏ lỡ đòn đánh khi đứng sát địch (`13.64% → 26.58%`) kết hợp thứ tự ưu tiên đánh trước – đi sau của engine C++ đã giải thích trọn vẹn hiện tượng quân `v3` tự lùi về tường chịu trận và chỉ thẳng sang đòn bẩy `Invalid-Action Masking` cho `v4`.
