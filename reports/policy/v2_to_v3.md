# Báo cáo Lesson Learned: `MAPPO v2 → MAPPO v3 (Sửa dead_penalty: -1.0 → -4.0)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy `MAPPO v3` — tổng hợp hiện trạng `v2`, kết quả phép kiểm chứng phân tách hai giả thuyết trên checkpoint đóng băng, suy luận DFS tìm nút thắt gốc $P_2^*$ và chốt đúng **1 đòn bẩy duy nhất**. **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-policy-based-v3`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v3`: Phân tích lỗi `MAPPO v2` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v2` (`mappo_v2`) → `MAPPO v3` (`mappo_v3`)
- **1 Đòn bẩy duy nhất ở `v3`:** **Trục (A) Hàm thưởng** — đổi `dead_penalty = -1.0 → -4.0` *(giữ nguyên 100% kiến trúc mạng nhẹ, đối thủ Self-Play PFSP-Lite, tỷ lệ ngân sách 15p/40p và siêu tham số PPO của `v2`)*.
- **Kaggle Notebook `v3`:** [A_policy_based_v3.ipynb](../../notebooks/policy/A_policy_based_v3.ipynb) · [minhviettran/a-policy-based-v3](https://www.kaggle.com/code/minhviettran/a-policy-based-v3) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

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

*(Đang chạy `a-policy-based-v3` trên Kaggle GPU T4. Sau khi chạy xong mới kéo kết quả vào `runs/policy_v3/` và chấm kiểm định lại với `heuristic_policy.pt` rồi điền Phần B.)*

## 5. So sánh thực tế `MAPPO v3` vs `MAPPO v2`

| Bài kiểm tra | Đối thủ | `MAPPO v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v3` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.1% / 1620.00 / 90.8 / 1.000` | | |
| `easy_to_easy` | `base_policy` | `100.0% / 99.8% / 33.5% / 2.98 / 173.6 / 0.966` | | |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4050.00 / 58.3 / 1.000` | | |
| `hard_to_hard` | `base_policy` | `100.0% / 94.0% / 48.8% / 1.92 / 391.1 / 0.945` | | |
| `easy_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1012.50 / 100.8 / 1.000` | | |
| `easy_to_hard` | `base_policy` | `94.0% / 98.6% / 38.0% / 2.60 / 177.4 / 0.921` | | |
| `hard_to_hard` *(eval ngoài)* | `heuristic_policy` | `0.0% / 52.4% / 92.7% / 0.57 / 497.1 / 0.060` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `MAPPO v3` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_3^*$) lộ ra từ `v3` *(đầu vào cho `v3 → v4`)*:** *(Điền sau khi có kết quả thực tế)*
- **Bài học rút ra cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
