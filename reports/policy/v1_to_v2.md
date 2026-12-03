# Báo cáo Lesson Learned: `MAPPO v1 → MAPPO v2 (Self-Play PFSP-Lite)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v1` và chốt đúng 1 thay đổi duy nhất cho `v2`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-policy-based-v2`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v2`: Phân tích lỗi `MAPPO v1` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v1` (`mappo_v1`) → `MAPPO v2` (`mappo_v2`)
- **1 Đòn bẩy duy nhất ở `v2`:** **Trục (B) Đối thủ huấn luyện** — chuyển từ `100% RandomPolicy` sang **Self-Play kết hợp kho bản sao quá khứ (`PFSP-Lite`)** *(giữ nguyên 100% kiến trúc mạng, hàm thưởng và siêu tham số PPO của `v1`)*.
- **Kaggle Notebook `v2`:** [A_policy_based_v2.ipynb](../../notebooks/policy/A_policy_based_v2.ipynb) · [minhviettran/a-policy-based-v2](https://www.kaggle.com/code/minhviettran/a-policy-based-v2) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

## 2. Hiện trạng của `MAPPO v1` *(từ độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `810.00` | `34.2` | `1.000` |
| `easy_to_easy` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `34.1%` | `100.0%` | `0.34` | `39.5` | `0.034` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `1350.00` | `33.2` | `1.000` |
| `hard_to_hard` | `base_policy` | `14.0%` | `2.0%` | `84.0%` | `76.4%` | `98.0%` | `0.78` | `104.9` | `0.198` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `1012.25` | `82.7` | `1.000` |
| `easy_to_hard` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `33.5%` | `99.8%` | `0.34` | `129.6` | `0.034` |

- **Ghi chú đường cong & nhật ký train (`mappo_v1_*_history.jsonl`, [training_curves.png](../../runs/policy_v1/mappo_v1_training_curves.png)):**
  - `Easy` (`15` phút): `127,232 steps` (`142 steps/s`, `1,987` ván), đạt `win = 1.00` từ phút **`1.37`** (`11,520 steps`, `28` ván) và `death < 1%` từ phút **`2.45`** (`20,992 steps`).
  - `Hard` (`40` phút): `336,384 steps` (`140 steps/s`, `8,537` ván), đạt `win = 1.00` từ phút **`1.59`** (`13,824 steps`, `34` ván) và `death < 1%` từ phút **`2.28`** (`19,712 steps`); cuối train `death = 0.06%`, `mean_len = 31.8`, `critic_loss = 0.335`.

## 3. Phân tích lỗi của `MAPPO v1` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  1. *Subtask A & B trước `base_policy`:* Thua `84.0%` trên `Hard` (`K/D = 0.78`, $S_B = 0.198$) và thua trắng `100.0%` trên `Easy` (`E→E` và `E→H` đều `K/D = 0.34`, $S_B = 0.034$), do quân ta luôn lao lên đổi mạng lỗ (`death = 98.0% – 100.0%`).
  2. *Bão hòa quá sớm trong train:* Sau chưa đầy `2.5` phút đầu trên cả `Easy` lẫn `Hard`, `win = 100%` và `death` tụt về `< 1%` — tức **83% thời gian `Easy` và 94% thời gian `Hard`** chỉ lặp lại cùng một kịch bản quét sạch `Random`.
  3. *Nghịch lý tăng bước không tăng `K/D` qua `1.0`:* Dù `Hard` được chạy gấp `2.6×` số bước so với `Easy` (`336k` vs `127k` steps) và `entropy` nén sâu hơn (`0.35` vs `1.03`), cả hai vẫn đụng trần `K/D < 1.0`.

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_1^*$):**
  1. **Số đo bất thường của `v1`:** `death ≈ 0.06%` và `mean_len ≈ 32` trong suốt 94% thời gian cuối lúc train, nhưng gặp `base_policy` thì `death = 98.0% – 100.0%`.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ:** Dưới áp lực chiết khấu $\gamma = 0.99$ và đối thủ `Random` không biết phối hợp bắn trả, chiến thuật tối ưu để ăn thưởng `+5.0` nhanh nhất là **lao thẳng ùa lên dứt điểm trong ~32 lượt**. Quân lính **chưa bao giờ rơi vào trạng thái bị dồn sát thương, thấp máu, hay cần lùi về `green_zone` / tránh `red_zone`**.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_1^*$ — Sụp đổ phân phối trạng thái giao tranh do đối thủ tĩnh quá yếu):** Gradient của Policy Gradient phụ thuộc trực tiếp vào phân phối trạng thái thực tế $d^{\pi_\theta, \pi_{\text{opp}}}(s)$ do cặp chính sách tạo ra:
     $$\nabla_\theta J(\theta) = \mathbb{E}_{s \sim d^{\pi_\theta, \pi_{\text{opp}}},\, a \sim \pi_\theta}\!\left[\nabla_\theta \log \pi_\theta(a \mid o)\, A^{\pi_\theta, \pi_{\text{opp}}}(s, a)\right]$$
     Khi $\pi_{\text{opp}} = \text{RandomPolicy}$, xác suất xuất hiện các trạng thái giao tranh ngang sức, tập trung hỏa lực hay cần hồi máu ở Zone xấp xỉ `0`, nên **gradient học phòng thủ, giữ đội hình và tận dụng Zone bị triệt tiêu hoàn toàn** sau phút thứ 3.
  4. **Kiểm tra loại trừ *(Vì sao ở `v2` chưa đổi thưởng hay kiến trúc cùng lúc?)*:** Nếu vẫn giữ đối thủ `Random` mà tăng `dead_penalty` lên `-5.0` hay thêm `ResConv` phức tạp, thì từ phút thứ 3 trở đi `death ≈ 0.06%` khiến phạt chết gần như không bao giờ kích hoạt, còn đổi kiến trúc ngay sẽ trộn lẫn công giữa mạng mới và đối thủ mới. Do đó bắt buộc phải mở khóa nút thắt đối thủ $P_1^*$ trước, giữ nguyên phần còn lại làm biến kiểm soát.

- **Thí nghiệm kiểm chứng tối thiểu:** Không cần — mốc thời gian `win=100%` ở phút `1.4–1.6` và `death<1%` ở phút `2.3–2.5` trong `mappo_v1_*_history.jsonl` đã chứng minh trực tiếp điểm bão hòa trên cả `Easy` và `Hard`.

## 4. Kế hoạch sửa tối giản cho `MAPPO v2`

- **1 thay đổi duy nhất đánh thẳng vào $P_1^*$ (giữ nguyên 100% kiến trúc `v1`, thưởng `v1` và hyperparams PPO `v1`):**
  - Bật đối thủ **Self-Play + kho bản sao quá khứ (`PFSP-Lite`)** ngay trong `train_one_setting` (Cell 13):
    - *Cổng kích hoạt tự nhiên:* Chơi với `Random` cho tới khi thắng ổn định (`win20 >= 0.90` sau ít nhất `20` ván, hoặc chạm trần dự phòng `rho >= 0.20`), tránh cảnh hai đội chưa biết đi đánh nhau quá sớm.
    - *Kho đối thủ tự sinh (100% nội sinh, tối đa `8` bản sao):* Chụp snapshot `model.actor` sau mỗi `9%` thời gian (`snapshot_every_rho=0.09`); phân bổ đối thủ mỗi ván gồm `50%` bản mới nhất + `40%` bốc từ kho quá khứ theo trọng số ưu tiên bản ta đang hay thua $(1 - w_{\text{ema}} + 0.05)^2$ + `10%` `Random` để chống quên kỹ năng cơ bản.
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):** Khi đối thủ cùng tiến hóa theo chính sách hiện tại, phân phối trạng thái $d^{\pi_\theta, \pi_{\text{opp}}}(s)$ luôn duy trì giao tranh cân bằng (`death > 0`), ép gradient cập nhật các kỹ năng dồn hỏa lực, giữ đội hình và tận dụng hồi máu ở `green_zone`. Việc giữ tỷ lệ phối hợp với kho bản sao cũ (PFSP) và `10%` `Random` giúp chống vòng lặp quên bài (catastrophic forgetting) thường gặp khi chỉ tự đấu bản mới nhất.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (Đối thủ huấn luyện), giữ nguyên `22` cells, giữ nguyên kiến trúc nhẹ `v1`, thưởng `v1` và contract TorchScript `load_policy()`.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay checkpoint ngoại sinh lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Cải thiện trực tiếp năng lực thực chiến (thắng + hiệu số quân sống $\Delta N$) trên cả Subtask A lẫn Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Tốc độ thu thập vẫn giữ cao (vì dùng mạng nhẹ `v1`, kỳ vọng `≥ 80 steps/s`); `hard_to_hard` vs `base_policy` vượt mốc `K/D > 1.0` (`win ≥ 50%`), đồng thời `easy_to_easy` và `easy_to_hard` thoát khỏi mốc `0%` mà không mất tỷ lệ thắng `100%` trước `Random`.
  - *Tiêu chí `REVERT`:* Nếu 2 đội tự đấu rơi vào thế đứng giữ khoảng cách không giao tranh (`mean_len > 420` kèm `draw > 15%`) và `K/D` không vượt được `v1` → quay lại kiểm tra cơ chế lấy mẫu PFSP.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/policy_v1_to_v2.diff.md](../../diffs/policy_v1_to_v2.diff.md) *(3 cells: `Cell 9`, `Cell 11`, `Cell 13` với `+73 / -7` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v2`: So sánh với `MAPPO v1` & Bài học

*(Đang chờ chạy `a-policy-based-v2` trên Kaggle. Sau khi có kết quả mới lưu log nhẹ vào `runs/policy_v2/` và điền Phần B.)*

## 5. So sánh thực tế `MAPPO v2` vs `MAPPO v1`

| Bài kiểm tra | Đối thủ | `MAPPO v1` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.1% / 810.00 / 34.2 / 1.000` | | |
| `easy_to_easy` | `base_policy` | `0.0% / 34.1% / 100.0% / 0.34 / 39.5 / 0.034` | | |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1350.00 / 33.2 / 1.000` | | |
| `hard_to_hard` | `base_policy` | `14.0% / 76.4% / 98.0% / 0.78 / 104.9 / 0.198` | | |
| `easy_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1012.25 / 82.7 / 1.000` | | |
| `easy_to_hard` | `base_policy` | `0.0% / 33.5% / 99.8% / 0.34 / 129.6 / 0.034` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `MAPPO v2` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_2^*$) lộ ra từ `v2` *(đầu vào cho `v2 → v3`)*:** *(Điền sau khi đọc log & `results_A.json` của `v2`)*
- **Bài học rút ra cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
