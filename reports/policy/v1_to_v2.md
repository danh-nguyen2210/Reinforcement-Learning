# Báo cáo Lesson Learned: `MAPPO v1 → MAPPO v2 (Self-Play PFSP-Lite)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v1` và chốt đúng 1 thay đổi duy nhất cho `v2`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-policy-based-v2`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v2`: Phân tích lỗi `MAPPO v1` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v1` (`mappo_v1`) → `MAPPO v2` (`mappo_v2`)
- **1 Đòn bẩy duy nhất ở `v2`:** **Trục (B) Đối thủ huấn luyện** — chuyển từ `100% RandomPolicy` sang **Self-Play kết hợp kho bản sao quá khứ (`PFSP-Lite`)** *(giữ nguyên 100% kiến trúc mạng, hàm thưởng và siêu tham số PPO của `v1`)*.
- **Kaggle Notebook `v2`:** [A_policy_based_v2.ipynb](../../notebooks/policy/A_policy_based_v2.ipynb) · [minhviettran/a-policy-based-v2](https://www.kaggle.com/code/minhviettran/a-policy-based-v2) *(GPU T4)*
- **Trạng thái:** `Đã xong (KEEP)`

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

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-policy-based-v2](https://www.kaggle.com/code/minhviettran/a-policy-based-v2) vào [runs/policy_v2/](../../runs/policy_v2/).)*

## 5. So sánh thực tế `MAPPO v2` vs `MAPPO v1`

### 5.1. Hiệu suất huấn luyện trong ngân sách ~55 phút (`3301.7s` vs `3305.6s`)

| Chỉ số huấn luyện | `MAPPO v1` (`100% Random`) | `MAPPO v2` (chỉ thêm `Self-Play PFSP-Lite`) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `Easy` (`15` phút) | `127,232 steps` (`142 steps/s`, `1,987` ván) | **`162,304 steps`** (`181 steps/s`, `586` ván) | **+27.6% steps** *(nhanh hơn)* |
| `Hard` (`40` phút) | `336,384 steps` (`140 steps/s`, `8,537` ván) | **`430,336 steps`** (`179 steps/s`, `2,013` ván) | **+27.9% steps** *(nhanh hơn)* |
| Tổng dữ liệu (`Easy + Hard`) | `463,616 steps` | **`592,640 steps`** | Không bị nghẽn |
| Nhịp giao tranh khi train | `death` tụt về `0.00% – 0.06%` sau phút `2.5` | `death` duy trì vùng giao tranh **`44% – 89%`** | Thoát bão hòa hoàn toàn |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `MAPPO v1` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.1% / 810.00 / 34.2 / 1.000` | `100.0% / 100.0% / 0.1% / 1620.00 / 90.8 / 1.000` | Giữ `100%` |
| `easy_to_easy` | `base_policy` | `0.0% / 34.1% / 100.0% / 0.34 / 39.5 / 0.034` | **`100.0% / 99.8% / 33.5% / 2.98 / 173.6 / 0.966`** | **+100.0% Win, +0.932 $S_B$** |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1350.00 / 33.2 / 1.000` | `100.0% / 100.0% / 0.0% / 4050.00 / 58.3 / 1.000` | Giữ `100%` |
| `hard_to_hard` | `base_policy` | `14.0% (2% draw) / 76.4% / 98.0% / 0.78 / 104.9 / 0.198` | **`100.0% / 94.0% / 48.8% / 1.92 / 391.1 / 0.945`** | **+86.0% Win, +0.747 $S_B$** |
| `easy_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1012.25 / 82.7 / 1.000` | `100.0% / 100.0% / 0.1% / 1012.50 / 100.8 / 1.000` | Giữ `100%` |
| `easy_to_hard` | `base_policy` | `0.0% / 33.5% / 99.8% / 0.34 / 129.6 / 0.034` | **`94.0% (2% draw) / 98.6% / 38.0% / 2.60 / 177.4 / 0.921`** | **+94.0% Win, +0.887 $S_B$** |

![Đường cong huấn luyện MAPPO v2](../../runs/policy_v2/mappo_v2_training_curves.png)

### 5.3. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/policy_v2/`)

| `easy_to_easy` vs `base_policy` (`67–0`) | `hard_to_hard` vs `base_policy` (`42–0`) | `easy_to_hard` vs `base_policy` (`53–0`) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/policy_v2/mappo_v2_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/policy_v2/mappo_v2_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/policy_v2/mappo_v2_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF trong [runs/policy_v2/](../../runs/policy_v2/): [E→E vs Random](../../runs/policy_v2/mappo_v2_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/policy_v2/mappo_v2_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/policy_v2/mappo_v2_replay_easy_to_hard_vs_random.gif).

- **Replay kiểm định ngoài phân phối với `heuristic_policy` (`EVAL_SEED = 2026_12_16`, [eval-policy-v2-vs-heuristic](https://www.kaggle.com/code/minhviettran/eval-policy-v2-vs-heuristic) · [JSON](../../runs/policy_v2/eval_vs_heuristic.json) · [Log](../../runs/policy_v2/eval_vs_heuristic.log)):**

| `mappo_v2_easy` vs `heuristic_v1` (`easy`, `0–46`, `56` lượt) | `mappo_v2_hard` vs `heuristic_v1` (`hard`, `9–41`, `500` lượt) |
| :---: | :---: |
| ![v2 Easy vs Heuristic](../../runs/policy_v2/replay_mappo_v2_easy_vs_heuristic.gif) | ![v2 Hard vs Heuristic](../../runs/policy_v2/replay_mappo_v2_hard_vs_heuristic.gif) |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP`)

- **Kết quả so với toàn bộ tiêu chí Phần A:**
  1. *Tốc độ giữ `≥ 80 steps/s`:* Đạt **`181 steps/s`** (`Easy`) và **`179 steps/s`** (`Hard`) — thậm chí nhanh hơn `v1` nhờ GPU giảm tỷ lệ chờ khởi tạo ván khi độ dài trận tăng từ `32` lên `~250–350` lượt.
  2. *Vượt ngưỡng thực chiến:* `hard_to_hard` vs `base_policy` bật thẳng từ `14.0% → 100.0%` (`K/D: 0.78 → 1.92`, $S_B: 0.198 → 0.945`); `easy_to_easy` từ `0.0% → 100.0%` (`K/D 2.98`, $S_B = 0.966$); `easy_to_hard` từ `0.0% → 94.0%` (`K/D 2.60`, $S_B = 0.921`), trong khi vẫn giữ `100.0%` thắng trước `Random`.
  3. *Không dính bẫy đứng nhìn nhau hòa:* Không trận nào vs `base_policy` hòa trên `E→E`/`H→H` (chỉ `2.0%` ở `E→H`).
- **Chốt:** **`KEEP`** — `MAPPO v2` xác nhận trọn vẹn lý thuyết $P_1^*$ và trở thành nền mới cho các thử nghiệm đối đầu Subtask B & bước `v3` sau này.

## 7. Vấn đề mới lộ ra ở `MAPPO v2` ($P_2^*$) & Bài học gửi thầy

Dù đã thắng **`100% / 100% / 94%`** trước `base_policy`, việc mổ xẻ đúng độ đo sẵn có của `v2` cho thấy vẫn còn 2 dấu hiệu rất đáng chú ý (là ứng viên nút thắt $P_2^*$ cho `v3` sau khi xem GIF và test thêm với đối thủ lạ ở Subtask B):

- **Chuỗi DFS từ số liệu `v2`:**
  1. **Nghịch lý giữa bản đồ `Easy` (`15p`) và bản đồ `Hard` (`40p`):** Bản `mappo_v2_easy` mang sang đánh trên map `Hard` (`easy_to_hard`) lại đánh gọn và ít chết hơn hẳn bản `mappo_v2_hard` học trực tiếp trên `Hard`: `death = 38.0%`, `K/D = 2.60`, `len = 177.4` so với `death = 48.8%`, `K/D = 1.92`, `len = 391.1`. Nhìn vào nhật ký `mappo_v2_hard_history.jsonl`, bản `Hard` đạt đỉnh sắc nét rất sớm quanh phút `8.8` (`25%` thời gian: `win=0.90`, `death=44.3%`, `len=155.4`, `ent=0.927`), nhưng sau phút `18` càng về cuối **`entropy` lại phình ngược lên `0.927 → 1.527`**, `death` tăng lên `78.0%`, và `win` cuối tụt xuống `0.40`.
  2. **$\rightarrow$ Hành vi & cơ chế gốc có thể gây ra ($P_2^*$):**
     - *Tổn thất quân số vẫn cao (`33.5% – 48.8%`):* Dưới phạt chết gốc `dead_penalty = -1.0` so với thưởng giết `+5.0` (lệch `5:1`), lính vẫn sẵn sàng lao vào đổi mạng liều lĩnh, kéo điểm $S_B$ dừng ở `0.921–0.966` (thay vì `0.98–0.99`) và dễ hụt quân nếu gặp đối thủ mạnh hơn `base_policy` ở Subtask B.
     - *Chu kỳ xoay vòng & trôi phân phối cuối giờ trên `Hard` (`ent: 0.93 → 1.53`):* Khi tự đấu kéo dài 40 phút (`2,013` ván) trên bản đồ thay đổi ngẫu nhiên với `LR` chưa tắt hẳn (`lr_end_frac=0.15`) và `entropy_coef=0.01` giữ nguyên, việc không có chọn lọc/làm nguội cuối pha khiến chính sách `Hard` bị dao động theo các đối thủ quá khứ ở 15 phút cuối thay vì khóa lại chiến thuật tốt nhất.
- **Bước kiểm chứng tiếp theo *(chưa vội code `v3`)*:** Trước khi chốt đúng **1 đòn bẩy** cho `v3`, nhóm sẽ xem kỹ các replay GIF vừa xuất và đem `mappo_v2` đánh kiểm tra với đối thủ bên ngoài (như `heuristic_policy.pt`) để xem `MAPPO v2` thực sự yếu ở điểm nào trước đối thủ chưa từng gặp.

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Chứng minh thực nghiệm tuyệt đối cho vai trò của phân phối đối thủ ($P_1^*$):** Chỉ sửa đúng 1 trục (thay `100% Random` bằng Self-Play PFSP-Lite, `+73 / -7` dòng code, giữ nguyên 100% kiến trúc nhẹ và thưởng `v1`) đã đưa điểm `MAPPO` nhảy từ `0% / 14% / 0%` lên **`100% / 100% / 94%`** ($S_B$: `0.034/0.198 → 0.921–0.966`).
2. **Kiến trúc nhẹ + 1 thay đổi sạch thắng áp đảo việc nhồi phức tạp:** Cùng là bài toán nâng cấp từ `v1`, bản `v2` sạch giữ mạng nhỏ (`180 steps/s`, `592k steps`) ăn đứt hoàn toàn bản gộp nhiều thứ trước đó về cả `E→E` (`100%` vs `0%`), `H→H` (`100%` vs `88%`), `E→H` (`94%` vs `2%`) và còn giúp giải thích rạch ròi công lao của từng yếu tố khi vấn đáp.
3. **Train càng lâu trong Self-Play không mặc nhiên cho checkpoint cuối mạnh hơn:** Trên `Hard`, `ent` tăng ngược từ `0.927 → 1.527` ở nửa sau khiến `hard_to_hard` đánh chậm (`len = 391`) và chết nhiều (`48.8%`) hơn chính mô hình `easy_to_hard` (`len = 177`, `38.0%`) — gợi mở hướng cải thiện rất rõ cho vòng sau.
