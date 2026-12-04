# Báo cáo Lesson Learned: `QMIX v4 → QMIX v5 (3-Step TD Return n_step=3)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v4` và chốt đúng 1 thay đổi duy nhất cho `v5`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v5`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v5`: Phân tích lỗi `QMIX v4` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `QMIX v4` (`qmix_v4`) → `QMIX v5` (`qmix_v5`)
- **1 Đòn bẩy duy nhất ở `v5`:** **Trục (D) Tối ưu hóa / Chân trời mục tiêu TD** — mở chân trời hoàn trả từ **`n_step = 1` sang `n_step = 3`** trong `Uint8RingBuffer.sample_nstep` *(giữ nguyên 100% mạng `AgentQ`, mạng trộn `QMIXMixer` đọc trạng thái toàn cục `(9, 9, 7)`, hệ số `aux_iql_coef = 0.2`, đối thủ `Self-Play PFSP-Lite`, tham số thưởng `dead=-1.0` và mọi siêu tham số khác của `v4`)*.
- **Kaggle Notebook `v5`:** [A_value_based_v5.ipynb](../../notebooks/value/A_value_based_v5.ipynb) · [minhviettran/a-value-based-v5](https://www.kaggle.com/code/minhviettran/a-value-based-v5) *(GPU T4)*
- **Trạng thái:** `REVERT` *(bác bỏ `n_step = 3`, giữ nền chuẩn `QMIX v4` (`KEEP`) để nhánh sang `QMIX v6`)*

## 2. Hiện trạng của `QMIX v4` *(từ độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.6%` | `0.0%` | `1613.00` | `312.5` | `1.000` |
| `easy_to_easy` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `98.6%` | `47.8%` | `2.06` | `178.2` | **`0.951`** |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.1%` | `810.00` | `56.0` | `1.000` |
| `hard_to_hard` | `base_policy` | `46.0%` | `0.0%` | **`54.0%`** | `68.6%` | `69.6%` | `0.99` | `428.6` | `0.467` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `98.9%` | `0.0%` | `4007.00` | `325.9` | `0.999` |
| `easy_to_hard` | `base_policy` | **`88.0%`** | `0.0%` | `12.0%` | `92.8%` | `51.9%` | `1.79` | `323.3` | **`0.845`** |

- **Ghi chú đường cong & nhật ký train (`qmix_v4_*_history.jsonl`, [training_curves.png](../../runs/value_v4/qmix_v4_training_curves.png)):**
  - `Easy` (`15` phút): `121,488 steps` (`135 steps/s`, `463` ván, `14,876` updates), mở Self-Play tại `step 13,000` (`phút 1.8`). Giải sạch bài `easy_to_easy` (`100.0%`) và kéo `easy_to_hard` zero-shot lên `88.0%`.
  - `Hard` (`40` phút): `315,920 steps` (`132 steps/s`, `1,477` ván, `39,126` updates), từng đạt đỉnh nội bộ `win20 = 0.95, kill20 = 96.3%, death20 = 21.5%` tại `step 274,000`, nhưng ở cuối buổi train bị cuốn vào chiến thuật nhấp lùi khiến `hard_to_hard` thua `54.0%` (`27/50` ván) trước `base_policy`.

## 3. Phân tích lỗi của `QMIX v4` *(Giải phẫu ca thua dễ hiểu → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  1. *Nghịch lý nội bộ `QMIX v4`:* Mạng `qmix_v4_easy.pt` (chỉ học `15` phút trên `Easy`) đem sang đánh `Hard` thắng `base_policy` **`88.0%`**, trong khi mạng `qmix_v4_hard.pt` (học `40` phút trực tiếp trên `Hard`) lại thua **`54.0%`** (`46.0%` thắng, `mean_len = 428.6` lượt).
  2. *Ca thua phụ ở `easy_to_hard` (`12.0%` thua):* Tỷ lệ quân chết còn ở mức `47.8% – 51.9%` và vẫn mất `6/50` ván trên `Hard`.

- **Chuỗi suy luận nhân quả 1 mạch (DFS kiểu con người dễ hiểu tìm nút thắt gốc $P_4^*$):**
  1. **Số đo bất thường của ca thua `H→H`:** Ngay ở pha chạm trán đầu tiên (`lượt 12 → 44` trên replay GIF cùng `EVAL_SEED = 2026_12_16`), `qmix_v4_easy` tiêu diệt `40` quân địch và chỉ mất `25` quân (`56` Đỏ vs `41` Xanh), còn `qmix_v4_hard` lại **mất tới `32` quân mà chỉ giết được `10` quân địch (`49` Đỏ vs `71` Xanh — lỗ mạng `1 : 3.2`)** rồi vỡ tan đội hình.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ (bệnh "nhát đòn, mới sứt máu đã quay đầu chạy"):**
     - Đo trực tiếp trên `215` khung hình lính tiền tuyến đứng sát mặt địch (`khoảng cách = 1`): khi mới trúng 1–2 nhát chém làm máu giảm về khoảng `60%` (`my_hp ≈ 0.62`), **`49.2%` hàng đầu của `qmix_v4_hard` không chịu chém trả mà quay lưng nhảy lùi 2 ô (`MOVE(-2, 0)` chiếm `22.3%`, lách dọc `26.9%`)**, chỉ chém trúng `41.9%` (đánh gió vào ô trống chỉ `1.7%`).
     - Theo mã C++ `GridWorld.cc` của môi trường, mỗi lượt game luôn **xử lý toàn bộ đòn chém (`attack_buffer`) trước rồi mới cho di chuyển (`move_buffers`) sau**. Do đó, lính tiền tuyến bấm nút bỏ chạy thì **vẫn ăn trọn nhát chém của địch ở ô cũ rồi mới lùi được**, vừa mất máu oan vừa trả lại `0` sát thương. Hàng đầu lùi làm hàng hai bị địch lấy đông hiếp ít nên cũng hoảng chạy theo dây chuyền, vỡ nát toàn quân.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_4^*$ — Cận thị do chỉ nhìn trước 1 bước `n_step = 1`):**
     Trong game này phải chém đủ **5 nhát** (`0.2` HP/nhát) địch mới chết để nhận thưởng lớn **`+5.0`**, còn 1 nhát chém lẻ chỉ được **`+0.18`** (`+0.0022` khi chia cho `81` quân). Khi mục tiêu TD chỉ nhìn trước đúng **1 lượt (`n_step = 1`)**:
     $$y^{(1)}_t = r_t + \gamma\,Q_{\text{tot}}^{\text{target}}(s_{t+1}, \mathbf{q}_{t+1})$$
     - Nếu lính tiền tuyến (`máu ~60%`) đứng lại chém ở lượt $t$: nó chỉ thấy `+0.18` ít ỏi, mà sang ngay lượt $t+1$ vẫn đứng sát mặt địch với `máu ~40%` (dễ chết bị phạt `-1.0`, chưa nhìn thấy cục thưởng `+5.0` ở lượt $t+2, t+3$).
     - Ngược lại nếu nó **nhảy lùi 2 ô** ở lượt $t$: sang ngay lượt $t+1$ quan sát của nó biến thành "đứng sau lưng đồng đội không có địch cạnh bên", được mạng `target` chấm điểm an toàn rất cao (`+3.85` so với `+2.09`), **che khuất hoàn toàn hậu quả xảy ra ở lượt $t+1, t+2$** là người đồng đội bị nó bỏ rơi vừa chết thay (`-1.0`) và địch hồi máu tràn lên tiếp!
  4. **Kiểm tra loại trừ *(Vì sao chọn `n_step = 3` thay vì Action Masking hay tăng `dead_penalty`?)*:**
     - *Loại trừ `Invalid-Action Masking`:* Khi đứng sát địch ở trận `H→H`, tỷ lệ đánh vào ô trống của `qmix_v4_hard` chỉ là **`1.7%`**, còn **`49.2%`** là bước di chuyển lùi hợp lệ — khóa nút đánh trượt hoàn toàn không ngăn được lính bỏ chạy.
     - *Loại trừ tăng `dead_penalty`:* Lính đang quá sợ chết nên mới nhảy lùi sớm ở `máu 60%`; phạt chết nặng hơn càng làm bệnh bỏ chạy trầm trọng thêm (như đã kiểm chứng ở `policy-v3`).

- **Thí nghiệm kiểm chứng tối thiểu:** Không cần chạy thêm probe trên Kaggle — phép đo trực tiếp trên `215` trạng thái giáp lá cà từ trọng số `.pt` và thứ tự thực thi trong `GridWorld.cc` đã chứng minh trọn vẹn $P_4^*$.

## 4. Kế hoạch sửa tối giản cho `QMIX v5`

- **1 thay đổi duy nhất đánh thẳng vào $P_4^*$ (giữ nguyên 100% `AgentQ`, `QMIXMixer`, `aux_iql_coef = 0.2`, `Self-Play PFSP-Lite`, thưởng `dead=-1.0` và mọi hyperparams của `v4`):**
  - Đổi đúng 1 tham số **`n_step = 1 → 3`** trong `VDN_CFG` và truyền vào `buf.sample_nstep(..., n_step=cfg['n_step'], ...)` (hàm `sample_nstep` trong `Cell 13` đã xử lý sẵn biên kết thúc ván `true_term` và loại bỏ ván cắt giờ `500` bước cho mọi `n_step` mà không rò rỉ qua `reset`):
    $$y^{(3)}_t = \sum_{s=0}^{2} \gamma^s R_{\text{team}, t+s} + \gamma^3 Q_{\text{tot}}^{\text{target}}(s_{t+3}, \mathbf{q}_{t+3}), \qquad y^{\text{ind},(3)}_{i,t} = \sum_{s=0}^{2} \gamma^s r_{i, t+s} + \gamma^3 m'_{i,t+3} Q_{\bar{\theta}}(o'_{i,t+3}, a^*_i)$$
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):** Hoàn trả nhiều bước `n_step = 3` (Sutton & Barto, 2018; chuẩn mực trong PyMARL QMIX) gộp trực tiếp kết quả thực của **3 lượt giao tranh liên tiếp** trước khi bootstrap: (i) khi cả hàng tiền tuyến cùng đứng lại dồn chém hạ gục mục tiêu trong 2–3 lượt, phần thưởng kết liễu lớn **`+5.0`** xuất hiện trực tiếp trong tổng thưởng thật thay vì bị nghẽn sau sai số ước lượng 1 bước; (ii) nếu lính tiền tuyến nhảy lùi ở lượt $t$ bỏ mặc đồng đội chết ở lượt $t+1, t+2$, khoản phạt đồng đội tử trận (`-1.0/81`) đi thẳng vào tổng thưởng thật 3 bước của `loss_qmix`, triệt tiêu ảo giác "trốn ra sau ăn điểm an toàn".
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (`n_step = 1 → 3`), giữ nguyên `22` cells, giữ nguyên kiến trúc `AgentQ` + `QMIXMixer` và contract TorchScript `load_policy()`.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay checkpoint ngoại sinh lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p` (`n_step = 3` chỉ cộng vòng lặp `3` phần tử trên mảng RAM có sẵn, giữ nguyên tốc độ `~130 steps/s`).
  - [x] Khắc phục trực tiếp bệnh vỡ tuyến trên `Hard` để nâng đồng thời cả Subtask A lẫn Subtask B ($S_B$).
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ tốc độ cao (`≥ 115 steps/s`) và `100%` thắng `Random`; kéo `hard_to_hard` vs `base_policy` bật mạnh từ `46.0%` trở lại vùng **`≥ 80%`** (vượt mốc `Mean Win = 78.0%` và `Mean S_B = 0.754` của `QMIX v4`, đồng thời giữ vững `E→E` và `E→H` ở vùng `≥ 85–100%`).
  - *Tiêu chí `REVERT`:* Nếu phương sai off-policy của `n_step = 3` ở đầu pha khám phá làm hỏng `Easy` (`E→E < 80%`) hoặc `hard_to_hard` vẫn `< 60%` (`Mean S_B ≤ 0.754`) → chốt `REVERT` về `QMIX v4` và kiểm tra cơ chế chọn lọc đối thủ `PFSP` / lưu checkpoint ổn định.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v4_to_v5.diff.md](../../diffs/value_v4_to_v5.diff.md) *(2 cells: `Cell 11, Cell 13` với `+5 / -5` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `QMIX v5`: So sánh với `QMIX v4` & Bài học từ kết quả `REVERT`

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-value-based-v5](https://www.kaggle.com/code/minhviettran/a-value-based-v5) vào [runs/value_v5/](../../runs/value_v5/).)*

## 5. So sánh thực tế `QMIX v5` (`n_step = 3`) vs `QMIX v4` (`n_step = 1`, `KEEP`)

### 5.1. Hiệu suất huấn luyện trong ngân sách ~55 phút (`3303.1s` vs `3301.7s`)

| Chỉ số huấn luyện | `QMIX v4` (`n_step = 1`, `KEEP`) | `QMIX v5` (`n_step = 3`, `REVERT`) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `Easy` (`15` phút) | `121,488 steps` (`135 sps`, `463` ván, `loss` cuối `0.0106`) | `125,960 steps` (`140 sps`, `586` ván, **`loss` cuối `0.0427`**) | Loss cuối cao gấp **`4.0×`**, trôi Q |
| `Hard` (`40` phút) | `315,920 steps` (`132 sps`, `1,477` ván, `loss` cuối `0.0200`) | `329,024 steps` (`137 sps`, `1,370` ván, **`loss` cuối `0.0435–0.070`**) | Loss cuối phình gấp **`2.2×–3.5×`** |
| Hành vi cận chiến (`ADJ_ENEMY`) trên `Hard` | `hit = 43.3%`, `retreatW = 22.3%`, `AIR_ATK = 1.7%` | **`hit = 75.2%` (`+31.9%`), `retreatW = 9.2%`, `AIR_ATK = 5.0%`** | Xóa nhát đòn nhưng nổ đánh gió `3×` |
| Trung bình 3 bài vs `base_policy` | **Mean Win `78.0%`** · **Mean $S_B = 0.754$** | `Mean Win 22.3%` · `Mean` $S_B = 0.263$ | **Tụt `-55.7%` Win $\rightarrow$ `REVERT`** |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v5` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 99.6% / 0.0% / 1613.00 / 312.5 / 1.000` | `100.0% / 100.0% / 0.1% / 810.00 / 105.1 / 1.000` | Nhanh hơn `3.0×` trước `Random` |
| `easy_to_easy` | `base_policy` | **`100.0% / 98.6% / 47.8% / 2.06 / 178.2 / 0.951`** | `5.0% / 61.7% / 95.6% / 0.65 / 450.4 / 0.106` | **Sập `-95.0%` Win trên `Easy`** |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 810.00 / 56.0 / 1.000` | `100.0% / 100.0% / 0.0% / 4050.00 / 47.8 / 1.000` | Dọn `Random` kỷ lục `47.8` lượt |
| `hard_to_hard` | `base_policy` | `46.0% / 68.6% / 69.6% / 0.99 / 428.6 / 0.467` | `46.0% (2% hòa) /` **`87.1%`** `/ 83.8% / 1.04 / 328.9 / 0.479` | **Kill `+18.5%`**, nhưng chết cũng tăng `+14.2%` |
| `easy_to_hard` | `random` | `100.0% / 98.9% / 0.0% / 4007.00 / 325.9 / 0.999` | `100.0% / 99.7% / 0.1% / 1009.75 / 190.6 / 1.000` | Giữ `100.0%` thắng |
| `easy_to_hard` | `base_policy` | **`88.0% / 92.8% / 51.9% / 1.79 / 323.3 / 0.845`** | `16.0% / 62.7% / 88.6% / 0.71 / 458.0 / 0.202` | **Sập `-72.0%` Win zero-shot** |

![Đường cong huấn luyện QMIX v5](../../runs/value_v5/qmix_v5_training_curves.png)

### 5.3. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/value_v5/`)

| `easy_to_easy` vs `base_policy` (`39–79`, lượt `500`) | `hard_to_hard` vs `base_policy` (`62–81`, lượt `358`) | `easy_to_hard` vs `base_policy` (`57–74`, lượt `500`) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/value_v5/qmix_v5_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/value_v5/qmix_v5_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/value_v5/qmix_v5_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF trong [runs/value_v5/](../../runs/value_v5/): [E→E vs Random](../../runs/value_v5/qmix_v5_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/value_v5/qmix_v5_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/value_v5/qmix_v5_replay_easy_to_hard_vs_random.gif).

## 6. Đối chiếu dự đoán & Chốt quyết định (`REVERT`)

- **Kết quả so với dự đoán Phần A:**
  1. *Về vi mô cận chiến (đúng nửa đầu giả thuyết):* Chạy trực tiếp trọng số `qmix_v5_hard_state.pt` xác nhận `n_step = 3` **đã triệt tiêu đúng bệnh nhát đòn nhảy lùi** — tỷ lệ chém trúng khi đứng sát địch (`ADJ_ENEMY`) vọt từ `43.3% → 75.2%` (`retreatW` giảm mạnh từ `22.3% → 9.2%`), kéo sát thương `kill_pct` trên `hard_to_hard` từ **`68.6% → 87.1%`** (`+18.5%`) và rút ngắn trận đấu `100` lượt (`428.6 → 328.9`).
  2. *Về vĩ mô & tác dụng phụ off-policy (chạm đúng tiêu chí `REVERT` đã tiên lượng ở Phần A):* Đúng như rủi ro đã rào trước ở mục 4 (`E→E < 80%` hoặc `Mean S_B ≤ 0.754`), phương sai hoàn trả 3 bước không hiệu chỉnh off-policy làm `Optimization loss` cuối pha `eps = 0.05` phình ngược gấp `3–4×` (`0.0106 → 0.0427` trên `Easy`; `0.0200 → 0.070` trên `Hard`), kéo sập `easy_to_easy` từ `100.0% → 5.0%` và giữ `hard_to_hard` dậm chân ở `46.0%`.
- **Chốt:** **`REVERT` dứt khoát về nền chuẩn `QMIX v4` (`KEEP`, `100.0% / 46.0% / 88.0%`, `n_step = 1`)** — giữ nguyên nhật ký `v5` làm bằng chứng thực nghiệm đối chứng âm (negative ablation) cho báo cáo IEEE.

## 7. Giải phẫu nguyên nhân `v5` thất bại & Nút thắt gốc thật sự ($P_5^*$) trên nền `QMIX v4` để lên `QMIX v6`

Kết hợp hai lát cắt thực nghiệm của `QMIX v4` và `QMIX v5` (đo trực tiếp trên trọng số `.pt` và đối chứng sang bước nhảy `MAPPO v2 → MAPPO v4` đạt `100% / 100% / 100%`) bóc trần nguyên nhân thật sự theo một mạch cực kỳ sáng rõ:

1. **Tại sao `n_step = 3` (`v5`) lại làm hỏng `Easy` và bơm lỗi đánh gió tăng vọt `3×–21×`?**
   - Đo trực tiếp trên trọng số `qmix_v5`: ngay khi đứng sát địch (`ADJ_ENEMY`), tỷ lệ **chém nhầm vào ô trống bên cạnh (`AIR_ATK`)** tăng gấp **`21×`** trên `Easy` (`0.4% → 8.4%`) và **`3×`** trên `Hard` (`1.7% → 5.0%`); lúc đang tiến quân (`VIEW_NO_ADJ`), `AIR_ATK` vẫn chiếm tới **`16.5%`**.
   - Lý do rất đời thường: khi gộp tổng thưởng 3 lượt liên tiếp `r_t + r_{t+1} + r_{t+2}` trên bộ nhớ Replay off-policy, nếu ở lượt 1 lính **lỡ tay chém gió vào không khí** hoặc **bước bừa vào ô `red_zone`**, nhưng ở lượt 2–3 đồng đội bên cạnh (hoặc chính nó) ăn được mạng **`+5.0`**, thì công thức 3 bước **thưởng oan luôn cục `+5.0` đó cho cả cú chém gió ở lượt 1**! Với `81` quân cùng khám phá $\epsilon$-greedy ($(0.95)^{162} = 0.025\%$ xác suất cả đội không nhiễu trong 2 bước trung gian), tín hiệu bị nhòe làm lính vừa hay chém trượt vừa lao thẳng xuyên qua `red_zone` trung tâm trên `Easy` (`100% → 5%`).

2. **Quay về nền sạch `QMIX v4` (`n_step = 1`): Điều gì thực sự đã làm `qmix_v4_hard` bị xé lẻ đội hình và định giá ảo bước nhảy lùi `MOVE(-2, 0)`?**
   Nhìn lại số đo vi mô của chính `QMIX v4` (chưa khóa các nút hành động bất khả thi trong `AgentQ`):
   - **Thứ nhất — Xé nát đội hình từ lúc hành quân:** Ngay ở `lượt 0` xuất phát của `qmix_v4_hard`, có **`9/81` lính (`11.1%`) đứng khựng tại chỗ vung kiếm đánh không khí `ATK(1,1)`**, và suốt quá trình tiếp cận địch ở cự ly `2..6` ô (`72.1%` thời lượng giao tranh), **`11.7%` lính `qmix_v4_hard` (và `23.2%` lính `qmix_v4_easy`) đứng khựng đánh vào ô trống mỗi lượt**! Chính vì hơn 1/10 quân bị khựng lại dọc đường nên hàng đầu của `qmix_v4_hard` lao vào tâm địch lẻ tẻ, bị lấy đông hiếp ít trước khi hàng sau kịp tới.
   - **Thứ hai — Điểm mù "Q ảo của đòn đánh gió" bơm phồng giá trị bước nhảy lùi (`Double-Q Phantom Bootstrap`):** Khi lính tiền tuyến ở cự ly `1` nhảy lùi 2 ô `MOVE(-2, 0)`, sang lượt kế tiếp nó rơi vào cự ly `2..3` ô (`không có địch sát cạnh`, cả 8 nút đánh `13..20` đều vô hiệu). Thế nhưng vì `AgentQ` chưa khóa 8 nút đánh vô hiệu đó, phép lấy cực đại `next_a = online(next_obs).argmax(-1)` trong mục tiêu TD 1 bước lại **chọn trúng nút đánh gió vô hiệu trên `11.7%–23.2%` trạng thái tiếp cận** (ví dụ `Q_atk = +4.14 > Q_moveE = +3.66` ở cự ly 2 ô) — trực tiếp **thổi phồng điểm an toàn ảo của trạng thái sau khi nhảy lùi**!
   - **Thứ ba — Nhiễu khám phá `38%` & đối thủ tự đấu yếu:** Suốt `60%` thời gian train đầu (`eps: 1.0 → 0.05`), hơn `94%` số bước quanh lính không có địch sát cạnh nhưng bộ chọn ngẫu nhiên vẫn bốc vào `8/21` (`38.1%`) nút đánh không khí, đồng thời các bản sao đối thủ trong `pool` cũng tự khựng `11–23%` dọc đường thay vì giữ khối đặc như `base_policy`.

3. **Định hướng 1 đòn bẩy duy nhất cho `QMIX v6` (nhánh trực tiếp từ nền chuẩn `QMIX v4` `KEEP`, giữ `n_step = 1`):**
   - **Trục (C) Kiến trúc đầu ra `AgentQ`:** Tích hợp **`Invalid-Action Masking`** trực tiếp trong `AgentQ` (khóa các bước đâm tường và khóa 8 nút đánh `13..20` khi ô kề cạnh không có địch `obs[..., 3] <= 0.5`, đồng thời chỉ lấy mẫu khám phá $\epsilon$-greedy trên các hành động hợp lệ để `chosen` không bao giờ bốc phải ô bị khóa).
   - *Đối chứng chéo trực tiếp với nhánh Policy:* Chính đòn bẩy duy nhất này khi gắn lên `MAPPO v2` đã tạo ra **`MAPPO v4` (`100.0% / 100.0% / 100.0%` trước `base_policy`)** nhờ đồng thời xóa `100%` nhịp khựng dọc đường, xóa `100%` Q ảo của nút đánh gió trong `argmax` mục tiêu `n_step = 1`, và biến toàn bộ kho đối thủ Self-Play thành đội hình đặc không đánh trượt.

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Trong MARL 81 tác tử off-policy, `n_step = 3` không có hiệu chỉnh tầm quan trọng gây hiện tượng *gán công trạng nhầm xuyên bước* (False Multi-Step Credit):** Dù `n_step = 3` kéo sát thương cận chiến trên `Hard` tăng `+18.5%` (`68.6% → 87.1%`), việc cộng dồn thưởng `+5.0` của đồng đội ở bước sau cho hành động đánh gió hoặc dẫm `red_zone` ở bước trước làm nổ `loss` gấp `3–4×` và sập chính sách trên `Easy`.
2. **Kỷ luật `REVERT` giữ nguyên tính đơn điệu của chuỗi cải tiến:** Nhờ đối chiếu nghiêm ngặt với tiêu chí bác bỏ đã viết trước ở Phần A, ta không chồng sửa chữa lên nền nhiễu `v5` mà quay về đúng nền sạch `QMIX v4` (`Mean Win 78.0%`, `n_step = 1`).
3. **Các hành động bất khả thi vật lý gây hại kép trong Value-Based Q-learning:** Khác với Policy Gradient (chỉ làm loãng xác suất lấy mẫu), trong QMIX/DQN các nút đánh không khí không bị khóa còn được chọn nhầm bởi toán tử `max` ở trạng thái kế tiếp (`Double-Q target`), trực tiếp làm sai lệch giá trị bootstrap của các bước di chuyển lùi.
