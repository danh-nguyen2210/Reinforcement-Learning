# Báo cáo Lesson Learned: `QMIX v4 → QMIX v5 (3-Step TD Return n_step=3)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v4` và chốt đúng 1 thay đổi duy nhất cho `v5`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v5`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v5`: Phân tích lỗi `QMIX v4` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `QMIX v4` (`qmix_v4`) → `QMIX v5` (`qmix_v5`)
- **1 Đòn bẩy duy nhất ở `v5`:** **Trục (D) Tối ưu hóa / Chân trời mục tiêu TD** — mở chân trời hoàn trả từ **`n_step = 1` sang `n_step = 3`** trong `Uint8RingBuffer.sample_nstep` *(giữ nguyên 100% mạng `AgentQ`, mạng trộn `QMIXMixer` đọc trạng thái toàn cục `(9, 9, 7)`, hệ số `aux_iql_coef = 0.2`, đối thủ `Self-Play PFSP-Lite`, tham số thưởng `dead=-1.0` và mọi siêu tham số khác của `v4`)*.
- **Kaggle Notebook `v5`:** [A_value_based_v5.ipynb](../../notebooks/value/A_value_based_v5.ipynb) · [minhviettran/a-value-based-v5](https://www.kaggle.com/code/minhviettran/a-value-based-v5) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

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

# PHẦN B — SAU KHI CHẠY XONG `QMIX v5`: So sánh với `QMIX v4` & Bài học

*(Đang chờ chạy `a-value-based-v5` trên Kaggle. Sau khi có kết quả mới lưu log nhẹ vào `runs/value_v5/` và điền Phần B.)*

## 5. So sánh thực tế `QMIX v5` vs `QMIX v4`

| Bài kiểm tra | Đối thủ | `QMIX v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `QMIX v5` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 99.6% / 0.0% / 1613.00 / 312.5 / 1.000` | | |
| `easy_to_easy` | `base_policy` | `100.0% / 98.6% / 47.8% / 2.06 / 178.2 / 0.951` | | |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 810.00 / 56.0 / 1.000` | | |
| `hard_to_hard` | `base_policy` | `46.0% / 68.6% / 69.6% / 0.99 / 428.6 / 0.467` | | |
| `easy_to_hard` | `random` | `100.0% / 98.9% / 0.0% / 4007.00 / 325.9 / 0.999` | | |
| `easy_to_hard` | `base_policy` | `88.0% / 92.8% / 51.9% / 1.79 / 323.3 / 0.845` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `QMIX v5` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_5^*$) lộ ra từ `v5` *(đầu vào cho `v5 → v6` nếu cần)*:** *(Điền sau khi đọc log & `results_A.json` của `v5`)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
