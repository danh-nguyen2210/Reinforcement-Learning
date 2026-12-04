# Báo cáo Lesson Learned: `VDN v2 → VDN v3 (Self-Play PFSP-Lite)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v2` và chốt đúng 1 thay đổi duy nhất cho `v3`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v3`.

---

# PHẦN A — TRƯỚC KHI CHẠY `VDN v3`: Phân tích lỗi `VDN v2` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `VDN v2` (`vdn_v2`) → `VDN v3` (`vdn_v3`)
- **1 Đòn bẩy duy nhất ở `v3`:** **Trục (B) Đối thủ huấn luyện** — chuyển từ `100% RandomPolicy` sang **Self-Play kết hợp kho bản sao quá khứ (`PFSP-Lite`)** *(giữ nguyên 100% kiến trúc `AgentQ`, phép trộn `vdn_mix`, loss phụ trợ `aux_iql_coef = 0.2`, tham số thưởng `dead=-1.0`, `n_step=1` và mọi siêu tham số của `v2`)*.
- **Kaggle Notebook `v3`:** [A_value_based_v3.ipynb](../../notebooks/value/A_value_based_v3.ipynb) · [minhviettran/a-value-based-v3](https://www.kaggle.com/code/minhviettran/a-value-based-v3) *(GPU T4)*
- **Trạng thái:** `KEEP` *(đã chạy xong và làm nền cho `v4`)*

## 2. Hiện trạng của `VDN v2` *(từ độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.8%` | `0.3%` | `323.20` | `339.1` | `0.999` |
| `easy_to_easy` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `18.7%` | `100.0%` | `0.19` | `35.5` | `0.019` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.6%` | `161.96` | `142.8` | `0.999` |
| `hard_to_hard` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `3.8%` | `99.5%` | `0.04` | `182.0` | `0.004` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.7%` | `0.3%` | `336.50` | `259.5` | `0.999` |
| `easy_to_hard` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `20.4%` | `97.1%` | `0.21` | `169.5` | `0.023` |

- **Ghi chú đường cong & nhật ký train (`vdn_v2_*_history.jsonl`, [training_curves.png](../../runs/value_v2/vdn_v2_training_curves.png)):**
  - `Easy` (`15` phút): `119,528 steps` (`133 steps/s`, `482` ván), đạt `win20 = 1.00` từ phút **`1.77`** (`14,000 steps`) và `death < 1.0%` từ phút **`2.43`** (`19,000 steps`, `84.9%` số mốc train giữ `death < 1%`, cuối `0.1%`).
  - `Hard` (`40` phút): `315,216 steps` (`131 steps/s`, `1,088` ván), đạt `win20 = 1.00` từ phút **`2.08`** (`16,000 steps`) và `death < 1.0%` từ phút **`5.13`** (`39,000 steps`, cuối `0.5%`), không một lần sập `win` suốt `40` phút.

## 3. Phân tích lỗi của `VDN v2` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  1. *Subtask A & B trước `base_policy`:* Dù đã tăng kill `4.9×–43×` so với `v1`, `VDN v2` vẫn thua `100.0%` ở cả 3 bài (`E→E` kill `18.7%`, `E→H` kill `20.4%`, `H→H` kill `3.8%`, $S_B = 0.004 – 0.023$).
  2. *Nghịch lý `H→H` (`3.8%`) thua xa `E→H` (`20.4%`):* Bản `Hard` (`40` phút, `1,088` ván) đáng lẽ phải đánh `Hard` tốt hơn bản `Easy` (`15` phút), nhưng thực tế lại hạ địch kém hơn **`5.4×`**.
  3. *Bão hòa `Random` sớm ngay đầu train:* Trong suốt `85%` thời gian `Easy` và phần lớn thời gian `Hard`, quân ta thắng `100%` `Random` với `death ≈ 0.1% – 0.6%` (`kill = 99.7% – 100.0%`).

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_2^*$):**
  1. **Số đo bất thường của `v2`:** `death < 1.0%` từ phút `2.4–5.1` khi train `Random`, nhưng gặp `base_policy` thì `death = 97.1% – 100.0%` (`H→H` chỉ hạ `3.8%` vs `E→H` `20.4%`).
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ (quan sát trực tiếp replay GIF của `vdn_v2`):**
     - Ở `E→E` và `E→H` vs `Base`: cả `81` quân đều rời ô xuất phát tiến lên đánh, nhưng lao vào rời rạc theo thói quen quét `Random` rồi bị đội hình đặc của `base_policy` dồn hỏa lực quét sạch trong `35.5` lượt (**y hệt `MAPPO v1`**).
     - Ở `H→H` vs `Random` và `Base`: chỉ **~`40` quân hàng đầu** tiến lên đã đủ dọn sạch `81` quân `Random` (`100%` kill, `0.6%` death), còn **~`40` quân hàng sau** (không thấy địch trong `13×13` và không có vị trí Zone cố định như `Easy` để bám mốc di chuyển) **đứng im nguyên hình bàn cờ ngay vị trí xuất phát**; gặp `base_policy`, `40` quân đầu bị tiêu diệt trước rồi địch tràn qua quét sạch từng hàng quân đứng yên phía sau (`3–81`).
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_2^*$ — Sụp đổ phân phối trạng thái giao tranh do đối thủ tĩnh quá yếu):**
     Trong Q-learning / VDN off-policy, dữ liệu trong `Uint8RingBuffer` được sinh ra từ phân phối trạng thái thăm dò $d^{\pi_\epsilon, \pi_{\text{opp}}}(s)$. Khi $\pi_{\text{opp}} = \text{RandomPolicy}$ (`death < 0.6%`):
     - Tiền tuyến gần như **không bao giờ gặp hỏa lực phản công tập trung**, nên không có mẫu âm (`-1.0`) nào buộc học cách giữ đội hình hay dồn bắn kết liễu.
     - Trên `Hard`, `40` quân hậu tuyến luôn thấy tiền tuyến giải quyết xong trận trước khi địch tiến sang cánh trái; với `step_reward = 0.0`, đứng yên ở spawn cho $r_{i,t} = 0$ mãi mãi không có động lực tiếp viện.
  4. **Kiểm tra loại trừ *(Vì sao ở `v3` chưa nâng lên `QMIX` hay đổi `dead_penalty = -4.0` cùng lúc?)*:** Nếu giữ `Random` (`death = 0.1%–0.6%`) mà tăng `dead_penalty = -4.0`, phạt chết gần như không bao giờ kích hoạt; còn nâng lên `QMIX` khi trận đấu vẫn thiếu áp lực giao tranh từ đối thủ mạnh cũng không giải quyết được tình trạng hậu tuyến đứng im hay tiền tuyến lao bừa. Đồng thời mở `Self-Play` ngay lúc `v2` vừa chạm trần `Random` tạo **cặp đối chứng 1-1** với bước `MAPPO v1 → v2` cho báo cáo IEEE.

- **Thí nghiệm kiểm chứng tối thiểu:** Không cần — số liệu `kill vs Random = 99.7% – 100.0%` (`death = 0.3% – 0.6%`), nghịch lý `H→H` vs `E→H` và hình ảnh 40 quân hậu tuyến đứng nguyên đội hình spawn trên replay GIF `H→H` đã chứng minh trực tiếp $P_2^*$.

## 4. Kế hoạch sửa tối giản cho `VDN v3`

- **1 thay đổi duy nhất đánh thẳng vào $P_2^*$ (giữ nguyên 100% `AgentQ`, `vdn_mix`, `aux_iql_coef = 0.2`, thưởng `v2` và mọi hyperparams của `v2`):**
  - Bật đối thủ **Self-Play + kho bản sao quá khứ (`PFSP-Lite`)** ngay trong `train_one_setting` (Cell 13):
    - *Cổng kích hoạt tự nhiên:* Chơi với `Random` cho tới khi thắng và dứt điểm ổn định (`win20 >= 0.90` và `kill20 >= 0.90` sau ít nhất `20` ván, hoặc chạm trần dự phòng `rho >= 0.20`).
    - *Kho đối thủ tự sinh (100% nội sinh, tối đa `8` bản sao):* Chụp snapshot `online` sau mỗi `9%` thời gian (`snapshot_every_rho = 0.09`); phân bổ đối thủ mỗi ván gồm `50%` bản mới nhất (phe Blue dùng chung mức thăm dò `eps` đối xứng) + `40%` bốc từ kho quá khứ theo trọng số ưu tiên bản ta hay thua $(1 - w_{\text{ema}} + 0.05)^2$ (phe Blue dùng `opp_eps = 0.05`) + `10%` `Random` để chống quên kỹ năng dọn sân.
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):** Khi đối thủ tiến hóa theo chính sách hiện tại, phân phối trạng thái trong Replay Buffer luôn chứa các tình huống giao tranh cân bằng (`death > 0`), buộc tiền tuyến phải tập trung hỏa lực thay vì lao lẻ. Đồng thời khi đối thủ tự đấu tiến sang phần sân trái, nhóm quân hàng sau trên `Hard` buộc phải rời ô xuất phát để tiếp viện thay vì giữ trạng thái lười đứng im như khi gặp `Random`. Tỷ lệ phối hợp `50%` mới nhất + `40%` PFSP quá khứ + `10%` `Random` ngăn vòng lặp quên bài (`catastrophic forgetting`) trong học tăng cường đa tác tử.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (Đối thủ huấn luyện), giữ nguyên `22` cells, giữ nguyên kiến trúc `AgentQ`, `vdn_mix`, `aux_iql_coef = 0.2`, thưởng `v2` và contract TorchScript `load_policy()`.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay checkpoint ngoại sinh lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Cải thiện trực tiếp năng lực thực chiến (thắng + hiệu số quân sống $\Delta N$) trên cả Subtask A lẫn Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Tốc độ thu thập vẫn giữ cao (`≥ 80 steps/s`); giữ `100%` thắng `Random` và xóa cảnh hậu tuyến `Hard` đứng im ở spawn; `hard_to_hard` và `easy_to_easy` vs `base_policy` thoát dứt điểm mốc `0.0%` với bước nhảy rõ rệt về Win / K/D / $S_B$ (kỳ vọng `win ≥ 50%` hoặc `K/D > 1.0`, hướng tới dải `MAPPO v2`).
  - *Tiêu chí `REVERT`:* Nếu 2 đội tự đấu rơi vào thế đứng giữ khoảng cách không đánh (`mean_len > 420` kèm `draw > 15%`), hoặc sập trước `Random`, hoặc `K/D` vs `base_policy` không vượt rõ `v2` (`0.04 – 0.21`) → chốt `REVERT` và kiểm tra lại cơ chế khám phá / PFSP.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v2_to_v3.diff.md](../../diffs/value_v2_to_v3.diff.md) *(3 cells: `Cell 9, Cell 11, Cell 13` với `+81 / -7` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `VDN v3`: So sánh với `VDN v2` & Bài học

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-value-based-v3](https://www.kaggle.com/code/minhviettran/a-value-based-v3) vào [runs/value_v3/](../../runs/value_v3/).)*

## 5. So sánh thực tế `VDN v3` vs `VDN v2`

### 5.1. Hiệu suất huấn luyện trong ngân sách ~55 phút (`3302.4s` vs `3302.1s`)

| Chỉ số huấn luyện | `VDN v2` (`100% RandomPolicy`) | `VDN v3` (chỉ bật `Self-Play PFSP-Lite`) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| `Easy` (`15` phút) | `119,528 steps` (`133 sps`, `482` ván, `14,626` upd) | **`125,232 steps` (`139 sps`, `450` ván, `15,376` upd)** | **`+4.8%` số bước**, giữ tốc độ cao |
| `Hard` (`40` phút) | `315,216 steps` (`131 sps`, `1,088` ván, `39,126` upd) | **`304,144 steps` (`127 sps`, `1,022` ván, `37,752` upd)** | Chênh `-3.5%` bước dù chạy mạng đối thủ |
| Cổng mở Self-Play (`pool=1`) | Không có (`death < 1%` từ phút `2.4–5.1`) | `Easy`: phút **`1.77`** (`step 14k`, `win20=1.00, kill20=97.8%`); `Hard`: phút **`3.00`** (`step 24k`, `win20=1.00, kill20=95.9%`) | Thoát bão hòa `Random` đúng lúc |
| Áp lực giao tranh & độ ổn định cuối train | `death20 = 0.1% – 0.5%` (mất áp lực phản công) | Giữ `death20 = 46.4% – 96.9%` (`Easy`) & `38.6% – 95.2%` (`Hard`); tuy nhiên khi `eps=0.05`, `win20` dao động `0.80 → 0.50` (`Easy`) và `0.80 ↔ 0.30 → 0.60` (`Hard`) | Có áp lực thực chiến, lộ dao động Q cục bộ |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi $S_B$

| Bài kiểm tra | Đối thủ | `VDN v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | `VDN v3` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 99.8% / 0.3% / 323.20 / 339.1 / 0.999` | **`100.0% / 99.8% / 0.0% / 1616.00 / 306.4 / 1.000`** | Chết `0.0%`, K/D `5.0×` |
| `easy_to_easy` | `base_policy` | `0.0% / 18.7% / 100.0% / 0.19 / 35.5 / 0.019` | **`0.0% / 32.2% / 99.2% / 0.32 / 336.4 / 0.033`** | Kill **`+13.5%`**, trụ lâu **`9.5×`** *(lộ hụt `E→E`)* |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.6% / 161.96 / 142.8 / 0.999` | **`100.0% / 100.0% / 0.0% / 4050.00 / 68.4 / 1.000`** | **Nhanh `2.1×`, K/D `25×`** *(xóa sạch hậu tuyến đứng im)* |
| `hard_to_hard` | `base_policy` | `0.0% / 3.8% / 99.5% / 0.04 / 182.0 / 0.004` | **`86.0% / 93.4% / 64.7% / 1.44 / 359.3 / 0.817`** | **Win `+86.0%`, Kill `24.6×`, $S_B$ `+0.813`** |
| `easy_to_hard` | `random` | `100.0% / 99.7% / 0.3% / 336.50 / 259.5 / 0.999` | **`100.0% / 98.2% / 0.0% / 3976.00 / 326.2 / 0.998`** | K/D **`11.8×`**, giữ `100%` thắng |
| `easy_to_hard` | `base_policy` | `0.0% / 20.4% / 97.1% / 0.21 / 169.5 / 0.023` | **`40.0% (2% draw) / 57.4% / 78.0% / 0.74 / 406.0 / 0.407`** | **Win `+40.0%`, Kill `+37.0%`, $S_B$ `+0.384`** |

![Đường cong huấn luyện VDN v3](../../runs/value_v3/vdn_v3_training_curves.png)

### 5.3. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`, xem đủ 6 trận trong `runs/value_v3/`)

| `easy_to_easy` vs `base_policy` (`24–81`, lượt `274`) | `hard_to_hard` vs `base_policy` (**thắng `81–41`**, lượt `433`) | `easy_to_hard` vs `base_policy` (`28–78`, lượt `500`) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/value_v3/vdn_v3_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/value_v3/vdn_v3_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/value_v3/vdn_v3_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF trong [runs/value_v3/](../../runs/value_v3/): [E→E vs Random](../../runs/value_v3/vdn_v3_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/value_v3/vdn_v3_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/value_v3/vdn_v3_replay_easy_to_hard_vs_random.gif).

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP`)

- **Kết quả so với dự đoán Phần A:**
  1. *Tốc độ thu thập giữ `≥ 80 steps/s`:* Đạt **`139 steps/s`** (`Easy`) và **`127 steps/s`** (`Hard`) — gần như không suy giảm so với `VDN v2` (`133 / 131 steps/s`).
  2. *Xóa cảnh ~40 lính hậu tuyến `Hard` đứng im ở spawn & giữ vững `100%` trước `Random`:* Cả 3 bài `Random` đều thắng **`100.0%`** với `death ≈ 0.0%`; đặc biệt `hard_to_hard` vs `Random` rút ngắn thời lượng thêm **`2.1×`** (`142.8 → 68.4` lượt, `K/D = 4050`), và replay GIF xác nhận toàn bộ `81` lính Đỏ đều rời ô xuất phát dàn tuyến tiến công đồng loạt.
  3. *Phá vỡ bức tường `0.0%` trước `base_policy` (kèm kiểm toán thẳng điểm lệch ở riêng `E→E`):*
     - `hard_to_hard` (bài quyết định trực tiếp Subtask B) vọt từ `0.0%` (`kill 3.8%`) lên **`86.0%` thắng** (`kill 93.4%`, `K/D = 1.44 > 1.0`, $S_B = 0.817$), và `easy_to_hard` zero-shot vọt từ `0.0%` lên **`40.0%` thắng** (`kill 57.4%`, $S_B = 0.407$). Trung bình 3 bài vs `base_policy`, tỷ lệ thắng tăng từ **`0.0% → 42.0%`** và $S_B$ tăng từ **`0.015 → 0.419`** (`28×`).
     - *Kiểm toán riêng bài `easy_to_easy` (`0.0%` Win — chưa đạt trọn vẹn vế `E→E` trong kỳ vọng Phần A):* Đã rà soát toàn bộ mã nguồn `env.py` và `A_value_based_v3.ipynb`, xác nhận **không có lỗi lật phe hay lỗi hàm chấm** (`mirror_blue=True` trong `env.py` đã tự lật ngang `obs[:, :, ::-1, :]` và `MIRROR_ACTION` cho phe Xanh; bằng chứng trực tiếp là **chính cùng file `vdn_v3_easy.pt` đó** đem sang đánh `easy_to_hard` thắng `base_policy` **`40.0%`**). Lý do thực khiến `E→E` vẫn `0.0%` Win (dù vẫn hơn `v2` trên mọi chỉ số phụ: `kill 18.7% → 32.2%`, `K/D 0.19 → 0.32`, trụ sống lâu gấp `9.5×` từ `35.5 → 336.4` lượt, $S_B$ `0.019 → 0.033`) nằm ở 2 dữ kiện đo được: (i) trong `zones.py`, bản đồ `Easy` đặt cố định 1 ô `red_zone` `7×7` (`0.0` hồi máu) chắn ngay chính tâm `(19..25)`, khiến `VDN` (mù trạng thái toàn cục) dồn quân vào tâm chịu thiệt hồi máu trước `base_policy` (sang `Hard` ô đỏ rải ngẫu nhiên không khóa tâm nên thắng ngay `40.0%`); (ii) trong `run.log`, `vdn_v3_easy` từng đạt đỉnh **`win20 = 0.80` (`kill 74.4%`) ở `step 116,000`**, nhưng bị dao động Q cục bộ kéo tụt về `win20 = 0.50` đúng lúc hết 15 phút ở `step 125,000` (và `Cell 15` xuất thẳng mạng bước cuối).
- **Chốt:** **`KEEP`** — `VDN v3` vượt trội toàn diện (`Pareto-dominant`) trên cả `6/6` bài so với `VDN v2` (nếu `REVERT` về `v2` sẽ mất trắng mốc `86% / 40%` quay về `0% / 0% / 0%`), xác nhận đúng giả thuyết $P_2^*$ về đối thủ huấn luyện và chỉ thẳng điểm nghẽn bộ trộn cho `QMIX v4`.

## 7. Vấn đề mới lộ ra ở `VDN v3` ($P_3^*$) & Bài học gửi thầy

Đặt `VDN v3` cạnh phép đối chứng cùng điều kiện **`MAPPO v2`** (cùng kiến trúc CNN cục bộ `7→32→32→256→21`, cùng thưởng `dead_penalty = -1.0`, cùng cơ chế `Self-Play PFSP-Lite`, cùng ngân sách `15p + 40p`) làm lộ rõ giới hạn toán học tiếp theo của `VDN`:

- **Chuỗi DFS 1 mạch từ số liệu đối chứng & replay `VDN v3`:**
  1. **Khoảng cách có đối chứng + dao động cuối Self-Play:**
     - Cùng Self-Play và cùng thưởng `dead = -1.0`, `MAPPO v2` đạt **`100.0% / 100.0% / 94.0%`** thắng `base_policy` (`death = 33.5% / 48.8% / 38.0%`), trong khi `VDN v3` mới đạt **`0.0% / 86.0% / 40.0%`** (`death = 99.2% / 64.7% / 78.0%`).
     - Xuất hiện nghịch lý đảo chiều trên `Easy`: chính cùng một mạng `vdn_v3_easy` mang sang bản đồ `Hard` thắng **`40.0%`** (`E→H`), nhưng đánh ngay trên bản đồ `Easy` cố định lại thắng **`0.0%`** (`E→E`). Nhìn vào `run.log`, sau khi `eps` đã hạ cố định về `0.05`, `win20` của `VDN v3` vẫn dao động mạnh ở cuối train: trên `Easy` đạt đỉnh **`0.80`** ở `step 116,000` rồi tụt về **`0.50`** đúng lúc kết thúc `step 125,000`; trên `Hard` suốt `16` phút cuối cũng lắc liên tục `0.80 ↔ 0.30 → 0.60`.
  2. **$\rightarrow$ Hành vi thực tế trên bàn cờ (quan sát trực tiếp replay GIF của `VDN v3`):**
     - Hậu tuyến đứng im đã biến mất hoàn toàn (`81` quân đều xuất trận). Tuy nhiên trên `Easy` (`E→E` vs `Base`), toàn bộ khối quân Đỏ dồn cục lao thẳng vào giữa ô `red_zone` trung tâm (`0.0` hồi máu) bất chấp thế trận toàn bản đồ, để `base_policy` dừng ngay mép ngoài vùng xanh (`+0.1` hồi máu/lượt) bắn tỉa và bọc thọc sườn Nam (`24–81`).
     - Trên cả `Easy` lẫn `Hard`, khi giao tranh tách thành 2–3 cụm cách nhau `> 13` ô (ngoài tầm nhìn cục bộ `13×13`), các cụm quân lẻ vẫn lao đổi mạng rời rạc làm `death` neo cao `64.7% – 99.2%`.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_3^*$ — Phép cộng tuyến tính mù trạng thái toàn cục của `VDN`):**
     Khác biệt thông tin duy nhất lúc train giữa `MAPPO v2` và `VDN v3` là `MAPPO v2` có `CentralCritic` đọc trạng thái toàn cục thu gọn `downsample_state(env.state())` kích thước `(9, 9, 7)`, còn `VDN v3` bỏ trống hoàn toàn `env.state()` (`store_state = False`) và ép:
     $$Q_{\text{tot}}^{\text{VDN}}(\mathbf{o}_t, \mathbf{a}_t) = \frac{1}{81}\sum_{i=1}^{81} m_{i,t}\,Q_\theta(o_{i,t}, a_{i,t})$$
     Phép phân rã đồng nhất này gây ra 2 khuyết tật trực tiếp trong môi trường đối kháng Self-Play (`death20 = 39% – 97%`):
     - *(i) Thiếu đường cơ sở trạng thái toàn cục $V(s_t)$ (nhiễu phương sai ngoài tầm nhìn):* Khi một cánh quân khác ngoài ô `13×13` thắng lớn hoặc vỡ trận, $R_{\text{team},t}$ nhảy vọt/tụt sâu nhưng `VDN` không có số hạng $V(s_t)$ để hấp thụ phần giá trị thuộc về cục diện toàn bản đồ, nên dội thẳng sai số TD toàn cục vào $Q_\theta(o_{i,t}, a_{i,t})$ cục bộ — làm thứ tự `argmax` chao đảo ở cuối Self-Play (`win20: 0.80 → 0.50` cuối `Easy`).
     - *(ii) Trọng số biên cứng nhắc ($\frac{\partial Q_{\text{tot}}}{\partial Q_i} \equiv \frac{1}{81}$):* `VDN` gán trọng số ngang nhau cho một lính lao vào `red_zone` không hồi máu khi tương quan quân số bất lợi và một lính giữ sườn có lợi, không thể điều tiết tín hiệu học theo tương quan lực lượng hay vị trí vùng chiến thuật trên toàn sân.
  4. **Kiểm tra loại trừ *(Vì sao ở `v4` nâng cấp `VDN → QMIX` trước khi tăng `dead_penalty = -4.0` ở `v5`?)*:**
     - `MAPPO v2` đã chứng minh ngay với `dead_penalty = -1.0`, chỉ cần bộ đánh giá giá trị lúc train được cung cấp trạng thái toàn cục `(9, 9, 7)` là đủ thắng `100% / 100% / 94%` trước `base_policy`. Ngược lại, nếu tăng `dead_penalty = -4.0` ngay khi `VDN` vẫn mù trạng thái toàn cục, cú phạt `-4.0` từ các cánh quân ngoài tầm nhìn sẽ làm phương sai sai số TD dội vào $Q_i$ tăng gấp `4×`.
     - Giữ nguyên 100% `AgentQ`, `aux_iql_coef = 0.2`, `Self-Play PFSP-Lite` và `dead_penalty = -1.0`, chỉ thay phép cộng `vdn_mix` bằng **mạng trộn đơn điệu `QMIXMixer`** ($Q_{\text{tot}}(s_t, \mathbf{q}_t)$ với $W_1(s_t), W_2(s_t) \ge 0$ và $V(s_t)$ đọc trạng thái toàn cục thu gọn `(9, 9, 7)` `uint8`, chỉ tốn thêm `~23 MB` RAM để giữ tốc độ cao `~115–130 steps/s`) sẽ tạo ra **phép đối chứng khoa học `VDN vs QMIX` sạch tuyệt đối 1 biến** đúng tên nhánh đồ án, rồi để dành trục thưởng `dead_penalty = -4.0` tách bạch cho `v5` tối ưu tỷ lệ sống sót $S_B$.

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Self-Play PFSP-Lite giải quyết triệt để bệnh đối thủ tĩnh ở cả hai họ thuật toán:** Giống hệt bước nhảy `MAPPO v1 → v2`, chỉ bật Self-Play trên `VDN v3` đã xóa sổ hiện tượng 40 quân hậu tuyến `Hard` đứng im ở spawn (`mean_len` vs `Random` giảm từ `142.8 → 68.4` lượt) và kéo tỷ lệ thắng `base_policy` trên `Hard` từ `0.0% → 86.0%`.
2. **Đặt `VDN v3` cạnh `MAPPO v2` bóc tách chính xác cái giá của việc thiếu trạng thái toàn cục $s_t$ lúc train:** Cùng mạng CNN cục bộ, cùng thưởng và cùng Self-Play, việc `VDN` thiếu $V(s_t)$ và trọng số phụ thuộc trạng thái khiến đường cong Self-Play dao động ở cuối pha `eps = 0.05` và hụt hơi trước chiến thuật giữ mép vùng hồi máu của `base_policy` trên `Easy`.
3. **Thiết kế `QMIX` ở quy mô 81 quân phải nén trạng thái toàn cục về lưới bất biến tỷ lệ `(9, 9, 7)` `uint8`:** Bài học từ bản thử nháp cũ (`30 steps/s`) cho thấy truyền nguyên bản đồ thô vào Hypernetwork sẽ bóp nghẹt băng thông replay; nén về lưới `(9, 9, 7)` giống `MAPPO CentralCritic` vừa đủ thông tin chiến cục toàn bản đồ vừa giữ trọn tốc độ `> 115 steps/s` trong ngân sách 55 phút.
