# Báo cáo Lesson Learned: `VDN v2 → VDN v3 (Self-Play PFSP-Lite)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v2` và chốt đúng 1 thay đổi duy nhất cho `v3`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v3`.

---

# PHẦN A — TRƯỚC KHI CHẠY `VDN v3`: Phân tích lỗi `VDN v2` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `VDN v2` (`vdn_v2`) → `VDN v3` (`vdn_v3`)
- **1 Đòn bẩy duy nhất ở `v3`:** **Trục (B) Đối thủ huấn luyện** — chuyển từ `100% RandomPolicy` sang **Self-Play kết hợp kho bản sao quá khứ (`PFSP-Lite`)** *(giữ nguyên 100% kiến trúc `AgentQ`, phép trộn `vdn_mix`, loss phụ trợ `aux_iql_coef = 0.2`, tham số thưởng `dead=-1.0`, `n_step=1` và mọi siêu tham số của `v2`)*.
- **Kaggle Notebook `v3`:** [A_value_based_v3.ipynb](../../notebooks/value/A_value_based_v3.ipynb) · [minhviettran/a-value-based-v3](https://www.kaggle.com/code/minhviettran/a-value-based-v3) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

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

*(Đang chờ chạy `a-value-based-v3` trên Kaggle. Sau khi có kết quả mới lưu log nhẹ vào `runs/value_v3/` và điền Phần B.)*

## 5. So sánh thực tế `VDN v3` vs `VDN v2`

| Bài kiểm tra | Đối thủ | `VDN v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | `VDN v3` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 99.8% / 0.3% / 323.20 / 339.1 / 0.999` | | |
| `easy_to_easy` | `base_policy` | `0.0% / 18.7% / 100.0% / 0.19 / 35.5 / 0.019` | | |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.6% / 161.96 / 142.8 / 0.999` | | |
| `hard_to_hard` | `base_policy` | `0.0% / 3.8% / 99.5% / 0.04 / 182.0 / 0.004` | | |
| `easy_to_hard` | `random` | `100.0% / 99.7% / 0.3% / 336.50 / 259.5 / 0.999` | | |
| `easy_to_hard` | `base_policy` | `0.0% / 20.4% / 97.1% / 0.21 / 169.5 / 0.023` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `VDN v3` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_3^*$) lộ ra từ `v3` *(đầu vào cho `v3 → v4`)*:** *(Điền sau khi đọc log & `results_A.json` của `v3`)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
