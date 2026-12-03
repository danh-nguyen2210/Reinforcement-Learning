# Báo cáo Lesson Learned: `VDN v1 → VDN v2 (Aux IQL Credit Anchor)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy Kaggle để chẩn đoán lỗi của `v1` và chốt đúng 1 thay đổi duy nhất cho `v2`; **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle `a-value-based-v2`.

---

# PHẦN A — TRƯỚC KHI CHẠY `VDN v2`: Phân tích lỗi `VDN v1` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản:** `VDN v1` (`vdn_v1`) → `VDN v2` (`vdn_v2`)
- **1 Đòn bẩy duy nhất ở `v2`:** **Trục (D) Tối ưu hóa / Phân bổ công trạng** — bật **hàm mất mát phụ trợ cá nhân `aux_iql_coef = 0.2`** ($\mathcal{L} = \mathcal{L}_{\text{VDN}} + 0.2\,\mathcal{L}_{\text{IQL}}$) trên nền `VDN v1` *(giữ nguyên 100% kiến trúc `AgentQ`, phép trộn `vdn_mix`, đầu ra `QToLogits(25.0)`, đối thủ `100% RandomPolicy`, tham số thưởng `dead=-1.0`, `n_step=1` và mọi siêu tham số khác của `v1`)*.
- **Kaggle Notebook `v2`:** [A_value_based_v2.ipynb](../../notebooks/value/A_value_based_v2.ipynb) · [minhviettran/a-value-based-v2](https://www.kaggle.com/code/minhviettran/a-value-based-v2) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

## 2. Hiện trạng của `VDN v1` *(từ độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `94.6%` | `1.7%` | `54.75` | `500.0` | `0.993` |
| `easy_to_easy` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `0.4%` | `99.3%` | `0.00` | `319.1` | `0.001` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `97.5%` | `3.9%` | `24.99` | `491.7` | `0.994` |
| `hard_to_hard` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `0.8%` | `83.1%` | `0.01` | `409.3` | `0.018` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `78.8%` | `3.9%` | `20.08` | `500.0` | `0.975` |
| `easy_to_hard` | `base_policy` | `0.0%` | `2.0%` | `98.0%` | `1.3%` | `89.8%` | `0.01` | `275.0` | `0.019` |

- **Ghi chú đường cong & nhật ký train (`vdn_v1_*_history.jsonl`, [training_curves.png](../../runs/value_v1/vdn_v1_training_curves.png)):**
  - `Easy` (`15` phút): `130,608 steps` (`145 steps/s`, `358` ván, `16,002` updates), đạt `win20 = 1.00` từ phút `2.40` (`20,000 steps`) với `0` lần sập suốt phần còn lại. Tuy nhiên xuất hiện nghịch lý rõ rệt: tại `step 40,000` (`eps = 0.501`), quân ta diệt `99.9% Random` chỉ trong `170.4` lượt; nhưng khi `eps` giảm về `0.05` (`100k–130k steps`), `mean_len` lại phình ngược lên `500.0` lượt (`kill = 91.4% – 95.6%`).
  - `Hard` (`40` phút): `328,000 steps` (`137 steps/s`, `666` ván, `40,752` updates), đạt `win20 = 1.00` từ phút `2.72` (`22,000 steps`) với `0` lần sập, TD loss cực êm (`max 0.0058`), nhưng `mean_len` cuối train vẫn kẹt `474.4` lượt (`kill = 98.1%`, `death = 4.8%`).

## 3. Phân tích lỗi của `VDN v1` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B, kèm đối chứng `MAPPO v1`):**
  1. *Subtask A & B trước `base_policy`:* Thua `98.0% – 100.0%` ở cả `E→E`, `H→H` và `E→H`, chỉ hạ nổi **`0.4% – 1.3%`** quân địch (`K/D = 0.00 – 0.01`, $S_B = 0.001 – 0.019$). Kết quả này kém xa `MAPPO v1` (`34.1% – 76.4%` kill) dù cả hai đều dùng đúng kiến trúc CNN cơ bản, đúng thưởng `dead=-1.0` và cùng train với `100% Random`.
  2. *Đánh `Random` nhưng không dứt điểm:* Thắng `100%` theo điểm số nhưng cả 3 bài đánh `Random` kéo dài **`491.7 – 500.0` lượt** (`15×` chậm hơn `33–34` lượt của `MAPPO v1`).
  3. *Nghịch lý khi tắt thăm dò ($\epsilon \to 0.05$):* Chính sách greedy thuần của `VDN v1` dọn sân chậm hơn hẳn lúc còn `50%` hành động ngẫu nhiên (`500` lượt vs `170` lượt trên `Easy`).

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_1^*$):**
  1. **Số đo bất thường của `v1`:** `mean_len = 491.7 – 500.0` trước `Random`, `kill = 0.4% – 1.3%` trước `base_policy`, và nghịch lý `mean_len` tăng ngược từ `170.4 → 500.0` khi `eps: 0.50 → 0.05`.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ (quan sát trực tiếp replay GIF của `vdn_v1`):**
     - Trên `Hard` (cả vs `Random` lẫn `Base`), ngay từ đầu trận có **`~25–27` lính hàng sau quay ngược ra bám chết dọc tường trái (`x = 0`) suốt 500 lượt không hề tham chiến** (`Hard vs Base` còn `27` quân sống đến lượt `500` mà `red_kills = 0`!); toán tiền tuyến trên `Hard vs Random` sau khi quét gần xong cũng kẹt dọc tường phải (`x = 44`) bỏ mặc `3` quân địch giữa sân.
     - Trên `Easy vs Random`, `~65` lính bó cục đứng im ngay vùng Đỏ trung tâm suốt `~400` lượt cuối; khi gặp `base_policy`, `red_kills = 0` ở cả 3 replay.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_1^*$ — Sụp đổ phân bổ công trạng trên 81 quân / "Hội chứng lính lười — Lazy Agent" của VDN thuần):**
     Trong `VDN v1`, toàn bộ thưởng của `81` lính bị nén về 1 vô hướng đội $R_{\text{team},t} = \frac{1}{81}\sum_{j=1}^{81} m_{j,t}\,r_{j,t}$ và hồi quy qua tổng $Q_{\text{tot}} = \frac{1}{81}\sum_{j=1}^{81} m_{j,t}\,Q_\theta(o_{j,t}, a_{j,t})$, nên gradient cho mỗi lính $i$ là:
     $$\frac{\partial \mathcal{L}_{\text{VDN}}}{\partial Q_\theta(o_{i,t}, a_{i,t})} = -\frac{1}{81}\,\delta_t = -\frac{1}{81^2}\sum_{j=1}^{81}\Big(r_{j,t} + \gamma\,m'_{j,t} Q_{\bar{\theta}}(o'_{j,t}, a^*_j) - Q_\theta(o_{j,t}, a_{j,t})\Big)$$
     Khác với `MAPPO v1` (mỗi lính nhận trực tiếp $r_{i,t}$ với tỷ lệ tín hiệu/nhiễu `1:1`), VDN thuần ở quy mô 81 quân mắc đồng thời 2 điểm nghẽn:
     - *(i) Pha loãng tín hiệu `80:1`:* Một phát đánh trúng hay kết liễu của lính $i$ chỉ làm $R_{\text{team},t}$ nhích lên `1/81`, bị chìm nghỉm dưới phương sai thưởng/phạt của `80` đồng đội khác.
     - *(ii) Không gian nghiệm rỗng 80 chiều ("Lazy Agent", Sunehag et al., 2018):* Vì VDN chỉ ràng buộc *tổng* $\sum_j Q_j$, các lính hàng sau bám tường trái vẫn được hưởng đều TD dương mỗi khi tiền tuyến diệt `Random` mà không chịu rủi ro chết (`-1.0`). Khi `eps = 0.50`, nhiễu ngẫu nhiên còn kéo chúng rời tường dọn sân trong `170` lượt; về `eps = 0.05`, chiến thuật bám tường/đứng yên trở thành điểm cân bằng lười biếng cố định dưới `argmax`.
  4. **Kiểm tra loại trừ *(Vì sao ở `v2` chưa bật Self-Play, khóa nút đánh trượt hay nâng lên `QMIX` cùng lúc?)*:**
     - *Chưa bật Self-Play trước:* Khi `VDN v1` còn chưa tự gắn được hành động đánh trúng với phần thưởng ngay trước `Random` (`0.4%` kill vs `base`, 1/3 quân bám tường), tự đấu với chính nó chỉ sinh ra 2 đội cùng bám tường và tăng thêm nhiễu chéo trong $R_{\text{team},t}$.
     - *Khóa nút đánh trượt (`Action Masking`):* Không ngăn được việc lính đi ra bám tường trái hay đứng yên hợp lệ.
     - *Thay ngay `QMIX`:* `QMIX` cũng chỉ học từ 1 vô hướng $R_{\text{team},t}$ nên không tự xóa được hội chứng lính lười ở bước đầu nếu thiếu neo công trạng cá nhân, đồng thời làm chậm tốc độ roll/update trước khi kiểm chứng được nguyên nhân gốc.

- **Thí nghiệm kiểm chứng tối thiểu:** Không cần — log `vdn_v1_*_history.jsonl` (nghịch lý `eps 0.50 → 0.05`), đối chứng chéo cùng điều kiện với `MAPPO v1`, và quan sát trực tiếp replay GIF cục bộ (`27` quân bám tường trái, `red_kills = 0` vs Base) đã xác nhận trực tiếp $P_1^*$.

## 4. Kế hoạch sửa tối giản cho `VDN v2`

- **1 thay đổi duy nhất đánh thẳng vào $P_1^*$ (giữ nguyên 100% kiến trúc `AgentQ`, phép trộn `vdn_mix`, đối thủ `RandomPolicy`, thưởng `v1`, `n_step=1` và mọi hyperparams của `v1`):**
  - Bật **hàm mất mát phụ trợ cá nhân `aux_iql_coef = 0.2`** ngay trong Cell 13 (tức *Van #2* trong [PLAN.md](../../PLAN.md)):
    $$\mathcal{L} = \mathcal{L}_{\text{VDN}} + \lambda_{\text{aux}}\,\mathcal{L}_{\text{IQL}}, \qquad \lambda_{\text{aux}} = 0.2$$
    trong đó `Uint8RingBuffer` (đã viết sẵn cờ `store_indiv_r` từ `v1`) bật `store_indiv_r=True`, lưu `indiv_r=r_step, term_indiv=term_r`, và tính $\mathcal{L}_{\text{IQL}}$ trên **chính `chosen` và `tq` đã có sẵn** (không thêm bất kỳ forward pass nào qua mạng, bộ nhớ tăng `< 10 MB` RAM).
- **Nền tảng lý thuyết (3–5 câu bảo vệ với thầy / vấn đáp):** Khi $\lambda_{\text{aux}} > 0$ neo từng $Q_\theta(o_{i,t}, a_{i,t})$ vào TD mục tiêu cá nhân $y^{\text{ind}}_{i,t} = r_{i,t} + \gamma\,m'_{i,t} Q_{\bar{\theta}}(o'_{i,t}, a^*_i)$, bài toán tối ưu lập tức loại bỏ không gian nghiệm rỗng 80 chiều của VDN: lính bám tường nhận $r_{i,t}=0$ nên không còn được ăn ké phần thưởng diệt địch của tiền tuyến. Về mặt toán học, do phép trộn VDN tuyến tính $\frac{1}{81}\sum_i m_i Q_i$ có nghiệm tổng đúng bằng trung bình cộng các giá trị cá nhân khi $r_{\text{team}} = \frac{1}{81}\sum_i m_i r_i$, neo IQL hoàn toàn tương thích điểm bất động với $\mathcal{L}_{\text{VDN}}$ chứ không làm lệch nghiệm tối ưu như khi áp đặt lên bộ trộn phi tuyến, đồng thời khôi phục tỷ số tín hiệu/nhiễu `1:1` cho từng quân lính để hội tụ nhanh phản xạ giao tranh.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục (Tối ưu hóa / Phân bổ công trạng), giữ nguyên `22` cells, giữ nguyên kiến trúc `AgentQ`, `vdn_mix`, `RandomPolicy`, thưởng `v1` và contract TorchScript `load_policy()`.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay checkpoint ngoại sinh lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Giải quyết đồng thời nút thắt hành vi đánh địch & sống sót cho cả Subtask A và Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ nguyên tốc độ cao (`≥ 110 steps/s` vì không thêm forward pass); thời lượng đánh `Random` giảm mạnh từ `492–500` lượt xuống **`< 200` lượt** (`kill` tiến sát `99–100%`, xóa cảnh lính bám tường khi `eps = 0.05`), và tỷ lệ hạ `base_policy` (`kill`) nhảy vọt từ mức `0.4% – 1.3%` lên **`≥ 20%`** (hoặc `H→H` đạt `kill ≥ 30%`, tiến gần năng lực thực chiến của `MAPPO v1`).
  - *Tiêu chí `REVERT`:* Nếu `mean_len` vs `Random` vẫn `> 400` lượt hoặc `kill` vs `base_policy` vẫn `< 5%`, hoặc TD loss nổ/sập `win` trước `Random` → chốt `REVERT` và kiểm tra lại hệ số `aux_iql_coef` / `term_indiv`.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v1_to_v2.diff.md](../../diffs/value_v1_to_v2.diff.md) *(2 cells: `Cell 11, Cell 13` với `+13 / -6` dòng)*.

---

# PHẦN B — SAU KHI CHẠY XONG `VDN v2`: So sánh với `VDN v1` & Bài học

*(Đang chờ chạy `a-value-based-v2` trên Kaggle. Sau khi có kết quả mới lưu log nhẹ vào `runs/value_v2/` và điền Phần B.)*

## 5. So sánh thực tế `VDN v2` vs `VDN v1`

| Bài kiểm tra | Đối thủ | `VDN v1` *(Win / Kill / Death / K/D / Len / $S_B$)* | `VDN v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 94.6% / 1.7% / 54.75 / 500.0 / 0.993` | | |
| `easy_to_easy` | `base_policy` | `0.0% / 0.4% / 99.3% / 0.00 / 319.1 / 0.001` | | |
| `hard_to_hard` | `random` | `100.0% / 97.5% / 3.9% / 24.99 / 491.7 / 0.994` | | |
| `hard_to_hard` | `base_policy` | `0.0% / 0.8% / 83.1% / 0.01 / 409.3 / 0.018` | | |
| `easy_to_hard` | `random` | `100.0% / 78.8% / 3.9% / 20.08 / 500.0 / 0.975` | | |
| `easy_to_hard` | `base_policy` | `0.0% (2% draw) / 1.3% / 89.8% / 0.01 / 275.0 / 0.019` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `VDN v2` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_2^*$) lộ ra từ `v2` *(đầu vào cho `v2 → v3`)*:** *(Điền sau khi đọc log & `results_A.json` của `v2`)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
