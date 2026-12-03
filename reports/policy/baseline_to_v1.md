# Báo cáo Lesson Learned: `MAPPO Baseline (Chị Kim Anh) → MAPPO v1`

> Tài liệu này đi theo đúng trình tự 2 pha bắt buộc của [WORKFLOW.md](../../WORKFLOW.md): **Phần A** chẩn đoán lỗi của bản Baseline chị Kim Anh và lập kế hoạch sửa tối giản trước khi chạy; **Phần B** đối chiếu kết quả thực tế sau khi chạy xong `MAPPO v1` và chỉ ra nút thắt mới cho vòng tiếp theo.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v1`: Phân tích lỗi Baseline chị Kim Anh & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `policy-based-baseline` (TA Nguyễn Kim Anh) → `MAPPO v1` (`mappo_v1`)
- **Trục sửa ở `v1`:** Hạ tầng song song hóa + Ổn định tối ưu hóa MAPPO *(giữ nguyên kiến trúc mạng, đối thủ và hàm thưởng để có biến kiểm soát sạch)*
- **Notebook `v1`:** [A_policy_based_v1.ipynb](../../notebooks/policy/A_policy_based_v1.ipynb) (`a-policy-based-ver1-1`)
- **Trạng thái:** `KEEP` *(đã chạy xong và làm nền cho các bản sau)*

## 2. Hiện trạng của Baseline chị Kim Anh *(từ độ đo sẵn có trong `policy-based-baseline.ipynb`)*

### 2.1. Nhật ký huấn luyện gốc
- **Phần cứng & tốc độ:** chạy 1 bàn cờ đơn trên `CPU` (`torch 2.11.0+cpu`), chia giờ `25 phút Easy + 30 phút Hard` (tổng `3,304.2 giây`):
  - `Easy`: `25,216 steps` (`~16.8 steps/s`), `158+` ván (`it=190`, `critic_loss = 3.4736`, `ent = 1.034`).
  - `Hard`: `30,336 steps` (`~16.9 steps/s`), `167+` ván (`it=230`, `critic_loss = 2.3546`, đỉnh tới `3.8013` ở `it=190`, `ent = 1.529`).
- **Tổng trải nghiệm thu được:** `55,552 steps` trong toàn bộ `55` phút.

### 2.2. Kết quả đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi Subtask B ($S_B$)

Theo công thức điểm Subtask B $s_e = 0.8\,\mathbb{I}[\Delta N_e > 0] + 0.4\,\mathbb{I}[\Delta N_e = 0] + 0.1 + 0.1\,\frac{\Delta N_e}{81}$, kỳ vọng $S_B$ tính trực tiếp từ tỷ lệ thắng/hòa và hiệu số kill–death là:
$$S_B = 0.8 \cdot \text{win} + 0.4 \cdot \text{draw} + 0.1 + 0.1 \cdot \frac{\text{kill\_pct} - \text{death\_pct}}{100}$$

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.6%` | `180.00` | `58` | `0.999` |
| `easy_to_easy` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `4.9%` | `100.0%` | `0.05` | `56` | `0.005` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.3%` | `311.46` | `60` | `1.000` |
| `hard_to_hard` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `12.3%` | `100.0%` | `0.12` | `46` | `0.012` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `1.3%` | `76.42` | `78` | `0.999` |
| `easy_to_hard` | `base_policy` | `0.0%` | `0.0%` | `100.0%` | `6.5%` | `99.9%` | `0.07` | `125` | `0.007` |

## 3. Phân tích lỗi của Baseline chị Kim Anh *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn từ bảng trên):**
  1. **Gần như chưa biết gây sát thương trước đối thủ thật:** Gặp `base_policy`, cả 3 chế độ `E→E`, `H→H`, `E→H` đều thua trắng `0.0%`, chỉ giết nổi `4.9% – 12.3%` quân địch và bị quét sạch trong `46 – 56` lượt (`K/D` từ `0.05` đến `0.12`).
  2. **Chính sách chưa kịp sắc nét:** Đến cuối giờ train, độ phân tán hành động (`entropy`) vẫn còn cao (`1.034` ở `Easy`, `1.529` ở `Hard`) và đánh với `Random` vẫn kéo dài `58 – 60` lượt.
  3. **Hàm giá trị Critic mất ổn định ngược về cuối:** `critic_loss` không giảm dần về `0` mà nhảy vọt từ `0.001 – 0.004` ở đầu train lên `2.35 – 3.80` ở cuối train.

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_0^*$):**
  1. **Số đo bất thường:** `kill = 4.9% – 12.3%`, `entropy = 1.03 – 1.53`, `critic_loss = 2.35 – 3.80`.
  2. **$\rightarrow$ Trạng thái học của mô hình:** Actor mới chỉ kịp học cách đi bừa không tự sát trước `Random`, hoàn toàn chưa hội tụ phản xạ cận chiến chính xác; cùng lúc đó Critic chấm sai biên độ điểm tương lai nên đại lượng advantage $A_t = R_t - V(s_t)$ cấp cho Actor bị nhiễu nặng.
  3. **$\rightarrow$ Nguyên nhân gốc kỹ thuật & toán học trong code Baseline ($P_0^*$ — Nghẽn lưu lượng mẫu & Trượt thang giá trị Critic):**
     - **(a) Nghẽn thu thập dữ liệu:** Chạy 1 môi trường đơn trên CPU chỉ đạt `~16.8 steps/s` (~`160` ván trong 55 phút) — quá thiếu mẫu so với không gian `81 lính × 21 hành động`.
     - **(b) Thế năng không chặn + thiếu chuẩn hóa giá trị:** Trong Cell 13 của bản gốc, thế năng tiếp cận dùng `phi = x[..., 3].sum((1, 2))` (không chặn cận trên), nên khi lính đứng giữa `15–20` địch giá trị $\Phi$ phóng đại lớn, cộng thêm việc **không có `ValueNorm`**, **không có `vf_clip`** và **không `bootstrap` tại bước cắt `500`**, khiến target hồi quy của Critic dao động mạnh (`critic_loss → 3.80`).
  4. **Kiểm tra loại trừ *(Vì sao ở `v1` chưa đổi kiến trúc, thưởng hay đối thủ?)*:** Khi tốc độ thu thập mới ở `16.8 steps/s` và Critic đang nổ loss gấp `10×` thông thường, ta chưa hề thấy giới hạn thật của cấu hình MAPPO gốc. Nếu sửa luôn đối thủ hay kiến trúc ngay lúc nền tối ưu hóa còn lỗi, ta sẽ không phân biệt được lỗi do hạ tầng hay lỗi do thuật toán.

- **Thí nghiệm kiểm chứng phụ:** Không cần — log `steps = 55,552`, `entropy = 1.03–1.53` và `critic_loss = 3.47–3.80` trong chính notebook gốc đã xác nhận trực tiếp cả hai điểm nghẽn của $P_0^*$.

## 4. Kế hoạch sửa tối giản cho `MAPPO v1`

- **Biến kiểm soát giữ nguyên 100% từ Baseline:** Giữ nguyên kiến trúc `MAPPOActor` & `CentralCritic`, giữ nguyên đối thủ train (`100% RandomPolicy`), giữ nguyên tham số thưởng (`step_reward=0.0`, `dead_penalty=-1.0`, `attack_penalty=-0.02`, `approach_coef=0.05`) và trần tổng giờ ~`55` phút.
- **Nâng cấp mục tiêu nhắm thẳng $P_0^*$:**
  1. *Mở khóa lưu lượng dữ liệu:* Bật GPU `Tesla T4`, chạy `FastVecEnv` `4` bàn cờ song song qua `mp.Pipe` (khóa `OMP_NUM_THREADS=1`, nén ảnh `uint8`), chỉnh phân bổ giờ `25p/30p → 15p/40p` để dồn thêm thời gian cho bản đồ `Hard` đa dạng hơn.
  2. *Ổn định thang giá trị Critic & GAE:* Chuẩn hóa thế năng bị chặn $\Phi(o) = \min(\#\text{enemy}, 5)/5 \in [0, 1]$, thêm `ValueNorm` (theo MAPPO, Yu et al. 2022) + `vf_clip=0.2` + `LR decay` tuyến tính theo đồng hồ + `truncation bootstrap` ở bước `500`.
- **Nền tảng lý thuyết (tóm tắt báo cáo thầy):** Tăng gấp nhiều lần số mẫu rollout giúp giảm phương sai ước lượng policy gradient $\nabla_\theta J(\theta)$ trên bài toán 81 quân; đồng thời chặn cận trên thế năng $\Phi \in [0,1]$ và chuẩn hóa target bằng `ValueNorm` giữ thang sai số của Critic nằm trong khoảng đơn vị chuẩn hóa, giúp hàm advantage GAE ổn định để Actor hội tụ dứt điểm phản xạ giao tranh.
- **Dự đoán kiểm chứng được (Falsifiable) trước khi bấm chạy:**
  - *Tiêu chí `KEEP`:* Tốc độ thu thập đạt $\ge 5\times$ bản gốc (`≥ 250,000 steps`), `critic_loss` giảm và ổn định dưới `0.5`, đồng thời tỷ lệ hạ địch (`kill`) trước `base_policy` tăng rõ rệt so với mức `4.9% – 12.3%` của baseline.
  - *Tiêu chí `REVERT`:* Nếu `critic_loss` vẫn nổ $> 1.5$ hoặc tốc độ không vượt `3×` bản gốc → quay lại kiểm tra xung đột tiến trình hoặc công thức `ValueNorm`.
- **Bản diff code để đọc trong lúc chờ Kaggle chạy:** [diffs/policy_baseline_to_v1.diff.md](../../diffs/policy_baseline_to_v1.diff.md) (`7` cells code: `4, 9, 11, 13, 15, 17, 21`).

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v1`: So sánh với Baseline chị Kim Anh & Bài học

## 5. So sánh thực tế `MAPPO v1` vs `Baseline chị Kim Anh`

### 5.1. So sánh hiệu suất huấn luyện

| Chỉ số huấn luyện | Baseline chị Kim Anh | `MAPPO v1` (thực chạy) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| Thời gian train (`Easy / Hard`) | `1501.7s / 1799.1s` (tổng `3304.2s`) | `898.5s / 2397.8s` (tổng `3301.7s`) | Đều ≤ `55` phút |
| Số bước & số ván `Easy` | `25,216 steps` (`~16.8 steps/s`, `158+` ván) | **`127,232 steps`** (`142 steps/s`, **`1,987` ván**) | **5.0× steps** |
| Số bước & số ván `Hard` | `30,336 steps` (`~16.9 steps/s`, `167+` ván) | **`336,384 steps`** (`140 steps/s`, **`8,537` ván**) | **11.1× steps** |
| Tổng dữ liệu (`Easy + Hard`) | `55,552 steps` | **`463,616 steps`** | **Gấp 8.3×** |
| `critic_loss` cuối train | Dao động mạnh `2.35 – 3.80` | Ổn định **`0.15 – 0.37`** | Giảm ~10× |

### 5.2. So sánh đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`) & $S_B$

| Bài kiểm tra | Đối thủ | Baseline *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v1` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :--- | :--- | :---: |
| `easy_to_easy` | `random` | `100.0%` / `100.0%` / `0.6%` / `180.00` / `58` / `0.999` | `100.0%` / `100.0%` / **`0.1%`** / **`810.00`** / **`34.2`** / `1.000` | Nhanh hơn `1.7×` |
| `easy_to_easy` | `base_policy` | `0.0%` / `4.9%` / `100.0%` / `0.05` / `56` / `0.005` | `0.0%` / **`34.1%`** / `100.0%` / **`0.34`** / `39.5` / `0.034` | Kill tăng **7.0×** |
| `hard_to_hard` | `random` | `100.0%` / `100.0%` / `0.3%` / `311.46` / `60` / `1.000` | `100.0%` / `100.0%` / **`0.1%`** / **`1350.00`** / **`33.2`** / `1.000` | Nhanh hơn `1.8×` |
| `hard_to_hard` | `base_policy` | `0.0%` / `12.3%` / `100.0%` / `0.12` / `46` / `0.012` | **`14.0%` (draw `2.0%`)** / **`76.4%`** / `98.0%` / **`0.78`** / `104.9` / **`0.198`** | **+14.0% Win, +0.186 $S_B$** |
| `easy_to_hard` | `random` | `100.0%` / `100.0%` / `1.3%` / `76.42` / `78` / `0.999` | `100.0%` / `100.0%` / **`0.1%`** / **`1012.25`** / `82.7` / `1.000` | Giảm chết `13×` |
| `easy_to_hard` | `base_policy` | `0.0%` / `6.5%` / `99.9%` / `0.07` / `125` / `0.007` | `0.0%` / **`33.5%`** / `99.8%` / **`0.34`** / `129.6` / `0.034` | Kill tăng **5.2×** |

![Đường cong huấn luyện MAPPO v1](../../runs/policy_v1/mappo_v1_training_curves.png)

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP`)

- **Đối chiếu với Phần A:** Đạt và vượt cả 3 tiêu chí đã đặt trước khi chạy — dữ liệu tăng **`8.3×`** (`463,616` vs `55,552` steps), `critic_loss` giảm và giữ ổn định **`0.15 – 0.37`** (không còn vọt lên `3.80`), tỷ lệ hạ `base_policy` tăng **`5.2× – 7.0×`** và lần đầu mở khóa **`14.0%` thắng** trên `hard_to_hard` ($S_B$: `0.012 → 0.198`).
- **Quyết định:** **`KEEP`** — dùng làm nền hạ tầng sạch cho mọi phiên bản Policy-Based tiếp theo.

## 7. Vấn đề mới lộ ra ở `MAPPO v1` ($P_1^*$) & Bài học gửi thầy

Dù đã tăng gấp `8.3×` số bước train và ổn định Critic, `MAPPO v1` vẫn thua `84%` trên `Hard` (`K/D = 0.78`) và thua `100%` trên `Easy` (`K/D = 0.34`) trước `base_policy`. Phân tích thẳng trên nhật ký có sẵn của `v1` (`mappo_v1_easy_history.jsonl`, `mappo_v1_hard_history.jsonl`):

- **Chuỗi DFS từ số liệu `v1`:**
  1. **Số đo bất thường:** Trên `Easy`, chỉ sau **`1.37` phút** (`11,520 steps`, `28` ván) tỷ lệ thắng `Random` đã chạm `100%` và sau **`2.45` phút** (`20,992 steps`) tỷ lệ chết tụt xuống `< 1.0%`. Trên `Hard`, `win = 100%` ở phút **`1.59`** (`13,824 steps`) và `death < 1.0%` ở phút **`2.28`** (`19,712 steps`), cuối train `death = 0.06%`, `mean_len = 31.8`.
  2. **$\rightarrow$ Hành vi trên bàn cờ:** Trong suốt **83% thời gian train `Easy` và 94% thời gian train `Hard`**, quân ta chỉ lặp lại đúng một kịch bản: lao thẳng ùa lên dứt điểm `Random` trong ~`32` lượt mà hầu như không mất giọt máu nào (`death ≈ 0.06%`).
  3. **$\rightarrow$ Nút thắt gốc mới ($P_1^*$ — Sụp đổ phân phối trạng thái giao tranh do đối thủ tĩnh quá yếu):** Chính sách tối ưu phụ thuộc vào phân phối trạng thái $d^{\pi_\theta, \pi_{\text{opp}}}(s)$ do cặp chính sách tạo ra. Khi $\pi_{\text{opp}} = \text{RandomPolicy}$, xác suất rơi vào trạng thái bị tập trung hỏa lực, thấp máu hay phải rút về `green_zone` / tránh `red_zone` xấp xỉ `0`, nên **gradient học phòng thủ, giữ đội hình và đọc Zone triệt tiêu hoàn toàn**.
  4. **Kiểm tra loại trừ:** Tăng thời gian train lên `2.6×` (`Hard` `336k` steps so với `Easy` `127k` steps) hay nâng `dead_penalty` khi vẫn giữ đối thủ `Random` đều không mở được nút thắt này, vì khi `death ≈ 0.06%` thì phạt chết hầu như không bao giờ được kích hoạt.
- **Đề xuất hướng mở tiếp theo nhắm thẳng $P_1^*$:** Thay đối thủ `100% Random` bằng **Self-Play kết hợp kho bản sao quá khứ (PFSP-Lite)** để luôn duy trì giao tranh thực (`death > 0`) mà không vi phạm luật cấm đụng `base_policy_hard.pt`. *(Ghi chú: bản `policy-v2` được nhóm chạy trước khi chốt `WORKFLOW.md` nên đã gộp chung Self-Play cùng `ResConv`, khóa nút đánh trượt và sửa reward; từ `v3` trở đi nhóm phân tích từ số liệu `v2` và chỉ sửa đúng 1 thứ mỗi ver.)*

### Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp
1. **Phải làm sạch nền hạ tầng & thang giá trị trước khi đổi chiến thuật:** Giữ nguyên kiến trúc, đối thủ và thưởng, chỉ giải nghẽn thu thập (`8.3×`) và ổn định Critic (`ValueNorm` + $\Phi \in [0,1]$) đã nâng tỷ lệ hạ `base_policy` lên `5.2×–7.0×` và kiểm chứng được giới hạn thật của `Random` training.
2. **Train lâu hơn trên đối thủ yếu không tạo ra kỹ năng mới:** Khi `death` tụt về `< 1%` chỉ sau ~`2.5` phút, phần lớn thời gian GPU còn lại chỉ tối ưu tốc độ lao vào quét `Random`, còn `K/D` thực chiến bị khóa cứng dưới `1.0`.
3. **Thế năng tiếp cận bắt buộc phải bị chặn cận trên trong môi trường đông quân:** Chặn $\Phi(o) \in [0, 1]$ kết hợp `ValueNorm` triệt tiêu dao động target `critic_loss` (`2.35–3.80 → 0.15–0.37`).
