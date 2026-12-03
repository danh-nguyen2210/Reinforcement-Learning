# Báo cáo Lesson Learned: `MAPPO Baseline (Chị Kim Anh) → MAPPO v1`

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **So sánh:** `policy-based-baseline` (mẫu của TA Nguyễn Kim Anh) → `MAPPO v1` (`mappo_v1`)
- **Mục tiêu của `v1` (Tầng 1 — Hạ tầng & ổn định tối ưu hóa):** Chỉ mở khóa tốc độ thu thập dữ liệu (`FastVecEnv` 4 bàn cờ song song + GPU Tesla T4) và ổn định thuật toán MAPPO chuẩn (`ValueNorm`, `vf_clip`, `LR decay`, `truncation bootstrap` bước 500, thế năng bị chặn), **giữ nguyên biến kiểm soát** để đánh giá công bằng:
  - Giữ nguyên 100% kiến trúc `MAPPOActor` (Conv 7→32→32 + Flatten + Linear 256) và `CentralCritic` (Flatten 1183 + Conv 9×9).
  - Giữ nguyên đối thủ huấn luyện (`100% RandomPolicy`).
  - Giữ nguyên tham số thưởng môi trường (`step_reward=0.0`, `dead_penalty=-1.0`, `attack_penalty=-0.02`, `approach_coef=0.05`) và tổng ngân sách ~55 phút (`3304.2s` vs `3301.7s`).
- **Tài liệu liên quan:**
  - Code diff sạch (7 cells): [diffs/policy_baseline_to_v1.diff.md](../diffs/policy_baseline_to_v1.diff.md)
  - Notebook `v1`: [notebooks/policy/A_policy_based_v1.ipynb](../notebooks/policy/A_policy_based_v1.ipynb)
  - Log chạy Kaggle: [runs/policy_v1/run.log](../runs/policy_v1/run.log) · Kết quả JSON: [runs/policy_v1/results_A.json](../runs/policy_v1/results_A.json)

---

## 2. Kết quả đối chiếu từ độ đo sẵn có *(không thêm metric mới)*

### 2.1. Hiệu suất huấn luyện trong ngân sách ~55 phút

| Chỉ số huấn luyện | Baseline chị Kim Anh | `MAPPO v1` (của nhóm) | Chênh lệch |
| :--- | :--- | :--- | :---: |
| Phần cứng & số bàn cờ | `CPU` (`torch 2.11.0+cpu`), 1 env | `Tesla T4` (`torch 2.11.0+cu130`), **4 envs (`mp.Pipe`, `OMP=1`)** | Tăng song song |
| Phân bổ thời gian `Easy / Hard` | `25p / 30p` (tổng `3304.2s`) | `15p / 40p` (tổng `3301.7s`) | Dồn giờ cho `Hard` |
| `Easy` — Số bước & số ván | `25,216 steps` (`~16.8 steps/s`, `158+` ván) | **`127,232 steps`** (`142 steps/s`, **`1,987` ván**) | **5.0× steps** |
| `Hard` — Số bước & số ván | `30,336 steps` (`~16.9 steps/s`, `167+` ván) | **`336,384 steps`** (`140 steps/s`, **`8,537` ván**) | **11.1× steps** |
| Tổng dữ liệu (`Easy + Hard`) | `55,552 steps` | **`463,616 steps`** | **Gấp 8.3×** |
| `critic_loss` cuối train | Dao động mạnh `2.35 – 3.80` | Ổn định **`0.15 – 0.37`** | Giảm ~10× |

### 2.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván) & Quy đổi điểm Subtask B ($S_B$)

Theo quy tắc chấm điểm Subtask B, kỳ vọng điểm mỗi ván được tính trực tiếp từ tỷ lệ thắng/hòa và hiệu số quân sống $\Delta N$:
$$S_B = 0.8 \cdot \text{win} + 0.4 \cdot \text{draw} + 0.1 + 0.1 \cdot \frac{\text{kill\_pct} - \text{death\_pct}}{100}$$

| Bài kiểm tra | Đối thủ | Baseline chị Kim Anh *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v1` *(Win / Kill / Death / K/D / Len / $S_B$)* | Nhận xét |
| :--- | :--- | :--- | :--- | :--- |
| `easy_to_easy` | `random` | `100.0%` / `100.0%` / `0.6%` / `180.00` / `58` / `0.999` | `100.0%` / `100.0%` / **`0.1%`** / **`810.00`** / **`34.2`** / `1.000` | Dứt điểm nhanh hơn 1.7× |
| `easy_to_easy` | `base_policy` | `0.0%` / `4.9%` / `100.0%` / `0.05` / `56` / `0.005` | `0.0%` / **`34.1%`** / `100.0%` / **`0.34`** / `39.5` / `0.034` | Giết địch tăng **7.0×**, vẫn thua 100% |
| `hard_to_hard` | `random` | `100.0%` / `100.0%` / `0.3%` / `311.46` / `60` / `1.000` | `100.0%` / `100.0%` / **`0.1%`** / **`1350.00`** / **`33.2`** / `1.000` | Dứt điểm nhanh hơn 1.8× |
| `hard_to_hard` | `base_policy` | `0.0%` / `12.3%` / `100.0%` / `0.12` / `46` / `0.012` | **`14.0%` (draw `2.0%`)** / **`76.4%`** / `98.0%` / **`0.78`** / `104.9` / **`0.198`** | Thoát mốc 0%, thắng 7/50 ván |
| `easy_to_hard` | `random` | `100.0%` / `100.0%` / `1.3%` / `76.42` / `78` / `0.999` | `100.0%` / `100.0%` / **`0.1%`** / **`1012.25`** / `82.7` / `1.000` | Hạn chế mất quân khi chuyển map |
| `easy_to_hard` | `base_policy` | `0.0%` / `6.5%` / `99.9%` / `0.07` / `125` / `0.007` | `0.0%` / **`33.5%`** / `99.8%` / **`0.34`** / `129.6` / `0.034` | Giết địch tăng **5.2×**, vẫn thua 100% |

![Đường cong huấn luyện MAPPO v1](../runs/policy_v1/mappo_v1_training_curves.png)

---

## 3. Phân tích lý thuyết: Tại sao kết quả lại như vậy? *(Hợp nhánh BFS → Đào sâu DFS)*

### 3.1. Vì sao `MAPPO v1` vượt xa bản chị Kim Anh dù cùng mạng, cùng thưởng, cùng đối thủ?

1. **Lưu lượng trải nghiệm gấp 8.3× (`55,552 → 463,616 steps`):** Ở bản chị Kim Anh, mỗi lần chạy chỉ đủ ~`160–170` ván trên CPU, phần lớn bước đi bị tiêu tốn ở giai đoạn đầu chưa biết áp sát. Với `4` môi trường chạy song song trên GPU, `MAPPO v1` đi qua `1,987` ván `Easy` và `8,537` ván `Hard`, đủ thời gian để Actor rèn phản xạ cận chiến và rút ngắn thời gian hạ sạch đội `Random` từ `58–60` lượt xuống `33–34` lượt. Nhờ vậy khi gặp `base_policy`, tỷ lệ hạ địch nhảy vọt từ `4.9%–12.3%` lên `34.1%–76.4%` (`K/D` tăng `6.5×` ở `hard_to_hard`).
2. **Ổn định thang giá trị Critic (`ValueNorm` + `vf_clip` + $\Phi \in [0,1]$):** Trong code gốc của chị Kim Anh, thế năng tiếp cận cộng thẳng tổng kênh địch $\Phi = \sum \text{enemy}$ (không chặn cận trên), nên khi lính đứng giữa đám đông địch giá trị mục tiêu thay đổi biên độ lớn, kéo `critic_loss` ở cuối train nhảy vọt lên `2.35 – 3.80`. Khi chuẩn hóa về $\Phi \in [0, 1]$ kèm `ValueNorm` (đưa target về trung bình `0`, phương sai `1`), `critic_loss` giữ ổn định quanh `0.15 – 0.37` suốt 1,314 vòng, giúp ước lượng advantage GAE chính xác hơn.

### 3.2. Nhưng tại sao tăng gấp 8.3× dữ liệu mà `v1` vẫn thua `84%` trên `Hard` và `100%` trên `Easy` trước `base_policy`?

* **Hợp nhánh triệu chứng từ số liệu sẵn có (BFS ngắn trên nhật ký `*_history.jsonl` và `results_A.json`):**
  1. **Triệu chứng 1 — Bão hòa ngay từ những phút đầu:** Trên `mappo_v1_easy_history.jsonl`, chỉ sau **1.37 phút** (`11,520 steps`, `28` ván) tỷ lệ thắng `Random` đã chạm `100%`; sau **2.45 phút** (`20,992 steps`) tỷ lệ chết tụt xuống `< 1.0%`. Tương tự trên `Hard`, `win = 100%` ở phút **1.59** (`13,824 steps`) và `death < 1.0%` ở phút **2.28**. Nghĩa là **83% thời gian train `Easy` và 94% thời gian train `Hard`**, quân ta chỉ lặp đi lặp lại kịch bản thắng áp đảo `100%` trong `32–49` lượt với tỷ lệ chết `0.00% – 0.06%`.
  2. **Triệu chứng 2 — Gãy ngay khi gặp đối thủ biết đánh trả:** Trước `base_policy`, `easy_to_easy` chết sạch `100%` chỉ trong `39.5` lượt (`K/D = 0.34`), còn `hard_to_hard` tuy hạ được `76.4%` địch nhưng vẫn chết tới `98.0%` (`K/D = 0.78 < 1.0`).
  3. **Triệu chứng 3 — Nghịch lý "chạy lâu hơn nhưng không qua nổi `K/D = 1`":** `Hard` được chạy nhiều gấp `2.6×` số bước so với `Easy` (`336k` vs `127k`), `entropy` giảm sâu hơn (`0.35` vs `1.03`), giúp `kill` tăng từ `34.1%` lên `76.4%`, nhưng cuối cùng vẫn bị chặn dưới ngưỡng `K/D < 1.0`. Điều này chứng tỏ **lỗi không nằm ở việc thiếu thời gian train thêm trên `Random`**.

* **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nguyên nhân gốc $P^*$):**
  1. **Số đo:** Tỷ lệ chết khi train là `0.06%` suốt 94% thời gian cuối, nhưng sang gặp `base_policy` thì chết `98.0% – 100.0%` (`K/D` từ `0.34` đến `0.78`).
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ:** Dưới chiết khấu $\gamma = 0.99$, phần thưởng đến sớm luôn có giá trị lớn hơn phần thưởng đến muộn. Khi đối thủ `Random` di chuyển bừa bãi và hầu như không phản công phối hợp, chiến lược tối ưu để tối đa hóa tổng thưởng chiết khấu là **lao thẳng ùa lên áp sát nhanh nhất có thể** để hạ địch trong `32–34` lượt. Quân lính **chưa bao giờ rơi vào tình huống bị dồn sát thương, thấp máu, hay phải tính toán rút về `green_zone` / tránh `red_zone`**.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P^*$ — Sụp đổ phân phối trạng thái giao tranh do đối thủ tĩnh quá yếu):** Trong Policy Gradient, hướng cập nhật tham số phụ thuộc trực tiếp vào phân phối trạng thái thực tế $d^{\pi_\theta, \pi_{\text{opp}}}(s)$ do cặp chính sách $(\pi_\theta, \pi_{\text{opp}})$ sinh ra:
     $$\nabla_\theta J(\theta) = \mathbb{E}_{s \sim d^{\pi_\theta, \pi_{\text{opp}}},\, a \sim \pi_\theta}\!\left[\nabla_\theta \log \pi_\theta(a \mid o)\, A^{\pi_\theta, \pi_{\text{opp}}}(s, a)\right]$$
     Khi $\pi_{\text{opp}} = \text{RandomPolicy}$, xác suất xuất hiện các trạng thái giao tranh cân bằng, tập trung hỏa lực hay cần hồi máu ở Zone xấp xỉ `0`. Hệ quả là **gradient dạy lính giữ mạng, đánh hội đồng và đọc Zone gần như triệt tiêu hoàn toàn** sau phút thứ 3.
  4. **Kiểm tra loại trừ (vì sao `dead_penalty = -1.0` hay chưa khóa nút đánh trượt chưa phải nút thắt cần mở trước):** Nếu giữ nguyên đối thủ `Random` mà chỉ tăng phạt chết từ `-1.0` lên `-5.0`, thì từ phút thứ 3 trở đi `death ≈ 0.06%`, nên thành phần phạt chết gần như không được kích hoạt trong dữ liệu rollout. Muốn bất kỳ cơ chế thưởng hay kiến trúc nào dạy được kỹ năng giao tranh thật, trước hết **phân phối trạng thái $d^{\pi_\theta, \pi_{\text{opp}}}$ phải có giao tranh thật**.

### 3.3. Quyết định về thí nghiệm kiểm chứng phụ
Toàn bộ mạch giải thích trên đã được kiểm chứng trực tiếp bằng mốc định lượng trong nhật ký huấn luyện (`win = 100%` ở phút `1.4–1.6`, `death < 1%` ở phút `2.3–2.5`, `death = 0.06%` ở cuối train). Không tồn tại hai giả thuyết đối lập cần probe lại trên checkpoint `.pt`, nên **không thêm thí nghiệm phụ** để giữ phân tích gọn và đúng kỷ luật `WORKFLOW.md`.

---

## 4. Đề xuất bước sửa tối giản tiếp theo *(1 Version = 1 Đòn bẩy duy nhất)*

- **1 thay đổi duy nhất đánh thẳng vào $P^*$:** Thay đối thủ huấn luyện từ `100% RandomPolicy` sang **tự đấu với chính mình kết hợp kho bản sao quá khứ (Self-Play + PFSP-Lite, 100% tự sinh ngay trong notebook)**; giữ nguyên toàn bộ kiến trúc mạng, hàm thưởng và cấu hình tối ưu hóa của `v1`.
- **Nền tảng lý thuyết (tóm tắt bảo vệ vấn đáp):** Khi đối thủ cùng tiến hóa theo chính sách hiện tại $\pi_{\text{opp}} \leftarrow \{\pi_{\theta}, \pi_{\theta_{\text{past}}}\}$, áp lực giao tranh luôn duy trì quanh trạng thái cân bằng (`win ≈ 50%`, `death > 0`), buộc $d^{\pi_\theta, \pi_{\text{opp}}}(s)$ luôn chứa các pha cận chiến thật, thấp máu và tranh chấp Zone. Nhờ đó gradient tự động dạy lính dồn hỏa lực, giữ đội hình và hồi máu; việc giữ một tỷ lệ nhỏ đấu bản sao cũ + `Random` giúp tránh quên kỹ năng cơ bản và giảm dao động không dừng của học on-policy.
- **Kiểm tra ràng buộc Subtask A & B + luật thi:**
  - Tuyệt đối không nạp `base_policy_hard.pt` hay trọng số ngoài lúc train hoặc chọn checkpoint.
  - Khóa tổng thời gian train ≤ `56` phút; giữ nguyên cấu trúc `22` cells và contract TorchScript `load_policy()` chỉ dùng quan sát cục bộ `(N, 13, 13, 7) → (N, 21)`.
  - Tác động trực tiếp lên mục tiêu thắng + hiệu số quân sống $\Delta N$ của cả Subtask A (đủ 3 bài `E→E`, `H→H`, `E→H`) và Subtask B trước đối thủ chưa từng gặp.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Điểm đối đầu `base_policy` ở `hard_to_hard` vượt `K/D > 1.0` (từ `14%` lên `≥ 50%`), đồng thời `easy_to_easy` và `easy_to_hard` thoát khỏi mốc `0%` mà không đánh mất tỷ lệ thắng `100%` trước `random`.
  - *Tiêu chí `REVERT` / nút thắt kế tiếp:* Nếu sau khi bật tự đấu, hai đội sợ chết đứng giữ khoảng cách tới hết 500 lượt (`mean_len > 420` hoặc `draw > 15%`) và `K/D` không cải thiện, nguyên nhân chuyển sang hàm thưởng và sẽ xử lý ở version kế tiếp.
- **Ghi chú thực tế dự án:** Bản `policy-v2` chạy trước khi nhóm chuẩn hóa quy trình `WORKFLOW.md` đã gộp chung Self-Play cùng lúc với `ResConv`, khóa nút đánh trượt và chỉnh reward (`H→H` đạt `88.0%`, nhưng `E→E` còn `0.0%` và `E→H` còn `2.0%`). Vì vậy từ `policy-v3` trở đi, nhóm sẽ phân tích riêng trên số liệu `policy-v2` và khóa cứng kỷ luật **1 bản = 1 thay đổi**.

---

## 5. Tóm tắt thay đổi code (`Baseline chị Kim Anh → MAPPO v1`)

Chi tiết từng dòng xem tại: [diffs/policy_baseline_to_v1.diff.md](../diffs/policy_baseline_to_v1.diff.md) (`7` cells code: `4, 9, 11, 13, 15, 17, 21`).

1. **Cell 4:** Khóa `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` và `torch.set_num_threads(1)` trước `import battle_zones` để tránh xung đột luồng CPU khi chạy song song.
2. **Cell 9:** Đổi tỷ lệ ngân sách từ `25p / 30p` sang `15p / 40p` (tổng `55p ≤ 60p`) và ghi rõ chỉ dùng `base_policy_hard.pt` ở Cell 19 (eval-only).
3. **Cell 11:** Thêm lớp `ValueNorm` chuẩn hóa mục tiêu cho Critic (`MAPPO` theo Yu et al., 2022); giữ nguyên kiến trúc `MAPPOActor` và `CentralCritic`.
4. **Cell 13:** Thay vòng lặp đơn môi trường bằng `FastVecEnv` (`4` env qua `mp.Pipe`, nén ảnh `uint8`), thêm `truncation bootstrap` tại bước `500`, `vf_clip=0.2`, lịch giảm `LR` tuyến tính theo đồng hồ và chuẩn hóa thế năng tiếp cận bị chặn $\Phi \in [0,1]$.
5. **Cells 15, 17, 21:** Lưu nhật ký `*_history.jsonl`, kiểm tra tương thích TorchScript `load_policy()` với batch `(1, 17, 81)`, và xuất đồ thị + GIF replay để soi hành vi.

---

## 6. Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp

1. **Tăng tốc hạ tầng + ổn định toán học giúp khai thác đúng giới hạn của cấu hình gốc:** Chỉ riêng việc tăng gấp `8.3×` lượng dữ liệu và thêm `ValueNorm` (chưa đổi kiến trúc, thưởng hay đối thủ) đã đẩy tỷ lệ hạ `base_policy` từ `4.9%–12.3%` lên `34.1%–76.4%` và mở khóa trận thắng đầu tiên (`14%`) trên `hard_to_hard`.
2. **Tăng gấp 8× bước train trên đối thủ yếu không tạo ra kỹ năng mới:** Khi đối thủ quá yếu khiến `death → 0%` sau ~2.5 phút, thêm hàng trăm nghìn bước nữa chỉ tối ưu tốc độ lao lên đánh `Random`, còn năng lực đối đầu thực chiến bị khóa cứng dưới `K/D < 1.0`.
3. **Thế năng dẫn đường cần bị chặn cận trên và chuẩn hóa giá trị Critic là bắt buộc trong MARL 81 quân:** Thay `sum(enemy)` không giới hạn bằng $\Phi \in [0,1]$ kết hợp `ValueNorm` đưa `critic_loss` từ vùng dao động `2.35–3.80` về `0.15–0.37` trong suốt quá trình huấn luyện.
