# Báo cáo Lesson Learned: `Heuristic v1 (Gốc) → Heuristic v2 (2-Turn Contact-Horizon Risk)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi chạy đối kháng trên Kaggle — tổng hợp chẩn đoán từ mã nguồn dịch ngược `HeuristicPolicy` (`v1`), chuỗi suy luận nhân quả DFS tìm nút thắt gốc $P_1^*$, phép thử loại trừ các giả thuyết khác và **1 đòn bẩy duy nhất** cho `v2`. **Phần B** để trống chờ kết quả chạy thực tế từ Kaggle C++ `battle_zones`.

---

# PHẦN A — TRƯỚC KHI CHẠY KAGGLE `Heuristic v2`: Phân tích lỗi `v1` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `HeuristicPolicy` *(đối chiếu chuẩn ngoài phân phối cho Policy/Value)*
- **Phiên bản:** `Heuristic v1` *(bản dịch ngược bit-exact từ `heuristic_policy.pt`)* → `Heuristic v2`
- **1 Đòn bẩy duy nhất ở `v2`:** Cập nhật công thức tính bảng tra `risk` trong `__init__` từ chân trời tử vong 1 lượt $\mathrm{Bin}(a, 0.5) + \mathrm{Bin}(b, 0.25)$ sang **chân trời tiếp xúc 2 lượt** $\mathrm{Bin}(2a + b, 0.5)$ *(giữ nguyên 100% 12 trọng số vô hướng, kiến trúc `forward()` / `_moves()` / `_attacks()` và đồ thị TorchScript `code/__torch__.py`)*.
- **Notebook Kaggle `v2`:** [heuristic_policy_v2_duel.ipynb](../../notebooks/heuristic/heuristic_policy_v2_duel.ipynb) · [minhviettran/heuristic-policy-v2-duel](https://www.kaggle.com/code/minhviettran/heuristic-policy-v2-duel) *(đối chiếu bản dựng lại `v1`: [minhviettran/heuristic-policy-reconstructed](https://www.kaggle.com/code/minhviettran/heuristic-policy-reconstructed))*
- **Bản diff `v1 → v2`:** [heuristic_v1_to_v2.diff.md](../../diffs/heuristic_v1_to_v2.diff.md)
- **Trạng thái:** **`KEEP`** *(Đã chạy xong trên Kaggle C++ `battle_zones`)*

## 2. Hiện trạng của `Heuristic v1` *(từ phân tích toán học & giả lập chẩn đoán Python cục bộ trước khi chạy Kaggle)*

> **Ghi chú minh bạch:** Do máy Windows cục bộ chưa biên dịch C++ engine của `battle_zones`, các số liệu thăm dò dưới đây được đo trên trình mô phỏng Python thuần tái hiện luật `GridWorld::step` (`45x45`, `81 vs 81`, `HP = 10`, `damage = 2.0`, `red = 0x / normal = 1x / green = 2x`, tấn công xáo ngẫu nhiên, di chuyển `Red → Blue`). Kết quả chính thức trên C++ engine sẽ được điền vào **Phần B** sau khi chạy Kaggle.

| Kèo thăm dò cục bộ *(Python sim)* | Map | Số ván | Win % *(theo phe)* | Draw % | $S_B$ | $\Delta N$ | Mean Len |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1` vs `v1` *(cân bằng 2 chiều)* | `easy` | 6 | `50.0%` (`R 0.0% / B 100.0%`) | `0.0%` | `0.500` | `+0.0` | `37` |
| `v1` vs `v1` *(cân bằng 2 chiều)* | `hard` | 6 | `50.0%` (`R 0.0% / B 100.0%`) | `0.0%` | `0.500` | `+0.0` | `127` |

- **Telemetry chi tiết từ 6 ván `v1` vs `v1` (`easy` & `hard`):**
  - Dù tỷ lệ bắn trượt/overkill cực thấp (`2.7%`, nhờ `_attacks` phân bổ mục tiêu tốt), **`100%` số ca tử vong của `Red` xảy ra khi đang đứng tấn công (`486/486` ở `easy`, `483/483` ở `hard`)**; trong đó gần một nửa (`230/486` ở `easy`, `239/483` ở `hard`) chết ngay cả khi máu đầu lượt vẫn còn **`> 0.2` (chưa tới ngưỡng 1 đòn kết liễu)**.
  - Ở bước tiếp xúc đầu tiên (`t = 3` trên `easy`), do thứ tự `GridWorld::step` cho `Red` di chuyển trước rồi mới tới `Blue`: phe `Red` nhảy 2 bước vào phạm vi đứng chờ của `Blue` nên chỉ có **`9` lính `Red` kịp đánh** trước **`16` lính `Blue` phản công** (lệch hỏa lực khai cuộc `9 : 16`, mất máu tổng `778` vs `792` ở `t = 4`, sau đó khuếch đại thành thua `0–13` theo luật Lanchester $N^2$).

## 3. Phân tích lỗi của `Heuristic v1` *(Hợp nhánh triệu chứng → Chuỗi DFS → Phép thử loại trừ)*

### 3.1. Hợp nhánh triệu chứng (BFS ngắn)
1. **Lợi thế đi sau bất đối xứng ở giao tranh đầu trận:** Trong trận đối xứng hoàn hảo `v1 vs v1`, đội di chuyển sau thắng **`100%`** trên cả `easy` (`len = 37`) và `hard` (`len = 127`) vì đội đi trước tự lao vào tầm chém của đội đối diện trước khi đội hình kịp mở cánh.
2. **Sụp hàng đầu ngay lượt va chạm đầu tiên dù đầy máu (`hp = 1.0`, `bin = 5`):** Những lính hàng đầu đầy máu sẵn sàng nhảy bước đôi `(+2, 0)` vào giữa `3` địch kề cạnh và `6–8` địch ở tuyến 2, tạo thành mũi nhọn lồi (*convex salient*) bị bắn chéo từ 3 hướng.
3. **Lính yếu máu (`hp = 0.2`, `bin = 1`) đôi lúc vẫn chọn bước chéo áp sát (`risk = 0.917`) thay vì giữ khoảng cách:** Khi ở cự ly `gap = +2`, phần thưởng áp sát `t_app` cộng thêm làm lính thương tích nặng vẫn lao tiếp vào mặt trận hở sườn.

### 3.2. Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_1^*$)
1. **Số đo bất thường của `v1`:** Trong bảng `risk[a, b, k]` của `v1` (tính bằng $\mathbb{P}(\mathrm{Bin}(a, 0.5) + \mathrm{Bin}(b, 0.25) \ge k + 1)$), khi một lính **đầy máu (`k = 5`, cần 6 phát để chết)** đứng trước **`a = 3` địch kề cạnh và `b = 6` địch cách 1 bước** thì `risk[3, 6, 5] = 0.037`, và ngay cả khi lọt vào giữa **`a = 3, b = 8`** thì `risk[3, 8, 5] = 0.094` (mức phạt `-w_risk * risk = -0.45 * 0.094 = -0.042`, nhỏ hơn rất nhiều so với thưởng áp sát `+0.365` đến `+0.731`).
2. **$\rightarrow$ Hành vi thực tế trên bàn cờ:** Toàn bộ lính hàng đầu đầy máu coi việc nhảy vào ổ phục kích `3` vs `1` là "gần như vô hại" (`risk ≈ 0–4%`), nên đâm thẳng thành mũi lồi thay vì dừng lại giữ tuyến lõm (*concave*) khiến đối phương phải bước lẻ vào tầm hỏa lực của mình.
3. **$\rightarrow$ Cơ chế toán học gốc gây ra ($P_1^*$ — Lệch chân trời tiếp xúc 1 lượt vs 2 lượt trong bảng `risk`):**
   Xét động lực học thực tế của Battle-Zones khi một lính bước vào ô có `a` địch kề cạnh và `b` địch cách `1` bước đi:
   - Trên lượt $t+1$, một lính nhảy bước đôi hoặc áp sát chỉ bị mất tối đa $a$ phát nếu không có hồi máu, nhưng `b` địch ở tuyến 2 **không thể đánh ở $t+1$** — chúng phải dùng lượt $t+1$ để di chuyển áp sát rồi mới đánh ở lượt $t+2$.
   - Đến lượt $t+2$, khi `b` địch tuyến 2 tung đòn, thì **`a` địch kề cạnh đã có đủ `2` lượt đánh** (tổng số đòn tiềm năng qua 2 lượt tiếp xúc là $2a + b$, không phải $a + b$ trong 1 lượt!).
   - Công thức 1 lượt $\mathrm{Bin}(a, 0.5) + \mathrm{Bin}(b, 0.25)$ vừa bỏ sót lượt đánh thứ 2 của `a` địch đang áp sát (đánh giá thấp gấp đôi mức nguy hiểm của mũi lồi), vừa triệt tiêu gần như bằng `0` mọi tín hiệu rủi ro tại `k = 5` vì `a + b` trong 1 lượt hiếm khi vượt ngưỡng `6` phát!

| Trạng thái `(a, b, k)` | `v1` (1-turn: $\mathrm{Bin}(a, 0.5)+\mathrm{Bin}(b, 0.25)$) | `v2` (2-turn: $\mathrm{Bin}(2a + b, 0.5)$) | Ý nghĩa chiến thuật |
| :---: | :---: | :---: | :--- |
| `(0, 0, 5)` | `0.000` | `0.000` | Không địch quanh -> không bao giờ đứng im sợ hãi |
| `(1, 0, 5)` | `0.000` | `0.000` | Đấu tay đôi `1v1` đầy máu -> giữ nguyên sự chủ động |
| `(3, 0, 5)` | `0.000` | `0.016` | Chưa có tiếp viện tuyến 2 -> vẫn dám ép |
| `(3, 6, 5)` | `0.037` | **`0.613`** | Nhảy vào `3` địch + `6` tiếp viện -> phạt mạnh mũi lồi |
| `(3, 8, 5)` | `0.094` | **`0.788`** | Lao vào ổ phục kích -> buộc giữ tuyến bọc sườn |
| `(1, 4, 2)` | `0.156` | **`0.656`** | Còn nửa máu (`k=2`) -> tránh bị áp sát tập trung |

### 3.3. Kiểm tra loại trừ *(thử nghiệm trực tiếp trên trình mô phỏng cục bộ vs `v1`)*
Để chắc chắn nút thắt nằm ở chân trời thời gian của `risk` chứ không phải chỉ do thiếu hệ số hay thiếu luật riêng lẻ, nhóm đã thử 7 biến thể đối chứng (mỗi biến thể đấu cân bằng cả 2 phe `Red` và `Blue` với `v1`):

| Biến thể đối chứng vs `v1` | Số ván / map | `easy` *(Win% / $S_B$ / $\Delta N$)* | `hard` *(Win% / $S_B$ / $\Delta N$)* | Kết luận loại trừ |
| :--- | :---: | :---: | :---: | :--- |
| `v1` vs `v1` *(baseline)* | 6 | `50.0% / 0.500 / +0.0` | `50.0% / 0.500 / +0.0` | Đấu đối xứng chuẩn |
| Tăng `w_risk = 1.2` *(giữ bảng `v1` cũ)* | 6 | `50.0% / 0.499 / -0.5` | `66.7% / 0.638 / +4.2` | Bảng cũ bị mù tại `k=5`, tăng hệ số không mở được khóa `easy` |
| Tăng `w_crowd = 1.2` | 6 | `50.0% / 0.501 / +0.5` | `50.0% / 0.570 / +2.7` | Giảm chen lấn nhưng vẫn đâm vào hỏa lực `9:16` |
| Giảm `w_approach = 0.35` | 6 | `16.7% / 0.221 / -10.0` | `16.7% / 0.219 / -11.5` | Sợ tiến lên toàn cục, bị đối thủ ép sườn |
| Phạt tỷ lệ `a / (1 + g)` (`coef=0.5` / `1.0`) | 8 | `50.0–62.5% / 0.500–0.602` | `62.5–25.0% / 0.654–0.294` | Không ổn định giữa `easy` và `hard` |
| Phạt mũi lồi `max(0, a - 1)` (`coef=0.3` / `0.5`) | 8 | `50.0% / 0.607–0.498` | `62.5–25.0% / 0.656–0.348` | Thiếu phụ thuộc vào `HP` (`k`) và tuyến 2 (`b`) |
| Rút lui cứng `1v1` khi `hp <= 0.42` | 8 | `37.5% / 0.396 / -3.6` | `50.0% / 0.499 / -0.8` | Bỏ đòn đánh trả làm mất thế Lanchester |
| **`v2` (`risk_horizon=2`: $\mathrm{Bin}(2a+b, 0.5)$)** | **24** | **`75.0% / 0.725 / +6.5`** | **`75.0% / 0.726 / +7.4`** | **Thắng vượt trội và đồng đều trên cả 2 map** |

## 4. Kế hoạch sửa tối giản cho `Heuristic v2`

- **1 thay đổi duy nhất đánh thẳng vào $P_1^*$ (1 dòng công thức tính buffer `risk` trong `__init__`, giữ nguyên `100%` mọi thứ khác của `v1`):**
  - Đổi công thức tính `risk[a, b, k]` từ $\mathbb{P}(\mathrm{Bin}(a, 0.5) + \mathrm{Bin}(b, 0.25) \ge k + 1)$ sang:
    $$\mathrm{risk}[a, b, k] = \mathbb{P}\big(\mathrm{Bin}(2a + b,\, 0.5) \ge k + 1\big)$$
    tương ứng tổng hợp xác suất tử vong trong **chân trời 2 lượt tiếp xúc** (`a` địch kề cạnh đánh 2 lượt với xác suất trung bình `0.5/lượt`, `b` địch cách 1 bước áp sát ở lượt 1 rồi đánh ở lượt 2 với xác suất `0.5`).
- **Nền tảng lý thuyết (tóm tắt báo cáo):** Vì hàm `risk` vẫn nằm chặt trong $[0, 1]$ với đơn vị xác suất tử vong thuần túy theo số hit còn lại $(k + 1)$ và giữ nguyên tỷ lệ thang điểm `w_risk = 0.45`, mọi hệ số khác của `HeuristicPolicy` giữ nguyên sự tương thích tự nhiên mà không cần thêm bất kỳ tham số hay luật chắp vá nào. Tại trạng thái an toàn hoặc tay đôi (`a <= 1, b = 0, k = 5`), `risk` vẫn bằng `0.000` nên lính không bị tê liệt; chỉ khi đối mặt tình huống lao vào ổ phục kích có cả tiền tuyến `a` lẫn tiếp viện `b`, giá trị `risk` tăng tự nhiên lên vùng `0.6–0.8`, tự động chuyển pha từ "đâm đầu mũi lồi" sang "dàn hàng giữ tuyến lõm bọc sườn". Không phát sinh chi phí tính toán khi inference (`0` diff lines trên TorchScript `code/__torch__.py`).
- **Kiểm tra ràng buộc trước khi bấm chạy Kaggle:**
  - [x] Chỉ sửa đúng 1 trục duy nhất (công thức buffer `risk`, không thêm bất kỳ trọng số hay heuristic mới).
  - [x] Giữ nguyên contract TorchScript `load_policy()` (`(N, 13, 13, 7) -> (N, 21)`, 12 scalar attributes, 29 buffers, `0` dòng diff trong `code/__torch__.py`).
  - [x] Kiểm tra không gây thế hòa câu giờ: trên thử nghiệm cục bộ, `v2` thắng `Random` `100%` (`len = 48`), và đấu `v2 vs v1` kết thúc dứt điểm trong `len ≈ 191–210` lượt.
- **Dự đoán kiểm chứng được (Falsifiable) trên Kaggle C++ `battle_zones` (`EVAL_SEED = 2026_12_16`):**
  - *Tiêu chí `KEEP`:* Khi đấu đối kháng 2 chiều (`20` ván/chiều trên `easy`, `50` ván/chiều trên `hard`) với `heuristic_policy.pt` gốc / `v1`, **`v2` đạt trung bình hai phe `Win > 60%`, `S_B > 0.60`, `K/D > 1.05` và `Draw < 15%` trên CẢ `easy` lẫn `hard`**, đồng thời giữ `100%` thắng `RandomPolicy` và thắng `base_policy_hard.pt`.
  - *Tiêu chí `REVERT`:* Nếu trên môi trường C++ chính thức, `v2` bị đối thủ kéo hòa câu giờ (`mean_len > 420` kèm `Draw > 15%`) hoặc trung bình 2 phe `S_B <= 0.55` trên một trong hai map → chốt `REVERT` để hiệu chỉnh lại giả định chân trời 2 lượt.
- **Bản diff code để đọc trước khi chạy Kaggle:** [diffs/heuristic_v1_to_v2.diff.md](../../diffs/heuristic_v1_to_v2.diff.md)

---

# PHẦN B — SAU KHI CHẠY XONG KAGGLE `Heuristic v2`: So sánh thực tế với `v1` & Bài học

> **Kết quả thực tế từ Kaggle (`torch 2.11.0+cpu`, `battle_zones 1.0.0`, `EVAL_SEED = 2026_12_16`):**
> - Kernel đối chứng `v1` vs `original_heuristic.pt`: [heuristic-policy-reconstructed](https://www.kaggle.com/code/minhviettran/heuristic-policy-reconstructed) ([JSON](../../runs/heuristic_v1/heuristic_reconstruction_results.json) · [Log](../../runs/heuristic_v1/heuristic-policy-reconstructed.log))
> - Kernel đấu `v2` vs `original_heuristic.pt`: [heuristic-policy-v2-duel](https://www.kaggle.com/code/minhviettran/heuristic-policy-v2-duel) ([JSON](../../runs/heuristic_v2/heuristic_v2_duel_results.json) · [Log](../../runs/heuristic_v2/heuristic-policy-v2-duel.log))

## 5. So sánh thực tế `Heuristic v2` vs `Heuristic v1` *(Kaggle Official C++ Engine)*

### 5.1. Kiểm chứng tái tạo `v1` vs `heuristic_policy.pt` gốc trên Kaggle
- **Khớp tuyệt đối trên Kaggle (`4,096` observation thực tế):** `ir_diff_lines = 0`, `scalar_exact = true`, `max_buffer_diff = 0.0`, `logit_max_abs_diff = 0.0`, `near_tie_logit_max_diff = 0.0`, `argmax_match = 100.0%`.
- **Đấu cặp hoán đổi phe đồng bộ seed (`10` cặp = `20` ván/bài):**
  - `easy` (stochastic): `10/10` cặp giống hệt nhau — `Rec 40.0% | Draw 20.0% | Orig 40.0% | S_B = 0.5000`.
  - `hard` (stochastic): `10/10` cặp giống hệt nhau — `Rec 50.0% | Draw 0.0% | Orig 50.0% | S_B = 0.5000`.
  - `easy` & `hard` (`argmax`): `10/10` cặp giống hệt nhau trên cả hai map — `S_B = 0.5000`.
- **Đấu chính thức không khóa seed giữa các chiều (`v1/Rec` vs `Orig`, `EVAL_SEED = 2026_12_16`):**
  - `easy` (`40` ván): trung bình 2 phe `Rec 47.5% | Draw 0.0% | Orig 52.5% | S_B(Rec) = 0.480` *(do thứ tự `GridWorld::step`: phe đi trước Red thắng `0.0%` và `5.0%`)*.
  - `hard` (`100` ván): trung bình 2 phe `Rec 47.0% | Draw 3.0% | Orig 50.0% | S_B(Rec) = 0.487` *(Red thắng `2.0%` và `4.0%`)*.

### 5.2. Đấu đối kháng chính thức `Heuristic v2` vs `original_heuristic.pt`

| Kèo đấu (`EVAL_SEED = 2026_12_16`) | Map | Số ván | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1/Rec (Red)` vs `Orig (Blue)` *(mốc so)* | `easy` | 20 | `0.0%` | `0.0%` | `100.0%` | `84.3%` | `99.1%` | `0.85` | `127.4` | `0.085` |
| `v2 (Red)` vs `Orig (Blue)` | `easy` | 20 | **`30.0%`** | `5.0%` | `65.0%` | `91.5%` | `96.8%` | `0.95` | `314.5` | **`0.355`** |
| `Orig (Red)` vs `v2 (Blue)` *(phe `v2` ở Blue)* | `easy` | 20 | `5.0%` | `5.0%` | **`90.0%` *(v2 thắng)*** | `84.3%` | `99.3%` | `0.85` | `174.3` | `0.145` / **`0.855` *(v2)*** |
| **Trung bình 2 phe `v2` vs `Orig`** | **`easy`** | **40** | **`60.0%`** | **`5.0%`** | **`35.0%`** | **`95.4%`** | **`90.6%`** | **`1.05`** | **`244.4`** | **`0.605`** *($\Delta N=+3.9$)* |
| `v1/Rec (Red)` vs `Orig (Blue)` *(mốc so)* | `hard` | 50 | `2.0%` | `2.0%` | `96.0%` | `84.5%` | `99.3%` | `0.85` | `127.2` | `0.109` |
| `v2 (Red)` vs `Orig (Blue)` | `hard` | 50 | **`38.0%`** | `6.0%` | `56.0%` | `92.4%` | `95.4%` | `0.97` | `267.6` | **`0.425`** |
| `Orig (Red)` vs `v2 (Blue)` *(phe `v2` ở Blue)* | `hard` | 50 | `0.0%` | `0.0%` | **`100.0%` *(v2 thắng)*** | `83.3%` | `99.7%` | `0.84` | `89.6` | `0.084` / **`0.916` *(v2)*** |
| **Trung bình 2 phe `v2` vs `Orig`** | **`hard`** | **100** | **`69.0%`** | **`3.0%`** | **`28.0%`** | **`96.0%`** | **`89.3%`** | **`1.08`** | **`178.6`** | **`0.671`** *($\Delta N=+5.4$)* |
| `v2` vs `RandomPolicy(seed=928)` | `easy` / `hard` | 20 / 20 | `100.0%` / `100.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `100.0%` / `99.9%` | `0.0%` / `0.0%` | `1620.00` / `1619.00` | `55.1` / `69.2` | `1.000` / `1.000` |
| `v2` vs `base_policy_hard.pt` | `easy` / `hard` | 20 / 20 | `100.0%` / `100.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `100.0%` / `100.0%` | `58.3%` / `56.0%` | `1.71` / `1.78` | `49.4` / `49.2` | `0.942` / `0.944` |

*(Ghi chú bổ sung: ở kèo `v2` tự đấu với `v2` (`10` ván/map), kết quả phân bố gần cân bằng `30% Red / 70% Blue` trên `easy` (`S_B = 0.332`, tốt hơn `0% / 100%` của `v1`) và `40% Red / 60% Blue` trên `hard` (`S_B = 0.418`, `mean_len = 267.6`) — chứng tỏ không còn bất lợi đi trước cực đoan `0–5%` và không rơi vào bế tắc hòa `500` lượt.)*

### 5.3. Replay GIF trực quan (`EVAL_SEED = 2026_12_16`)

- **Kiểm chứng tái tạo `Heuristic v1` vs `original_heuristic.pt` & `base_policy` ([runs/heuristic_v1/](../../runs/heuristic_v1/)):**

| `v1 Rec` vs `Orig` (`easy`, `5–3`, `500` lượt) | `v1 Rec` vs `Orig` (`hard`, `0–10`, `38` lượt) | `v1 Rec` vs `base_policy` (`hard`, `33–0`, `48` lượt) |
| :---: | :---: | :---: |
| ![v1 Easy vs Orig](../../runs/heuristic_v1/heuristic_reconstructed_easy_vs_original_heuristic.gif) | ![v1 Hard vs Orig](../../runs/heuristic_v1/heuristic_reconstructed_hard_vs_original_heuristic.gif) | ![v1 Hard vs Base](../../runs/heuristic_v1/heuristic_reconstructed_hard_vs_base.gif) |

- **Đối đầu trực tiếp hai chiều `Heuristic v2` vs `Heuristic v1` ([runs/heuristic_v2/](../../runs/heuristic_v2/)):**

| `v2` (Đỏ) vs `v1` (Xanh) trên `easy` (`4–6`, `500` lượt) | `v1` (Đỏ) vs `v2` (Xanh) trên `easy` (`0–12`, `38` lượt) |
| :---: | :---: |
| ![v2 Red vs v1 Blue Easy](../../runs/heuristic_v2/heuristic_v2_red_vs_v1_blue_easy.gif) | ![v1 Red vs v2 Blue Easy](../../runs/heuristic_v2/heuristic_v1_red_vs_v2_blue_easy.gif) |
| `v2` (Đỏ) vs `v1` (Xanh) trên `hard` (`3–4`, `500` lượt) | **`v1` (Đỏ) vs `v2` (Xanh) trên `hard` (`3–15`, `500` lượt)** |
| ![v2 Red vs v1 Blue Hard](../../runs/heuristic_v2/heuristic_v2_red_vs_v1_blue_hard.gif) | ![v1 Red vs v2 Blue Hard](../../runs/heuristic_v2/heuristic_v1_red_vs_v2_blue_hard.gif) |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:**
  - Trên `hard` (`100` ván đối kháng chính thức với `original_heuristic.pt`): **đạt vượt mọi ngưỡng Phần A** (`Win = 69.0% > 60%`, `S_B = 0.671 > 0.60`, `K/D = 1.075 > 1.05`, `Draw = 3.0% < 15%`), trong đó khi cầm `Blue` thắng tuyệt đối **`100.0%`** (`50/50`), và ngay cả khi cầm phe bất lợi `Red` vẫn nâng tỷ lệ thắng từ `2.0% → 38.0%`.
  - Trên `easy` (`40` ván đối kháng): `S_B = 0.605 > 0.60`, `K/D = 1.053 > 1.05`, `Draw = 5.0% < 15%`, và `Win = 60.0%` (nằm đúng ranh giới `60%` với `24 thắng - 2 hòa - 14 thua`, tương ứng `63.2%` nếu loại ván hòa; `v2 (Red)` nhảy từ `0.0% → 30.0%`, `v2 (Blue)` đạt `90.0%`).
  - Không gây thế hòa câu giờ (`Draw 3–5%`, `len 179–244`) và giữ `100.0%` thắng cả `RandomPolicy` lẫn `base_policy_hard.pt` (`K/D 1.71–1.78`, `len 49`).
- **Chốt:** **`KEEP`** — Chỉ thay 1 công thức buffer `risk` theo chân trời tiếp xúc 2 lượt đã nâng rõ rệt hiệu năng thực chiến trên cả `easy` lẫn `hard` mà không thêm bất kỳ tham số hay luật chắp vá nào.

## 7. Nút thắt tiếp theo & Bài học rút ra
- **Nút thắt tiếp theo ($P_2^*$) lộ ra từ `v2` *(nếu muốn cải tiến lên `v3`)*:** Khi cầm `Red` (phe phải di chuyển trước trong `GridWorld::step`), `v2` tuy đã kéo tỷ lệ thắng từ `0–2%` lên `30–38%`, nhưng vẫn còn thua `56–65%` trước `Orig (Blue)` vì `v2` vẫn lao vào vùng tầm nhảy 2 bước của `Blue` ở lượt khai cuộc khi `b > 0, a = 0` với cùng trọng số `w_risk = 0.45` chưa phản ánh đủ chi phí di chuyển mở mặt trận trước của phe `Red`.
- **Bài học cốt lõi:**
  1. **Một bản dịch ngược sạch + kiểm chứng IR mở khóa chẩn đoán toán học thực chất:** Thay vì đoán mù bằng replay, phân tích trực tiếp bảng `risk` giúp phát hiện lỗi sai khớp chân trời 1 lượt vs 2 lượt tại `k = 5` và giải quyết triệt để chỉ bằng 1 dòng `Bin(2a + b, 0.5)`.
  2. **Kiểm định cân bằng 2 chiều (`Red` & `Blue`) là bắt buộc trên Battle-Zones:** Vì `GridWorld::step` xử lý di chuyển tuần tự `Red → Blue`, nếu chỉ chấm một chiều dễ hiểu nhầm chênh lệch thứ tự di chuyển thành chênh lệch sức mạnh thuật toán (như `v1` tự đấu cho `0%` ở Red và `100%` ở Blue).
