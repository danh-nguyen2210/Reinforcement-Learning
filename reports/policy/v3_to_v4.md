# Báo cáo Lesson Learned: `MAPPO v3 (REVERT → nền v2) → MAPPO v4 (Invalid-Action Masking trong MAPPOActor)`

> **Trình tự 2 pha theo [WORKFLOW.md](../../WORKFLOW.md):** **Phần A** được viết hoàn chỉnh trước khi bấm chạy `MAPPO v4` trên Kaggle; **Phần B** để trống chờ kết quả thực tế từ `a-policy-based-v4`.
> **Lưu ý kế thừa nhánh (`REVERT` ở `v3`):** Do `MAPPO v3` (`dead_penalty = -4.0`) đã chốt **`REVERT`** trong [v2_to_v3.md](v2_to_v3.md), code của **`MAPPO v4`** được nhánh trực tiếp từ nền chuẩn **`MAPPO v2` (`KEEP`, `dead_penalty = -1.0`)** — tức trả `dead_penalty` về lại `-1.0`, giữ nguyên 100% mạng CNN nhẹ cùng Self-Play PFSP-Lite của `v2`, và chỉ thêm đúng **1 đòn bẩy duy nhất** ở đầu ra `MAPPOActor`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v4`: Tổng kết bài học `v2`/`v3` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v3 (REVERT → quay về nền MAPPO v2)` → `MAPPO v4` (`mappo_v4`)
- **1 Đòn bẩy duy nhất ở `v4`:** **Trục (C) Kiến trúc đầu ra Actor** — tích hợp khóa hành động bất khả thi theo vật lý (**`Invalid-Action Masking`**) trực tiếp bên trong `MAPPOActor.forward(obs)` *(trên nền [A_policy_based_v2.ipynb](../../notebooks/policy/A_policy_based_v2.ipynb), giữ nguyên `dead_penalty = -1.0`, Self-Play PFSP-Lite và toàn bộ siêu tham số PPO của `v2`)*.
- **Kaggle Notebook `v4`:** [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb) · [minhviettran/a-policy-based-v4](https://www.kaggle.com/code/minhviettran/a-policy-based-v4) *(GPU T4)*
- **Trạng thái:** `Đang chạy Kaggle`

## 2. Hiện trạng trước `v4` *(đối chiếu nền chuẩn `MAPPO v2` (`KEEP`) và bản thử sai `MAPPO v3` (`REVERT`))*

### 2.1. Bảng kết quả chính thức Subtask A (`EVAL_SEED = 2026_12_16`, 240 ván)

| Bài kiểm tra | Đối thủ | Nền chuẩn `MAPPO v2` (`dead=-1.0`, `KEEP`) *(Win / Kill / Death / K/D / Len / $S_B$)* | Bản thử `MAPPO v3` (`dead=-4.0`, `REVERT`) *(Win / Kill / Death / K/D / Len / $S_B$)* |
| :--- | :--- | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.1% / 1620.00 / 90.8 / 1.000` | `100.0% / 100.0% / 0.0% / 1620.00 / 67.7 / 1.000` |
| `easy_to_easy` | `base_policy` | **`100.0% / 99.8% / 33.5% / 2.98 / 173.6 / 0.966`** | `0.0% / 70.5% / 96.5% / 0.73 / 414.5 / 0.074` |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4050.00 / 58.3 / 1.000` | `100.0% / 99.4% / 0.0% / 4027.00 / 270.7 / 0.999` |
| `hard_to_hard` | `base_policy` | **`100.0% / 94.0% / 48.8% / 1.92 / 391.1 / 0.945`** | `34.0% / 72.6% / 81.9% / 0.89 / 372.7 / 0.363` |
| `easy_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1012.50 / 100.8 / 1.000` | `100.0% / 100.0% / 0.0% / 4049.00 / 69.2 / 1.000` |
| `easy_to_hard` | `base_policy` | **`94.0% (2% hòa) / 98.6% / 38.0% / 2.60 / 177.4 / 0.921`** | `4.0% / 73.4% / 97.0% / 0.76 / 346.6 / 0.108` |

### 2.2. Kiểm định ngoài phân phối (Eval-Only vs `heuristic_policy.pt`) & Độ đo vi mô
- **`MAPPO v2` (`KEEP`):** Thua `0.0%` trước `heuristic_policy` (`easy`: `K/D = 0.48`, `len = 295.3`; `hard`: `K/D = 0.57`, `kill = 52.4%`, `death = 92.7%`, `len = 497.1`). Trong trận chỉ có **`adj_opp = 5.57%`** số lượt xuất hiện địch kề cạnh (tức `94.43%` số lượt quanh lính không có mục tiêu trong tầm `3×3`), nhưng mạng vẫn vung đòn chém vào ô trống **`miss_rate = 8.59%–22.02%`**, bỏ lỡ **`wasted_adj = 13.64%`** số lượt đứng sát địch, và `entropy` cuối train neo cao ở `1.38–1.53`.
- **`MAPPO v3` (`REVERT`):** Đổi `dead_penalty = -1.0 → -4.0` làm quân sợ chết rút chạy sát tường biên trái (`wasted_adj` tăng gấp đôi lên **`26.58%`**, `K/D` vs `heuristic_policy` trên `Hard` sụt còn **`0.30`**, thua đối đầu trực tiếp `mappo_v2_hard` `15%–85%`). Trong lúc train `Hard`, hai phe tự đấu né giao tranh khiến `kill20` rơi xuống `19.4%–30.4%` và `entropy` bật ngược lên `2.17–2.39`.

## 3. Phân tích lỗi của `v2` & Bài học từ `v3` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  1. *Tại sao `v3` thất bại (đóng hướng tăng phạt chết cá nhân):* Trong mã C++ `Map.cc:284`, thưởng hạ gục `+5.0` chỉ trao độc quyền cho **1 lính tung đòn kết liễu thứ 5**, còn phạt chết `-4.0` giáng trọn vào **1 lính đứng đầu hàng hy sinh** (`r_step = rew_r.copy()` cá nhân 100%). Nâng phạt chết lên `-4.0` làm kỳ vọng cá nhân của người bước vào tầm đánh trước bị âm ($\mathbb{E}[G_i \mid \text{tiến lên}] < 0$), trong khi chạy trốn ra góc trống được `0.0` (`step_reward = 0.0`). Lính chọn chạy ngay cả khi đang đứng sát địch (`26.58%`), mà `GridWorld.cc:482-513` xử lý đòn đánh trước bước di chuyển nên quân chạy bị chém trắng không đánh trả được phát nào.
  2. *Điểm yếu thực sự còn lại trên nền `MAPPO v2` (Subtask A & B):* Dù `v2` thắng `base_policy` `100% / 100% / 94%`, quân ta vẫn chết `33.5%–48.8%` trước `base_policy` và thua hỏa lực (`K/D 0.48–0.57`) trước khối đội hình đặc + không bao giờ đánh trượt (`miss_rate = 0.00%`, `wasted_adj = 0.00%`, `ent = 0.036`) của `heuristic_policy`. Trên GIF `easy` và `hard`, đội hình `v2` lúc tiến ra giữa bản đồ bị kéo giãn thành ~10 lớp rời rạc thay vì ập vào cùng lúc, và khi cận chiến đánh hụt vào ô trống tới `8.6%–22.0%` số đòn tấn công.

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_3^*$ trên nền `MAPPO v2`):**
  1. **Số đo bất thường của `v2`:** `94.43%` số bước trong trận không có địch trong tầm đánh `3×3` (`adj_opp = 5.57%`), nhưng `MAPPOActor` vẫn mở toàn bộ `21` logit hành động (gồm `8` hướng đánh `13..20` hoàn toàn bất khả thi), dẫn tới `miss_rate = 8.59%–22.02%` và `entropy` neo cao ở `1.38–1.53`.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ:**
     - *Lúc hành quân tiếp cận:* Lính đang chạy ra trung lộ thỉnh thoảng bốc trúng 1 trong 8 nút đánh vào không khí (do `Categorical(logits).sample()` lấy mẫu trên phân phối nhiễu) $\rightarrow$ vừa ăn phạt `-0.02`, vừa mất trắng 1 lượt di chuyển đứng khựng tại chỗ, làm hàng quân `81` người bị xé lẻ người trước người sau, lao vào nộp mạng lẻ tẻ trước khối `81` quân địch.
     - *Lúc giáp lá cà & trong vòng lặp Self-Play:* Khi có 1–2 địch đứng cạnh (6–7 ô xung quanh còn lại trống), mạng phải chia bớt dung lượng và gradient để đè 6–7 ô trống thay vì tập trung phân biệt ô địch thấp máu (`other_hp` kênh 4) để dồn sát thương dứt điểm. Đồng thời trong Self-Play của `v2`, **chính các bản sao đối thủ trong `pool` cũng đánh trượt `15–22%` và đi rải rác**, nên `v2` chưa từng bị ép phải đối phó với hỏa lực chuẩn xác 100%.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_3^*$ — Nhiễu gradient & ép phẳng Entropy trên các hành động bất khả thi vật lý):**
     Trong hàm mục tiêu của `MAPPO v2`, thưởng entropy $-\beta \mathcal{H}(\pi_\theta(\cdot \mid o))$ ($\beta = 0.01$) tính trên cả `21` hành động chưa khóa. Vì đạo hàm $\frac{\partial \mathcal{H}}{\partial p_a} = -(\ln p_a + 1) \to +\infty$ khi $p_a \to 0$, thành phần entropy **liên tục bơm xác suất dương ngược trở lại vào 8 nút đánh khí và các hướng đâm tường** bất chấp phạt `-0.02`. Ngược lại, theo định lý chiếu gradient của Invalid-Action Masking (Huang & Ontañón, 2022), khi gán logit bất khả thi về `-1e8`, xác suất $\pi_\theta(a_{\text{inv}} \mid o) = 0$ và gradient trên các nút chết triệt tiêu chính xác bằng `0`, dồn 100% cập nhật PPO và khám phá entropy vào tập hành động hợp lệ.
  4. **Kiểm tra loại trừ *(Vì sao ở `probe_v2` gắn Mask nguội lúc chấm chỉ nhích `K/D 0.59 → 0.60`, mà `v4` đưa Mask vào lúc train?)*:**
     - Ở `probe_v2`, mặt nạ chỉ gắn **sau khi `v2` đã train xong 55 phút trong môi trường không mặt nạ** (nơi cả quân mình lẫn đối thủ Self-Play đều chém gió `22%` và đi rách đội hình); gắn mặt nạ muộn lúc chấm không thể dạy lại cách xếp hàng hay chọn mục tiêu thấp máu. Đưa mặt nạ **vào thẳng `MAPPOActor` ngay từ bước train đầu tiên** thay đổi đồng thời cả chất lượng gradient của quân ta lẫn độ sắc bén của toàn bộ đối thủ Self-Play trong `pool`.
     - Loại trừ sửa tiếp `dead_penalty` (`-2.5`) vì vẫn vướng bẫy thưởng cá nhân last-hit của `Map.cc:284`; loại trừ trộn thưởng trung bình toàn đội (`team_spirit` chia 81) vì tầm nhìn `13×13` không có tọa độ toàn cục nên sẽ thưởng oan cho các quân đi lạc ở góc bản đồ sống lâu hưởng ké kill của đồng đội.

## 4. Kế hoạch sửa tối giản cho `MAPPO v4`

- **1 thay đổi duy nhất đánh thẳng vào $P_3^*$ (trên nền code [A_policy_based_v2.ipynb](../../notebooks/policy/A_policy_based_v2.ipynb), giữ `dead_penalty = -1.0`):**
  - Sửa duy nhất class `MAPPOActor` (Cell 11) để tính mặt nạ hợp lệ trực tiếp từ tensor quan sát cục bộ `obs` `(B, 13, 13, 7)` và che logit trước khi trả ra:
    1. **13 hành động di chuyển (`0..12` tại `MOVE_OFFSETS`, trong đó `6` là đứng yên `stay`):** Hợp lệ khi cả ô đích lẫn ô trung gian (cho bước nhảy 2 ô sát tường biên, do `Map.cc:147` cắt biên ngoài bản đồ về `0`) đều không đụng tường (`obs[..., 0] < 0.5`); riêng hành động `6` (`stay`) luôn bật `True` để tập hành động hợp lệ luôn $\ge 1$ với mọi đầu vào bất kỳ.
    2. **8 hành động tấn công (`13..20` tại `ATTACK_OFFSETS` 8 ô kề cạnh):** Chỉ hợp lệ khi ô đó thực sự có quân địch (`obs[..., 3] > 0.5`).
    3. Gán `raw.masked_fill(~valid, -1e8)` ngay cuối `MAPPOActor.forward(obs)` (dùng `-1e8` thay vì `-inf` để vừa cho $\exp(-10^8) = 0$, vừa vượt qua kiểm tra `assert torch.isfinite(logits).all()` ở Cell 16).
- **Nền tảng lý thuyết (tóm tắt gửi thầy / vấn đáp):** Trong không gian 21 hành động của Battle-Zones, hơn `94%` thời gian toàn bộ 8 nút tấn công đều nhắm vào ô trống không có địch. Nếu để mạng tự học tránh nút sai qua phạt `-0.02`, thành phần thưởng entropy (`0.01`) luôn đẩy xác suất dư vào các hành động bất khả thi, làm lính khựng nhịp khi hành quân và làm loãng gradient chọn mục tiêu cận chiến. Việc tích hợp Invalid-Action Masking trực tiếp từ quan sát cục bộ `13×13×7` vào đầu ra `MAPPOActor` chiếu chính xác phân phối chính sách và gradient PPO lên đơn hình các hành động vật lý hợp lệ, đồng thời nâng cấp các bản sao đối thủ Self-Play thành đối thủ `0%` đánh trượt ngay trong quá trình học và đóng gói trọn vẹn vào file `.pt` TorchScript khi chấm thi.
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 trục duy nhất (Kiến trúc `MAPPOActor` ở Cell 11; giữ nguyên 100% hàm thưởng `dead_penalty = -1.0`, Self-Play PFSP-Lite và siêu tham số của `v2`), giữ nguyên 22 cells và contract TorchScript `load_policy()` `(N, 13, 13, 7) → (N, 21)` chỉ dùng quan sát cục bộ.
  - [x] Tuyệt đối không dùng `base_policy_hard.pt` hay `heuristic_policy.pt` lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Giải quyết đồng thời tỷ lệ sống sót $\Delta N$ trên Subtask A (vs `base_policy`) và khả năng đấu đội hình/dồn sát thương trên Subtask B (vs `heuristic_policy` và các đối thủ khác).
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ tốc độ cao (`≥ 150 steps/s`) và giữ tỷ lệ thắng `base_policy` ở nhóm đỉnh như `v2` (`≥ 94%–100%`), đồng thời **giảm `death%` / tăng `K/D` trước `base_policy`** so với `v2` (`K/D > 2.98 / 1.92 / 2.60`) **VÀ** khi chấm kiểm định ngoài phân phối với `heuristic_policy.pt` (`miss_rate = 0.00%`), **`K/D` vượt rõ mốc `0.57` (và mốc gắn mask nguội `0.60` của `probe_v2`)**.
  - *Tiêu chí `REVERT`:* Nếu `Win%` hoặc `K/D` trước `base_policy` tụt đáng kể dưới `v2` và `K/D` trước `heuristic_policy` không vượt qua mốc gắn mask nguội `0.60` → bác bỏ, giữ `v2` và chuyển sang xét trục làm nguội `entropy_coef` / chọn lọc snapshot cuối pha.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/policy_v2_to_v4.diff.md](../../diffs/policy_v2_to_v4.diff.md).

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v4`: So sánh với `MAPPO v2` & Bài học

*(Đang chạy `a-policy-based-v4` trên Kaggle GPU T4. Sau khi chạy xong sẽ kéo kết quả vào `runs/policy_v4/`, chấm kiểm định ngoài phân phối với `heuristic_policy.pt` rồi điền Phần B.)*

## 5. So sánh thực tế `MAPPO v4` vs `MAPPO v2` (`KEEP` baseline)

| Bài kiểm tra | Đối thủ | `MAPPO v2` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.1% / 1620.00 / 90.8 / 1.000` | | |
| `easy_to_easy` | `base_policy` | `100.0% / 99.8% / 33.5% / 2.98 / 173.6 / 0.966` | | |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4050.00 / 58.3 / 1.000` | | |
| `hard_to_hard` | `base_policy` | `100.0% / 94.0% / 48.8% / 1.92 / 391.1 / 0.945` | | |
| `easy_to_hard` | `random` | `100.0% / 100.0% / 0.1% / 1012.50 / 100.8 / 1.000` | | |
| `easy_to_hard` | `base_policy` | `94.0% / 98.6% / 38.0% / 2.60 / 177.4 / 0.921` | | |
| `hard_to_hard` *(eval ngoài)* | `heuristic_policy` | `0.0% / 52.4% / 92.7% / 0.57 / 497.1 / 0.060` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(Chưa có — điền sau khi Kaggle chạy xong)*
- **Chốt:** *(Chưa có — `KEEP` hoặc `REVERT`)*

## 7. Vấn đề mới lộ ra ở `MAPPO v4` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_4^*$) lộ ra từ `v4` *(đầu vào cho `v4 → v5`)*:** *(Điền sau khi có kết quả thực tế)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(Điền sau khi có kết quả thực tế)*
