# Báo cáo Lesson Learned: `QMIX v7 (KEEP) → QMIX v8 (Melee Fire Allocation Core: Hierarchical Mask + 9×9 Bipartite Cavity MP + Local Kill-Pool C(e))`

> **Quy tắc trình tự bắt buộc theo [WORKFLOW.md](../../WORKFLOW.md):** **PHẦN A** được hoàn thành trọn vẹn (kèm bảng kiểm toán lý thuyết 5 cổng Kill-Gate ở Bước 3.5) trước khi đóng băng code và bấm chạy `a-value-based-v8` trên Kaggle; **PHẦN B** để trống chờ kết quả thực tế từ `a-value-based-v8` và bộ kiểm định đối kháng `eval-value-v8-vs-heuristics`.

---

# PHẦN A — TRƯỚC KHI CHẠY `QMIX v8`: Chẩn đoán `QMIX v7` & Thiết kế Lõi Phân Bổ Hỏa Lực

## 1. Thông tin nhanh
- **Nhánh:** `Value-Based (VDN → QMIX)`
- **Phiên bản kế thừa thực tế:** `QMIX v7` (`qmix_v7`, `KEEP`, [A_value_based_v7.ipynb](../../notebooks/value/A_value_based_v7.ipynb)) → `QMIX v8` (`qmix_v8`)
- **1 Cụm đòn bẩy duy nhất cô lập cho `v8` — Lõi Giao Tranh Cận Chiến & Phân Bổ Hỏa Lực (`Melee Fire-Allocation Core`):** Gồm đúng **3 mảnh khép kín không thể tách rời** trên nền giữ nguyên 100% `VDN_CFG`, `SmoothL1Loss(beta = 1.0)`, `aux_iql_coef = 0.20`, `QMIXMixer` và `PFSP-Lite` của `v7`:
  1. **Mặt nạ phân cấp vật lý cận chiến (`Cell 11`, `AgentQ.valid_mask`):** `move_ok = move_ok & (~has_adj)` (giữ nguyên khóa tường, bước nhảy đôi biên `move_mid_idx`, bước đâm địch, nút đánh ô trống và `stay_mask`; **không** khóa cứng ô có đồng đội `ally` để bảo toàn bước nhảy đôi `±2` khi mở màn `env.py:146`). Xóa tuyệt đối `wasted_adj ≡ 0.00%`, `miss_rate ≡ 0.00%`, `wall_bump ≡ 0.00%`.
  2. **Kiến trúc truyền tin 2 phía cục bộ `9×9` (`Cell 11`, `LocalBipartiteCavityHead` + `atk_base` trong `AgentQ`):** Chạy `L = 3` vòng suy luận `Đồng minh ↔ Địch` trên patch `9×9` (`obs[:, 2:11, 2:11, :]`, tâm `(4,4)`, giải chuỗi 2-hop/3-hop, có trừ chính bản thân `other_load = gather(total_load) - w_alpha` chống dao động ping-pong, có xác suất kịp ra đòn $p_{\text{surv}}$, hạt phá hòa `tie_bias = 1e-3`, cộng giữ `atk_base(feat)` cho thang Q tuyệt đối và nhánh thưa `has_adj` lúc train).
  3. **Chia quỹ hạ gục theo cụm giao tranh quanh địch vừa chết (`Cell 13`, `Local Enemy-Centered Kill-Pool C(e)`):** Thu thập tọa độ `pos_r` trước `env.step()`, mỗi mạng địch bị kết liễu chia đều `+5.0` cho đúng tập đồng minh vừa đánh trúng địch sống trong bán kính `‖p_i - p_e‖_∞ ≤ 2` quanh tọa độ địch vừa chết $p_e$ (bảo toàn `100.000%` tổng thưởng đội cho `QMIXMixer`, vừa phá bẫy Overkill vừa tránh pha loãng `1/H` toàn bản đồ).
- **Tách biến sạch sang `v9`:** Toàn bộ tinh chỉnh lịch `epsilon_decay_rho`, `opp_eps` và `Episode Vertical-Flip 50%` chủ động **chưa đưa vào `v8`** để cô lập 100% tác động của Lõi Phân Bổ Hỏa Lực khi nghiệm thu với `Heuristic v1/v2`.
- **Kaggle Notebook `v8`:** [A_value_based_v8.ipynb](../../notebooks/value/A_value_based_v8.ipynb) · [minhviettran/a-value-based-v8](https://www.kaggle.com/code/minhviettran/a-value-based-v8) *(GPU T4)*
- **Trạng thái:** `Running` *(sau khi chạy xong + eval Heuristic sẽ đổi thành `KEEP` hoặc `REVERT`)*

## 2. Hiện trạng của `QMIX v7` (`KEEP`) *(từ `results_A.json` & `eval_v7_vs_heuristics.log`)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.8%` | `0.0%` | `1616.00` | `267.8` | `1.000` |
| `easy_to_easy` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `98.3%` | `32.7%` | **`3.00`** | `460.8` | **`0.966`** |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `4050.00` | `61.4` | `1.000` |
| `hard_to_hard` | `base_policy` | **`100.0%`** | `0.0%` | `0.0%` | `99.4%` | `37.2%` | **`2.67`** | `158.5` | **`0.962`** |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.3%` | `0.0%` | `4020.00` | `361.5` | `0.999` |
| `easy_to_hard` | `base_policy` | `90.0%` | `0.0%` | **`10.0%`** | `94.6%` | `54.6%` | `1.73` | `457.8` | `0.860` |

- **Hiện trạng khi đối chuẩn ngoài phân phối (`eval-value-v7-vs-heuristics`, `550` ván `[M]`):**
  - Đạt kỷ lục nhánh Value trước `base_policy` (`Mean Win = 96.7%`, `Mean S_B = 0.929`, `miss = 0.00%`, `wall = 0.00%`), nhưng khi gặp đối thủ kỷ luật thật thì lộ ngay bộ mặt "hổ giấy":
    - `v7_hard` vs `heuristic_v1 / v2`: **`0.0%` Win**, `kill 20.4%–21.8%`, **`K/D 0.20–0.22`** (bị dồn sát tường `x = 1` chết `0–64`, thua cả `v4_hard` `K/D 0.41`!).
    - `v7_easy` vs `heuristic_v1 / v2` (`easy / hard`): **`0.0%` Win**, `kill 32.7%–36.7%`, **`K/D 0.33–0.37`**, chết sạch sau `64.5–101.8` lượt.
    - Đối đầu trực tiếp `v7_hard` vs `v4_hard`: **`0.0%` Win (`0–20` cả 2 chiều, `K/D 0.14`)**!
  - Ghi chú đường cong train (`124 steps/s` trên cả 2 chế độ): `Easy` thu `111,376` steps (`421` ván, `win20` cuối `0.25`); `Hard` thu `297,276` steps (`1,043` ván, `win20` cuối `0.70`, `death 57.6%`).

## 3. Phân tích lỗi của `QMIX v7` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  - *Subtask A (`E→E`, `H→H`, `E→H` vs `base_policy`):* `v7` giữ `100%` trên `E→E` và bật `H→H` lên `100%`, nhưng `E→H` vẫn rơi `10.0%` (`5/50` GPU, `6/50` CPU `[M]`) với `wasted_adj = 39.0%` (đỉnh `63.8%` ở seed thua `k = 9`).
  - *Subtask B ($\Delta N$ & sức chịu đựng trước `Heuristic v1/v2` / `QMIX v4`):* `K/D` sập xuống `0.14–0.37`, `focus_lowHP` thực chiến chỉ đạt `51.7%–61.7%` (vs `75.0%–79.8%` của Heuristic), `prefer_0.2HP` trên `.pt` rơi `100.0% → 69%–70%`.
- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P_7^*$):**
  1. **Số đo bất thường của `v7` (`[M]`):** Khi đối mặt địch `1.0 HP` ở cự ly `1`, `v7_hard` chấm `Q(MV(-2, 0)) = +3.00 >> Q(ATK) = [-0.4 .. -1.7]`, dẫn tới **`wasted_adj = 71.54%–72.42%`** trước `Heuristic` (`43.4%–46.0%` trên `v7_easy`) kèm **`ally_collide = 12.69%–30.61%`**, đồng thời 8 cột đánh của `Linear(256, 21)` tụt `focus_lowHP` xuống `52%–62%`.
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ:** `v7` thắng `base_policy` bằng thói quen "nhấp lùi dụ gà" (lợi dụng việc `base_policy` tự khựng `wasted_adj = 46%–51%`). Khi đụng khối quân biết đuổi bám và khóa cận chiến (`Heuristic` `wasted_adj = 0.00%`), hàng 1 của `v7` bỏ chém để bấm lùi, ăn trọn sát thương miễn phí trước khi di chuyển (`GridWorld.cc:482-513` `[G]`), tông ngược vào hàng 2 (`OP_COLLIDE`) và bị ép dồn vào tường trái `x = 1` giết sạch. Trên `10%` trận còn lại ở mặt trận, `8` đầu đánh vừa kém ưu tiên máu thấp vừa không biết chia hỏa lực dây chuyền.
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P_7^*$ — Lõi Cận Chiến chưa đóng khung vật lý & thiếu cấu trúc/tín hiệu phân bổ hỏa lực):**
     - **(a) Không khóa `move_ok & (~has_adj)`:** Để hở hành động di chuyển bị thống trị chặt về mặt vật lý bởi `OP_ATTACK` (`GridWorld.cc:482-513` `[G]`).
     - **(b) Bẫy thưởng `+5.0` độc quyền (`Map.cc:284` `[G]`):** Ép lính sợ mở giao tranh vào địch `1.0 HP` (`+0.18` đổi `-1.0`, gây thế đứng gườm cự ly `2` nếu chỉ khóa `~has_adj` như `MAPPO v6` `[M]`) và ép Overkill (`\ge +0.630 >> +0.180`). Ngược lại, kinh nghiệm thực chiến từ `MAPPO v7` ([reports/policy/v6_to_v7.md](../../reports/policy/v6_to_v7.md) `[M]`) đã chứng minh việc chia `100%` thưởng giết cho cả bản đồ (`1/H`, `H ≈ 15–25`) lại làm loãng tín hiệu máu trên `loss_iql`/`loss_policy`, kéo `focus_lowHP` tụt còn `40.9%–56.5%`.
     - **(c) Kiến trúc `Linear(256, 21)` & `5×5 Conv` bị mù chuỗi đa bước:** `Linear(256, 21)` chịu *Shortcut Degradation* khi che mask, còn ngay cả `5×5 Conv` chỉ có vùng nhìn `3×3` quanh địch nên mù hoàn toàn việc đồng minh bậc `1` ở cột `-4` có đang khóa chết `Đ2` để nhường `Đ1` ở cột `-1` sang cho mình rẽ sang `Đ3` hay không.
  4. **Kiểm tra loại trừ:**
     - *Chỉ sửa `~has_adj` mà không có `Local C(e)`:* Đã bị thực nghiệm `MAPPO v6` bác bỏ (`H→H kill` sụt xuống `19.0%` vì gườm nhau ở cự ly `2` `[M]`).
     - *Chỉ sửa `eps` hoặc `VFLIP` trên `v7`:* Dù tăng thời gian tự đấu sạch, lính vẫn mang `Linear(256, 21)` mù phân bổ hỏa lực và vẫn giữ phản xạ `wasted_adj = 72%` dưới thưởng `+5.0` thô. Vì vậy phải tháo cụm Lõi Cận Chiến & Phân Bổ Hỏa Lực tại `v8` trước, giữ nguyên `VDN_CFG` và `VFLIP` để tách biến sạch sang `v9`.

## 4. Kế hoạch sửa tối giản cho `QMIX v8`

- **1 cụm đòn bẩy duy nhất đánh thẳng vào $P_7^*$ (trên nền [A_value_based_v7.ipynb](../../notebooks/value/A_value_based_v7.ipynb), chỉ sửa Cell 11 & Cell 13):**
  1. **Cell 11 (`AgentQ.valid_mask`): Khóa phân cấp cận chiến `move_ok & (~has_adj)`** *(giữ nguyên `wall`, `move_mid_idx`, `enemy`, `stay_mask` và tuyệt đối không khóa `ally`)*, đồng bộ tại cả 4 điểm rollout, `pool`, `Double-Q` và `QToLogits`.
  2. **Cell 11 (`LocalBipartiteCavityHead` trong `AgentQ`): Mạng truyền tin 2 phía `9×9`, `L = 3` vòng + `atk_base(feat)`:**
     - Khởi tạo từ đúng kênh gốc bất biến quy mô: $z_e = \operatorname{ReLU}(\phi_E([\text{hp}_e, \text{red}_e, \text{green}_e]))$ và $u_a = \operatorname{ReLU}(\phi_A([\text{hp}_a, \text{enemy\_pres}, \text{enemy\_hp}, \text{red}_a, \text{green}_a]))$; ước lượng độ tin cậy kịp ra đòn $p_{\text{surv}} = \sigma(\text{head}(u_a)) \in (0, 1]$.
     - Chạy `L = 3` vòng trên `9×9`: mỗi đồng minh phát $\alpha_{i\to e}^{(t)} = \operatorname{softmax}_{e'\in \mathcal{N}_E(i)}(s_{i\to e'}^{(t)})$ (đồng minh thấy 1 địch tự động ra `1.000`), gom tổng tải lên địch qua `scatter_kernel`, **trừ chính bản thân** $\text{other\_load}_{e\setminus i} = \text{gather}(\text{total\_load}) - w_{\alpha}$ chống ping-pong, và cập nhật có giảm chấn $s^{(t+1)} = (1-\lambda)s^{(t)} + \lambda s_{\text{new}}$ kèm hạt phá hòa hình học `tie_bias = 1e-3` ở `t = 0`.
     - Xuất $Q_{\text{atk}} = V_{\text{atk}}(\text{feat}) + s_{\text{ego}}^{(3)}$ (`bias = False` trên `s`); khi train chạy nhánh thưa chỉ trên `~10%` mẫu `has_adj == True` (khớp toán học 100%, giữ tốc độ `~105–120 sps`), khi export `QToLogits` chạy full-batch không phân nhánh để `torch.jit.trace` sạch với mọi `N ∈ {1, 17, 81}`.
  3. **Cell 13 (`_SingleEnvWorker` & `train_one_setting`): `Local Enemy-Centered Kill-Pool C(e)`:**
     - Lưu vị trí Đỏ `pos_r` trước `env.step()`; mỗi mạng hạ gục `+5.0` của lính $j$ (`rew_r > 1.0`) được chuyển vào quỹ cộng đồng `5.0 / |C(e)|` cho mọi đồng minh Đỏ vừa chém trúng địch sống (`+0.18/+5.18` hoặc chết đồng thời `-0.82/+4.18`) trong bán kính `Chebyshev ≤ 2` quanh tọa độ địch vừa chết $p_e = p_j + \Delta a_j$. Bảo toàn `100.000%` tổng thưởng đội, `ep_return` vẫn ghi bằng `rew_r` gốc.

- **Nền tảng lý thuyết (3–5 câu bảo vệ với thầy / vấn đáp):**
  Trong trò chơi đa tác tử đồng bộ `Battle-Zones`, `OP_ATTACK` thực thi trước `OP_MOVE` (`GridWorld.cc:482-513`), nên mọi hành động di chuyển khi đang kề địch đều bị thống trị chặt về vật lý; khóa `move_ok & (~has_adj)` loại bỏ triệt để `72%` lượt bỏ đánh. Để chiến thuật cận chiến không rơi vào thế gườm nhau ở cự ly `2` hay tranh cướp xác chết (*Overkill*), cơ chế *Local Enemy-Centered Kill-Pool* $C(e)$ tái phân bổ thưởng `+5.0` ngay trong cụm giao tranh `‖p_i - p_e‖_∞ ≤ 2` — bảo toàn tổng thưởng đội cho bộ trộn đơn điệu `QMIXMixer` đồng thời biến việc rẽ hỏa lực sang địch còn sống kế bên thành cân bằng Nash tối ưu (`+2.68 > +2.58`) mà không bị nhiễu bởi `1/H` toàn bản đồ. Cuối cùng, thay 8 đầu đánh độc lập bằng *Local Bipartite Cavity Message Passing* `L = 3` vòng trên patch `9×9` (trừ tự tải `other_load`) cho phép mỗi tác tử suy luận chuỗi phụ thuộc 2–3 bước hoàn toàn phi tập trung ngay trong quan sát cục bộ `(13, 13, 7)` while giữ `atk_base(feat)` bảo toàn thang hồi quy Q tuyệt đối.

- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Chỉ sửa đúng 1 cụm Lõi Cận Chiến & Phân Bổ Hỏa Lực (Cell 11 & Cell 13), giữ nguyên `22` cells, giữ nguyên 100% `VDN_CFG`, `SmoothL1(beta=1.0)`, `aux_iql_coef = 0.20`, `QMIXMixer`, và contract `TorchScript` `load_policy()` `(N, 13, 13, 7) → (N, 21)`.
  - [x] Không dùng `base_policy_hard.pt` hay `heuristic_policy*.pt` lúc train (`pos_r` chỉ lấy tọa độ phe ta ở `_SingleEnvWorker` lúc train); tổng thời gian khóa `15p + 40p = 55p ≤ 56p`.
  - [x] Khắc phục đồng thời `wasted_adj`, `focus_lowHP` và `Overkill` để bứt phá trước `Heuristic v1/v2` ở Subtask B và giữ vững Subtask A.

- **Tự rà soát & Các phương án đã bác bỏ ngay trên lý thuyết (Bước 3.5 — xem [pre-train-theoretical-audit](../../.agents/skills/pre-train-theoretical-audit/SKILL.md)):**

  | Ý tưởng nháp | Kill-Gate vi phạm | Bằng chứng lý thuyết / tính toán (`[G]`/`[M]`) | Quyết định |
  | :--- | :--- | :--- | :--- |
  | Khóa cứng ô đang có đồng đội (`ally < 0.5`) trong `valid_mask` | Gate 1 (Đóng băng đội hình xuất phát `env.py:146`) | Đội hình spawn `9×9` xếp cách đúng `2` ô (`left_x = range(..., 2)`); mọi bước chạy đôi `±2` đều đáp vào ô đồng đội hàng trước (sẽ rỗng sau lượt tuần tự `GridWorld.cc:589`). Khóa `ally` cắt đôi tốc độ hành quân ngay lượt `0`; chính `HeuristicPolicy` cũng không khóa `ally`. | **KILLED** |
  | Dùng lưới `5×5` 1 lớp `Conv2d(3×3)` như `MAPPO v5/v6/v7` | Gate 1 & Gate 3 (Mù chuỗi `2-hop/3-hop`) | `Conv2d(3×3)` quanh `Đ1` chỉ nhìn 3 cột `[-2..-0]`, mù hoàn toàn đồng minh `C(-4)` và mục tiêu `Đ2(-3)` — không giải được bài toán "con thấy 1 địch đánh trước, con thấy 2 địch rẽ sang". | **KILLED** |
  | Truyền tin KHÔNG trừ bản thân (`total_load` thay vì `other_load = total_load - w_alpha`) | Gate 2 & Gate 3 (Dao động ping-pong) | Khi lính đứng một mình cạnh địch `0.0 HP`, ở vòng 2 nó thấy `total_load = 1.0` từ chính mình tưởng địch đã đủ chết và tự giảm điểm đánh đích đó. Bắt buộc dùng *Cavity exclusion* trừ `w_alpha`. | **KILLED** |
  | Dùng `Kill-Pool` toàn bản đồ `1/H` như `MAPPO v7` | Gate 2 & Gate 3 (Pha loãng `1/20` làm sập `focus_lowHP`) | Đã đo thực nghiệm ở `MAPPO v7` (`reports/policy/v6_to_v7.md` `[M]`): chia toàn map khiến `+5.0 / 20 ≈ +0.25` bị nhiễu cánh bên kia nuốt chửng, kéo `focus_lowHP` rớt còn `40.9%–56.5%`. Khóa cụm `‖p_i - p_e‖_∞ ≤ 2` thu gọn nhóm chia về `1–4` lính thực chiến. | **KILLED** |
  | Đổi `SmoothL1(beta=1.0 → 5.0)`, co `cap_per_env` hoặc gộp `eps/VFLIP` vào `v8` | Gate 5 (Làm bẩn biến kiểm soát & nguy cơ sập Loss như `v6`) | `QMIX` cực nhạy với tỷ lệ Loss/beta (`v6` sập về `0%`). Tách `eps/VFLIP` sang `v9` giữ nguyên `100%` bất biến Loss, buffer và lịch khám phá của `v7` để bóc tách sạch từng nguyên nhân. | **KILLED** |
  | **`v8`: `move_ok & (~has_adj)` + `Local Bipartite Cavity MP (9×9, L=3, atk_base, tie_bias, nhánh thưa)` + `Local Kill-Pool C(e)`** | **Đạt trọn Gates 1–5** | Xóa `wasted/miss/wall` về `0.00%` & trace tĩnh full-batch chuẩn `(N,13,13,7)→(N,21)` (Gate 1); bảo toàn `100%` tổng thưởng & phá Overkill ở cụm `≤2` không loãng `1/H` (Gate 2); nhánh thưa `has_adj` giữ tốc độ `≥ 100 sps` + giữ `atk_base` không suy biến thang Q (Gate 3); `tie_bias = 1e-3` phá bẫy song sinh của `argmax` mà giữ nguyên nền `v7` ổn định (Gates 4, 5). | **KEPT** |

- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Tốc độ train giữ **`≥ 100 steps/s`** (không timeout `torch.jit.trace` và không `NaN` loss); xóa sạch tuyệt đối **`wasted_adj = 0.00%`**, `miss_rate = 0.00%`, `wall_bump = 0.00%`; kiểm thử vi mô trên `.pt` đạt **`0.2 vs 1.0 HP ≥ 90%`**, giải đúng kịch bản **chuỗi 3-hop** (`Mình` rẽ sang `Đ3`) và đảo dấu **Overkill** khi có đồng minh; giữ vững mặt trận `base_policy` (`Mean Win ≥ 93%`, `H→H ≥ 94%`); và tạo bước nhảy đột phá trước `Heuristic v1/v2` (kéo `Hard K/D` từ `0.20–0.22` của `v7` lên **`≥ 0.65+`**, tăng vọt so với `v4` `0.41`, hướng tới vùng tranh thắng `0.85–1.05+`).
  - *Tiêu chí `REVERT`:* Nếu tốc độ rớt `< 85 steps/s`, hoặc `Mean Win` vs `base_policy` tụt `< 85%`, hoặc `Hard K/D` vs `Heuristic v2` không vượt nổi mốc `0.41` của `v4_hard` → chốt `REVERT` về `QMIX v7` và phân tích chính xác tầng nào bị nghẽn trước khi sang vòng mới.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/value_v7_to_v8.diff.md](../../diffs/value_v7_to_v8.diff.md)

---

# PHẦN B — SAU KHI CHẠY XONG `QMIX v8`: So sánh với `QMIX v7` & Kiểm định Heuristic

*(Chỉ điền phần này sau khi `minhviettran/a-value-based-v8` và `minhviettran/eval-value-v8-vs-heuristics` chạy xong và đã trích xuất kết quả nhẹ vào `runs/value_v8/`.)*

## 5. So sánh thực tế `QMIX v8` vs `QMIX v7` (`KEEP` hiện tại)

| Bài kiểm tra | Đối thủ | `QMIX v7` Win % (Kill / Death / K/D / $S_B$) | `QMIX v8` Win % (Kill / Death / K/D / $S_B$) | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | `100.0% (98.3% / 32.7% / 3.00 / 0.966)` | | |
| `hard_to_hard` | `base_policy` | `100.0% (99.4% / 37.2% / 2.67 / 0.962)` | | |
| `easy_to_hard` | `base_policy` | `90.0% (94.6% / 54.6% / 1.73 / 0.860)` | | |
| `v8_hard` | `heuristic_v1 / v2` | `0.0% (20.4–21.8% / 100% / 0.20–0.22)` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(chờ kết quả Kaggle)*
- **Chốt:** *(chờ kết quả Kaggle)*

## 7. Vấn đề mới lộ ra ở `QMIX v8` ($P_8^*$) & Định hướng `v9`
- **Nút thắt tiếp theo ($P_8^*$):** *(chờ kết quả Kaggle)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(chờ kết quả Kaggle)*
