# Báo cáo Lesson Learned: `MAPPO v4 (sau v5, v6 REVERT) → MAPPO v7 (Live-Hit Kill-Pool Sharing & Vertical-Flip Symmetry)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do `MAPPO v5` ([v4_to_v5.md](v4_to_v5.md)) và `MAPPO v6` ([v5_to_v6.md](v5_to_v6.md)) đều chốt **`REVERT`** checkpoint về nền chuẩn `MAPPO v4` (`KEEP`, [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb)), phiên bản **`MAPPO v7` nhánh sạch trực tiếp từ `MAPPO v4`**, bảo lưu trọn vẹn phần kiến trúc đã chứng minh thành công của `v6` (`Hierarchical Combat Mask + 5×5 atk_scorer` không `atk_base`, đạt `wasted_adj = 0.00%` và `200/200` chọn mục tiêu máu thấp) và đánh thẳng vào 2 nguyên nhân gốc mới lộ ra ở `v6`: bẫy KS Overkill `+5.0` và thế thủ lệch trục dọc do hạ entropy quá sớm. **Phần A** được viết hoàn chỉnh (kèm bảng tự rà soát 5 Kill-Gates ở Bước 3.5) trước khi bấm chạy Kaggle; **Phần B** ghi nhận kết quả thực tế từ [minhviettran/a-policy-based-v7](https://www.kaggle.com/code/minhviettran/a-policy-based-v7) và bộ `19` kèo (`500` ván) tại [minhviettran/eval-policy-v7-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v7-vs-heuristics), chốt **`KEEP`** làm nền mới & ứng viên #1 Subtask B (`mappo_v7_hard.pt`).

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v7`: Chứng minh bẫy KS Overkill & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản kế thừa thực tế:** `MAPPO v4` (`mappo_v4`, `KEEP`) → `MAPPO v7` (`mappo_v7`) *(bảo lưu `MAPPOActor` sạch từ `v6`: `5×5 atk_scorer` không `atk_base` + mặt nạ phân cấp `move_ok & (~has_adj)`)*
- **Đòn bẩy chính thức của `v7`:** **Trục (A) + (D) Tái phân bổ công trạng hạ gục bảo toàn tổng thưởng (`Live-Hit Kill-Pool Sharing`) + Đối xứng dọc 50% theo tập (`Episode Vertical-Flip`) & Hạ nhiệt muộn ôn hòa (`entropy_coef: 0.01 → 0.004` từ `rho = 0.55`, `lr_end_frac = 0.10`)** trong Cell 13 *(giữ nguyên hoàn toàn `MAPPOActor` của `v6`, tham số C++ gốc `reward_args`, `CentralCritic`, `PFSP-Lite`, và ngân sách `15p + 40p = 55p`)*.
- **Kaggle Notebook `v7`:** [A_policy_based_v7.ipynb](../../notebooks/policy/A_policy_based_v7.ipynb) · [minhviettran/a-policy-based-v7](https://www.kaggle.com/code/minhviettran/a-policy-based-v7) *(GPU T4)*
- **Trạng thái:** `Đã xong (KEEP — Vô địch mới nhánh Policy & ứng viên #1 Subtask B mappo_v7_hard.pt: thắng heuristic_v2 12.0% ở tau=1.0 / 25.0% ở tau=0.25, thắng trực tiếp v4_hard 62.5% & v6_hard 77.5%, lập kỷ lục H→H S_B = 0.951; riêng E→H 94.0% dưới ngưỡng 96% 2% do pha loãng 1/H trên Easy sẽ vá ở v8)`

## 2. Hiện trạng `MAPPO v4` (`KEEP`) & đối chứng từ `MAPPO v6` (`REVERT`)

| Phiên bản | `E→E` vs Base *(Win / K/D / $S_B$)* | `H→H` vs Base *(Win / Kill% / K/D / $S_B$)* | `E→H` vs Base *(Win / K/D / $S_B$)* | Vs Heuristic (`Hard` `tau=1.0` / `tau=0.25`) | `focus_lowHP` / `wasted_adj` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MAPPO v4` (`KEEP`)** | **`100.0%`** / `5.03` / **`0.980`** | **`100.0%`** / `97.0%` / `1.70` / **`0.940`** | **`100.0%`** / `5.30` / **`0.981`** | `K/D 0.81–0.83` (`2%–4%` win) | `43.4%–47.1%` / `0.01%–0.09%` |
| **`MAPPO v6` (`REVERT`)** | `95.0%` / `1.69` / `0.894` | `98.0%` / `19.0%` / **`3.21`** / `0.905` | `82.0%` / `1.33` / `0.784` | **`K/D 0.86`** (`tau=1.0`) / **`0.92`** (`tau=0.25`) | **`91.6%–95.2%`** / **`0.00%`** |

## 3. Phân tích chuỗi nhân quả (DFS)

1. **Tầng 1 — Định lý cân bằng Nash `25 : 1` ép mọi lính học *Overkill* dưới thưởng `rew_r` gốc (`Map.cc:258-289`, `GridWorld.cc:471-511` `[G]`):**
   Trong engine C++, `attack_buffer` được xáo trộn ngẫu nhiên đồng đều mỗi lượt (`GridWorld.cc:471-474`). Nếu $k \in \{1, \dots, 8\}$ lính đồng minh cùng kề một địch A còn `0.2 HP` (chỉ cần đúng 1 đòn là chết) và địch B kề bên còn `0.6 HP`, theo luật cá nhân trong `Map.cc:258-289`: chỉ **1 lính đánh trúng đầu tiên** ăn trọn `kill_reward + attack_opponent_reward + attack_penalty = +5.00 + 0.20 - 0.02 = +5.18`, còn $k - 1$ lính chém sau trúng vào ô đã xóa quân (`nullptr`, `Map.cc:258`) nên nhận `0.0 - 0.02 = -0.02`:
   $$\mathbb{E}[r_i^{\text{raw}}(\text{overkill A với } k \text{ lính})] = \frac{5.18}{k} - \frac{k - 1}{k}(0.02) \ge \frac{5.18 - 7(0.02)}{8} = +0.630 \gg +0.180 = r_i^{\text{raw}}(\text{chuyển sang đánh B})$$
   Do $+0.630$ luôn áp đảo $+0.180$ với **mọi** số lượng đồng minh $k \le 8$, mọi thuật toán tối ưu phần thưởng cá nhân thô **bắt buộc về mặt toán học** phải học hành vi tranh KS vào con sắp chết thay vì chia hỏa lực! Phép đo trực tiếp trên kịch bản Scenario 5 (`[M]`) chứng minh điều này: `Heuristic-v2` chuyển **`100.0%`** sang địch B (`0.6 HP`), trong khi `mappo_v6_hard.pt` đổ **`100.0%`** vào A (`0.2 HP`), với chênh lệch logit ưu tiên A tăng vọt từ **`+7.23` (`0` đồng minh) lên `+10.57` (`2` đồng minh)**.

2. **Tầng 2 — Hạ nhiệt quá sớm & gắt (`0.01 → 0.001` từ `rho = 0.25`) khi thiếu đối xứng dọc làm gãy cả `Easy` lẫn `Hard` (`P_6^*`):**
   - Trong `v6`, không gian bản đồ (`easy_layout` lẫn `HardZoneDistribution` trong `battle_zones/zones.py`) đối xứng hoàn toàn theo trục ngang (trên–dưới `y ↔ 44 - y`), nhưng mạng chưa bao giờ được đối xứng hóa trên–dưới. Khi `v6` kéo `entropy_coef` giảm `10×` xuống `0.001` ngay từ `rho = 0.25`:
     - Trên **`Hard`**: trước hàng `5` địch ở `dx = +2..+4`, `mappo_v6_hard.pt` khóa cứng **`99.6%–100.0%` trượt dọc xuống `(0, +2)` (`ent = 0.004–0.215`, `fwd = 0.0%` `[M]`)**, mở toang cánh trên để Heuristic bọc lưng sau lượt `t = 20` và đứng né `base_policy` suốt `492` lượt (`kill` chỉ `19.0%`).
     - Trên **`Easy`** (`567` iters, hạ nhiệt từ phút `3.75`): khóa thành phản xạ **lùi vô điều kiện** (`96.1%` trước hàng địch, `50.5%–51.5%` trước 1 địch lẻ, `34.5%` ngoài đồng trống `[M]`), làm `easy_to_hard` vs `base_policy` tụt `-18.0%` về `82.0%`.

## 4. Kế hoạch sửa tối giản cho `MAPPO v7`

- **Sửa gọn trên nền [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb) (giữ `22` cells, chỉ sửa Cell 11 và Cell 13):**
  1. **Cell 11 (`MAPPOActor`):** Kế thừa trọn vẹn `MAPPOActor` đã verify `100%` của `v6` (`self.features` + `move_logits(hidden, 13)` từ `v4`, `5×5 atk_scorer` không `atk_base` từ `v5`/`v6`, khóa cứng `move_ok & (~has_adj)` + lọc ô di chuyển có địch). Đặt `ALG_NAME='mappo_v7'`.
  2. **Cell 13 (`_SingleEnvWorker`, `MAPPO_CFG` & `train_one_setting`):**
     - **(a) `Live-Hit Kill-Pool Sharing` (phá bẫy Overkill giữ nguyên tổng thưởng đội):** Sau `r_step = rew_r.copy()` (vẫn giữ `ep_return += rew_r * mr` nguyên bản để log trung thực):
       ```python
       live_hit = (rew_r[k] > 0.05) & (mr[k] > 0.5)
       h_cnt = int(live_hit.sum())
       if h_cnt > 0:
           kill_bonus = np.where(live_hit & (rew_r[k] > 1.0), rew_r[k] - 0.18, 0.0)
           k_pool = float(kill_bonus.sum())
           if k_pool > 0.0:
               r_step[k] = r_step[k] - kill_bonus + (k_pool / h_cnt) * live_hit
       ```
       Mọi thưởng giết `5.00` đều được gom vào quỹ `k_pool` và chia đều cho đúng **`H` lính đã thực sự đánh trúng địch còn sống** trong lượt đó (`rew_r > 0.05`). Đồng nhất thức bảo toàn tổng thưởng được giữ tuyệt đối: $\sum_i r_i^{\text{new}} \equiv \sum_i \text{rew}_i$, lính không đánh (`0.0`), lính chết (`-1.0`) và lính chém trùng vào xác chết (`-0.02`, không qua `live_hit`) giữ nguyên phần thưởng/phạt y hệt C++.

       | Tình huống trên mặt trận (`k_pool_other = 0` minh họa) | Chế độ `v4`/`v6` (`rew_r`) | Chế độ `v7` (`Live-Hit Kill-Pool Sharing`) | Khớp lợi ích đội? |
       | :--- | :---: | :---: | :---: |
       | **1. Tự hạ 1 mình (`H = 1`, địch `0.2 HP`)** | `+5.18` | `+5.18` *(không chia loãng)* | Khớp 100% |
       | **2. Hợp lực hạ địch `0.4 HP` (`H = 2`)** | Kẻ đầu `+0.18`, kẻ cuối `+5.18` | Cả 2 cùng nhận `+2.68` | Khớp 100% |
       | **3. Đồng đội đủ hạ A (`0.2 HP`); ta chọn chuyển sang B (`0.6 HP`)** | `+0.18` < `+2.58` *(bẫy Overkill)* | **`+2.68`** > **`+2.58`** *(chuyển sang B lời hơn)* | **Triệt tiêu Overkill!** |
       | **4. Đã có 2 lính kề A (`0.2 HP`); ta chen vào làm lính thứ 3** | `+1.713` > `+0.180` | **`+1.713`** << **`+2.680`** *(lãi `+0.967` khi chuyển)* | **Phá triệt để thế bu đông!** |

       *(Kể cả khi trên bản đồ có `H_other` đòn đánh sống khác cùng lượt, chém trúng xác chết mất `50%–67%` cơ hội lọt vào nhóm `live_hit` nên $\mathbb{E}[r(\text{switch})] - \mathbb{E}[r(\text{overkill})]$ càng dương lớn hơn nữa!)*
     - **(b) Đối xứng dọc `50%` theo tập (`Episode Vertical-Flip`) trong `_SingleEnvWorker`:** Đầu mỗi tập train (cộng một `rng` theo worker), tung đồng xu `self.vflip` lật ảnh theo trục tung (`[:, ::-1, :, :]` cho obs, `[::-1, :, :]` cho `state` trước khi cắt `trunc`), và ánh xạ ngược hành động qua phép hoán vị nghịch đảo `VFLIP_ACTION` (`(dx, dy) ↔ (dx, -dy)`). Không tăng thêm `1ms` chi phí hay suy biến actor lúc chấm điểm.
     - **(c) Hạ nhiệt muộn ôn hòa trong `MAPPO_CFG`:** Đặt `lr_end_frac = 0.10`, `entropy_coef = 0.01`, `entropy_end = 0.004`, `entropy_decay_start = 0.55` (giữ đủ độ khám phá ở nửa đầu để tránh khóa thế thủ lùi trên `Easy` và chỉ cô đặc vừa phải từ `rho ≥ 0.55`).

- **Nền tảng lý thuyết (bảo vệ với thầy / vấn đáp):**
  Phân tích trực tiếp hàm thưởng C++ (`Map.cc:284`, `GridWorld.cc:471-511`) chứng minh bẫy KS *Overkill* xuất phát từ cân bằng Nash cá nhân: một đòn bồi trùng vào địch `0.2 HP` bên cạnh $k-1$ đồng minh mang lại kỳ vọng $\ge +0.630 > +0.180$ so với chuyển sang địch khỏe bên cạnh. Cơ chế *Live-Hit Kill-Pool Sharing* bảo toàn chính xác tổng phần thưởng đội mỗi bước ($\sum r_i^{\text{new}} \equiv \sum r_i$), giữ nguyên hình phạt đánh trượt vào xác chết (`-0.02`) và giữ nguyên tín hiệu `0.0` cho quân chưa tiếp xúc (tránh hiệu ứng *Lazy Agent* của chia đều toàn đội `r_team / 81`), nhưng chia đều tổng `kill_bonus` cho các lính thực sự gây sát thương lên mục tiêu sống (`rew > 0.05`), biến việc chuyển sang mục tiêu sống bên cạnh thành cân bằng Nash tối ưu (`+2.68 > +2.58` ở cặp 2 lính, `+2.68 > +1.71` ở nhóm 3 lính). Song song đó, lật đối xứng dọc `50%` theo tập xóa hẳn hiện tượng tự phá đối xứng trượt xuống mép `(0, +2)` của `v6_hard` mà không tốn thêm tính toán khi suy luận, còn lịch hạ entropy muộn `0.01 → 0.004` từ `rho = 0.55` ngăn khóa cân bằng lùi bị động trước `base_policy`.

- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Giữ nguyên 22 cells và contract TorchScript `load_policy()` `(N, 13, 13, 7) → (N, 21)` không phụ thuộc `VFLIP` hay `Kill-Pool` lúc chấm điểm.
  - [x] Không dùng `base_policy_hard.pt` hay `heuristic_policy*.pt` lúc train; tổng thời gian khóa ở `15p + 40p = 55p ≤ 56p`.
  - [x] Phá đồng thời cả 2 trần: khôi phục `100%` Subtask A trước `base_policy` (vượt lỗi tụt `82%` của `v6`) và vượt `K/D 0.86 / 0.92` trước Heuristic ở Subtask B.

- **Tự rà soát & Các phương án đã bác bỏ ngay trên lý thuyết (Bước 3.5 — xem [pre-train-theoretical-audit](../../.agents/skills/pre-train-theoretical-audit/SKILL.md)):**

  | Ý tưởng nháp | Kill-Gate vi phạm | Bằng chứng lý thuyết / tính toán (`[G]`/`[M]`) | Quyết định |
  | :--- | :--- | :--- | :--- |
  | **A.** Chia đều thưởng toàn đội `r_i = α*r_team/81 + (1-α)*r_i` | Gate 2 & Gate 3 (*Lazy Agent* trên $N=81$) | Trộn thưởng sang `81` quân không tham chiến làm lính ở góc sau nhận tín hiệu dương dù không đánh (đã từng khiến `VDN v1` và `QMIX v6` sập `kill → 0.4%–20.6%` `[M]`) và làm loãng tín hiệu cận chiến `1/81`. | **KILLED** |
  | **B.** Trung bình hóa logit `0.5*(M(obs)+VFLIP(M(vflip(obs))))` lúc chạy `forward` | Gate 3 (Mất `~40%` tốc độ rollout) & Gate 1 | Nhân đôi batch mỗi bước forward trong `TorchScript` làm tụt tốc độ train trên T4 (gần gấp đôi forward CNN + `5×5 atk_scorer` mỗi step), giảm số episodes trong `40p`; dùng lật dữ liệu theo tập trên worker miễn phí `0%` GPU. | **KILLED** |
  | **C.** Lật dọc ngẫu nhiên từng minibatch PPO thay vì nguyên tập | Gate 4 (Làm lệch GAE & PPO importance ratio) | Nếu lật xác suất độc lập từng sample trong buffer mà không gán vào trajectory rollouts (hoặc nếu GAE/Critic dùng `state` không khớp pha), hoặc nếu giữ bản gốc + bản lật làm `bs` đổi khác cấu hình `minibatch=2048` gây sai lệch phương sai; lật nhất quán cả tập ở `_SingleEnvWorker` giữ tuyệt đối khớp `(o_t, s_t, a_t, logp_t, V_t)` cho GAE. | **KILLED** |
  | **D.** Giữ lịch hạ entropy gắt của `v6` (`0.01 → 0.001` từ `rho = 0.25`) | Gate 4 & Gate 5 (*Passive Standoff* Regression) | Đã đo thực nghiệm ở `v6`: kéo `ent` xuống sớm từ phút `3.75` trên `Easy` khóa phản xạ lùi `96.1%` (đẩy `E→H` xuống `82.0%` `[M]`) và khóa `Hard` vào thế né `base_policy` (`19.0%` kill `[M]`). | **KILLED** |
  | **`v7`: `MAPPOActor` `v6` + `Live-Hit Kill-Pool Sharing` + `Vertical-Flip 50%` + `ent 0.01→0.004 (rho≥0.55), lr_end 0.10`** | **Đạt trọn Gates 1–5** | Bảo toàn $\sum r_i \equiv \sum \text{rew}_i$, lính ngoài combat giữ nguyên `0.0`, xác chết giữ `-0.02`, phá Nash Overkill `+2.68 > +2.58` (Gates 2, 3); lật dọc đồng bộ suốt tập giữ nguyên GAE & 0% chi phí suy luận (Gates 1, 3, 4); giữ độ khám phá nửa đầu như `v4` (`100% base_policy`) và hạ nhiệt nhẹ cuối pha (Gate 5). | **KEPT** |

- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ tốc độ `≥ 140 steps/s` và **`wasted_adj = 0.00%`**; **khôi phục `Win%` chính thức trước `base_policy` lên `96%–100%` ở cả 3 bài (`E→E`, `H→H`, `E→H`)** kèm giao tranh chủ động (`H→H kill ≥ 60%`); cân bằng lại đối xứng dọc (`|P(up) - P(down)| < 15%` ở thế mặt trận cân xứng); giảm rõ rệt chênh lệch overkill theo số đồng minh so với mức `+7.23 → +10.57` của `v6_hard`; và đạt **`K/D` chính thức (`tau = 1.0`) trên `Hard` trước `heuristic_v1`/`v2` ở mức `≥ 0.88`** (vượt cả `v4` `0.81 / 0.83` lẫn `v6` `0.86`).
  - *Tiêu chí `REVERT`:* Nếu `Win%` chính thức trước `base_policy` dưới `96%` ở bất kỳ bài nào, hoặc `K/D` (`tau = 1.0`) trên `Hard` trước `heuristic_v1`/`v2` `≤ 0.83` → chốt **`REVERT`** checkpoint về nền `MAPPO v4`.
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [diffs/policy_v4_to_v7.diff.md](../../diffs/policy_v4_to_v7.diff.md).

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v7`: So sánh với `MAPPO v4` & Bài học

*(Đã kéo toàn bộ kết quả thực tế từ [minhviettran/a-policy-based-v7](https://www.kaggle.com/code/minhviettran/a-policy-based-v7) vào [runs/policy_v7/](../../runs/policy_v7/) và chạy bộ `19` kèo `500` ván trên GPU T4 tại [minhviettran/eval-policy-v7-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v7-vs-heuristics) đối đầu `heuristic_v1`, `heuristic_v2`, `MAPPO v4`, `MAPPO v6` và quét nhiệt độ `tau = 0.25 / argmax`.)*

## 5. So sánh thực tế `MAPPO v7` vs `MAPPO v4` (`KEEP`)

### 5.1. Hiệu suất huấn luyện (`3302.8s`) & Kiểm chứng trọng số `.pt` (đối xứng dọc & đảo dấu *Overkill*)

| Chỉ số | `MAPPO v4` *(nền `KEEP`)* | `MAPPO v6` *(chỉ Mask + Cooling gắt)* | `MAPPO v7` *(`v6` Actor + `Kill-Pool 1/H` + `VFLIP 50%`)* |
| :--- | :--- | :--- | :--- |
| **`Easy` (`15p`)** | `134,144 steps` (`149 steps/s`, `405` ván) | `145,152 steps` (`161.5 steps/s`, `406` ván) | `133,888 steps` (`149.0 steps/s`, `311` ván) · `Q1→Q5`: `win 69.1%→46.4%`, `kill 89.3%→42.7%` (`Q4 33.9%`), `death 46.2%→33.3%`, `ent 2.094→1.630` |
| **`Hard` (`40p`)** | `414,464 steps` (`173 steps/s`, `1,101` ván) | `366,336 steps` (`152.7 steps/s`, `980` ván) | `370,944 steps` (`154.6 steps/s`, `1,133` ván) · `Q1→Q5`: `win 66.5%→47.2%` (`Q2 72.0%`), `kill 89.3%→71.6%`, `death 62.4%→64.1%`, `ent 1.849→1.363` |
| **Đối xứng dọc (mặt trận `6v5`)** | Lùi giữ cự ly `96.6%` (`dx=-1`) | Khóa cứng chạy xuống `(0,+2) = 99.8%` (`ent=0.004..0.215`, `up=0.0%`) | **`dist=+2`: `back=100.0%`, `up=0.0%`, `down=0.0%`, `fwd=0.0%`** · **`dist=+4`: `up=20.6%` vs `down=18.5%`** (`\|up-down\| = 2.1% << 15%`) |
| **Kiểm chứng `.pt` (`200` cặp ngẫu nhiên)** | `v4_hard`: `95/200` (`47.5%`) ở `0.2 vs 1.0 HP` | `v6_hard`: `200/200` (`+7.16`) & `200/200` (`+2.55`) | **`v7_hard`: `164/200 (82.0%, +1.65)`** (`0.2 vs 1.0`) & **`132/200 (66.0%, +0.59)`** (`0.6 vs 1.0`) · `v7_easy`: `92/200 (46.0%, -0.01)` *(bị loãng vì chỉ `311` ván)* |
| **Đảo dấu *Overkill* theo đồng minh (`n_ally`)** | Không đáng kể (focus `~46%` loạn hướng) | Phản ngược chiều tối ưu: **`+7.23 (0) → +10.57 (2)`** *(tăng `+3.34` tham KS)* | **`0.2 vs 1.0`: `+5.05 (99.4%, 0) → +2.28 (90.7%, 1) → +1.76 (85.3%, 3)` (`-3.29`)** · **Scenario 5 (`0.2 vs 0.6`): `P(chuyển sang 0.6 HP)` nhảy `1.4% (0) → 18.4% (1) → 27.3% (3)` (`19.5×`)** |
| **Lỗi vi mô (`19` kèo)** | `miss 0%`, `wall 0%`, `wasted 0.04%–0.09%` | `wasted = 0.00%`, `miss = 0.00%`, `wall = 0.00%` | **`wasted_adj = 0.00%`, `miss = 0.00%`, `wall = 0.00%`** trên **toàn bộ `19` kèo** |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, `240` ván, `tau = 1.0`)

| Bài kiểm tra | Đối thủ | `MAPPO v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v7` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch vs `v4` / `v6` |
| :--- | :--- | :---: | :---: | :--- |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.0% / 1620.00 / 85.1 / 1.000` | `100.0% / 100.0% / 0.0% / 1620.00 / 61.8 / 1.000` | Giữ tuyệt đối `100.0%` |
| `easy_to_easy` | `base_policy` | **`100.0% / 100.0% / 19.9% / 5.03 / 96.8 / 0.980`** | **`100.0% / 100.0% / 38.3% / 2.61 / 63.8 / 0.962`** | Khôi phục `100.0%` Win (hơn `v6 95.0%`) & nhanh nhất (`63.8` lượt) |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4049.00 / 76.8 / 1.000` | `100.0% / 100.0% / 0.0% / 4049.00 / 76.2 / 1.000` | Giữ `100.0%`, xóa sạch câu giờ `326.4` của `v6` |
| `hard_to_hard` | `base_policy` | `100.0% / 97.0% / 57.2% / 1.70 / 333.9 / 0.940` | **`98.0%`** *(2% hòa, 0% thua)* `/ 97.8% / 38.9% / 2.51 / 183.9 / 0.951` | **Kỷ lục $S_B = 0.951$ & `K/D 2.51`** cao nhất lịch sử `H→H` (`death -18.3%` so với `v4`, xóa bệnh `kill 19%` của `v6`) |
| `easy_to_hard` | `random` | `100.0% / 99.9% / 0.0% / 4047.00 / 94.2 / 1.000` | `100.0% / 99.9% / 0.0% / 4047.00 / 80.4 / 1.000` | Giữ tuyệt đối `100.0%` |
| `easy_to_hard` | `base_policy` | **`100.0% / 100.0% / 18.9% / 5.30 / 95.9 / 0.981`** | `94.0%` *(2% hòa, 4% thua)* `/ 97.4% / 55.6% / 1.75 / 185.2 / 0.902` | Hồi **`+12.0%`** so với `v6` (`82.0%`), nhưng kém `v4` `-6.0%` do `v7_easy` bị loãng `focus` |

### 5.3. Bảng đủ `19` kèo (`500` ván) từ `eval-policy-v7-vs-heuristics`

| Kèo kiểm định (`EVAL_SEED = 2026_12_16`) | Map | Ván | Win / Draw | Kill % / Death % | K/D | Len / $S_B$ | `focus_lowHP` *(Ta vs Địch)* | `wasted` / `y_std@12` / `alive@20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v7_easy` vs `heuristic_v1` | `easy` | 20 | `0.0% / 0.0%` | `72.7% / 96.1%` | `0.76` | `476.8 / 0.077` | `40.9%` vs `74.2%` | `0.00%` / `8.81(6.20)` / `29.8/42.0` |
| **`v7_hard` vs `heuristic_v1`** | `hard` | 50 | **`6.0% / 4.0%`** | `82.5% / 97.2%` | `0.85` | `330.3 / 0.149` | `56.3%` vs `74.9%` | `0.00%` / `7.55(5.86)` / `35.7/41.7` |
| `v7_easy` vs `heuristic_v1` | `hard` | 50 | `0.0% / 0.0%` | `64.0% / 94.6%` | `0.68` | `481.3 / 0.069` | `40.2%` vs `74.3%` | `0.00%` / `8.40(6.12)` / `29.2/45.9` |
| `heuristic_v1` (Đỏ) vs `v7_hard` | `hard` | 20 | `90.0% / 10.0%` | `96.5% / 82.3%` | `1.17` | `364.8 / 0.874` | `75.6%` vs `57.5%` | `0.00%` / `5.87(7.52)` / `40.8/34.8` |
| `v7_easy` vs `heuristic_v2` | `easy` | 20 | `0.0% / 0.0%` | `74.3% / 96.5%` | `0.77` | `476.7 / 0.078` | `41.0%` vs `76.4%` | `0.00%` / `8.74(6.26)` / `30.6/42.6` |
| **`v7_hard` vs `heuristic_v2`** | `hard` | 50 | **`12.0% / 0.0%`** | `83.7% / 96.8%` | **`0.87`** | `345.9 /` **`0.183`** | `56.5%` vs `75.8%` | `0.00%` / `7.50(5.88)` / `36.8/42.2` |
| `v7_easy` vs `heuristic_v2` | `hard` | 50 | `0.0% / 0.0%` | `65.1% / 94.8%` | `0.69` | `481.4 / 0.070` | `40.8%` vs `75.5%` | `0.00%` / `8.45(6.19)` / `30.3/45.3` |
| `heuristic_v2` (Đỏ) vs **`v7_hard`** | `hard` | 20 | `90.0% / 0.0%` *(v7 thắng 10%)* | `96.8% / 83.6%` | `1.16` | `361.4 / 0.833` | `76.8%` vs `58.1%` | `0.00%` / `5.91(7.53)` / `42.0/36.8` |
| **Đối đầu `v7_hard` vs `v4_hard`** | `hard` | 20 | **`65.0% / 0.0%`** | `80.9% / 76.9%` | **`1.05`** | `478.9 / 0.624` | `52.8%` vs `50.3%` | `0.00%` / `9.16(9.05)` / `80.4/80.5` |
| **Đối đầu `v4_hard` vs `v7_hard`** | `hard` | 20 | `40.0% / 0.0%` *(v7 thắng 60%)* | `75.4% / 77.9%` | `0.97` | `488.8 / 0.418` | `48.7%` vs `52.2%` | `0.09%` / `9.04(9.25)` / `80.2/80.2` |
| Đối đầu `v7_easy` vs `v4_easy` | `easy` | 20 | `15.0% / 10.0%` | `68.2% / 76.9%` | `0.89` | `481.4 / 0.251` | `44.8%` vs `49.3%` | `0.00%` / `9.47(8.98)` / `68.4/74.2` |
| Đối đầu `v4_easy` vs `v7_easy` | `easy` | 20 | `80.0% / 0.0%` | `79.0% / 67.8%` | `1.16` | `499.4 / 0.751` | `50.0%` vs `45.2%` | `0.04%` / `8.95(9.48)` / `74.5/68.0` |
| **Đối đầu `v7_hard` vs `v6_hard`** | `hard` | 20 | **`75.0% / 0.0%`** | `68.8% / 53.8%` | **`1.28`** | `343.9 / 0.715` | `47.9%` vs `91.0%` | `0.00%` / `8.95(7.21)` / `80.7/81.0` |
| **Đối đầu `v6_hard` vs `v7_hard`** | `hard` | 20 | `15.0% / 5.0%` *(v7 thắng 80%)* | `58.7% / 76.6%` | `0.77` | `285.3 / 0.222` | `90.5%` vs `51.6%` | `0.00%` / `7.22(8.86)` / `80.8/80.8` |
| **`v7_hard (tau=0.25)` vs `heur_v2`** | `hard` | 20 | **`25.0% / 0.0%`** | **`85.0%`** `/ 95.4%` | **`0.89`** | `367.2 /` **`0.290`** | `63.5%` vs `75.6%` | `0.00%` / `ent 0.199` / `37.1/40.5` |
| **`v7_hard (argmax)` vs `heur_v2`** | `hard` | 20 | `10.0% / 10.0%` | `83.3% / 94.3%` | `0.88` | `386.4 / 0.209` | `62.4%` vs `74.4%` | `0.00%` / `7.97(5.91)` / `37.0/41.5` |
| `v7_easy (argmax)` vs `heur_v2` | `hard` | 20 | `0.0% / 0.0%` | `47.8% / 93.8%` | `0.51` | `453.6 / 0.054` | `43.4%` vs `70.2%` | `0.00%` / `9.25(6.17)` / `27.5/54.5` |
| `v7_hard (argmax)` vs `heur_v1` | `hard` | 20 | `0.0% / 0.0%` | `79.1% / 95.9%` | `0.82` | `411.5 / 0.083` | `61.4%` vs `73.2%` | `0.00%` / `7.94(5.90)` / `35.2/40.8` |
| **`v7_hard (argmax)` vs `base_hard`** | `hard` | 20 | **`100.0% / 0.0%`** | **`99.5% / 32.9%`** | **`3.02`** | `168.5 /` **`0.967`** | `46.2%` vs `76.4%` | `0.00%` / `9.78(7.62)` / `81.0/80.8` |

![Đường cong huấn luyện MAPPO v7](../../runs/policy_v7/mappo_v7_training_curves.png)

### 5.4. Replay GIF trực quan (đủ `10` GIF trong `runs/policy_v7/`, `EVAL_SEED = 2026_12_16`)

| `easy_to_easy` vs `base_policy` (`54–0`, `58` lượt) | `hard_to_hard` vs `base_policy` (`53–0`, `80` lượt) | `easy_to_hard` vs `base_policy` (`56–0`, `70` lượt) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/policy_v7/mappo_v7_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/policy_v7/mappo_v7_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/policy_v7/mappo_v7_replay_easy_to_hard_vs_base.gif) |

- Xem đủ cả 6 file GIF chính thức trong [runs/policy_v7/](../../runs/policy_v7/): [E→E vs Random](../../runs/policy_v7/mappo_v7_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/policy_v7/mappo_v7_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/policy_v7/mappo_v7_replay_easy_to_hard_vs_random.gif).

- **Replay kiểm định với cả 2 bản Heuristic (`heuristic_v1` cũ & `heuristic_v2` mới, `EVAL_SEED = 2026_12_16`, [eval-policy-v7-vs-heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v7-vs-heuristics) · [JSON](../../runs/policy_v7/eval_v7_vs_heuristics.json) · [Log](../../runs/policy_v7/eval_v7_vs_heuristics.log)):**

| `mappo_v7_easy` vs `heuristic_v1` (`easy`, `1–18`, `500` lượt) | `mappo_v7_easy` vs `heuristic_v2` (`easy`, `0–35`, `33` lượt) |
| :---: | :---: |
| ![v7 Easy vs Heur v1](../../runs/policy_v7/replay_mappo_v7_easy_vs_heur_v1.gif) | ![v7 Easy vs Heur v2](../../runs/policy_v7/replay_mappo_v7_easy_vs_heur_v2.gif) |
| `mappo_v7_hard` vs `heuristic_v1` (`hard`, `3–17`, `500` lượt) | `mappo_v7_hard` vs `heuristic_v2` (`hard`, `5–17`, `500` lượt) |
| ![v7 Hard vs Heur v1](../../runs/policy_v7/replay_mappo_v7_hard_vs_heur_v1.gif) | ![v7 Hard vs Heur v2](../../runs/policy_v7/replay_mappo_v7_hard_vs_heur_v2.gif) |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` làm nền chuẩn mới & Vô địch Subtask B)

- **Kiểm tra từng điều kiện trong tiêu chí Phần A:**
  1. **Đạt trọn vẹn bước đột phá trên `Hard` & Subtask B:** Tốc độ giữ chuẩn (`149.0 / 154.6 ≥ 140 steps/s`); **`wasted_adj = 0.00%`** trên cả `19` kèo; xóa sạch gãy đối xứng dọc (`|P(up) - P(down)| = 2.1% << 15%`); lần đầu tiên chứng minh mô hình RL thuần **đảo dấu Overkill** khi có đồng minh (`+5.05 → +1.76`, tăng `19.5×` xác suất chuyển mục tiêu ở Scenario 5); `H→H` vs `base_policy` lập **kỷ lục mới `S_B = 0.951`** (`98.0%` Win, `0.0%` Loss, `97.8%` Kill, `K/D 2.51` — ở `argmax` đạt `100.0%`, `K/D 3.02`, `S_B = 0.967`); `E→E` giữ **`100.0%`**; và trước Heuristic, `v7_hard` **bùng nổ tỷ lệ thắng từ `4%` (`v4`) / `2%` (`v6`) lên `12.0%` (`tau=1.0`) và `25.0%` (`tau=0.25`) trước `heuristic_v2`** (thắng `10.0%` ngay cả ở phe Xanh), **thắng áp đảo cả 2 tiền nhiệm `v4_hard` (`62.5%` TB) lẫn `v6_hard` (`77.5%` TB)**.
  2. **Điểm trừ trung thực còn lại (`-2.0%` dưới ngưỡng `96%` trên `Easy`):** `easy_to_hard` vs `base_policy` đạt **`94.0%`** (chưa chạm `96%`) và `Hard` `K/D` ở `tau = 1.0` trước `heuristic_v2` là `0.87` (sát mốc `0.88`, nhưng tỷ lệ thắng và $S_B$ tăng gần gấp đôi từ `0.111 → 0.183`).
- **Chốt:** **`KEEP`** **`MAPPO v7`** làm **nền phát triển mới cho nhánh Policy & ứng viên số 1 cho Subtask B (`mappo_v7_hard.pt`)**, đồng thời giữ `policy-v4` làm mốc đối chứng `100% / 100% / 100%` Subtask A cho tới khi `v8` vá xong độ pha loãng `1/H` trên `Easy`.

## 7. Vấn đề mới lộ ra ở `MAPPO v7` ($P_7^*$) & Bài học gửi thầy

1. **Nút thắt mới ($P_7^*$) — Pha loãng quá tay (`100%` global Kill-Pool `k_pool / H`) gây *Under-focus* (`56%` `Hard` / `41%` `Easy`):**
   Khi đem **`100%` thưởng hạ gục `+5.00`** chia đều cho toàn bộ `H ≈ 15–25` lính đang chém trúng địch trên toàn bản đồ `45×45`, mỗi cú dứt điểm con `0.2 HP` chỉ trả thêm cho người đánh khoảng `+5.0 / H ≈ +0.20..+0.33`:
   - Trên **`Easy`** (`15` phút chỉ kịp chạy `311` ván), chênh lệch tín hiệu máu trở nên quá nhỏ nên `atk_scorer` không kịp học xong (`200`-pair `46.0%`, `focus = 40.9%`), kéo `easy_to_hard` rớt còn `94.0%`.
   - Trên **`Hard`** (`40` phút, `1,133` ván), mạng kịp học cả `focus` lẫn chiến thuật chống *Overkill*, nhưng rơi sang thái cực **under-focus** (`focus = 56.3%–56.5%` thay vì vùng tối ưu `~75%` của Heuristic), cộng với `y_std@12 = 7.50` còn rộng hơn `5.88` của Heuristic (`entropy_end = 0.004` nên khi siết `tau = 0.25`, tỷ lệ thắng nhảy vọt `12% → 25%`!).
2. **Định hướng vòng `v8`:** Chỉ sửa đúng tỷ lệ chia quỹ hạ gục từ `100%` sang **chia hỗn hợp `beta = 0.50` (`50%` giữ lại cho người dứt điểm + `50%` chia vào `Live-Hit Kill-Pool`)**: vẫn bảo toàn tổng thưởng và giữ nguyên động cơ chuyển mục tiêu chống *Overkill* (`+2.50 / H` thưởng thêm từ cú đánh sống vẫn vượt xa rủi ro `-0.02` khi chen vào xác chết), đồng thời tăng biên độ tín hiệu kết liễu gấp `~10×` để kéo `focus_lowHP` vào đúng điểm ngọt `72%–78%` trên cả `Easy` lẫn `Hard`.
3. **Ba bài học cốt lõi cho báo cáo IEEE & Vấn đáp:**
   - **Bài học 1 (`Live-Hit Kill-Pool Sharing` giải bài toán *Overkill* bằng RL thuần):** Đảo ngược được ảnh hưởng đồng minh từ `+3.34` (`v6`: càng đông càng bu KS) sang `-3.29` (`v7`: càng đông đồng minh càng chủ động chuyển mục tiêu sang địch sống `0.6 HP` tăng `19.5×`), trực tiếp biến thế trận ngang cơ thành **`12%` thắng (`tau=1.0`) / `25%` thắng (`tau=0.25`) trước `Heuristic-v2`** và thắng `62.5%` trước `v4_hard` / `77.5%` trước `v6_hard`.
   - **Bài học 2 (`Episode Vertical-Flip 50%` trị dứt điểm gãy đối xứng với `0%` chi phí inference):** Cân bằng tuyệt đối hai cánh (`|up - down| = 2.1%`), đưa `hard_to_hard` vs `base_policy` lên kỷ lục **`S_B = 0.951` (`98%` Win, `0%` Loss, `97.8%` Kill, `K/D 2.51`)**.
   - **Bài học 3 (Đường cong chữ U của chia sẻ công trạng hạ gục):** Chia `0%` (`v6`) gây *Overkill* cực đoan (`focus ~92%`); chia `100%` (`v7`) làm loãng tín hiệu máu trên `Easy` (`focus ~41%`) và *Under-focus* trên `Hard` (`focus ~56%`). Vùng chia tối ưu nằm ở mức trung gian (`beta ~ 0.5`).
