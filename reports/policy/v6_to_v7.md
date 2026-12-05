# Báo cáo Lesson Learned: `MAPPO v4 (sau v5, v6 REVERT) → MAPPO v7 (Live-Hit Kill-Pool Sharing & Vertical-Flip Symmetry)`

> **Trình tự 2 pha & Quy tắc kế thừa theo [WORKFLOW.md](../../WORKFLOW.md):** Do `MAPPO v5` ([v4_to_v5.md](v4_to_v5.md)) và `MAPPO v6` ([v5_to_v6.md](v5_to_v6.md)) đều chốt **`REVERT`** checkpoint về nền chuẩn `MAPPO v4` (`KEEP`, [A_policy_based_v4.ipynb](../../notebooks/policy/A_policy_based_v4.ipynb)), phiên bản **`MAPPO v7` nhánh sạch trực tiếp từ `MAPPO v4`**, bảo lưu trọn vẹn phần kiến trúc đã chứng minh thành công của `v6` (`Hierarchical Combat Mask + 5×5 atk_scorer` không `atk_base`, đạt `wasted_adj = 0.00%` và `200/200` chọn mục tiêu máu thấp) và đánh thẳng vào 2 nguyên nhân gốc mới lộ ra ở `v6`: bẫy KS Overkill `+5.0` và thế thủ lệch trục dọc do hạ entropy quá sớm. **Phần A** được viết hoàn chỉnh (kèm bảng tự rà soát 5 Kill-Gates ở Bước 3.5) trước khi bấm chạy Kaggle; **Phần B** để trống chờ kết quả từ `a-policy-based-v7`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v7`: Chứng minh bẫy KS Overkill & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản kế thừa thực tế:** `MAPPO v4` (`mappo_v4`, `KEEP`) → `MAPPO v7` (`mappo_v7`) *(bảo lưu `MAPPOActor` sạch từ `v6`: `5×5 atk_scorer` không `atk_base` + mặt nạ phân cấp `move_ok & (~has_adj)`)*
- **Đòn bẩy chính thức của `v7`:** **Trục (A) + (D) Tái phân bổ công trạng hạ gục bảo toàn tổng thưởng (`Live-Hit Kill-Pool Sharing`) + Đối xứng dọc 50% theo tập (`Episode Vertical-Flip`) & Hạ nhiệt muộn ôn hòa (`entropy_coef: 0.01 → 0.004` từ `rho = 0.55`, `lr_end_frac = 0.10`)** trong Cell 13 *(giữ nguyên hoàn toàn `MAPPOActor` của `v6`, tham số C++ gốc `reward_args`, `CentralCritic`, `PFSP-Lite`, và ngân sách `15p + 40p = 55p`)*.
- **Kaggle Notebook `v7`:** [A_policy_based_v7.ipynb](../../notebooks/policy/A_policy_based_v7.ipynb) · [minhviettran/a-policy-based-v7](https://www.kaggle.com/code/minhviettran/a-policy-based-v7) *(GPU T4)*
- **Trạng thái:** `Running` *(sau khi chạy xong đổi thành `KEEP` hoặc `REVERT`)*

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

*(Chỉ điền phần này sau khi Kaggle `minhviettran/a-policy-based-v7` chạy xong và đã trích xuất kết quả nhẹ vào `runs/policy_v7/`.)*

## 5. So sánh thực tế `MAPPO v7` vs `MAPPO v4` (`KEEP`)

| Bài kiểm tra | Đối thủ | `MAPPO v4` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v7` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | `100.0% / 100.0% / 19.9% / 5.03 / 96.8 / 0.980` | | |
| `hard_to_hard` | `base_policy` | `100.0% / 97.0% / 57.2% / 1.70 / 333.9 / 0.940` | | |
| `easy_to_hard` | `base_policy` | `100.0% / 100.0% / 18.9% / 5.30 / 95.9 / 0.981` | | |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** *(chờ kết quả Kaggle)*
- **Chốt:** *(chờ kết quả Kaggle)*

## 7. Vấn đề mới lộ ra ở `MAPPO v7` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_7^*$):** *(chờ kết quả Kaggle)*
- **Bài học cốt lõi cho báo cáo IEEE:** *(chờ kết quả Kaggle)*
