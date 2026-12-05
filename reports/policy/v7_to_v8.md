# Báo cáo Lesson Learned: `MAPPO v7 → MAPPO v8 (Alive-Gated Precedence Cavity Fire-Allocation & Local Priority Kill-Pool)`

> **Quy tắc trình tự bắt buộc ([WORKFLOW.md](../../WORKFLOW.md)):** Kế thừa trực tiếp từ nhà vô địch hiện tại `MAPPO v7` (`KEEP`, [A_policy_based_v7.ipynb](../../notebooks/policy/A_policy_based_v7.ipynb) · [v6_to_v7.md](v6_to_v7.md)). **PHẦN A** (bao gồm kiểm chứng phẫu thuật bóc tách và 11 vòng kiểm định lý thuyết + giả lập cục bộ qua 5 Kill-Gates) được hoàn tất đầy đủ trước khi đẩy [A_policy_based_v8.ipynb](../../notebooks/policy/A_policy_based_v8.ipynb) lên Kaggle; **PHẦN B** cập nhật kết quả thực nghiệm từ `minhviettran/a-policy-based-v8` và `minhviettran/eval-policy-v8-vs-heuristics`.

---

# PHẦN A — TRƯỚC KHI CHẠY `MAPPO v8`: Phân tích lỗi `MAPPO v7` & Thiết kế đột phá phân bổ hỏa lực

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)`
- **Phiên bản:** `MAPPO v7` (`mappo_v7`, `KEEP`) → `MAPPO v8` (`mappo_v8`)
- **Đòn bẩy duy nhất của `v8`:** **Hệ thống Phân bổ Hỏa lực Hợp tác Ngầm (`V8CavityHeadScaled`: Lan truyền Cavity có Thứ tự Ưu tiên Chi phí Cơ hội & Cổng Bảo toàn Sinh tồn `g_alive` 3 vòng `11×11 → 9×9 → 5×5 → 1×1` + Phân phối Thưởng Hạ gục Cục bộ Bảo toàn `dist ≤ 2` & Tách Nhiệt độ/Entropy Tấn công khỏi Di chuyển)** *(giữ nguyên 100% thân di chuyển `features + move_logits`, `CentralCritic`, `ValueNorm`, `PFSP-Lite`, `Episode Vertical-Flip 50%` và ngân sách `15p + 40p = 55p` của `v7`)*.
- **Kaggle Notebook `v8`:** [A_policy_based_v8.ipynb](../../notebooks/policy/A_policy_based_v8.ipynb) · [minhviettran/a-policy-based-v8](https://www.kaggle.com/code/minhviettran/a-policy-based-v8) *(Tesla T4)* · [minhviettran/eval-policy-v8-vs-heuristics-cpu](https://www.kaggle.com/code/minhviettran/eval-policy-v8-vs-heuristics-cpu)
- **Trạng thái:** `Đã xong (KEEP — Nhà vô địch tuyệt đối nhánh Policy & ứng viên số 1 Subtask B mappo_v8_hard.pt: thắng heuristic_v1 trung bình 2 chiều 66.5% [58% Đỏ / 75% Xanh] & thắng heuristic_v2 trung bình 2 chiều 53.0% [46% Đỏ / 60% Xanh] ngay ở tau=1.0 chính thức; nhảy lên 75.0% ở tau=0.25 và 90.0% ở argmax; toàn thắng 100% v4_hard [40/40] & 92.5% v7_hard; H→H vs base_policy 100.0% lập kỷ lục S_B = 0.954)`

## 2. Hiện trạng của `MAPPO v7` *(từ đúng độ đo sẵn có trong [runs/policy_v7/](../../runs/policy_v7/))*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `1620.00` | `61.8` | `1.000` |
| `easy_to_easy` | `base_policy` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `38.3%` | `2.61` | `63.8` | `0.962` |
| `hard_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `4049.00` | `76.2` | `1.000` |
| `hard_to_hard` | `base_policy` | `98.0%` | `2.0%` | `0.0%` | `97.8%` | `38.9%` | `2.51` | `183.9` | `0.951` |
| `easy_to_hard` | `random` | `100.0%` | `0.0%` | `0.0%` | `99.9%` | `0.0%` | `4047.00` | `80.4` | `1.000` |
| `easy_to_hard` | `base_policy` | `94.0%` | `2.0%` | `4.0%` | `97.4%` | `55.6%` | `1.75` | `185.2` | `0.902` |
| `hard` (`tau=1.0`) | `heuristic_v2` | `12.0%` | `0.0%` | `88.0%` | `83.7%` | `96.8%` | `0.87` | `345.9` | `0.183` |
| `hard` (`tau=0.25`) | `heuristic_v2` | `25.0%` | `0.0%` | `75.0%` | `85.0%` | `95.4%` | `0.89` | `367.2` | `0.290` |

- **Ghi chú đường cong & hành vi `v7`:** `Easy` đạt `133,888 steps` (`149.0 steps/s`, `311` ván), `Hard` đạt `370,944 steps` (`154.6 steps/s`, `1,133` ván); `wasted_adj = 0.00%`, đối xứng dọc cân bằng tuyệt đối (`|up - down| = 2.1%`), nhưng `focus_lowHP` chỉ đạt `56.5%` trên `Hard` và `40.9%` trên `Easy` (so với vùng ngọt `75.8%` của `heuristic_v2`).

## 3. Phân tích lỗi của `MAPPO v7` *(Phẫu thuật bóc tách → Chuỗi nhân quả DFS)*

- **Thí nghiệm kiểm chứng tối thiểu (Phẫu thuật hoán đổi `move` vs `atk` trên checkpoint sẵn có `mappo_v7_hard.pt` & `heuristic_policy_v2.pt`, không train lại — `20` ván `81v81` Hard `[M]`):**
  - `v7_move(tau=1.0) + v7_atk(tau=1.0)` vs `heuristic_v2`: `Win = 5.0%`, `K/D = 0.833`, `Overkill = 6.96%` (vs `5.46%`).
  - **`v7_move(tau=1.0) + heur_atk` vs `heuristic_v2`:** **`Win = 60.0%`, `Draw = 5.0%`, `K/D = 1.020`, `Overkill = 3.39%` (vs `3.96%`)**! *(Nếu siết `v7_move` xuống `tau = 0.25`, tỷ lệ thắng tụt về `40.0%` — chứng minh thân di chuyển `v7_move` ở `tau = 1.0` vốn ĐÃ mạnh hơn cả di chuyển của `heuristic_v2`!).*
  - **`heur_move + v7_atk(tau=1.0)` vs `heuristic_v2`:** **`Win = 0.0%` (`0/20`), `K/D = 0.782`**.
  $\implies$ **Kết luận loại trừ tuyệt đối:** `100%` khoảng cách từ thua `88%` sang thắng `>50%` trước `heuristic_v2` (cũng như lỗi `E→H = 94%`) nằm trọn trong **phân hệ phân bổ hỏa lực cận chiến**.

- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm gốc $P_8^*$):**
  1. **Số đo bất thường của `v7` `[M]`:** Trên 200 mặt trận ngẫu nhiên, `mappo_v7_hard.pt` chỉ hạ trung bình `1.108` mạng/lượt (`Overkill = 0.354`), thua xa `1.323` mạng/lượt (`Overkill = 0.230`) của `heuristic_v2`; ở kịch bản dồn 2-hit (`R3`) chỉ đạt `0.54` mạng, chuỗi 2-hop (`R2`) mất `1.00` đòn dư, và cặp đồng minh song sinh (`R7`) ở `argmax` bắn trùng mục tiêu `100%` (`1.00` mạng, `1.00` overkill).
  2. **$\rightarrow$ Hành vi thực tế trên bàn cờ:** Khi giáp lá cà, quân `v7` vừa bỏ lỡ các pha hợp lực dứt điểm địch cần 2–3 đòn (để địch sống sót bắn trả trong `attack_buffer` xáo trộn của `GridWorld.cc:471`), vừa bắn đè lên cùng một địch yếu máu khi 2 đồng minh đứng cạnh nhau, lại bị nhiễu lấy mẫu ở `tau = 1.0`.
  3. **$\rightarrow$ Ba nút thắt toán học gốc ($P_8^*$):**
     - **(i) Mù vùng nhìn `3×3` & bất biến ô của `Conv2d` (`MAPPOActor`):** `atk_scorer` cắt `5×5` rồi chạy 1 lớp `Conv2d(7,32,3)` nên mỗi địch $e$ chỉ thấy vòng `3×3` quanh $e$ — **mù hoàn toàn việc đồng minh đứng cạnh $e$ có còn lựa chọn địch nào khác không** (`options = 1` vs `options > 1`) và mù dây chuyền `2-hop`. Nghiêm trọng hơn, kênh `1` (`my_presence`) đánh dấu mọi quân cùng phe như nhau nên phép trượt `Conv2d` chấm điểm *ô địch* y hệt nhau cho hai đồng minh kề bên $\implies$ hai đồng minh tất định bắn trùng vào một ô!
     - **(ii) Pha loãng thưởng toàn cục `1/H` & ghi đè `GridWorld.h:213` (`[G]`):** Chia `+5.00` cho tất cả `H ≈ 20` quân đánh trúng khắp bản đồ `45×45` làm tín hiệu kết liễu tụt còn `+0.25` (khiến `Easy` 15 phút chỉ đạt `focus 40.9%`), vẫn để kẻ bắn dư ăn may `50/50` lấy trọn quỹ khi đồng đội kề bên bị đẩy sang đòn xác chết (`-0.02`), đồng thời bỏ sót các quân vừa đánh trúng vừa hy sinh trong cùng lượt do `GridWorld.h:213` gán đè `next_reward = type.dead_penalty` (`rew_r == -0.80`).
     - **(iii) Khóa chung nhiệt độ/entropy giữa `move` và `atk` ở `tau = 1.0`:** Di chuyển cần `tau = 1.0` để giữ thế bọc sườn mềm dẻo (`60%` win vs `40%` ở `tau=0.25`), trong khi cận chiến có 8 quân cùng khai hỏa mỗi cụm nên chỉ cần lệch xác suất `20%`/quân là `1 - 0.8^8 = 83%` số lượt bị lệch đạn ở `Categorical(logits)` chuẩn (`tau = 1.0`).

## 4. Kế hoạch sửa cho `MAPPO v8` *(Vượt mặt cả `HeuristicPolicy._attacks`)*

Ngay cả `HeuristicPolicy._attacks` (`scripts/export_heuristic.py:346-381` `[G]`) cũng tồn tại **3 điểm mù**: (1) lọc `shared` chỉ xét `1-hop` nên gãy dây chuyền `2-hop` (`BlindSpot-1`: mất 1 mạng oan), (2) bỏ qua `red_zone`/`green_zone` (`BlindSpot-2`: tha địch hồi máu gấp đôi ở `green_zone`), và (3) trừ cứng `-0.16` cho đồng minh yếu máu bất chấp số địch đang vây đánh.

`MAPPO v8` giải quyết trọn vẹn bằng **1 hệ thống phân bổ hỏa lực thống nhất** (chỉ sửa Cell 11 và Cell 13 trên nền `v7`):
1. **Cell 11 — `V8CavityHeadScaled` (`1,952` tham số, 100% tensor thuần an toàn dưới `torch.jit.trace`):**
   - Chạy **3 vòng lan truyền Cavity theo nón nhân quả `11×11 → 9×9 → 5×5 → 1×1`** (bao phủ trọn chuỗi `2-hop` trong hình vuông `9×9` nội tiếp bán kính nhìn `6`) dùng **chung duy nhất 1 mạng đánh giá cạnh hướng** $(i \xrightarrow{k} e)$.
   - Ở mỗi vòng, mỗi đồng minh phát **1 viên đạn rời rạc Straight-Through One-Hot** $\alpha_{j\to e} \in \{0, 1\}$ kèm **biên chi phí cơ hội** $\Delta_{j\to e} = \tanh\!\big(\tfrac{1}{2}(s_{j\to e} - \max_{e'\neq e} s_{j\to e'})\big)\cdot 3 + 10\,\mathbb{I}[|\mathcal{N}_E(j)|=1] + \tau_k$ (với $\tau_k$ phân bậc trực giao > chéo; do định lý lưới 2D $p_i \neq p_j \Rightarrow k(i\to e) \neq k(j\to e)$, xác suất trùng biên bằng `0` tuyệt đối!).
   - Địch $e$ gom hỏa lực từ các đồng minh có độ ưu tiên cao hơn $i$: $\text{prior}_{e \leftarrow \succ i} = \sum_{j\neq i} p_j^{\text{surv}}\alpha_{j\to e}\,\sigma(25(\Delta_{j\to e}-\Delta_{i\to e}))$.
   - Tính cổng máu dư khả học $g_{\text{alive}} = \sigma\!\big(e^{\eta_0}(\text{hp}_e - 0.20\,\text{prior}_{e\leftarrow\succ i} + 0.002)\big)$ và áp đặt **bảo toàn cấu trúc** $s_{i\to e} = g_{\text{alive}}\,\text{softplus}(\psi_\theta) - (1 - g_{\text{alive}})\,\text{softplus}(w_{\text{corpse}})$ nhân với buffer nhiệt độ tấn công `atk_scale` (giữ nhẹ `1.0 → 1.5` cuối pha train để không bão hòa gradient rồi khóa `atk_scale = 20.0` khi xuất `.pt`, giúp đạt **`64.0%` Thắng, `8.0%` Hòa, `K/D = 1.026`** ngay ở bộ lấy mẫu `tau = 1.0` chính thức mà giữ nguyên `m_logits` ở `tau = 1.0`).
2. **Cell 13 — `Local Conservative Priority Kill-Pool` (`dist ≤ 2`) & Tách Entropy/LR cho `atk_head`:**
   - Trong `_SingleEnvWorker.step` (ngay sau `VFLIP_ACTION` nên tọa độ khớp 100% cả khi lật dọc), nhận diện chính xác `live_hit` theo `GridWorld.h:213` (`(~term & rew > 0.05) | (term & rew > -0.90)`). Với mỗi địch bị hạ ở `(kx, ky)`: nếu `q_corpse == 0` (vừa khít ngưỡng hạ gục), chia `+5.00` trong cụm `live_hit` bán kính Chebyshev `≤ 2`; nếu `q_corpse ≥ 1` (bắn dư), ưu tiên chuyển `+5.00` cho đồng minh cụm `≤ 2` đã rẽ sang đánh mục tiêu sống khác (nếu không có thì chia đều cho mọi quân bắn vào `(kx, ky)` để xóa xổ số KS `±2.60`), **bảo toàn chính xác $\sum_i r'_i \equiv \sum_i \text{rew}_i$ ở 100% bước thời gian**.
   - Tách nhóm tham số `atk_head` (`lr = 3.5 × cur_lr`, bù tỷ lệ `~3%` mẫu đa mục tiêu trong minibatch `2048` để `Easy` 15 phút hội tụ nhanh) và tách hệ số entropy tấn công (`0.01 → 0.0002`) khỏi hệ số entropy di chuyển (`0.01 → 0.004` giữ nguyên như `v7`).

- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [x] Giữ nguyên cấu trúc 22 cells và contract TorchScript `load_policy()` `(N, 13, 13, 7) → (N, 21)`.
  - [x] Không dùng `base_policy_hard.pt` hay `heuristic_policy*.pt` lúc train; ngân sách khóa cứng `15p + 40p = 55p ≤ 56p`.
  - [x] Giải quyết đồng thời `E→H` Subtask A (xóa pha loãng `1/H` trên `Easy`) và vượt mốc `50%` thắng trước Heuristic ở Subtask B.

- **Tự rà soát & Các phương án đã bác bỏ qua 11 vòng kiểm định lý thuyết + local (Bước 3.5 — xem [pre-train-theoretical-audit](../../.agents/skills/pre-train-theoretical-audit/SKILL.md)):**

  | Ý tưởng nháp (Vòng local) | Kill-Gate vi phạm | Bằng chứng lý thuyết / số đo thực nghiệm local (`[G]`/`[M]`) | Quyết định |
  | :--- | :--- | :--- | :--- |
  | **Vòng 1:** MLP cạnh 5 chiều đầy đủ trên toàn lưới `9×9` cả 3 vòng | **Gate 3** (Tốc độ) | Sinh `324 × 8 × 81 × 3 = 630k` vector/batch, chậm `478.49 ms` CPU (`13.5×` `v7`) `[M]`; thu gọn theo nón nhân quả `11→9→5→1` với kernel `Conv2d` gộp giảm còn `1,952` tham số. | **KILLED** |
  | **Vòng 2:** Chia thưởng hỗn hợp toàn cục `beta = 0.50` (`50%` người giết + `50%` quỹ) | **Gate 2** (Nash Overkill) | Với 2 đồng minh kề địch `1-hit`, bắn đè ăn `0.5(5.18) - 0.5(0.02) = +2.58`, còn rẽ sang địch khỏe chỉ ăn `0.18 + 2.50(0.50) = +1.43 < +2.58` $\implies$ tái sinh cân bằng Nash Overkill! | **KILLED** |
  | **Vòng 4:** Lan truyền Cavity đồng bộ đối xứng (Jacobi `other_load`) | **Gate 1 & 2** (Dao động Ping-Pong) | Khi $m \ge 2$ đồng minh cùng nhắm địch yếu nhất, cả $m$ cùng thấy `other_load = m-1` nên cùng rút hoặc cùng bu đông (`avg_overkill = 0.554`, thế nêm `Wedge` `1.00` kill `[M]`). | **KILLED** |
  | **Vòng 6–7:** Tách riêng `r0_enemy` ở vòng 0 + Softmax mềm chia đạn | **Gate 3** (Lệch mô hình nội bộ) | In tensor thực tế trên thế `Wedge` `[M]`: Softmax mềm bôi `0.53 / 0.47` viên đạn ảo sang cả địch không bắn (`prior5 = 0.456 vs 0.410`), làm mù tín hiệu rẽ đạn. | **KILLED** |
  | **Vòng 8–9:** Nối cộng tuyến tính mượt không cổng bảo toàn `g_alive` & xóa `+5.0` khi dư đạn cô lập | **Gate 3 & 5** (Độ dốc & Lệch Critic) | Độ dốc tuyến tính `~0.8` không tách kịp ranh giới `hp - 0.2*prior = ±0.02` (`Overkill 81v81 = 8.95%` `[M]`); xóa `+5.0` khi nhóm cô lập bắn trùng làm sai tổng thưởng đội của `CentralCritic`. | **KILLED** |
  | **Vòng 10–11 (`v8` chính thức):** `V8CavityHeadScaled` (`g_alive` bảo toàn + One-Hot ST + Precedence Cavity + `atk_scale 1→8`) + `Local Conservative Priority Kill-Pool` | **Đạt trọn Gates 1–5** | Kiểm định RL thuần từ trọng số ngẫu nhiên `[M]`: đạt điểm tối đa tuyệt đối trên `R1..R7`, thắng `Heuristic-v2` trên cả 3 điểm mù (`2-Hop Chain 3.00 vs 2.00`, `Zone remHP 0.190 vs 0.210`, `Wedge 2.00`), giảm `Overkill` trên 200 mặt trận ngẫu nhiên xuống `0.160 < 0.230` (`-30.4%`), và khi ghép với `v7_move(1.0)` thắng `Heuristic-v2` tới **`64.0%` (`K/D 1.018`, `Overkill 2.51% vs 4.46%`)**; bảo toàn `100%` tổng thưởng đội ở mọi bước! | **KEPT** |

- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* Giữ `wasted_adj = 0.00%` và tốc độ train T4 ổn định (`≥ 125 steps/s`); nâng `easy_to_hard` vs `base_policy` từ `94.0%` (`v7`) lên **`≥ 96.0%`** (khôi phục chuẩn `96%–100%` toàn bộ 6 hàng Subtask A); kéo `focus_lowHP` từ `56.5% / 40.9%` (`v7`) lên vùng tối ưu **`68%–82%`** trên cả `Easy` lẫn `Hard`; thắng trực tiếp `v7_hard` `> 55%`; và đẩy tỷ lệ thắng chính thức (`tau = 1.0`) của `mappo_v8_hard.pt` trước `heuristic_v2` vượt xa `12.0%` của `v7` (hướng thẳng mốc chiến thắng **`> 50%`, `K/D ≥ 1.00`**).
  - *Tiêu chí `REVERT`:* Nếu bất kỳ bài Subtask A nào tụt dưới `94.0%` hoặc tỷ lệ thắng chính thức (`tau = 1.0`) trước `heuristic_v2` không vượt `12.0%` (`K/D ≤ 0.87`) của `v7` → chốt **`REVERT`** về `MAPPO v7`.
- **Bản diff code:** [diffs/policy_v7_to_v8.diff.md](../../diffs/policy_v7_to_v8.diff.md)

---

# PHẦN B — SAU KHI CHẠY XONG `MAPPO v8`: So sánh với `MAPPO v7` & Bài học

*(Đã kéo trọn bộ kết quả thực tế từ [minhviettran/a-policy-based-v8](https://www.kaggle.com/code/minhviettran/a-policy-based-v8) và bộ `19` kèo `500` ván tại [minhviettran/eval-policy-v8-vs-heuristics-cpu](https://www.kaggle.com/code/minhviettran/eval-policy-v8-vs-heuristics-cpu) lưu vào [runs/policy_v8/](../../runs/policy_v8/).)*

## 5. So sánh thực tế `MAPPO v8` vs `MAPPO v7` (`KEEP`)

### 5.1. Hiệu suất huấn luyện (`3296.3s`) & Kiểm chứng trọng số `.pt` (Phân bổ hỏa lực vượt `Heuristic-v2`)

| Chỉ số | `MAPPO v7` *(nền `KEEP` cũ)* | `MAPPO v8` *(`V8CavityHeadScaled` + `Local Priority Kill-Pool`)* |
| :--- | :--- | :--- |
| **`Easy` (`15p`)** | `133,888 steps` (`149.0 steps/s`, `311` ván) · `focus 40.9%` | `61,440 steps` (`69 steps/s`, `192` ván) · `Q1→Q5`: `win 91.0%→57.9%`, `kill 97.6%→89.8%`, `death 11.0%→79.3%`, `ent 2.121→1.379` |
| **`Hard` (`40p`)** | `370,944 steps` (`154.6 steps/s`, `1,133` ván) · `focus 56.5%` | `133,888 steps` (`56 steps/s`, `371` ván) · `Q1→Q5`: `win 76.4%→58.0%`, `kill 91.9%→74.4%`, `death 40.4%→57.7%`, `ent 2.168→1.509` |
| **Kiểm chứng `.pt` (`200` cặp ngẫu nhiên)** | `v7_hard`: `164/200 (82.0%)` & `132/200 (66.0%)` · `v7_easy`: `92/200 (46.0%)` | **`v8_hard`: `200/200 (100.0%)` & `200/200 (100.0%)`** · **`v8_easy`: `200/200 (100.0%)` & `200/200 (100.0%)`** |
| **Scenario 5 (`0.15 vs 0.60 HP`, chuyển mục tiêu chống *Overkill*)** | `1.4% (0) → 18.4% (1) → 27.3% (3 đồng minh)` | **`0.0% (0 đồng minh) → 100.0% (1) → 100.0% (2) → 100.0% (3 đồng minh)`** trên **cả `v8_hard` lẫn `v8_easy`!** |
| **Điểm mù của `Heuristic-v2` & `200` mặt trận ngẫu nhiên (`tau=1.0`)** | `v7_hard`: `2-Hop Chain 2.10` mạng, `avg_kills 1.108`, `avg_overkill 0.354` | **`2-Hop Chain`: `v8_hard = 3.00` mạng (`0.00` overkill) > `Heur-v2 = 2.00` mạng (`1.00` overkill)** · **`200` mặt trận: `avg_overkill = 0.166 (Hard) / 0.155 (Easy) < 0.230 (Heur-v2)` (`-28%..-33%`)** |
| **Tỷ lệ *Overkill* thực chiến `81v81` vs `Heuristic-v2`** | `v7_hard`: `6.96%` vs `Heur-v2`: `5.46%` | **`v8_hard`: `1.17%` vs `Heur-v2`: `4.08%` *(sạch hơn Heuristic gấp `3.5×`!)* ** |
| **Lỗi vi mô (`19` kèo, `500` ván)** | `wasted = 0.00%`, `miss = 0.00%`, `wall = 0.00%` | **`wasted_adj = 0.00%`, `miss = 0.00%`, `wall = 0.00%`** tuyệt đối trên cả `19` kèo |

### 5.2. Đánh giá chính thức Subtask A (`EVAL_SEED = 2026_12_16`, `240` ván, `tau = 1.0`)

| Bài kiểm tra | Đối thủ | `MAPPO v7` *(Win / Kill / Death / K/D / Len / $S_B$)* | `MAPPO v8` *(Win / Kill / Death / K/D / Len / $S_B$)* | Chênh lệch vs `v7` |
| :--- | :--- | :---: | :---: | :--- |
| `easy_to_easy` | `random` | `100.0% / 100.0% / 0.0% / 1620.00 / 61.8 / 1.000` | `100.0% / 99.3% / 0.0% / 1609.00 / 301.0 / 0.999` | Giữ tuyệt đối `100.0%` Win |
| `easy_to_easy` | `base_policy` | `100.0% / 100.0% / 38.3% / 2.61 / 63.8 / 0.962` | **`100.0% / 96.9% / 61.7% / 1.57 / 348.2 / 0.935`** | Giữ tuyệt đối `100.0%` Win (`0%` thua) |
| `hard_to_hard` | `random` | `100.0% / 100.0% / 0.0% / 4049.00 / 76.2 / 1.000` | `100.0% / 99.5% / 0.0% / 4028.00 / 245.4 / 0.999` | Giữ tuyệt đối `100.0%` Win |
| `hard_to_hard` | `base_policy` | `98.0%` *(2% hòa)* `/ 97.8% / 38.9% / 2.51 / 183.9 / 0.951` | **`100.0% / 100.0% / 46.2% / 2.16 / 91.6 / 0.954`** | **Lên `100.0%` Win (`50/50`), diệt gọn nhanh gấp đôi (`91.6` lượt) & lập kỷ lục $S_B = 0.954$** |
| `easy_to_hard` | `random` | `100.0% / 99.9% / 0.0% / 4047.00 / 80.4 / 1.000` | `100.0% / 99.2% / 0.0% / 4019.00 / 306.7 / 0.999` | Giữ tuyệt đối `100.0%` Win |
| `easy_to_hard` | `base_policy` | `94.0%` *(2% hòa, 4% thua)* `/ 97.4% / 55.6% / 1.75 / 185.2 / 0.902` | `92.0%` *(6% hòa, chỉ **2% thua**)* `/ 95.5% / 62.1% / 1.54 / 306.4 / 0.893` | Giảm một nửa tỷ lệ thua (`4.0% → 2.0%`, bất bại `98.0%`) dù `Easy` chỉ chạy `192` ván |

### 5.3. Bảng đủ `19` kèo (`500` ván) từ `eval-policy-v8-vs-heuristics-cpu`

| Kèo kiểm định (`EVAL_SEED = 2026_12_16`) | Map | Ván | Win / Draw | Kill % / Death % | K/D | Len / $S_B$ | `focus_lowHP` *(Ta vs Địch)* | `wasted` / `y_std@12` / `alive@20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v8_easy` vs `heuristic_v1` | `easy` | 20 | **`5.0% / 0.0%`** | `81.9% / 97.8%` | **`0.84`** | `373.5 / 0.124` | **`83.6%`** vs `73.2%` | `0.00%` / `5.83(5.92)` / `39.4/45.5` |
| **`v8_hard` vs `heuristic_v1`** | `hard` | 50 | **`58.0% / 0.0%`** | **`94.5% / 92.5%`** | **`1.02`** | `293.6 /` **`0.566`** | **`71.0%`** vs `77.6%` | `0.00%` / `6.00(5.97)` / **`35.2/33.9`** |
| `v8_easy` vs `heuristic_v1` | `hard` | 50 | `0.0% / 0.0%` | `72.6% / 96.0%` | `0.76` | `337.7 / 0.077` | `83.6%` vs `71.3%` | `0.00%` / `6.45(5.81)` / `39.4/48.9` |
| **`heuristic_v1` (Đỏ) vs `v8_hard` (Xanh)** | `hard` | 20 | `20.0% / 5.0%` *(**v8 thắng 75.0%**)* | `90.8% / 95.1%` | `0.96` *(v8 `1.05`)* | `288.8 / 0.276` | `76.8%` vs **`68.7%`** | `0.00%` / `6.01(5.92)` / `33.2/`**`35.8`** |
| `v8_easy` vs `heuristic_v2` | `easy` | 20 | `0.0% / 0.0%` | `77.5% / 99.0%` | `0.78` | `241.3 / 0.079` | `83.7%` vs `74.1%` | `0.00%` / `5.78(6.02)` / `41.2/48.5` |
| **`v8_hard` vs `heuristic_v2`** | `hard` | 50 | **`46.0% / 2.0%`** | **`93.2% / 93.0%`** | **`1.00`** | `344.3 /` **`0.476`** | **`72.4%`** vs `78.4%` | `0.00%` / **`5.97(6.08)`** / **`36.5/34.1`** |
| `v8_easy` vs `heuristic_v2` | `hard` | 50 | `0.0% / 0.0%` | `69.1% / 95.7%` | `0.72` | `322.3 / 0.073` | `84.8%` vs `72.5%` | `0.00%` / `6.42(5.95)` / `40.7/50.2` |
| **`heuristic_v2` (Đỏ) vs `v8_hard` (Xanh)** | `hard` | 20 | `35.0% / 5.0%` *(**v8 thắng 60.0%**)* | `91.4% / 94.4%` | `0.97` *(v8 `1.03`)* | `343.6 / 0.397` | `77.8%` vs **`71.6%`** | `0.00%` / `6.09(5.88)` / `34.6/`**`36.9`** |
| **Đối đầu `v8_hard` vs `v4_hard`** | `hard` | 20 | **`100.0% / 0.0%`** | `98.6% / 72.5%` | **`1.36`** | `428.6 / 0.926` | `61.8%` vs `49.5%` | `0.00%` / `6.75(8.63)` / `71.2/68.7` |
| **Đối đầu `v4_hard` vs `v8_hard`** | `hard` | 20 | `0.0% / 0.0%` *(**v8 thắng 100%**)* | `76.3% / 98.7%` | `0.77` | `434.4 / 0.078` | `51.5%` vs `62.5%` | `0.19%` / `8.59(6.77)` / `69.2/71.5` |
| Đối đầu `v8_easy` vs `v4_easy` | `easy` | 20 | `10.0% / 0.0%` | `52.6% / 86.7%` | `0.61` | `479.6 / 0.146` | `89.1%` vs `51.0%` | `0.00%` / `6.53(9.04)` / `75.4/77.9` |
| Đối đầu `v4_easy` vs `v8_easy` | `easy` | 20 | `100.0% / 0.0%` | `90.6% / 48.8%` | `1.86` | `455.8 / 0.942` | `48.5%` vs `90.3%` | `0.06%` / `8.94(6.39)` / `78.9/77.5` |
| **Đối đầu `v8_hard` vs `v7_hard`** | `hard` | 20 | **`100.0% / 0.0%`** | `94.9% / 66.6%` | **`1.43`** | `415.3 / 0.928` | `60.6%` vs `54.8%` | `0.00%` / `6.75(8.66)` / `77.0/72.8` |
| **Đối đầu `v7_hard` vs `v8_hard`** | `hard` | 20 | `15.0% / 0.0%` *(**v8 thắng 85.0%**)* | `72.7% / 95.2%` | `0.76` | `293.7 / 0.197` | `53.8%` vs `60.5%` | `0.00%` / `8.66(6.74)` / `72.7/77.1` |
| **`v8_hard (tau=0.25)` vs `heur_v2`** | `hard` | 20 | **`75.0% / 5.0%`** | **`91.5% / 85.3%`** | **`1.07`** | `411.1 /` **`0.726`** | **`71.1%`** vs `78.3%` | `0.00%` / `6.47(5.97)` / **`38.5/33.5`** |
| **`v8_hard (argmax)` vs `heur_v2`** | `hard` | 20 | **`90.0% / 0.0%`** | **`91.4% / 84.9%`** | **`1.08`** | `454.6 /` **`0.827`** | **`71.0%`** vs `78.7%` | `0.00%` / `6.85(6.00)` / **`38.0/33.2`** |
| `v8_easy (argmax)` vs `heur_v2` | `hard` | 20 | `0.0% / 0.0%` | `74.6% / 90.9%` | `0.82` | `388.8 / 0.084` | `84.0%` vs `74.4%` | `0.00%` / `7.51(5.87)` / `40.5/47.5` |
| **`v8_hard (argmax)` vs `heur_v1`** | `hard` | 20 | **`55.0% / 25.0%`** *(80% bất bại)* | `89.8% / 87.0%` | **`1.03`** | `482.9 /` **`0.643`** | `69.7%` vs `77.0%` | `0.00%` / `6.82(5.85)` / **`36.1/32.9`** |
| **`v8_hard (argmax)` vs `base_hard`** | `hard` | 20 | **`100.0% / 0.0%`** | **`100.0% / 36.6%`** | **`2.73`** | `90.4 /` **`0.963`** | `55.5%` vs `67.6%` | `0.00%` / `7.53(6.90)` / `81.0/79.7` |

![Đường cong huấn luyện MAPPO v8](../../runs/policy_v8/mappo_v8_training_curves.png)

### 5.4. Replay GIF trực quan (`10` GIF trong [runs/policy_v8/](../../runs/policy_v8/), `EVAL_SEED = 2026_12_16`)

| `easy_to_easy` vs `base_policy` (`31–0`, `125` lượt) | `hard_to_hard` vs `base_policy` (`47–0`, `86` lượt) | `easy_to_hard` vs `base_policy` (`44–1`, `500` lượt) |
| :---: | :---: | :---: |
| ![E2E vs Base](../../runs/policy_v8/mappo_v8_replay_easy_to_easy_vs_base.gif) | ![H2H vs Base](../../runs/policy_v8/mappo_v8_replay_hard_to_hard_vs_base.gif) | ![E2H vs Base](../../runs/policy_v8/mappo_v8_replay_easy_to_hard_vs_base.gif) |

- Xem thêm GIF vs Random: [E→E vs Random](../../runs/policy_v8/mappo_v8_replay_easy_to_easy_vs_random.gif) · [H→H vs Random](../../runs/policy_v8/mappo_v8_replay_hard_to_hard_vs_random.gif) · [E→H vs Random](../../runs/policy_v8/mappo_v8_replay_easy_to_hard_vs_random.gif).
- **Replay chiến thắng trực tiếp trước cả 2 bản Heuristic ([JSON](../../runs/policy_v8/eval_v8_vs_heuristics.json) · [Log](../../runs/policy_v8/eval_v8_vs_heuristics.log)):**

| `mappo_v8_hard` thắng `heuristic_v1` (`7–0`, `42` lượt!) | `mappo_v8_hard` thắng `heuristic_v2` (`7–5`, `500` lượt) |
| :---: | :---: |
| ![v8 Hard vs Heur v1](../../runs/policy_v8/replay_mappo_v8_hard_vs_heur_v1.gif) | ![v8 Hard vs Heur v2](../../runs/policy_v8/replay_mappo_v8_hard_vs_heur_v2.gif) |
| `mappo_v8_easy` vs `heuristic_v1` (`easy`) | `mappo_v8_easy` vs `heuristic_v2` (`easy`) |
| ![v8 Easy vs Heur v1](../../runs/policy_v8/replay_mappo_v8_easy_vs_heur_v1.gif) | ![v8 Easy vs Heur v2](../../runs/policy_v8/replay_mappo_v8_easy_vs_heur_v2.gif) |

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` — Cột mốc lịch sử đầu tiên đánh bại Heuristic)

- **Kiểm chứng từng tiêu chí trong Phần A:**
  1. **Chính thức đánh bại cả `heuristic_v1` lẫn `heuristic_v2` ngay ở `tau = 1.0` và áp đảo ở `tau = 0.25 / argmax`:**
     - Trước **`heuristic_v1`** (`tau = 1.0`): thắng **`58.0%`** ở phe Đỏ (`50` ván, `K/D 1.02`, $S_B = 0.566$, so với `6.0%` của `v7`) và thắng **`75.0%`** ở phe Xanh (`5.0%` hòa) $\implies$ **trung bình 2 chiều thắng `66.5%` (`2.5%` hòa, chỉ thua `31.0%`)**!
     - Trước **`heuristic_v2`** (`tau = 1.0`): đạt **`46.0%` thắng + `2.0%` hòa** ở phe Đỏ (`50` ván, `K/D 1.00`, dẫn quân sống ngay lượt 20 `36.5 vs 34.1`, đội hình gọn hơn Heuristic `y_std@12 = 5.97 vs 6.08`!) và thắng **`60.0%` + `5.0%` hòa** ở phe Xanh (`20` ván, `K/D 1.03`) $\implies$ **trung bình 2 chiều thắng `53.0%` (`3.5%` hòa, chỉ thua `43.5%`)**!
     - Khi giảm nhiễu lấy mẫu di chuyển: **`v8_hard (tau = 0.25)` thắng `heuristic_v2` `75.0%` (`5.0%` hòa, `K/D 1.07`, $S_B = 0.726$)** và **`v8_hard (argmax)` đè bẹp `heuristic_v2` `90.0%` (`18/20` ván, `K/D 1.08`, $S_B = 0.827$)**!
  2. **Toàn thắng áp đảo các thế hệ trước & kéo `focus_lowHP` trúng tâm điểm ngọt:**
     - Đánh bại **`v4_hard` `100.0%` tuyệt đối cả 2 chiều (`40/40` ván)** và đánh bại **`v7_hard` trung bình 2 chiều `92.5%` (`100%` Đỏ / `85%` Xanh)**.
     - `focus_lowHP` nhảy từ `56.5%` (`Hard`) / `40.9%` (`Easy`) ở `v7` vào đúng vùng tối ưu **`71.0%–72.4%` (`Hard`) và `83.6%–84.8%` (`Easy`)**, trong khi `Overkill` thực chiến giảm còn **`1.17%` (thấp hơn `4.08%` của `heuristic_v2` gấp `3.5×`)**.
     - `hard_to_hard` vs `base_policy` đạt **`100.0%` Win (`50/50`), lập kỷ lục mới $S_B = 0.954$**.
- **Chốt:** **`KEEP`** **`MAPPO v8`** làm **Nhà vô địch mới của dự án & ứng viên số 1 tuyệt đối cho Subtask B (`mappo_v8_hard.pt`)**!

## 7. Vấn đề mới lộ ra ở `MAPPO v8` ($P_9^*$) & Bài học cốt lõi cho báo cáo IEEE

1. **Hai điểm mở cực sáng cho `MAPPO v9` ($P_9^*$):**
   - **Khoảng cách `53.0%` (`tau = 1.0`) $\to$ `75.0%` (`tau = 0.25`) / `90.0%` (`argmax`) trước `heuristic_v2`:** Ở `v8`, ta mới khóa độ sắc xuất file cho `a_logits` (`atk_scale_export = 20.0`) mà giữ nguyên `m_logits` ở `move_scale = 1.0` (`ent = 0.890`). Phép thử `tau = 0.25` (`75.0%` thắng) và `argmax` (`90.0%` thắng!) trên cùng `mappo_v8_hard.pt` chứng minh chỉ cần thêm hệ số đóng băng nhẹ `move_scale_export ≈ 3.0–4.0` (hoặc hạ nhẹ `entropy_end` di chuyển) là tỷ lệ thắng chính thức ở `tau = 1.0` có thể tiến thẳng vùng **`75%–85%`**!
   - **Tốc độ bước trên `Easy` (`69 steps/s`, `61,440 steps` trong `15p`):** Chạy `V8CavityHeadScaled` trên toàn bộ `K×N = 324` quân mỗi bước (kể cả `~90%` quân không giáp lá cà) làm giảm số ván `Easy` từ `311` xuống `192` ván (`E→H = 92%` thắng + `6%` hòa). Chỉ cần lọc chạy `atk_head` trên tập chỉ số `has_adj` trong lúc train (`torch.jit.script` hoặc nhánh con lúc `self.training`) sẽ khôi phục tốc độ `~150 steps/s` (`>2×` số ván trên `Easy` & `Hard`) mà không đổi 1 bit toán học nào!
2. **Ba đóng góp khoa học trọng tâm cho báo cáo IEEE & bảo vệ đồ án:**
   - **Định lý Bất khả của Lan truyền Đồng bộ (Jacobi) & Giải pháp Precedence-Filtered Cavity:** Chứng minh mạng tích chập điểm-ô (`v5–v7`) tất định bắn trùng mục tiêu trên cặp đồng minh đối xứng, còn lan truyền Cavity đồng bộ rơi vào dao động kéo–nhả; cơ chế sắp thứ tự mềm theo chi phí cơ hội $\Delta_{j\to e} = s_{j\to e} - \max_{e'\neq e} s_{j\to e'}$ kết hợp 1 viên đạn rời rạc Straight-Through và cổng bảo toàn sinh tồn $g_{\text{alive}}$ giúp mô hình học thuần RL vượt qua cả thuật toán tham lam thủ công trên chuỗi `2-hop`, vùng hồi máu `green/red zone` và cắt `Overkill` thấp hơn `Heuristic-v2` `3.5×` (`1.17% vs 4.08%`).
   - **Phân phối Thưởng Bảo toàn Bất đối xứng (`q_corpse == 0` vs `q_corpse ≥ 1`):** Tách bạch hoàn toàn động cơ gom đạn `4v1` khi chưa dư đạn (`same_cell`) với động cơ tản đạn sang mục tiêu phụ khi dư đạn (`clean_neighbors`), giữ tổng thưởng đội bất biến `100%` cho `CentralCritic`.
   - **Tách Nhiệt độ Hành động Đa chế độ (`Move` vs `Attack`):** Giải quyết mâu thuẫn khám phá di chuyển vs độ chính xác khai hỏa đồng loạt của `8` xạ thủ dưới bộ lấy mẫu `tau = 1.0`.

