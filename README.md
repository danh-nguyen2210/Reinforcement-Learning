# MAgent Battle-Zones

Repo này để cả team xem nhanh code hiện tại, phần sửa giữa các bản, lý do sửa gửi thầy và kết quả các lần chạy trên Kaggle.

## Hiện tại đang ở đâu & cần làm gì?

- **Nhánh Policy-Based (MAPPO):** nền chuẩn hiện tại là **`policy-v4` (`KEEP`)** — **`100.0% / 100.0% / 100.0%`** trước `base_policy` (`K/D 5.03 / 1.70 / 5.30`) và `K/D 0.81 / 0.83` (`4%` thắng + `4%` hòa) trước `heuristic_v1/v2`. Bản thử **`policy-v5` (`Target-Shared 3×3 Scorer`, [reports/policy/v4_to_v5.md](reports/policy/v4_to_v5.md))** chứng minh lý thuyết khôi phục triệt để khả năng dồn sát thương (`focus_lowHP` nhảy từ `45.8% → 90.8%–94.5%`, `200/200` cặp `.pt`, đẩy `tau=0.25/argmax K/D` lên **`0.87`**, giữ `100% / 100% / 100%` Subtask A), nhưng ở `tau = 1.0` lại sụp `Q5` + rò rỉ bỏ đánh qua `atk_base` (`wasted_adj 16.6%` trên `Easy`, `K/D 0.76` trước Heuristic, thua `v4` `15–85`) nên chốt **`REVERT`** checkpoint về `v4` để sửa sạch ở vòng kế tiếp.
- **Nhánh Value-Based (VDN → QMIX):** nền chuẩn hiện tại là **`value-v4` (`QMIX`, `KEEP`)** — thắng `base_policy` **`100.0%`** ở `E→E` (`K/D 2.06`, $S_B = 0.951$) và **`88.0%`** ở `E→H` (`K/D 1.79`, $S_B = 0.845$), `H→H` đạt `46.0%` ([reports/value/v3_to_v4.md](reports/value/v3_to_v4.md)). Bản thử **`value-v5` (`n_step = 3`, [reports/value/v4_to_v5.md](reports/value/v4_to_v5.md))** chốt **`REVERT`** về `value-v4` (`n_step = 1`). Hiện đang chạy **`value-v6` (`Scale-Balanced QMIX`, [reports/value/v5_to_v6.md](reports/value/v5_to_v6.md))** từ nền `value-v4`: cân bằng `1/N` trên `hyper_v/b1` + `beta = 1/N` trong `loss_qmix` + hạ tuyến tính `aux_iql: 0.20 → 0.03` để xóa lệch đạo hàm `1/6,561` và hiện tượng `V(g)` cướp tín hiệu `81×`.
- **Nhánh Đối chuẩn Heuristic (`Eval-Only`):** đã dịch ngược chuẩn xác bit-for-bit `0` dòng diff IR từ `heuristic_policy.pt` thành **`heuristic-v1`** ([scripts/export_heuristic.py](scripts/export_heuristic.py) · [heuristic_policy_reconstructed.ipynb](notebooks/heuristic/heuristic_policy_reconstructed.ipynb)), và nâng cấp thành **`heuristic-v2` (`KEEP`)** bằng 1 dòng sửa bảng rủi ro sang chân trời tiếp xúc 2 lượt $\mathrm{Bin}(2a + b, 0.5)$ — thắng `v1` trung bình 2 chiều `60.0%` trên `Easy` ($S_B = 0.605$) và `69.0%` trên `Hard` ($S_B = 0.671$), thắng `base_policy` `100% / 100%` ([reports/heuristic/v1_to_v2.md](reports/heuristic/v1_to_v2.md)). Cả hai chỉ dùng **Eval-Only** (không bao giờ dùng lúc train).
- **Đang chạy/chờ trên Kaggle:** **`value-v6`** đang chạy GPU T4 tại [minhviettran/a-value-based-v6](https://www.kaggle.com/code/minhviettran/a-value-based-v6) (~55 phút train + eval); nhánh Policy đang ở nền `policy-v4` (`KEEP`).

## Vào repo này thì dùng sao?

- **Xem code hiện tại:** bấm chữ `Code` ở bảng dưới (file nằm trong `notebooks/policy/` và `notebooks/value/`).
- **Xem bản mới sửa gì so với bản cũ:** bấm chữ `Diff` để đọc gọn trong lúc chờ Kaggle chạy 60 phút.
- **Xem lý do sửa và bài học gửi thầy:** chia làm 3 thư mục `reports/policy/`, `reports/value/` và `reports/heuristic/` (đã có [Baseline → MAPPO v1](reports/policy/baseline_to_v1.md), [MAPPO v1 → v2](reports/policy/v1_to_v2.md), [MAPPO v2 → v3](reports/policy/v2_to_v3.md), [MAPPO v3 → v4](reports/policy/v3_to_v4.md), [MAPPO v4 → v5](reports/policy/v4_to_v5.md), [Baseline → VDN v1](reports/value/baseline_to_v1.md), [VDN v1 → v2](reports/value/v1_to_v2.md), [VDN v2 → v3](reports/value/v2_to_v3.md), [VDN v3 → QMIX v4](reports/value/v3_to_v4.md), [QMIX v4 → v5](reports/value/v4_to_v5.md), [QMIX v4 → v6](reports/value/v5_to_v6.md) và [Heuristic v1 → v2](reports/heuristic/v1_to_v2.md); từ nay bản nào cũng viết phần phân tích lỗi trước khi chạy rồi mới so sánh kết quả).
- **Quy tắc chung khi chạy bản mới:** trước khi bấm `Save & Run All`, đặt đúng tên notebook `a-policy-based-v{k}` hoặc `a-value-based-v{k}` (đừng để tên mặc định kiểu `notebookff4c6cad9b`); không đẩy `.pt` hay `.zip` lên GitHub (cứ giữ ở Kaggle Output rồi gắn link; chỉ đẩy các GIF replay nhẹ trong `runs/` để cả team xem); và **mỗi bản chỉ sửa đúng 1 thứ** (chi tiết xem [WORKFLOW.md](WORKFLOW.md)).

## Bảng theo dõi các bản

### Policy-Based (`MAPPO`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **policy-v1** | Đã xong | Khung MAPPO CNN cơ bản, train với `random`, `dead=-1.0` | `0.0%` / `14.0%` / `0.0%` | [Code](notebooks/policy/A_policy_based_v1.ipynb) · [Diff gốc→v1](diffs/policy_baseline_to_v1.diff.md) · [Report](reports/policy/baseline_to_v1.md) · [Log](runs/policy_v1/run.log) · [Curves](runs/policy_v1/mappo_v1_training_curves.png) · [6 GIFs](runs/policy_v1/) · `a-policy-based-ver1-1` *(dán link)* |
| **policy-v2** | Đã xong (`KEEP`) | Chỉ đổi đối thủ sang Self-Play PFSP-Lite *(giữ nguyên mạng & thưởng v1)* | **`100.0%`** *(K/D 2.98)* / **`100.0%`** *(K/D 1.92)* / **`94.0%`** *(K/D 2.60)* | [Code](notebooks/policy/A_policy_based_v2.ipynb) · [Diff v1→v2](diffs/policy_v1_to_v2.diff.md) · [Report](reports/policy/v1_to_v2.md) · [Log](runs/policy_v2/run.log) · [Curves](runs/policy_v2/mappo_v2_training_curves.png) · [8 GIFs](runs/policy_v2/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v2) · [Eval Heuristic](https://www.kaggle.com/code/minhviettran/eval-policy-v2-vs-heuristic) |
| **policy-v3** | Đã xong (`REVERT`) | Chỉ đổi `dead_penalty=-1.0 → -4.0` *(giữ nguyên mạng & Self-Play v2)* | `0.0%` *(K/D 0.73)* / `34.0%` *(K/D 0.89)* / `4.0%` *(K/D 0.76)* | [Code](notebooks/policy/A_policy_based_v3.ipynb) · [Diff v2→v3](diffs/policy_v2_to_v3.diff.md) · [Report](reports/policy/v2_to_v3.md) · [Log](runs/policy_v3/run.log) · [Curves](runs/policy_v3/mappo_v3_training_curves.png) · [9 GIFs](runs/policy_v3/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v3) · [Eval Heuristic](https://www.kaggle.com/code/minhviettran/eval-policy-v3-vs-heuristic) |
| **policy-v4** | Đã xong (`KEEP`) | Từ nền `policy-v2`, chỉ thêm `Invalid-Action Masking` trong `MAPPOActor` *(giữ `dead=-1.0` & Self-Play v2)* | **`100.0%`** *(K/D 5.03)* / **`100.0%`** *(K/D 1.70)* / **`100.0%`** *(K/D 5.30)* | [Code](notebooks/policy/A_policy_based_v4.ipynb) · [Diff v2→v4](diffs/policy_v2_to_v4.diff.md) · [Report](reports/policy/v3_to_v4.md) · [Log](runs/policy_v4/run.log) · [Curves](runs/policy_v4/mappo_v4_training_curves.png) · [10 GIFs](runs/policy_v4/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v4) · [Eval Heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v4-vs-heuristics) · [Probe v4](https://www.kaggle.com/code/minhviettran/probe-policy-v4-temperature) |
| **policy-v5** | Đã xong (`REVERT`) | Từ nền `policy-v4`, giữ thân `13×13` & `13` logit đi, chỉ thay `8` cột đánh bằng `atk_base(1) + Target-Shared 3×3 Scorer` | **`100.0%`** *(K/D 2.23)* / **`100.0%`** *(K/D 1.93)* / **`100.0%`** *(K/D 2.46)* | [Code](notebooks/policy/A_policy_based_v5.ipynb) · [Diff v4→v5](diffs/policy_v4_to_v5.diff.md) · [Report](reports/policy/v4_to_v5.md) · [Log](runs/policy_v5/run.log) · [Curves](runs/policy_v5/mappo_v5_training_curves.png) · [10 GIFs](runs/policy_v5/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v5) · [Eval Heuristics](https://www.kaggle.com/code/minhviettran/eval-policy-v5-vs-heuristics) |

### Value-Based (`VDN → QMIX`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **value-v1** | Đã xong | Khung VDN CNN cơ bản, train với `random`, `n_step=1`, `dead=-1.0` | `0.0%` / `0.0%` / `0.0%` | [Code](notebooks/value/A_value_based_v1.ipynb) · [Diff gốc→v1](diffs/value_baseline_to_v1.diff.md) · [Report](reports/value/baseline_to_v1.md) · [Log](runs/value_v1/run.log) · [Curves](runs/value_v1/vdn_v1_training_curves.png) · [6 GIFs](runs/value_v1/) · `a-value-based-ver1` *(dán link)* |
| **value-v2** | Đã xong (`KEEP`) | Chỉ thêm loss phụ trợ cá nhân `aux_iql_coef=0.2` *(giữ nguyên mạng, VDN, thưởng & Random v1)* | `0.0%` *(kill 18.7%)* / `0.0%` *(kill 3.8%)* / `0.0%` *(kill 20.4%)* | [Code](notebooks/value/A_value_based_v2.ipynb) · [Diff v1→v2](diffs/value_v1_to_v2.diff.md) · [Report](reports/value/v1_to_v2.md) · [Log](runs/value_v2/run.log) · [Curves](runs/value_v2/vdn_v2_training_curves.png) · [6 GIFs](runs/value_v2/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v2) |
| **value-v3** | Đã xong (`KEEP`) | Chỉ đổi đối thủ sang Self-Play PFSP-Lite *(giữ nguyên mạng, VDN+Aux-IQL & thưởng v2)* | `0.0%` *(kill 32.2%)* / **`86.0%`** *(K/D 1.44)* / **`40.0%`** *(K/D 0.74)* | [Code](notebooks/value/A_value_based_v3.ipynb) · [Diff v2→v3](diffs/value_v2_to_v3.diff.md) · [Report](reports/value/v2_to_v3.md) · [Log](runs/value_v3/run.log) · [Curves](runs/value_v3/vdn_v3_training_curves.png) · [6 GIFs](runs/value_v3/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v3) |
| **value-v4** | Đã xong (`KEEP`) | Chỉ nâng bộ trộn `VDN → QMIX` đối xứng hoán vị đọc trạng thái toàn cục `(9,9,7)` *(giữ `AgentQ`, `aux_iql=0.2`, Self-Play & thưởng v3)* | **`100.0%`** *(K/D 2.06)* / `46.0%` *(K/D 0.99)* / **`88.0%`** *(K/D 1.79)* | [Code](notebooks/value/A_value_based_v4.ipynb) · [Diff v3→v4](diffs/value_v3_to_v4.diff.md) · [Report](reports/value/v3_to_v4.md) · [Log](runs/value_v4/run.log) · [Curves](runs/value_v4/qmix_v4_training_curves.png) · [6 GIFs](runs/value_v4/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v4) |
| **value-v5** | Đã xong (`REVERT`) | Chỉ mở chân trời TD `n_step = 1 → 3` *(giữ nguyên 100% `AgentQ`, `QMIXMixer`, `aux_iql=0.2`, Self-Play & thưởng v4)* | `5.0%` *(K/D 0.65)* / `46.0%` *(2% hòa, kill 87.1%)* / `16.0%` *(K/D 0.71)* | [Code](notebooks/value/A_value_based_v5.ipynb) · [Diff v4→v5](diffs/value_v4_to_v5.diff.md) · [Report](reports/value/v4_to_v5.md) · [Log](runs/value_v5/run.log) · [Curves](runs/value_v5/qmix_v5_training_curves.png) · [6 GIFs](runs/value_v5/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v5) |
| **value-v6** | Đang chạy | Từ nền `value-v4`, cân bằng đạo hàm `QMIX`: `inv_n` trên `hyper_v/b1` + `SmoothL1(beta=1/N)` + hạ tuyến tính `aux_iql: 0.20 → 0.03` | *(đang chạy ~55p)* | [Code](notebooks/value/A_value_based_v6.ipynb) · [Diff v4→v6](diffs/value_v4_to_v6.diff.md) · [Report](reports/value/v5_to_v6.md) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v6) |

*(Ghi chú: tất cả các bản đã chạy (`policy-v1..v5`, `value-v1..v5`) đều thắng `random` 100% ở cả 3 bài `E→E`, `H→H`, `E→H`; số chi tiết hơn xem trong `results_A.json` của từng thư mục trong `runs/`.)*

### Heuristic Benchmark (`Eval-Only` — Đối thủ kiểm định ngoài phân phối)

| Bản | Trạng thái | Cơ chế / Thay đổi | Kết quả kiểm chứng | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **heuristic-v1** | Đã xong | Dịch ngược bit-exact `heuristic_policy.pt` (`0` dòng diff IR, `Bin(a,0.5)+Bin(b,0.25)`, phân bổ focus-fire `5×5`) | Khớp `100.0%` argmax (`4,096` obs) · thắng `base_policy` `100%` (`E: K/D 1.78` / `H: K/D 1.71`, `33–0` GIF) | [Script Py](scripts/export_heuristic.py) · [Code](notebooks/heuristic/heuristic_policy_reconstructed.ipynb) · [Report](reports/heuristic/v1_to_v2.md) · [Log](runs/heuristic_v1/heuristic-policy-reconstructed.log) · [JSON](runs/heuristic_v1/heuristic_reconstruction_results.json) · [3 GIFs](runs/heuristic_v1/) · [Kaggle CPU](https://www.kaggle.com/code/minhviettran/heuristic-policy-reconstructed) |
| **heuristic-v2** | Đã xong (`KEEP`) | Chỉ sửa 1 dòng bảng `risk` sang chân trời tiếp xúc 2 lượt `Bin(2a + b, 0.5)` | Thắng `v1` 2 chiều: **`60.0%`** (`Easy`, $S_B 0.605$) & **`69.0%`** (`Hard`, $S_B 0.671$) · thắng `base_policy` `100% / 100%` | [Script Py](scripts/export_heuristic.py) · [Code](notebooks/heuristic/heuristic_policy_v2_duel.ipynb) · [Diff v1→v2](diffs/heuristic_v1_to_v2.diff.md) · [Report](reports/heuristic/v1_to_v2.md) · [Log](runs/heuristic_v2/heuristic-policy-v2-duel.log) · [JSON](runs/heuristic_v2/heuristic_v2_duel_results.json) · [4 GIFs](runs/heuristic_v2/) · [Kaggle CPU](https://www.kaggle.com/code/minhviettran/heuristic-policy-v2-duel) |

## Lệnh cập nhật khi có bản mới

```bash
# 1. Tạo bản diff code sạch trước khi đẩy notebook lên Kaggle
python scripts/make_nb_diff.py notebooks/policy/A_policy_based_v2.ipynb notebooks/policy/A_policy_based_v3.ipynb diffs/policy_v2_to_v3.diff.md --title "Policy-Based (MAPPO): v2 -> v3"

# 2. Đẩy code, diff, report và log nhẹ lên GitHub
git add .
git commit -m "policy-v3: mo ta ngan 1 thu da sua"
git push
```

## Tài liệu khác

- [PLAN.md](PLAN.md) — kế hoạch tổng 7 ngày và phân vai cho 3 thành viên.
- [WORKFLOW.md](WORKFLOW.md) — quy trình 5 bước làm từ `v3` trở đi.
- [reports/TEMPLATE.md](reports/TEMPLATE.md) — mẫu báo cáo ngắn gửi thầy sau mỗi bản.
