# MAgent Battle-Zones

Repo này để cả team xem nhanh code hiện tại, phần sửa giữa các bản, lý do sửa gửi thầy và kết quả các lần chạy trên Kaggle.

## Hiện tại đang ở đâu & cần làm gì?

- **Nhánh Policy-Based (MAPPO):** đã xong **`policy-v3` (`REVERT`)** ([reports/policy/v2_to_v3.md](reports/policy/v2_to_v3.md)), giữ **`policy-v2` (`KEEP`)** (`100.0% / 100.0% / 94.0%` vs `base_policy`, `dead_penalty=-1.0`) làm nền và vừa đẩy **`policy-v4`** (chỉ tích hợp `Invalid-Action Masking` trực tiếp trong `MAPPOActor` để triệt tiêu `8.6%–22.0%` đòn đánh trượt & giữ khối hành quân) lên Kaggle GPU T4 — đợi chạy xong để điền Phần B cho [reports/policy/v3_to_v4.md](reports/policy/v3_to_v4.md).
- **Nhánh Value-Based (VDN → QMIX):** đã xong **`value-v3` (`KEEP`)** — thắng `base_policy` **`86.0%`** ở `H→H` (`K/D 1.44`, $S_B = 0.817`) và **`40.0%`** ở `E→H` (`E→E` `0.0%`, kill `32.2%`), xóa sạch cảnh hậu tuyến `Hard` đứng im (`H→H` vs `Random` chỉ `68.4` lượt). Đã đẩy **`value-v4` (`QMIX`)** (chỉ nâng bộ trộn `VDN → QMIX` đối xứng hoán vị đọc trạng thái toàn cục thu gọn `(9, 9, 7)` `uint8`; giữ nguyên `AgentQ`, `aux_iql_coef=0.2`, Self-Play & thưởng `v3`) lên Kaggle GPU T4 — đợi chạy xong để điền Phần B cho [reports/value/v3_to_v4.md](reports/value/v3_to_v4.md).
- **Đang chạy/chờ trên Kaggle:** `policy-v4` ([minhviettran/a-policy-based-v4](https://www.kaggle.com/code/minhviettran/a-policy-based-v4) · [Diff v2→v4](diffs/policy_v2_to_v4.diff.md) · [Report Phần A](reports/policy/v3_to_v4.md)) và `value-v4` ([minhviettran/a-value-based-v4](https://www.kaggle.com/code/minhviettran/a-value-based-v4) · [Diff v3→v4](diffs/value_v3_to_v4.diff.md) · [Report Phần A](reports/value/v3_to_v4.md)).

## Vào repo này thì dùng sao?

- **Xem code hiện tại:** bấm chữ `Code` ở bảng dưới (file nằm trong `notebooks/policy/` và `notebooks/value/`).
- **Xem bản mới sửa gì so với bản cũ:** bấm chữ `Diff` để đọc gọn trong lúc chờ Kaggle chạy 60 phút.
- **Xem lý do sửa và bài học gửi thầy:** chia làm 2 thư mục `reports/policy/` và `reports/value/` (đã có [Baseline → MAPPO v1](reports/policy/baseline_to_v1.md), [MAPPO v1 → v2](reports/policy/v1_to_v2.md), [MAPPO v2 → v3](reports/policy/v2_to_v3.md), Phần A của [MAPPO v3 → v4](reports/policy/v3_to_v4.md), [Baseline → VDN v1](reports/value/baseline_to_v1.md), [VDN v1 → v2](reports/value/v1_to_v2.md), [VDN v2 → v3](reports/value/v2_to_v3.md) và Phần A của [VDN v3 → QMIX v4](reports/value/v3_to_v4.md); từ nay bản nào cũng viết phần phân tích lỗi trước khi chạy rồi mới so sánh kết quả).
- **Quy tắc chung khi chạy bản mới:** trước khi bấm `Save & Run All`, đặt đúng tên notebook `a-policy-based-v{k}` hoặc `a-value-based-v{k}` (đừng để tên mặc định kiểu `notebookff4c6cad9b`); không đẩy `.pt` hay `.zip` lên GitHub (cứ giữ ở Kaggle Output rồi gắn link; chỉ đẩy các GIF replay nhẹ trong `runs/` để cả team xem); và **mỗi bản chỉ sửa đúng 1 thứ** (chi tiết xem [WORKFLOW.md](WORKFLOW.md)).

## Bảng theo dõi các bản

### Policy-Based (`MAPPO`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **policy-v1** | Đã xong | Khung MAPPO CNN cơ bản, train với `random`, `dead=-1.0` | `0.0%` / `14.0%` / `0.0%` | [Code](notebooks/policy/A_policy_based_v1.ipynb) · [Diff gốc→v1](diffs/policy_baseline_to_v1.diff.md) · [Report](reports/policy/baseline_to_v1.md) · [Log](runs/policy_v1/run.log) · [Curves](runs/policy_v1/mappo_v1_training_curves.png) · [6 GIFs](runs/policy_v1/) · `a-policy-based-ver1-1` *(dán link)* |
| **policy-v2** | Đã xong (`KEEP`) | Chỉ đổi đối thủ sang Self-Play PFSP-Lite *(giữ nguyên mạng & thưởng v1)* | **`100.0%`** *(K/D 2.98)* / **`100.0%`** *(K/D 1.92)* / **`94.0%`** *(K/D 2.60)* | [Code](notebooks/policy/A_policy_based_v2.ipynb) · [Diff v1→v2](diffs/policy_v1_to_v2.diff.md) · [Report](reports/policy/v1_to_v2.md) · [Log](runs/policy_v2/run.log) · [Curves](runs/policy_v2/mappo_v2_training_curves.png) · [6 GIFs](runs/policy_v2/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v2) |
| **policy-v3** | Đã xong (`REVERT`) | Chỉ đổi `dead_penalty=-1.0 → -4.0` *(giữ nguyên mạng & Self-Play v2)* | `0.0%` *(K/D 0.73)* / `34.0%` *(K/D 0.89)* / `4.0%` *(K/D 0.76)* | [Code](notebooks/policy/A_policy_based_v3.ipynb) · [Diff v2→v3](diffs/policy_v2_to_v3.diff.md) · [Report](reports/policy/v2_to_v3.md) · [Log](runs/policy_v3/run.log) · [Curves](runs/policy_v3/mappo_v3_training_curves.png) · [6 GIFs](runs/policy_v3/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v3) · [Eval Heuristic](https://www.kaggle.com/code/minhviettran/eval-policy-v3-vs-heuristic) |
| **policy-v4** | Đang chạy Kaggle | Từ nền `policy-v2`, chỉ thêm `Invalid-Action Masking` trong `MAPPOActor` *(giữ `dead=-1.0` & Self-Play v2)* | *(đang chạy...)* | [Code](notebooks/policy/A_policy_based_v4.ipynb) · [Diff v2→v4](diffs/policy_v2_to_v4.diff.md) · [Report Phần A](reports/policy/v3_to_v4.md) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v4) |

### Value-Based (`VDN → QMIX`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **value-v1** | Đã xong | Khung VDN CNN cơ bản, train với `random`, `n_step=1`, `dead=-1.0` | `0.0%` / `0.0%` / `0.0%` | [Code](notebooks/value/A_value_based_v1.ipynb) · [Diff gốc→v1](diffs/value_baseline_to_v1.diff.md) · [Report](reports/value/baseline_to_v1.md) · [Log](runs/value_v1/run.log) · [Curves](runs/value_v1/vdn_v1_training_curves.png) · [6 GIFs](runs/value_v1/) · `a-value-based-ver1` *(dán link)* |
| **value-v2** | Đã xong (`KEEP`) | Chỉ thêm loss phụ trợ cá nhân `aux_iql_coef=0.2` *(giữ nguyên mạng, VDN, thưởng & Random v1)* | `0.0%` *(kill 18.7%)* / `0.0%` *(kill 3.8%)* / `0.0%` *(kill 20.4%)* | [Code](notebooks/value/A_value_based_v2.ipynb) · [Diff v1→v2](diffs/value_v1_to_v2.diff.md) · [Report](reports/value/v1_to_v2.md) · [Log](runs/value_v2/run.log) · [Curves](runs/value_v2/vdn_v2_training_curves.png) · [6 GIFs](runs/value_v2/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v2) |
| **value-v3** | Đã xong (`KEEP`) | Chỉ đổi đối thủ sang Self-Play PFSP-Lite *(giữ nguyên mạng, VDN+Aux-IQL & thưởng v2)* | `0.0%` *(kill 32.2%)* / **`86.0%`** *(K/D 1.44)* / **`40.0%`** *(K/D 0.74)* | [Code](notebooks/value/A_value_based_v3.ipynb) · [Diff v2→v3](diffs/value_v2_to_v3.diff.md) · [Report](reports/value/v2_to_v3.md) · [Log](runs/value_v3/run.log) · [Curves](runs/value_v3/vdn_v3_training_curves.png) · [6 GIFs](runs/value_v3/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v3) |
| **value-v4** | Đang chạy Kaggle | Chỉ nâng bộ trộn `VDN → QMIX` đối xứng hoán vị đọc trạng thái toàn cục `(9,9,7)` *(giữ `AgentQ`, `aux_iql=0.2`, Self-Play & thưởng v3)* | *(đang chạy...)* | [Code](notebooks/value/A_value_based_v4.ipynb) · [Diff v3→v4](diffs/value_v3_to_v4.diff.md) · [Report Phần A](reports/value/v3_to_v4.md) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v4) |
| **value-v5** | Sắp làm | *(Chỉ sửa 1 thứ sau khi có kết quả `value-v4`)* | *(chưa chạy)* | `a-value-based-v5` |

*(Ghi chú: tất cả các bản đã chạy (`policy-v1..v3`, `value-v1..v3`) đều thắng `random` 100% ở cả 3 bài `E→E`, `H→H`, `E→H`; số chi tiết hơn xem trong `results_A.json` của từng thư mục trong `runs/`.)*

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
