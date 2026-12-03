# MAgent Battle-Zones

Repo này để cả team xem nhanh code hiện tại, phần sửa giữa các bản, lý do sửa gửi thầy và kết quả các lần chạy trên Kaggle.

## Hiện tại đang ở đâu & cần làm gì?

- **Nhánh Policy-Based (MAPPO):** đang dừng ở **`policy-v2`** — thắng `base_policy` **88.0%** ở `H→H` (`K/D 1.30`), nhưng `E→E` đang **0.0%** và `E→H` **2.0%**. Việc tiếp theo cho **`v3`**: phân tích xem vì sao bản đồ `easy` lại yếu thế, rồi sửa đúng 1 thứ tập trung vào điểm đó.
- **Nhánh Value-Based (VDN → QMIX):** đang dừng ở **`value-v2`** — thắng `base_policy` **94.0%** ở `H→H` (`K/D 2.67`), `E→E` **70.0%**, `E→H` **50.0%**. Việc tiếp theo cho **`v3`**: tìm nguyên nhân kéo `easy` và `easy → hard` xuống rồi sửa đúng 1 thứ.
- **Đang chạy trên Kaggle:** hiện chưa có bản `v3` nào đang chạy. Khi bấm chạy bản tiếp theo nhớ đặt tên đúng là `a-policy-based-v3` hoặc `a-value-based-v3` rồi dán link vào bảng bên dưới.

## Vào repo này thì dùng sao?

- **Xem code hiện tại:** bấm chữ `Code` ở bảng dưới (file nằm trong `notebooks/policy/` và `notebooks/value/`).
- **Xem bản mới sửa gì so với bản cũ:** bấm chữ `Diff` để đọc gọn trong lúc chờ Kaggle chạy 60 phút.
- **Xem lý do sửa và bài học gửi thầy:** chia làm 2 thư mục `reports/policy/` và `reports/value/` (đã có [Baseline → MAPPO v1](reports/policy/baseline_to_v1.md); từ `v3` trở đi bản nào cũng viết phần phân tích lỗi trước khi chạy rồi mới so sánh kết quả).
- **Quy tắc chung khi chạy bản mới:** trước khi bấm `Save & Run All`, đặt đúng tên notebook `a-policy-based-v{k}` hoặc `a-value-based-v{k}` (đừng để tên mặc định kiểu `notebookff4c6cad9b`); không đẩy `.pt`, `.zip`, `.gif` lên GitHub (cứ giữ ở Kaggle Output rồi gắn link); và từ `v3` trở đi **mỗi bản chỉ sửa đúng 1 thứ** (chi tiết xem [WORKFLOW.md](WORKFLOW.md)).

## Bảng theo dõi các bản

### Policy-Based (`MAPPO`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **policy-v1** | Đã xong | Khung MAPPO CNN cơ bản, train với `random`, `dead=-1.0` | `0.0%` / `14.0%` / `0.0%` | [Code](notebooks/policy/A_policy_based_v1.ipynb) · [Diff gốc→v1](diffs/policy_baseline_to_v1.diff.md) · [Report](reports/policy/baseline_to_v1.md) · [Log](runs/policy_v1/run.log) · [Curves](runs/policy_v1/mappo_v1_training_curves.png) · `a-policy-based-ver1-1` *(dán link)* |
| **policy-v2** | Đã xong | Gộp `ResConv` + khóa nút trượt + reward (`dead=-3.5, atk=+0.3, step=-0.001`) + Self-Play PFSP | `0.0%` / **`88.0%`** *(K/D 1.30)* / `2.0%` | [Code](notebooks/policy/A_policy_based_v2.ipynb) · [Diff v1→v2](diffs/policy_v1_to_v2.diff.md) · [Log](runs/policy_v2/run.log) · [Curves](runs/policy_v2/mappo_v2_training_curves.png) · `a-policy-based-ver2` *(dán link)* |
| **policy-v3** | Sắp làm | *(Chỉ sửa 1 thứ sau khi phân tích xong `policy-v2`)* | *(chưa chạy)* | `a-policy-based-v3` |

### Value-Based (`VDN → QMIX`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **value-v1** | Đã xong | Khung VDN CNN cơ bản, train với `random`, `n_step=1`, `dead=-1.0` | `0.0%` / `0.0%` / `0.0%` | [Code](notebooks/value/A_value_based_v1.ipynb) · [Log](runs/value_v1/run.log) · [Curves](runs/value_v1/vdn_v1_training_curves.png) · `a-value-based-ver1` *(dán link)* |
| **value-v2** | Đã xong | Gộp `QMIX` + `ResConv` + khóa nút trượt + `n_step=3` + reward (`dead=-3.5, atk=+0.3, step=-0.001`) + Self-Play PFSP | `70.0%` / **`94.0%`** *(K/D 2.67)* / `50.0%` | [Code](notebooks/value/A_value_based_v2.ipynb) · [Diff v1→v2](diffs/value_v1_to_v2.diff.md) · [Log](runs/value_v2/run.log) · [Curves](runs/value_v2/qmix_v2_training_curves.png) · `notebookff4c6cad9b` *(đổi tên & dán link)* |
| **value-v3** | Sắp làm | *(Chỉ sửa 1 thứ sau khi phân tích xong `value-v2`)* | *(chưa chạy)* | `a-value-based-v3` |

*(Ghi chú: cả 4 bản trên đều đã thắng `random` 100% ở cả 3 bài `E→E`, `H→H`, `E→H`; số chi tiết hơn xem trong `results_A.json` của từng thư mục trong `runs/`.)*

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
