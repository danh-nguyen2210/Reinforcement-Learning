# MAgent Battle-Zones

Repo này để cả team xem nhanh code hiện tại, phần sửa giữa các bản, lý do sửa gửi thầy và kết quả các lần chạy trên Kaggle.

## Hiện tại đang ở đâu & cần làm gì?

- **Nhánh Policy-Based (MAPPO):** đã xong **`policy-v2`** (`KEEP`, chỉ thêm đúng 1 thứ Self-Play PFSP-Lite trên nền `v1`) — thắng `base_policy` **`100.0%` / `100.0%` / `94.0%`** (`K/D 2.98 / 1.92 / 2.60`, xem [Report Phần A & B](reports/policy/v1_to_v2.md) và [6 GIFs](runs/policy_v2/)). Tiếp theo: xem GIF + đấu thử với model bên ngoài trước khi chốt hướng cho `v3`.
- **Nhánh Value-Based (VDN → QMIX):** đã xong **`value-v1`** ([Report](reports/value/baseline_to_v1.md)), đã xóa bản `qmix_v2` gộp cũ và đẩy **`value-v2` sạch từ nền `v1`** (chỉ thêm đúng 1 thứ khớp report `v1`: loss phụ trợ cá nhân `aux_iql_coef=0.2`; giữ nguyên mạng, VDN, thưởng & `Random` `v1`) lên Kaggle chạy tự động trên GPU T4. Việc tiếp theo: đợi ~55 phút chạy xong rồi kéo kết quả về điền Phần B cho [reports/value/v1_to_v2.md](reports/value/v1_to_v2.md).
- **Đang chạy trên Kaggle:** `value-v2` ([minhviettran/a-value-based-v2](https://www.kaggle.com/code/minhviettran/a-value-based-v2) · [Diff](diffs/value_v1_to_v2.diff.md) · [Report Phần A](reports/value/v1_to_v2.md)) đang chạy GPU T4. (`policy-v2` đã chạy xong!)

## Vào repo này thì dùng sao?

- **Xem code hiện tại:** bấm chữ `Code` ở bảng dưới (file nằm trong `notebooks/policy/` và `notebooks/value/`).
- **Xem bản mới sửa gì so với bản cũ:** bấm chữ `Diff` để đọc gọn trong lúc chờ Kaggle chạy 60 phút.
- **Xem lý do sửa và bài học gửi thầy:** chia làm 2 thư mục `reports/policy/` và `reports/value/` (đã có [Baseline → MAPPO v1](reports/policy/baseline_to_v1.md), Phần A của [MAPPO v1 → v2](reports/policy/v1_to_v2.md), [Baseline → VDN v1](reports/value/baseline_to_v1.md) và Phần A của [VDN v1 → v2](reports/value/v1_to_v2.md); từ nay bản nào cũng viết phần phân tích lỗi trước khi chạy rồi mới so sánh kết quả).
- **Quy tắc chung khi chạy bản mới:** trước khi bấm `Save & Run All`, đặt đúng tên notebook `a-policy-based-v{k}` hoặc `a-value-based-v{k}` (đừng để tên mặc định kiểu `notebookff4c6cad9b`); không đẩy `.pt` hay `.zip` lên GitHub (cứ giữ ở Kaggle Output rồi gắn link; chỉ đẩy các GIF replay nhẹ trong `runs/` để cả team xem); và **mỗi bản chỉ sửa đúng 1 thứ** (chi tiết xem [WORKFLOW.md](WORKFLOW.md)).

## Bảng theo dõi các bản

### Policy-Based (`MAPPO`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **policy-v1** | Đã xong | Khung MAPPO CNN cơ bản, train với `random`, `dead=-1.0` | `0.0%` / `14.0%` / `0.0%` | [Code](notebooks/policy/A_policy_based_v1.ipynb) · [Diff gốc→v1](diffs/policy_baseline_to_v1.diff.md) · [Report](reports/policy/baseline_to_v1.md) · [Log](runs/policy_v1/run.log) · [Curves](runs/policy_v1/mappo_v1_training_curves.png) · [6 GIFs](runs/policy_v1/) · `a-policy-based-ver1-1` *(dán link)* |
| **policy-v2** | Đã xong (`KEEP`) | Chỉ đổi đối thủ sang Self-Play PFSP-Lite *(giữ nguyên mạng & thưởng v1)* | **`100.0%`** *(K/D 2.98)* / **`100.0%`** *(K/D 1.92)* / **`94.0%`** *(K/D 2.60)* | [Code](notebooks/policy/A_policy_based_v2.ipynb) · [Diff v1→v2](diffs/policy_v1_to_v2.diff.md) · [Report](reports/policy/v1_to_v2.md) · [Log](runs/policy_v2/run.log) · [Curves](runs/policy_v2/mappo_v2_training_curves.png) · [6 GIFs](runs/policy_v2/) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-policy-based-v2) |
| **policy-v3** | Sắp làm | *(Chỉ sửa 1 thứ sau khi có kết quả `policy-v2`)* | *(chưa chạy)* | `a-policy-based-v3` |

### Value-Based (`VDN → QMIX`)

| Bản | Trạng thái | Sửa gì | Kết quả vs Base (`E→E` / `H→H` / `E→H`) | Xem & Kaggle |
| :--- | :---: | :--- | :--- | :--- |
| **value-v1** | Đã xong | Khung VDN CNN cơ bản, train với `random`, `n_step=1`, `dead=-1.0` | `0.0%` / `0.0%` / `0.0%` | [Code](notebooks/value/A_value_based_v1.ipynb) · [Diff gốc→v1](diffs/value_baseline_to_v1.diff.md) · [Report](reports/value/baseline_to_v1.md) · [Log](runs/value_v1/run.log) · [Curves](runs/value_v1/vdn_v1_training_curves.png) · [6 GIFs](runs/value_v1/) · `a-value-based-ver1` *(dán link)* |
| **value-v2** | Đang chạy Kaggle | Chỉ thêm loss phụ trợ cá nhân `aux_iql_coef=0.2` *(giữ nguyên mạng, VDN, thưởng & Random v1)* | *(đang chạy...)* | [Code](notebooks/value/A_value_based_v2.ipynb) · [Diff v1→v2](diffs/value_v1_to_v2.diff.md) · [Report Phần A](reports/value/v1_to_v2.md) · [Kaggle T4](https://www.kaggle.com/code/minhviettran/a-value-based-v2) |
| **value-v3** | Sắp làm | *(Chỉ sửa 1 thứ sau khi có kết quả `value-v2`)* | *(chưa chạy)* | `a-value-based-v3` |

*(Ghi chú: các bản đã chạy (`policy-v1`, `policy-v2`, `value-v1`) đều thắng `random` 100% ở cả 3 bài `E→E`, `H→H`, `E→H`; số chi tiết hơn xem trong `results_A.json` của từng thư mục trong `runs/`.)*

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
