# MAgent Battle-Zones — Bảng Điều Khiển Team (SOTA MARL)

> **1 Link duy nhất cho cả team 3 thành viên:** Mở repo này là thấy ngay **(1) Code từng ver**, **(2) Diff ver mới vs ver cũ**, **(3) Lý thuyết & Bài học cho thầy**, **(4) Hướng sửa tiếp theo**, **(5) Notebook Kaggle nào đang chạy**, và **(6) Kết quả thực tế**.

- **Luật làm việc giữa các ver:** [WORKFLOW.md](WORKFLOW.md) — **1 Version = 1 Bệnh Gốc ($P^*$) = 1 Đòn Bẩy Duy Nhất**
- **Kế hoạch tổng 7 ngày:** [PLAN.md](PLAN.md)
- **Mẫu báo cáo gửi thầy:** [reports/TEMPLATE.md](reports/TEMPLATE.md)
- **Agent Skill tự động bám workflow:** [.agents/skills/marl-single-delta-iteration/SKILL.md](.agents/skills/marl-single-delta-iteration/SKILL.md)

---

## Trạng thái hiện tại & Hướng sửa tiếp theo

- **Ver nền hiện tại:**
  - Nhánh Policy-Based: **`policy-v2`** (`mappo_v2`) — `H→H vs Base: 88.0%`, nhưng `E→E: 0.0%` và `E→H: 2.0%`.
  - Nhánh Value-Based: **`value-v2`** (`qmix_v2`) — `H→H vs Base: 94.0%` (`K/D 2.67`), `E→E: 70.0%`, `E→H: 50.0%`.
- **Ghi chú chuyển giao quy trình:** Giai đoạn `v1 → v2` trước đây gộp nhiều nâng cấp vào cùng 1 bản (`ResConv` + `Action Masking` + reward + `PFSP Self-Play` + `QMIX/n_step=3`). **Từ `v3` trở đi**, team khóa chặt [WORKFLOW.md](WORKFLOW.md): mỗi version chỉ giải đúng **1 bệnh gốc ($P^*$)** bằng **1 đòn bẩy duy nhất**.
- **Đang chạy trên Kaggle:**
  - Policy-Based (`v3`): `[Chưa chạy — Acc#2 | a-policy-based-v3]` *(điền link Kaggle khi bấm Commit)*
  - Value-Based (`v3`): `[Chưa chạy — Acc#3 | a-value-based-v3]` *(điền link Kaggle khi bấm Commit)*
- **Hướng sửa tiếp theo:**
  - Chạy **Bước 1–3 của `WORKFLOW.md`** trên dữ liệu `policy-v2` và `value-v2` để chốt 1 đòn bẩy tối giản cho `v3`, xuất đồng bộ `reports/<branch>_v2_to_v3.md`, `notebooks/..._v3.ipynb`, và `diffs/<branch>_v2_to_v3.diff.md`.

---

## Nhánh Policy-Based (`MAPPO`)

| Ver | Trạng thái | Thay đổi cốt lõi | Kaggle Notebook (Slug & Link) | vs Random (`E→E` / `H→H` / `E→H`) | vs Base (`E→E` / `H→H` / `E→H`) | Xem nhanh |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **policy-v1** | `Baseline` | `MAPPO` CNN cơ bản, train vs `random`, `dead=-1.0` | `a-policy-based-ver1-1` *([Gắn link Kaggle](#))* | `100%` / `100%` / `100%` | `0.0%` *(K/D 0.34)* / `14.0%` *(K/D 0.78)* / `0.0%` *(K/D 0.34)* | [Code](notebooks/policy/A_policy_based_v1.ipynb) · [Log](runs/policy_v1/run.log) · [JSON](runs/policy_v1/results_A.json) · [Curves](runs/policy_v1/mappo_v1_training_curves.png) |
| **policy-v2** | `Done (Nền v3)` | Gộp `ResConv` + `Action Masking` + reward (`dead=-3.5, atk=+0.3, step=-0.001`) + `PFSP Self-Play` | `a-policy-based-ver2` *([Gắn link Kaggle](#))* | `100%` / `100%` / `100%` *(len 500)* | `0.0%` *(K/D 0.75, len 500)* / **`88.0%`** *(K/D 1.30, len 430)* / `2.0%` *(K/D 0.76, len 500)* | [Code](notebooks/policy/A_policy_based_v2.ipynb) · [Diff v1→v2](diffs/policy_v1_to_v2.diff.md) · [Log](runs/policy_v2/run.log) · [JSON](runs/policy_v2/results_A.json) · [Curves](runs/policy_v2/mappo_v2_training_curves.png) |
| **policy-v3** | `Next` | *(Chờ phân tích DFS từ `policy-v2` — chỉ 1 đòn bẩy)* | `a-policy-based-v3` *([Acc#2](#))* | *(chờ)* | *(chờ)* | *(sẽ tạo theo `WORKFLOW.md`)* |

---

## Nhánh Value-Based (`VDN → QMIX`)

| Ver | Trạng thái | Thay đổi cốt lõi | Kaggle Notebook (Slug & Link) | vs Random (`E→E` / `H→H` / `E→H`) | vs Base (`E→E` / `H→H` / `E→H`) | Xem nhanh |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **value-v1** | `Baseline` | `VDN` CNN cơ bản, train vs `random`, `n_step=1`, `dead=-1.0` | `a-value-based-ver1` *([Gắn link Kaggle](#))* | `100%` / `100%` / `100%` | `0.0%` *(K/D 0.00)* / `0.0%` *(K/D 0.01)* / `0.0%` *(K/D 0.01)* | [Code](notebooks/value/A_value_based_v1.ipynb) · [Log](runs/value_v1/run.log) · [JSON](runs/value_v1/results_A.json) · [Curves](runs/value_v1/vdn_v1_training_curves.png) |
| **value-v2** | `Done (Nền v3)` | Gộp `QMIX` + `ResConv` + `Action Masking` + `n_step=3` + reward (`dead=-3.5, atk=+0.3, step=-0.001`) + `PFSP Self-Play` | `notebookff4c6cad9b` *([Đổi tên & gắn link Kaggle](#))* | `100%` / `100%` / `100%` *(len 86–191)* | `70.0%` *(K/D 1.03, len 500)* / **`94.0%`** *(K/D 2.67, len 315)* / `50.0%` *(K/D 1.03, len 401)* | [Code](notebooks/value/A_value_based_v2.ipynb) · [Diff v1→v2](diffs/value_v1_to_v2.diff.md) · [Log](runs/value_v2/run.log) · [JSON](runs/value_v2/results_A.json) · [Curves](runs/value_v2/qmix_v2_training_curves.png) |
| **value-v3** | `Next` | *(Chờ phân tích DFS từ `value-v2` — chỉ 1 đòn bẩy)* | `a-value-based-v3` *([Acc#3](#))* | *(chờ)* | *(chờ)* | *(sẽ tạo theo `WORKFLOW.md`)* |

---

## Cấu trúc thư mục Repo *(Chỉ chứa file nhẹ; `.pt` / `.zip` / `.gif` lưu ở Kaggle Output)*

```text
.
├── README.md                              # Bảng điều khiển trung tâm (đọc đầu tiên)
├── WORKFLOW.md                            # Quy trình 5 bước "1 Ver = 1 Bệnh = 1 Đòn Bẩy"
├── PLAN.md                                # Cẩm nang & kế hoạch tác chiến 7 ngày
├── .gitignore                             # Chặn file nặng (*.pt, *.zip, *.gif) & file thô ở root
├── .agents/skills/marl-single-delta-iteration/
│   └── SKILL.md                           # Skill để AI tự động tuân thủ đúng WORKFLOW.md
├── scripts/
│   └── make_nb_diff.py                    # Tạo file diff code sạch giữa 2 bản .ipynb
├── notebooks/
│   ├── policy/                            # A_policy_based_v1.ipynb, v2.ipynb, ...
│   └── value/                             # A_value_based_v1.ipynb, v2.ipynb, ...
├── diffs/                                 # Diff sạch đọc trong 60 phút chờ Kaggle
├── reports/
│   └── TEMPLATE.md                        # Mẫu báo cáo Lesson Learned gửi thầy & ghép IEEE
└── runs/                                  # Log nhẹ, results_A.json, history.jsonl, curves.png
```

---

## Thao tác nhanh cho team

1. **Sinh bản diff sạch trước khi đẩy lên Kaggle:**
   ```bash
   python scripts/make_nb_diff.py notebooks/policy/A_policy_based_v2.ipynb notebooks/policy/A_policy_based_v3.ipynb diffs/policy_v2_to_v3.diff.md --title "Policy-Based (MAPPO): v2 -> v3"
   ```
2. **Đặt tên notebook trên Kaggle trước khi bấm `Save & Run All (Commit)`:**
   - Bắt buộc đặt đúng slug `a-policy-based-v{k}` hoặc `a-value-based-v{k}` (không dùng tên mặc định `notebook...`).
3. **Đẩy repo lên GitHub Private lần đầu để chia sẻ cho cả team:**
   ```bash
   git remote add origin <URL_REPO_GITHUB_PRIVATE>
   git push -u origin main
   ```
   *(Các lần sau chỉ cần `git add . && git commit -m "<branch>-v{k}: <mo-ta-1-don-bay>" && git push`.)*
