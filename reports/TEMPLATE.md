# Báo cáo Lesson Learned: `<Branch> v{k} → v{k+1}`

> **Quy tắc trình tự bắt buộc:** Điền xong **PHẦN A** trước khi bấm chạy `v{k+1}` trên Kaggle; sau khi có kết quả `v{k+1}` mới điền tiếp **PHẦN B**.

---

# PHẦN A — TRƯỚC KHI CHẠY `v{k+1}`: Phân tích lỗi `v{k}` & Kế hoạch sửa

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)` / `Value-Based (QMIX)`
- **Phiên bản:** `v{k}` → `v{k+1}`
- **1 Đòn bẩy duy nhất dự kiến ở `v{k+1}`:** *(Chọn đúng 1: Phần thưởng / Đối thủ & Lịch học / Kiến trúc / Config & Tối ưu)*
- **Kaggle Notebook `v{k+1}`:** `a-<branch>-based-v{k+1}` (`[Acc#?]`, [Link Kaggle])
- **Trạng thái:** `Running` *(sau khi chạy xong đổi thành `KEEP` hoặc `REVERT`)*

## 2. Hiện trạng của `v{k}` *(từ đúng độ đo sẵn có — không thêm metric mới)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len | $S_B$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | | | | | | | | |
| `easy_to_easy` | `base_policy` | | | | | | | | |
| `hard_to_hard` | `random` | | | | | | | | |
| `hard_to_hard` | `base_policy` | | | | | | | | |
| `easy_to_hard` | `random` | | | | | | | | |
| `easy_to_hard` | `base_policy` | | | | | | | | |

- **Ghi chú đường cong & nhật ký train (`training_curves.png` / `*_history.jsonl`):** *(Tốc độ hội tụ, hiện tượng bão hòa/dao động, số bước/ván cuối giờ train).*

## 3. Phân tích lỗi của `v{k}` *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  - *Subtask A (`E→E`, `H→H`, `E→H`):* ...
  - *Subtask B (tỷ lệ thắng + hiệu số quân sống $\Delta N$):* ...
- **Chuỗi suy luận nhân quả 1 mạch (DFS tìm nút thắt gốc $P^*$):**
  1. **Số đo bất thường của `v{k}`:** ...
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ:** ...
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P^*$):** ...
  4. **Kiểm tra loại trừ:** *(Vì sao nguyên nhân khác chưa phải nút thắt cần mở trước $P^*$?)*
- **Thí nghiệm kiểm chứng tối thiểu *(Mặc định xóa mục này nếu dữ liệu `v{k}` đã đủ chứng minh)*:** ...

## 4. Kế hoạch sửa tối giản cho `v{k+1}`

- **1 thay đổi duy nhất đánh thẳng vào $P^*$:** *(Mô tả chính xác 1 thứ sẽ sửa).*
- **Nền tảng lý thuyết (3–5 câu bảo vệ với thầy / vấn đáp):** ...
- **Kiểm tra ràng buộc trước khi bấm chạy:**
  - [ ] Chỉ sửa đúng 1 trục duy nhất, giữ nguyên 22 cells và contract TorchScript `load_policy()`.
  - [ ] Không dùng `base_policy_hard.pt` hay checkpoint ngoài lúc train; tổng thời gian ≤ 56 phút.
  - [ ] Giải quyết đồng thời yêu cầu trên Subtask A và Subtask B.
- **Tự rà soát & Các phương án đã bác bỏ ngay trên lý thuyết (Bước 3.5 — xem [pre-train-theoretical-audit](../../.agents/skills/pre-train-theoretical-audit/SKILL.md)):**

  | Ý tưởng nháp | Kill-Gate vi phạm | Bằng chứng lý thuyết / tính toán (`[G]`/`[M]`) | Quyết định |
  | :--- | :--- | :--- | :--- |
  | *(Phương án bị loại)* | Gate ... | ... | **KILLED** |
  | *(Đòn bẩy cuối cùng)* | Đạt Gates 1–5 | ... | **KEPT** |

- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* ...
  - *Tiêu chí `REVERT`:* ...
- **Bản diff code để đọc trong khi chờ Kaggle chạy:** [`../../diffs/<branch>_v{k}_to_v{k+1}.diff.md`](../../diffs/%3Cbranch%3E_v%7Bk%7D_to_v%7Bk+1%7D.diff.md)

---

# PHẦN B — SAU KHI CHẠY XONG `v{k+1}`: So sánh với `v{k}` & Bài học

*(Chỉ điền phần này sau khi Kaggle chạy xong và đã lưu kết quả vào `runs/<branch>_v{k+1}/`.)*

## 5. So sánh thực tế `v{k+1}` vs `v{k}`

| Bài kiểm tra | Đối thủ | `v{k}` Win % (Kill / Death / K/D / $S_B$) | `v{k+1}` Win % (Kill / Death / K/D / $S_B$) | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | | | |
| `hard_to_hard` | `base_policy` | | | |
| `easy_to_hard` | `base_policy` | | | |

*(Đặt ảnh `![Đường cong huấn luyện v{k+1}](../../runs/<branch>_v{k+1}/<alg>_training_curves.png)` tại đây nếu cần.)*

## 6. Đối chiếu dự đoán & Chốt quyết định (`KEEP` / `REVERT`)
- **Kết quả so với dự đoán Phần A:** ...
- **Chốt:** **`KEEP`** / **`REVERT`**

## 7. Vấn đề mới lộ ra ở `v{k+1}` & Bài học gửi thầy
- **Nút thắt tiếp theo ($P_{\text{next}}^*$) lộ ra từ `v{k+1}` *(đầu vào cho vòng `v{k+1} → v{k+2}`)*:** ...
- **Bài học cốt lõi cho báo cáo IEEE:** ...
