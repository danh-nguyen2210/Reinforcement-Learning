# Báo cáo Lesson Learned: `<Branch> v{k} → v{k+1}`

## 1. Thông tin nhanh
- **Nhánh:** `Policy-Based (MAPPO)` / `Value-Based (QMIX)`
- **Phiên bản:** `v{k}` → `v{k+1}`
- **1 Đòn bẩy duy nhất ở `v{k+1}`:** *(Chọn đúng 1: Phần thưởng / Đối thủ & Lịch học / Kiến trúc / Config & Tối ưu)*
- **Kaggle Notebook `v{k+1}`:** `a-<branch>-based-v{k+1}` (`[Acc#?]`, [Link Kaggle])
- **Trạng thái:** `Running` *(sau khi xong đổi thành `KEEP` hoặc `REVERT`)*

---

## 2. Kết quả hiện có của `v{k}` *(từ độ đo sẵn có)*

| Bài kiểm tra | Đối thủ | Win % | Draw % | Loss % | Kill % | Death % | K/D | Mean Len |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy_to_easy` | `random` | | | | | | | |
| `easy_to_easy` | `base_policy` | | | | | | | |
| `hard_to_hard` | `random` | | | | | | | |
| `hard_to_hard` | `base_policy` | | | | | | | |
| `easy_to_hard` | `random` | | | | | | | |
| `easy_to_hard` | `base_policy` | | | | | | | |

- **Ghi chú đường cong train (`training_curves.png` / `*_history.jsonl`):** *(Tốc độ hội tụ, hiện tượng plateau/dao động, số bước/ván cuối giờ train).*

---

## 3. Phân tích nguyên nhân gốc *(Hợp nhánh triệu chứng → Chuỗi DFS)*

- **Hợp nhánh triệu chứng (BFS ngắn trên Subtask A & B):**
  - *Subtask A (`E→E`, `H→H`, `E→H`):* ...
  - *Subtask B (tỷ lệ thắng + hiệu số quân $\Delta N$):* ...
- **Chuỗi suy luận nhân quả (DFS 1 mạch):**
  1. **Triệu chứng đo được:** ...
  2. **$\rightarrow$ Hành vi thực tế của lính trên bàn cờ:** ...
  3. **$\rightarrow$ Cơ chế toán / RL gốc gây ra ($P^*$):** ...

---

## 4. Thí nghiệm kiểm chứng tối thiểu *(Chỉ giữ mục này khi thật sự cần; mặc định xóa)*
- **Lý do bắt buộc phải thử:** *(Hai giả thuyết đối lập nào cùng khớp dữ liệu `v{k}`?)*
- **Cách thử tối thiểu (trên `.pt` có sẵn):** ...
- **Kết quả & Kết luận chọn giả thuyết:** ...

---

## 5. Thiết kế tối giản cho `v{k+1}`

- **Giải pháp duy nhất nhắm thẳng $P^*$:** *(Mô tả cụ thể 1 thứ thay đổi duy nhất).*
- **Nền tảng lý thuyết (3–5 câu gửi thầy / bảo vệ vấn đáp):** ...
- **Kiểm tra ràng buộc:**
  - [ ] Chỉ sửa 1 trục duy nhất, giữ nguyên 22 cells và contract `load_policy()`.
  - [ ] Không dùng `base_policy_hard.pt` hay checkpoint ngoài lúc train; tổng thời gian ≤ 56 phút.
  - [ ] Cải thiện mục tiêu thật trên cả Subtask A và Subtask B.
- **Dự đoán kiểm chứng được (Falsifiable):**
  - *Tiêu chí `KEEP`:* ...
  - *Tiêu chí `REVERT`:* ...

---

## 6. Tóm tắt thay đổi code
- Xem đầy đủ diff từng cell tại: [`diffs/<branch>_v{k}_to_v{k+1}.diff.md`](../diffs/%3Cbranch%3E_v%7Bk%7D_to_v%7Bk+1%7D.diff.md)
- Tóm tắt ngắn các dòng sửa chính: ...

---

## 7. Kết quả thực tế `v{k+1}` & Bài học rút ra *(Điền sau khi Kaggle chạy xong)*

| Bài kiểm tra | Đối thủ | `v{k}` Win % (K/D) | `v{k+1}` Win % (K/D) | Chênh lệch |
| :--- | :--- | :---: | :---: | :---: |
| `easy_to_easy` | `base_policy` | | | |
| `hard_to_hard` | `base_policy` | | | |
| `easy_to_hard` | `base_policy` | | | |

- **Quyết định cuối (`KEEP` / `REVERT`):** ...
- **Bài học rút ra cho báo cáo IEEE / thầy:** ...
