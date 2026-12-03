# WORKFLOW CHUẨN GIỮA CÁC VERSION (`v_k → v_{k+1}`)

> **Thiết quân luật duy nhất:** **1 Version = 1 Bệnh Gốc ($P^*$) = 1 Đòn Bẩy Duy Nhất.**
> Không bao giờ gộp ≥ 2 thay đổi độc lập (ví dụ vừa đổi phần thưởng, vừa đổi kiến trúc, vừa đổi self-play) vào cùng một version. Nếu gộp, sau 60 phút chạy Kaggle sẽ không biết thứ gì tạo ra tăng/giảm điểm và mất sạch cơ sở lý thuyết để viết báo cáo cho thầy.

> **Trình tự thời gian BẮT BUỘC (2 Pha tuần tự):**
> Luôn làm xong **Pha 1 (Phân tích lỗi `v_k` → Lên kế hoạch sửa → Code & Diff `v_{k+1}`)** trước khi bấm chạy Kaggle; sau khi có kết quả mới làm **Pha 2 (So sánh `v_{k+1}` vs `v_k` → Chốt `KEEP/REVERT` → Rút bài học & chỉ ra lỗi mới)**. Không nhảy cóc sang code khi chưa có bản phân tích lỗi của bản trước.

---

## PHA 1 — TRƯỚC KHI CHẠY KAGGLE `v_{k+1}` *(Chẩn đoán `v_k` & Lên kế hoạch sửa)*

### Bước 1 — Chốt hiện trạng từ độ đo SẴN CÓ của `v_k` *(Cấm đẻ thêm metric)*
- Chỉ đọc đúng các output đã có của `v_k` trong `runs/<branch>_v{k}/`:
  - `run.log`
  - `results_A.json`
  - `*_history.jsonl`
  - `*_training_curves.png` (và xem GIF replay cục bộ nếu cần quan sát hành vi thực tế).
- **Quy tắc chống rối:** Tuyệt đối **không thêm chỉ số/độ đo mới** nếu các số hiện có (`win`, `draw`, `loss`, `kill_pct`, `death_pct`, `kd_ratio`, `mean_len` trên 3 bài `easy_to_easy`, `hard_to_hard`, `easy_to_hard` + đường cong train) đã đủ phân tích ra bệnh.

---

### Bước 2 — Phân tích lỗi của `v_k` *(Hợp nhánh BFS → Đào sâu DFS)*
1. **Hợp nhánh triệu chứng (BFS ngắn):** Gom toàn bộ điểm yếu quan sát được ở `v_k` trên cả 2 mục tiêu bắt buộc:
   - **Subtask A:** Đủ 3 bài `easy_to_easy`, `hard_to_hard`, `easy_to_hard` (cả vs `random` và vs `base_policy`).
   - **Subtask B:** Thắng + hiệu số quân sống $\Delta N = \text{red\_alive} - \text{blue\_alive}$ (theo công thức điểm $S_B = 0.8\,\mathbb{I}[\Delta N > 0] + 0.4\,\mathbb{I}[\Delta N = 0] + 0.1 + 0.1\,\frac{\Delta N}{81}$) và khả năng giữ vững trước nhiều kiểu đối thủ.
2. **Đào sâu 1 mạch nhân quả duy nhất (DFS kiểu con người):** Rút gọn các triệu chứng về **1 nút thắt gốc lớn nhất ($P^*$)** theo mạch dễ hiểu:
   $$\text{Số đo bất thường của } v_k \;\longrightarrow\; \text{Hành vi thực tế của lính trên bàn cờ} \;\longrightarrow\; \text{Cơ chế toán / RL gốc gây ra } (P^*)$$
   *(Đặt câu hỏi theo đúng chuỗi nhân quả: "Cái này dẫn đến cái kia" và kiểm tra loại trừ để chắc chắn $P^*$ là nút thắt phải mở trước.)*
3. **Cổng thí nghiệm kiểm chứng *(Mặc định BỎ QUA)*:**
   - Nếu chuỗi DFS đã giải thích trọn vẹn số liệu hiện có của `v_k` → **đi thẳng sang Bước 3** (giữ mọi thứ thật đơn giản và sạch sẽ).
   - **Chỉ** chạy 1 phép kiểm chứng nhỏ (vài phút trên checkpoint `.pt` sẵn có, không train lại từ đầu) khi có **≥ 2 giả thuyết lý thuyết đối lập cùng khớp số liệu cũ** và thiếu phép thử đó thì không thể kết luận.

---

### Bước 3 — Chọn ĐÚNG 1 giải pháp tối giản cho `v_{k+1}`
Chọn **duy nhất 1 trục can thiệp** đánh thẳng vào $P^*$ (chọn 1 trong 4, **tuyệt đối không gộp**):
- **(A) Phần thưởng:** Chỉ chỉnh tham số môi trường / trọng số thưởng sẵn có; HOẶC
- **(B) Đối thủ / Lịch huấn luyện:** Self-play, opponent pool, sampling ratio, curriculum; HOẶC
- **(C) Kiến trúc mạng:** Encoder, trunk, critic, mixer, head; HOẶC
- **(D) Cấu hình / Thuật toán tối ưu:** Learning rate, entropy, batch, buffer, n-step, temperature $\tau$.

Trước khi sửa code, giải pháp bắt buộc vượt qua **Cổng duyệt 4 điều kiện**:
1. **Tối giản tuyệt đối:** Sửa ít dòng nhất có thể, giữ nguyên cấu trúc **22 cells** của notebook chuẩn, không vá chắp thêm heuristic phụ.
2. **Nền tảng lý thuyết rõ ràng:** Diễn giải mạch lạc trong 3–5 câu tại sao sửa đúng chỗ này sẽ triệt tiêu $P^*$ (dùng trực tiếp để báo cáo thầy và trả lời vấn đáp).
3. **Thắng cả Subtask A & B và sạch luật thi:**
   - Cấm tuyệt đối dùng `base_policy_hard.pt` (hoặc file `.pt` ngoại sinh) lúc train hoặc chọn checkpoint.
   - Khóa cứng trần train ≤ 56 phút (`EASY + HARD`).
   - Giữ nguyên interface TorchScript `load_policy()` (nhận `(N, 13, 13, 7)` trả `(N, 21)`, chỉ dùng quan sát cục bộ).
   - Hướng tới điểm tối đa nhưng phải thực chất trên cả Subtask A (`E→E`, `H→H`, `E→H`) lẫn Subtask B.
4. **Giả thuyết kiểm chứng được (Falsifiable):** Viết rõ **trước khi bấm chạy Kaggle**:
   *"Nếu lý thuyết đúng, chỉ số X ở `v_{k+1}` phải đổi theo hướng Y để chốt `KEEP`; nếu không đạt thì chốt `REVERT`, không chồng thêm patch lên bản lỗi."*

---

### Bước 4 — Viết Phần A Report, Code `v_{k+1}` & Xuất Diff trước khi chạy
Mỗi lần chốt xong Bước 3, tạo đồng bộ **3 file** (chia rõ báo cáo vào `reports/policy/` hoặc `reports/value/`):
1. **Điền xong PHẦN A của báo cáo:** Dùng [reports/TEMPLATE.md](reports/TEMPLATE.md) tạo `reports/<branch>/v{k}_to_v{k+1}.md` (ghi rõ hiện trạng `v_k`, phân tích lỗi `v_k` tìm $P^*$, kế hoạch 1 đòn bẩy và dự đoán trước khi chạy).
2. **Notebook chạy Kaggle:** `notebooks/<branch>/A_<branch>_based_v{k+1}.ipynb` (sửa tối thiểu trên nền `v_k`, kiểm tra cú pháp Python và pass compatibility test).
3. **Bản diff code sạch:** `diffs/<branch>_v{k}_to_v{k+1}.diff.md` sinh bằng lệnh:
   ```bash
   python scripts/make_nb_diff.py notebooks/<branch>/A_<branch>_based_v{k}.ipynb notebooks/<branch>/A_<branch>_based_v{k+1}.ipynb diffs/<branch>_v{k}_to_v{k+1}.diff.md --title "<Branch>: v{k} -> v{k+1}"
   ```
   *(Team đọc bản phân tích Phần A + bản diff xanh/đỏ này trên GitHub trong 60 phút chờ Kaggle chạy.)*

---

## PHA 2 — SAU KHI CHẠY XONG KAGGLE `v_{k+1}` *(So sánh, Chốt & Tìm lỗi tiếp theo)*

### Bước 5 — So sánh với `v_k`, chốt `KEEP/REVERT` & đẩy kết quả
1. Tạo thư mục `runs/<branch>_v{k+1}/` và chỉ lưu các file nhẹ: `run.log`, `results_A.json`, `*_history.jsonl`, `*_training_curves.png` (**tuyệt đối không đưa `.pt`, `.zip`, `.gif` vào Git** — các file nặng giữ trên Kaggle Version Output và gắn link vào `README.md`).
2. Điền **PHẦN B** của `reports/<branch>/v{k}_to_v{k+1}.md`:
   - Bảng so sánh trực tiếp `v_{k+1}` vs `v_k` trên cả Subtask A lẫn $S_B$.
   - Đối chiếu với dự đoán ở Phần A và chốt dứt khoát **`KEEP`** (làm nền cho `v_{k+2}`) hoặc **`REVERT`** (ghi nhận bài học giả thuyết sai, quay về nền `v_k`).
   - Chỉ ra **nút thắt mới ($P_{\text{next}}^*$)** vừa lộ ra ở `v_{k+1}` và 2–3 bài học rút ra gửi thầy / ghép báo cáo IEEE.
3. Cập nhật bảng & mục "Hiện tại đang ở đâu & cần làm gì?" trong [README.md](README.md), rồi `git add` + `git commit` + `git push`.

---

## 3 Đèn Đỏ Phải Dừng Lại Ngay
1. **Chưa viết xong phân tích lỗi `v_k` & kế hoạch 1 đòn bẩy (Phần A)** mà đã sửa code bấm chạy `v_{k+1}` → Dấu hiệu làm mò, dễ gộp nhiều thứ.
2. **Diff quá cồng kềnh (> 40–60 dòng code logic)** mà không phải là thay 1 module kiến trúc đơn nhất → Dấu hiệu đang nhồi ≥ 2 thay đổi cùng lúc.
3. **Định thêm metric mới** chỉ để "vẽ cho đẹp" trong khi các metric sẵn có đã đủ kết luận nguyên nhân gốc.

---

## Quy ước đặt tên Kaggle Notebook (Bắt buộc)
Trước khi bấm **`Save Version → Save & Run All (Commit)`**, luôn đặt tên notebook trên Kaggle theo đúng format:
- Nhánh Policy-Based: **`a-policy-based-v{k}`** (ví dụ: `a-policy-based-v3`)
- Nhánh Value-Based: **`a-value-based-v{k}`** (ví dụ: `a-value-based-v3`)

**Tuyệt đối không để tên mặc định kiểu `notebookff4c6cad9b`** để file log tải về luôn khớp 1-1 với thư mục `runs/<branch>_v{k}/` và dễ truy vết giữa 3 thành viên.
