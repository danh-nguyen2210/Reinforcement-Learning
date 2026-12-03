# CẨM NANG & KẾ HOẠCH TÁC CHIẾN 7 NGÀY — MAGENT BATTLE-ZONES (SOTA MARL)

> **Tài liệu gốc duy nhất cho cả nhóm 3 thành viên** | Thời gian nước rút: **02/12 – 08/12/2026** (Đóng băng code 23:59 ngày 08/12) → **Subtask B:** 09/12 – 12/12 → **Báo cáo IEEE (≤ 8 trang) & Vấn đáp cá nhân:** 16/12/2026.

---

## BẢN ĐỒ TOÀN CẢNH ĐỌC TRONG 1 PHÚT

### 1. Game này đánh nhau như thế nào?
- Hai đội quân **Đỏ** (bên trái) và **Xanh** (bên phải), mỗi đội **81 quân lính**, đánh nhau trên bàn cờ ô vuông `45 × 45` trong tối đa **500 lượt**.
- Mỗi lính có **10 máu (HP)**, mỗi phát đánh trúng địch trừ **2 máu**, chỉ nhìn thấy các ô xung quanh mình trong bán kính 6 ô (vùng vuông `13 × 13`) và chọn 1 trong **21 nút bấm** mỗi lượt (`13` nút di chuyển + `8` nút đánh 8 ô kề bên).
- **Đặc sản của bài toán (Battle-Zones):** Mặt đất có 3 loại ô ảnh hưởng đến tốc độ tự hồi máu mỗi lượt:
  - **Ô thường:** hồi `+0.1` máu/lượt.
  - **Ô Xanh lá (`green_zone`):** hồi nhanh gấp đôi (`+0.2` máu/lượt) → chỗ trú ẩn hồi máu.
  - **Ô Đỏ (`red_zone`):** **không hồi máu** (`0.0` máu/lượt) → bẫy chết người nếu đánh giằng co.
- **Hai chế độ bản đồ:** `Easy` (vị trí các ô Đỏ/Xanh cố định y hệt nhau mọi ván) và `Hard` (mỗi ván mới máy bốc ngẫu nhiên vị trí và kích thước các ô Đỏ/Xanh).
- **Ai thắng?** Hết 500 lượt (hoặc 1 bên chết sạch), **đội nào còn nhiều lính sống hơn thì thắng** (bằng quân thì hòa).

### 2. Nộp đúng những gì và chấm điểm ra sao?
Điểm tổng chia đều **4 phần × 25%**: *(1) Báo cáo PDF chuẩn IEEE ≤ 8 trang*, *(2) Codebase sạch & chạy lại được*, *(3) Điểm thi đấu Subtask B*, *(4) Vấn đáp cá nhân (mỗi người tự trả lời, có thể lệch điểm giữa các thành viên)*.

| Mốc hạn | Sản phẩm bắt buộc phải nộp |
| :--- | :--- |
| **23:59 Thứ Ba 08/12** *(Subtask A — Đóng băng code)* | 1. Link phiên bản đã chạy xong bằng nút **`Save Version → Save & Run All (Commit)`** của 2 notebook tự chạy từ đầu đến cuối trên Kaggle: `A_value_based.ipynb` và `A_policy_based.ipynb`.<br>2. 4 file "bộ não" đã đóng gói: `<value>_easy.pt`, `<value>_hard.pt`, `<policy>_easy.pt`, `<policy>_hard.pt`.<br>3. File `results_A.json` ghi đủ kết quả **480 ván chấm chính thức** (240 ván/thuật toán).<br>4. Tên **1 file `.pt` duy nhất** nhóm đề cử mang đi thi đấu Subtask B. |
| **23:59 Thứ Bảy 12/12** *(Subtask B)* | Làm đúng theo hướng dẫn chạy & nộp Subtask B mà giảng viên công bố ngày 09/12 trên đúng 2 notebook đã đóng băng ngày 08/12 (tuyệt đối không sửa code đã đóng băng), nộp kết quả `results_B.json`. |
| **23:59 Thứ Tư 16/12** *(Báo cáo & Vấn đáp)* | File Báo cáo PDF chuẩn IEEE (≤ 8 trang chưa tính tài liệu tham khảo/phụ lục) + thi Vấn đáp cá nhân sau ngày 16/12. |

### 3. Hai luật CẤM TUYỆT ĐỐI (Vi phạm là mất điểm ngay)
1. **CẤM dùng bất kỳ model có sẵn nào từ bên ngoài để tập luyện (training):**
   - Theo xác nhận chính thức của TA `Nguyenkimanh`, **cấm tuyệt đối** dùng `base_policy_hard.pt` (cũng như các đối thủ Subtask B sau này) để làm đối thủ tập đánh hay lấy trọng số khởi đầu — **chỉ được dùng để chấm điểm (evaluation)**.
   - **Cấm lấy file `.pt` đã train ở notebook/phiên chạy khác** sang làm đối thủ tập đánh (ví dụ: cấm lấy `mappo_hard.pt` sang làm đối thủ tập đánh cho `QMIX`). Mọi đối thủ lúc tập đánh chỉ được là đội đi bừa (`RandomPolicy`) hoặc các bản sao **tự sinh ra ngay trong cùng 1 notebook đó**.
2. **CẤM train quá 60 phút/notebook và CẤM sửa code sau ngày 08/12:**
   - Tổng thời gian tập luyện `Easy + Hard` của mỗi notebook phải **≤ 60 phút** trên GPU Kaggle (không tính thời gian chấm điểm). Nhóm khóa cứng trần an toàn là **56 phút (`14 phút Easy + 42 phút Hard`)**.
   - Sau 23:59 ngày 08/12, code của 2 notebook bị đóng băng theo đúng form mẫu của giảng viên; sang Subtask B làm đúng hướng dẫn nộp của thầy.

### 4. Sơ đồ lộ trình 7 ngày đi từ con số 0 lên SOTA
```text
[Tầng 1: Ngày 1–2]     Chạy thông 2 notebook mẫu (MAPPO & VDN) → Tăng tốc 4 bàn cờ song song + Khóa 56p + Chống tràn RAM / Hỏng .pt
        │
        ▼
[Tầng 2: Sáng Ngày 3]  Chạy test 8 hướng → Khóa tay nút đánh trượt + Tăng phạt chết -5.0 cho lính biết quý mạng
        │
        ▼
[Tầng 3: Chiều 3–4]    Đổi sang "đôi mắt mới" chống học vẹt (Easy→Hard) + Nâng VDN lên QMIX biết phối hợp toàn bản đồ
        │
        ▼
[Tầng 4: Chiều 4–5]    Bật tự đấu với chính mình & kho bản sao quá khứ (Self-Play) → Đạt sức mạnh SOTA thi Subtask B
        │
        ▼
[Ngày 6–7: 07–08/12]   Chạy Save & Run All sạch trọn 56 phút đúng form mẫu → Họp "tráo vai" ôn Vấn đáp 25% → Nộp!
```

---

## TỪ ĐIỂN TRỰC GIÁC ("NÓI TIẾNG NGƯỜI" TRƯỚC KHI ĐỌC CODE & CÔNG THỨC)

| Thuật ngữ | Giải thích đời thường: Nó là gì? | Nếu KHÔNG có nó thì lính trong game "ngu" ở chỗ nào? |
| :--- | :--- | :--- |
| **`CTDE`** | *"Ở nhà tập luyện thì có bản đồ vệ tinh nhìn toàn chiến trường; ra trận thật thì mỗi lính chỉ tự nhìn quanh mình 6 ô mà đánh."* | Nếu bắt lính ra trận dùng bản đồ toàn cục sẽ phạm luật; còn lúc tập mà không dùng bản đồ toàn cục thì 81 lính rất khó học phối hợp. |
| **`MAPPO`** | Cách dạy 1 **cầu thủ** tự sửa thói quen bấm nút nhờ 1 **ông thầy trên khán đài** nhìn cả sân chấm điểm khen/chê từng nước đi. | Không có ông thầy nhìn cả bản đồ, lính không biết đồng đội phía sau đang kéo lên tiếp viện hay đã chết hết → học chập chờn. |
| **`VDN`** | Cách định giá đơn giản nhất: dạy từng lính tự chấm điểm 21 nút bấm, rồi **cộng đều** điểm 81 lính lại ra điểm cả đội. | Dễ viết, ít lỗi để dựng mốc đầu; nhưng quá đơn giản vì coi lính đứng góc xa quan trọng ngang lính đang đánh nhau ở tiền tuyến. |
| **`QMIX`** | Bản nâng cấp của `VDN`: gắn thêm 1 bộ trộn biết nhìn cả bản đồ để **ưu tiên điểm của những lính đang ở điểm nóng**. | Không có `QMIX`, đội Value-Based bỏ phí bản đồ toàn cục `env.state()` nên phối hợp yếu hơn ở các trận đông quân. |
| **`IGM`** | *Luật đồng lòng:* đảm bảo mỗi lính tự chọn nút điểm cao nhất cho mình cũng trùng khớp với phương án tốt nhất cho cả đội. | Nếu trộn điểm bừa bãi phá luật `IGM`, khi ra trận mỗi lính đi theo ý mình lại phá hỏng chiến thuật của cả đội. |
| **`GAE`** | Phép chia công/tội ngược về các bước trước (hiểu lính chết ở bước 50 là do bước 45 đã lao vào chỗ đông địch). | Không có `GAE`, lính chỉ thấy thưởng ngay trước mắt nên không biết đi vòng né bẫy hay lùi về ô Xanh chờ hồi máu. |
| **`Action Masking`** | *Khóa tay nút vô nghĩa:* ô bên cạnh không có địch thì khóa nút chém hướng đó; ô có tường thì khóa nút đâm tường. | Không khóa, lính phí hàng triệu bước chỉ để tập không chém vào không khí và đứng đâm đầu vào tường biên. |
| **`Self-Play / PFSP`** | Cho đội quân tự đấu với chính mình và **chọn đấu nhiều hơn với những "bản sao quá khứ" nào mà mình hay thua nhất**. | Vì bị cấm tập đánh với đối thủ của giảng viên, nếu chỉ tập đánh bot đi bừa (`Random`), lính sẽ mãi yếu khi gặp đối thủ thật. |
| **`Dual-Side Rollout`** | Vì bản đồ đối xứng gương, khi đội Đỏ tự đánh với đội Xanh (cùng 1 bộ não), ta gom luôn bài học của **cả 2 bên** vào học cùng lúc. | Bỏ phí đúng **50% kinh nghiệm quý nhất** trong mỗi ván tự đấu dù máy đã mất công chạy mô phỏng cả 2 đội. |
| **`TorchScript`** | Đóng gói mạng PyTorch thành 1 file `.pt` chạy độc lập, nhận ảnh `(N, 13, 13, 7)` và trả về 21 điểm nút bấm `(N, 21)`. | Không đóng gói đúng chuẩn `TorchScript` thì máy chấm `load_policy()` của giảng viên không mở được file. |
| **`Nhiệt độ τ`** | Nút vặn độ "chắc tay": chia 21 điểm đầu ra cho một số $\tau$ nhỏ để nút điểm cao nhất nổi vọt lên trước khi máy chấm bốc thăm xác suất. | Máy chấm mặc định bốc thăm xác suất chứ không chọn max; thiếu $\tau$ nhỏ, đội `VDN`/`QMIX` sẽ bị biến thành **đi ngẫu nhiên bừa bãi**! |

---

## PHẦN 1. CHẨN ĐOÁN TỪ TÀI LIỆU & MÃ NGUỒN MẪU

Đối chiếu trực tiếp 5 nguồn sự thật — [description.pdf](file:///c:/Users/Danh/Desktop/RL/description.pdf), repo https://github.com/kanh2002/magent-battle-zones-marl (`README.md`, `description/main.tex`), **xác nhận chính thức của TA `Nguyenkimanh`**, mã nguồn trong [battle_zones (2).zip](file:///c:/Users/Danh/Desktop/RL/battle_zones%20(2).zip) (`env.py`, `zones.py`, `GridWorld.cc`, `GridWorld.h`, `Map.cc`) và [starter_kit (1).ipynb](file:///c:/Users/Danh/Desktop/RL/starter_kit%20(1).ipynb) — phát hiện **7 điểm sống còn** phải chặn ngay từ đầu:

### 1.1. Mâu thuẫn luật thi & Nguyên tắc an toàn `Strictest-Rule Wins`
- **Mâu thuẫn:** `README.md`/`main.tex` trên GitHub từng viết cho phép dùng `base_policy_hard.pt` làm đối thủ hoặc khởi tạo trọng số, trái ngược với [description.pdf](file:///c:/Users/Danh/Desktop/RL/description.pdf) trang 5 (*"You cannot use the provided baseline for training"*).
- **Chốt luật cứng (theo xác nhận chính thức của TA `Nguyenkimanh`):**
  1. **Cấm tuyệt đối** dùng `base_policy_hard.pt` (và các đối thủ Subtask B) trong quá trình tập luyện (cấm cả lấy trọng số khởi tạo lẫn làm đối thủ tập đánh) — **chỉ dùng để chấm điểm (Evaluation)**.
  2. **Cấm đối thủ ngoại sinh giữa các notebook:** Không nạp file `.pt` đã train ở notebook/phiên chạy khác vào làm đối thủ tập đánh (ví dụ không lấy `mappo_hard.pt` làm đối thủ train cho `QMIX`) để tuân thủ tuyệt đối *"No pre-trained weights from outside the notebook"* và trần 60 phút. Mọi đối thủ khi train chỉ gồm `RandomPolicy` và bản sao **tự đấu sinh ra ngay trong chính notebook đó** (chỉ cho các notebook đấu chéo nhau ở khâu Evaluation).

### 1.2. Giữ nguyên Form Notebook Mẫu & Đóng băng Code ngày 08/12
- Giảng viên đã cung cấp sẵn 2 notebook mẫu trên Kaggle (`policy-based-baseline` cho `MAPPO` và `value-based-baseline` cho `VDN`) với đúng cấu trúc cài đặt, hàm chấm `evaluate()` và định dạng xuất `results_A.json`.
- **Nguyên tắc thực thi:** Bám chặt và sửa trực tiếp bên trong các phần có sẵn của đúng 2 notebook mẫu này — **không tự đẻ thêm cell mới hay chế khung riêng** để tránh sai form nộp bài; khi đến Subtask B (09/12), tuân thủ chính xác hướng dẫn chạy và nộp mà giảng viên công bố trên bản đã đóng băng.

### 1.3. Ba quy luật vật lý thật moi ra từ mã C++ (`GridWorld.cc`, `GridWorld.h`, `Map.cc`)
1. **Đánh trước — Hồi máu giữa — Đi sau (`GridWorld::step`, dòng 470–626):**
   - Trong mỗi lượt, máy xử lý **toàn bộ đòn đánh trước**, sau đó mới hồi máu theo Zone, cuối cùng mới cho quân di chuyển.
   - **Hệ quả vàng:** Vì địch chưa kịp chạy đi khi đòn đánh diễn ra, một nút đánh hướng $(\Delta x_k, \Delta y_k)$ **chỉ trúng địch khi và chỉ khi ô kề đó đang có địch ngay đầu lượt (`obs[:, 6+dy_k, 6+dx_k, 3] > 0`)**. Nếu ô đó trống hoặc là đồng đội, bấm nút đánh chắc chắn trượt 100%, mất lượt và bị trừ điểm phạt.
   - Các đòn đánh trong cùng 1 lượt được xáo trộn thứ tự xử lý: nếu một lính bị tập trung bắn chết trước, **đòn phản công nó vừa bấm trong lượt đó bị hủy bỏ (`if (agent->is_dead()) continue;`)** → dồn hỏa lực kết liễu địch vừa diệt quân vừa triệt tiêu sát thương địch đánh trả!
2. **Ngưỡng chết là `HP < 0.0` (nghiêm ngặt nhỏ hơn 0, không phải `≤ 0.0`):**
   - Trong `GridWorld.h` dòng 210–212: `hp -= 2.0; if (hp < 0.0) dead = true;`.
   - Lính đầy `10.0` máu dính **5 đòn** còn `0.0` máu vẫn sống; cần **đòn thứ 6** mới chết ngay. Khi còn `0.0` máu, đứng ở **ô Đỏ** không bao giờ hồi máu (chạm 1 đòn chết ngay), còn đứng ở **ô Xanh** (`+0.2`/lượt) chỉ cần **10 lượt** (nhanh gấp đôi ô thường) để hồi lên `2.0` máu và chịu thêm được trọn 1 đòn đánh.
3. **Đối xứng gương hoàn hảo (`env.py` dòng 409–419, 530–531, 573–577):** Mọi quân đều khóa hướng `NORTH`, chiều ảnh `[row=y, col=x, c]` khớp 1-1 với bảng hướng di chuyển/đánh cho cả phe Đỏ lẫn phe Xanh đã lật gương (`mirror_blue=True`).

### 1.4. Ba bẫy ngầm trong [starter_kit (1).ipynb](file:///c:/Users/Danh/Desktop/RL/starter_kit%20(1).ipynb) & Giải mã công thức điểm Subtask B
1. **Bẫy lấy mẫu xác suất ở `load_policy()` (Cell 8):** Mặc định `TorchPolicy` đặt `deterministic=False` nên gọi bốc thăm xác suất (`Categorical(logits).sample()`) thay vì chọn nút lớn nhất (`argmax`). Nếu nhánh Value-Based (`VDN`/`QMIX`) xuất thẳng điểm $Q$ thô (chênh lệch giữa các nút thường rất nhỏ ~0.1), `load_policy()` sẽ biến đội quân đã học giỏi thành **đi ngẫu nhiên gần như bừa bãi**.
2. **Bẫy thưởng lệch 5:1 đi ngược công thức điểm Subtask B ($S_B$):**
   - Vì mỗi đội đều khởi đầu với 81 quân, ta luôn có $\text{kills}_e - \text{deaths}_e = \text{red\_alive}_e - \text{blue\_alive}_e \triangleq \Delta N_e$. Do đó điểm Subtask B trên mỗi ván là:
     $$s_e = 0.8\,\mathbb{I}[\Delta N_e > 0] + 0.4\,\mathbb{I}[\Delta N_e = 0] + 0.1 + 0.1\,\frac{\Delta N_e}{81}$$
   - **80% tổng điểm nằm ở việc thắng hay thua hiệu số sống $\Delta N_e$** (hơn 1 quân sống đạt `0.901`, hòa `0.500`, kém 1 quân tụt thẳng xuống `0.099`!). Trong khi đó, `starter_kit` thưởng giết `+5.0` nhưng phạt chết chỉ `-1.0` (lệch 5:1) → lính sẵn sàng hy sinh 3–4 quân mình để đổi lấy 1 quân địch và thua thảm ở Subtask B.
3. **Bẫy tràn 76 GB RAM ở sổ lưu lịch sử (`Replay Buffer`) & Nghẽn luồng CPU (`OpenMP`):**
   - Lưu `100,000` lượt đánh bằng số thực thông thường (`float32`) và nhân đôi trạng thái hiện tại + trạng thái kế tiếp tốn **76.6 GB RAM** → sập máy Kaggle (chỉ có 29 GB RAM). Vì toàn bộ 7 kênh ảnh đều là bội số chính xác của `0.01`, đổi sang **nén bằng số nguyên nhỏ 1 byte (`uint8`, bằng cách nhân `100` rồi làm tròn)** trên **cuốn sổ vòng tuần tự** (không lưu trùng trạng thái kế tiếp) vừa **không mất 1 chữ số chính xác nào**, vừa ép `40,000` lượt xuống còn **~4.4 GB RAM**.
   - Mã C++ của game bật chia luồng tự động (`OpenMP`); nếu chạy 4 bàn cờ song song mà không khóa `OMP_NUM_THREADS=1`, 16 luồng sẽ giành nhau 4 nhân CPU Kaggle làm chạy chậm hơn cả 1 bàn cờ.

### 1.5. Danh sách tài nguyên ngoài cần tải bổ sung & Các `[Giả định cần xác nhận]`
Workspace local hiện chỉ có [description.pdf](file:///c:/Users/Danh/Desktop/RL/description.pdf), [battle_zones (2).zip](file:///c:/Users/Danh/Desktop/RL/battle_zones%20(2).zip) và [starter_kit (1).ipynb](file:///c:/Users/Danh/Desktop/RL/starter_kit%20(1).ipynb). Cần tải ngay sáng Ngày 1 và gắn vào cả 3 tài khoản Kaggle:
1. **Staff Base Policy (`base_policy_hard.pt` — CHỈ DÙNG CHẤM ĐIỂM):** https://www.kaggle.com/models/kimanh2002/base-policy/
2. **Notebook mẫu Value-Based (VDN starter):** https://www.kaggle.com/code/kimanh2002/value-based-baseline
3. **Notebook mẫu Policy-Based (MAPPO starter):** https://www.kaggle.com/code/kimanh2002/policy-based-baseline
4. **Dataset `battle-zones` trên Kaggle:** https://www.kaggle.com/datasets/kimanh2002/battle-zones/data

**4 `[Giả định cần xác nhận]` trong 2 giờ đầu sáng Ngày 1 khi mở 2 notebook Kaggle mới:**
- `[Giả định #1 — Khuôn mẫu JSON & Hàm chấm]:` Kiểm tra đúng tên các trường trong `results_A.json`, số hạt giống (`EVAL_SEED`) và hàm `evaluate()` của 2 notebook mẫu mới; giữ nguyên bản 100% ngay trong 2 notebook mẫu, không sửa đổi.
- `[Giả định #2 — Cách viết hàm mất mát của VDN mẫu]:` Mở đọc ngay notebook `value-based-baseline` để xem giảng viên tính sai số huấn luyện và lưu bộ nhớ như thế nào.
- `[Giả định #3 — Cách hoạt động của load_policy]:` Kiểm tra `load_policy()` giữ `deterministic=False` (bốc thăm xác suất) hay đã đổi sang `True` *(lớp chia nhiệt độ bên dưới chạy chuẩn cho cả hai)*.
- `[Giả định #4 — Phần cứng Kaggle]:` Đo thực tế xem Kaggle cấp card đồ họa nào (P100 hay T4) và tốc độ chạy 4 bàn cờ song song đạt bao nhiêu bước/giây.

---

## PHẦN 2. QUYẾT ĐỊNH THIẾT KẾ CỐT LÕI, KIẾN TRÚC CHUẨN & GIAO THỨC KIỂM ĐỊNH

Mỗi mục lớn dưới đây luôn tách thành đúng 2 khối nhỏ: **💡 Giải thích cho người chưa biết gì** (tiếng Việt bình dân, đọc 30 giây hiểu ngay) và **⚙️ Thông số chuẩn để code & trả lời vấn đáp** (đầy đủ công thức & chuẩn kỹ thuật).

---

### 2.1. Chọn 2 đại diện thuật toán chuẩn lý thuyết gốc

#### 💡 Giải thích cho người chưa biết gì
- **Đội quân chủ lực — `MAPPO` (Câu chuyện Cầu thủ đá bóng + Ông thầy trên khán đài):**
  - Hãy hình dung mỗi quân lính là một **cầu thủ trên sân** (bộ não chọn nút bấm `Actor`) chỉ nhìn thấy khoảng đất nhỏ quanh chân mình.
  - Khi tập ở nhà, đội có thêm **ông thầy ngồi trên khán đài** (bộ chấm điểm toàn cục `Critic`) nhìn bao quát được cả bàn cờ `45 × 45`.
  - Cả đội ra sân đánh thử 1 đoạn → ông thầy nhìn cả sân để khen hoặc chê từng nước đi, đồng thời truy ngược công/tội về những nước đi trước đó (phép chia công `GAE`) → cầu thủ sửa nhẹ thói quen bấm nút theo lời thầy → xong là **xé bỏ nhật ký cũ** đi đá ván mới ngay.
  - Đến ngày thi thật, ta **chỉ mang cầu thủ ra sân và để ông thầy ở nhà** (đúng luật tập chung, đánh riêng `CTDE`). Nhờ luôn học trên trải nghiệm mới nhất, `MAPPO` cực hợp để tự đấu với chính mình!
- **Đội quân thứ hai — `VDN → QMIX` (Lính tự chấm điểm 21 nút bấm + Sổ nén 1 byte để ôn bài):**
  - Thay vì học thói quen bấm nút trực tiếp, cách này dạy mỗi lính **tự đoán xem bấm từng nút trong 21 nút sẽ mang về bao nhiêu điểm tương lai** (giá trị $Q_i$), rồi cứ nút nào điểm cao nhất thì bấm.
  - Ở bước đầu (**`VDN`**), ta chỉ **cộng đều điểm của 81 lính lại** cho cực dễ viết và dễ bắt lỗi. Sang bước nâng cấp (**`QMIX`**), ta gắn thêm một **bộ trộn 2 lớp biết đọc cả bàn cờ** để coi trọng hơn những lính đang ở điểm nóng, nhưng vẫn giữ chặt **luật đồng lòng (`IGM`)** để lính mạnh ai nấy chọn nút vẫn khớp ý cả đội.
  - Toàn bộ **40.000 lượt đánh cũ** được ghi vào **cuốn sổ nén bằng số nguyên nhỏ 1 byte (`uint8`)**, giúp giảm RAM từ 76 GB xuống còn **dưới 5 GB** để lật ra ôn đi ôn lại mà không sập máy Kaggle.
  - Trước khi đóng gói thành file `.pt`, bắt buộc phải **chia 21 điểm cho số nhỏ `0.02`** để khi máy chấm thi bốc thăm xác suất (`load_policy`), nút điểm cao nhất sẽ chiếm > 99.5% cơ hội được chọn thay vì bị bốc nhầm sang nút yếu.

#### ⚙️ Thông số chuẩn để code & trả lời vấn đáp

| Họ bắt buộc | Các ứng viên đã xét | Phân tích đánh đổi dưới trần 56 phút (`81 lính × 21 nút`) | Phương án chốt (Trung thành bài báo gốc) |
| :--- | :--- | :--- | :--- |
| **Policy-Based** *(Chủ lực Subtask B)* | `IPPO` vs. **`MAPPO`** vs. `HAPPO` vs. `COMA`/`MADDPG` | • `MADDPG` / `COMA`: Phải xét tổ hợp hành động của 80 lính kia → nổ số chiều, khó học.<br>• `HAPPO`: Sửa lần lượt từng lính một → quá chậm cho giới hạn 56 phút.<br>• `IPPO`: Không có ông thầy nhìn toàn bản đồ `env.state()`.<br>• **`MAPPO` (Yu et al., NeurIPS 2022)**: Gom cả 81 lính vào 1 lượt tính siêu nhanh trên GPU, học trên dữ liệu nóng hổi (`on-policy`) nên hợp tuyệt đối với tự đấu. | **`MAPPO`** *(Yu et al., 2022)* — Cầu thủ dùng chung trọng số + Ông thầy nhìn toàn bản đồ + Tự co giãn thang điểm (`ValueNorm`) |
| **Value-Based** | **`VDN`** vs. **`QMIX`** vs. `QTRAN`/`QPLEX` | • `QTRAN` / `QPLEX`: Bộ trộn cho `81 × 21` luồng quá cồng kềnh, dễ tràn RAM và chậm hội tụ.<br>• `VDN` (Sunehag et al., 2018): Rất ngắn gọn, dễ bắt lỗi cho **Tầng 1**, nhưng bỏ phí bản đồ toàn cục `env.state()`.<br>• **`QMIX` (Rashid et al., ICML 2018)**: Chuẩn mực nhất họ cộng giá trị, dùng bộ trộn 2 lớp phi tuyến có trọng số không âm thỏa đúng luật đồng lòng (`IGM`), chỉ ~35 dòng code, cực dễ bảo vệ khi vấn đáp. | **Tầng 1:** **`VDN`** *(Sunehag et al., 2018)* → **Tầng 3–4 (Nộp chính):** **`QMIX`** *(Rashid et al., 2018)* |

- **Tiêu chí chọn đúng 1 file `.pt` đi thi Subtask B (chốt tối Ngày 5):** Đem cả `mappo_hard.pt` và `qmix_hard.pt` chấm theo đúng công thức $S_B$ trên tập đối thủ hoàn toàn chưa từng xuất hiện lúc train (gồm `base_policy_hard.pt` và 3 bot luật nội bộ $\mathcal{B}_{\text{val}}$), chọn đội có điểm tổng hợp cao hơn: $0.7\,\overline{S}_B + 0.3\,\min_b S_B$ (vừa mạnh trung bình, vừa không bị thua sập trước bất kỳ kiểu đánh lạ nào).

---

### 2.2. Kiến trúc "Đôi mắt mới" chống học vẹt & Bộ trộn toàn cục

#### 💡 Giải thích cho người chưa biết gì
- **Vì sao mạng nhìn cũ của starter kit dễ học vẹt?** Mạng cũ trải phẳng nguyên bức ảnh tầm nhìn thành 1 hàng số dài (`Flatten`) rồi nối cứng vào mạng nơ-ron. Kiểu này khiến lính hay học thuộc lòng vị trí cố định của bản đồ `Easy` (*"thấy ô Đỏ ở giữa thì né"*); mang sang bản đồ `Hard` đổi chỗ các ô là lính bị loạn.
- **"Đôi mắt mới" (`ResConv`) chia tầm nhìn thành 2 phần giống người chơi thật:**
  - **Mắt cận cảnh (`5 × 5` ô ngay quanh chân lính):** Bao trọn đúng 13 ô có thể bước tới và 8 ô có thể chém tới → giúp lính nhìn rõ từng ô để dứt điểm địch ít máu và né tường chính xác.
  - **Mắt bao quát (gom gọn cả vùng nhìn `13 × 13` ô):** Chỉ tóm tắt tín hiệu trung bình và tín hiệu nổi bật nhất trên cả khung hình thay vì nhớ từng ô cố định → lính học được quy luật chung (*"máu thấp thì đi về phía có ô Xanh"*) nên tập trên `Easy` mang sang `Hard` vẫn đánh rất tốt!
- **Khóa tay nút vô nghĩa (`Action Masking`):** Ngay trước khi trả ra 21 điểm nút bấm, mạng tự liếc 8 ô xung quanh trong chính ảnh tầm nhìn của lính: ô nào không có địch thì gán điểm `-10.000` để khóa nút đánh hướng đó; ô nào có tường thì khóa nút đâm tường; riêng nút `6` (*đứng yên*) luôn để mở để lính không bao giờ bị kẹt không có nút bấm.

#### ⚙️ Thông số chuẩn để code & trả lời vấn đáp
1. **Thân mạng dùng chung cho 81 lính (`obs: (B, 13, 13, 7) → logits: (B, 21)`, ~120K tham số):**
   - Lớp lọc ảnh đầu (`Conv 7→32, khung 3×3, đệm viền 1 → hàm kích hoạt ReLU`) nối tiếp 1 **khối tích chập có đường nối tắt chống mờ chi tiết (`ResBlock 32→64, khung 3×3, đệm viền 1`)**, giữ nguyên lưới `13 × 13`.
   - *Nhánh cận cảnh:* cắt ô `5 × 5` quanh tâm `F[:, :, 4:9, 4:9]` → lớp tích chập thu gọn (`Conv 64→64, khung 3×3, không đệm`) → duỗi thẳng thành `576` số.
   - *Nhánh bao quát:* gom trung bình trong vòng tròn tầm nhìn ghép với giá trị lớn nhất trên lưới `13 × 13` thành `128` số.
   - Ghép 2 nhánh (`704` số) → lớp tuyến tính (`Linear 704→192`) → lớp ổn định phân phối (`LayerNorm`) → `ReLU` cho ra đặc trưng $z_i \in \mathbb{R}^{192}$.
   - **Khóa nút & chia nhiệt độ $\tau_{\text{eval}}$ an toàn số học ngay trong `forward(obs)`:** Luôn đổi điểm đầu ra sang số thực 32-bit (`float32`) trước khi che nút vô nghĩa bằng **`-1e4`** (chặn tràn thành `-inf`/`NaN` dưới mọi chế độ tính toán) và trừ đi điểm lớn nhất của các nút hợp lệ:
     $$\text{logits}_{\text{out}} = \text{clamp}\!\left(\frac{u_{\text{masked}} - \max_{a \in \mathcal{A}_{\text{valid}}} u_a}{\tau_{\text{eval}}},\; \min=-10^4\right), \quad \text{sau đó gán } -10^4 \text{ cho } a \notin \mathcal{A}_{\text{valid}}$$
     *(Đội `VDN`/`QMIX` cố định $\tau_{\text{eval}} = 0.02$; đội `MAPPO` quét chọn $\tau_{\text{eval}} \in \{0.3, 0.5, 0.75, 1.0\}$ ở bước đánh giá ngoài giờ train).*
2. **Bộ đọc toàn bản đồ `env.state()` `(45, 45, 7)` (Chỉ dùng lúc train, không xuất vào file `.pt`):**
   - 3 tầng tích chập thu nhỏ ảnh (`Conv 7→32→64→64, bước nhảy 2, đệm viền 1`) + gom trung bình toàn ảnh (`AdaptiveAvgPool2d(1)`) ghép thêm 2 tỷ lệ quân còn sống $[\frac{\tilde{N}_{\text{ally}}}{81}, \frac{\tilde{N}_{\text{enemy}}}{81}]$ → đặc trưng toàn cục $h_s \in \mathbb{R}^{64}$.
   - **Ông thầy của `MAPPO` (Yu et al., 2022):** Chấm điểm riêng cho từng lính dựa trên cả góc nhìn của lính đó lẫn toàn bản đồ: $V_\phi(o_i, s) = \text{MLP}_\phi([z_i \,\|\, h_s])$, có **tự co giãn thang điểm cho mượt (`ValueNorm`)**.
   - **Bộ trộn của `VDN` (Tầng 1) và `QMIX` (Tầng 3 — Đúng bài báo Rashid et al., ICML 2018):**
     - Luôn nhân mặt nạ lính sống $q^{\text{masked}}_{i,t} = m_{i,t}\, Q_i(o_{i,t}, a_{i,t})$ để lính chết ($m_i = 0$) bị loại khỏi phép trộn.
     - `VDN`: $Q_{\text{tot}} = \frac{1}{81}\sum_{i=1}^{81} m_{i,t}\, Q_i(o_{i,t}, a_{i,t})$.
     - `QMIX` (bộ trộn 2 lớp phi tuyến dùng hàm kích hoạt `ELU`, kích thước lớp ẩn `d_m = 32`, trọng số luôn không âm để bảo toàn `IGM`):
       $$W_1(s_t) = |f_{W_1}(h_s)| \in \mathbb{R}_{\ge 0}^{81 \times 32},\quad W_2(s_t) = |f_{W_2}(h_s)| \in \mathbb{R}_{\ge 0}^{32 \times 1},\quad b_1(s_t) = f_{b_1}(h_s),\quad V(s_t) = f_V(h_s)$$
       $$Q_{\text{tot}}(s_t, \mathbf{a}_t) = \text{ELU}\!\left(\left(\frac{q^{\text{masked}}_t}{81}\right)^\top W_1(s_t) + b_1(s_t)\right) W_2(s_t) + V(s_t)$$

---

### 2.3. Điểm thưởng đối xứng & 2 Van An Toàn Thực Chiến

#### 💡 Giải thích cho người chưa biết gì
- **Ví dụ thực tế trong trận 81 vs 81 cho thấy lỗi của điểm thưởng cũ:** Luật thắng là *đội nào còn nhiều quân sống hơn thì thắng*. Thế nhưng điểm thưởng của starter kit lại cho giết 1 địch `+5.0` mà chết chỉ phạt `-1.0`. Nếu **3 quân ta lao lên thí mạng (`-3.0`) để đổi lấy 1 quân địch (`+5.0`)**, sổ điểm vẫn báo **lời `+2.0`**! Kết quả là quân ta cứ lao lên đổi mạng lỗ rồi thua ngược.
- **Sửa cực gọn bằng đúng tham số sẵn có của game:** Tăng phạt chết lên **`-5.0`** ngang với thưởng giết `+5.0` (và thưởng `+0.3` cho mỗi phát đánh trúng). Khi đó hạ 1 địch (5 phát trúng + 1 phát kết liễu) cho tổng **`+6.38`**:
  - Đánh thắng tay đôi không mất quân: lời **`+6.38`** → cực thích!
  - Đổi ngang 1 quân lấy 1 quân: lời nhẹ **`+1.38`** → quân vẫn chịu tiến lên đánh chứ không sợ bỏ chạy.
  - Đổi lỗ **2 quân mình lấy 1 quân địch**: **`+6.38 - 10.0 = -3.62`** (lỗ nặng!) → lính tự khắc học cách **đánh hội đồng dứt điểm** và **lùi về ô Xanh giữ mạng** mà không cần viết thưởng thủ công cho từng ô!
- **2 "Van an toàn" lắp sẵn phòng sự cố thực tế:**
  - **Van #1 — Phá thế "2 đội đứng nhìn nhau hòa 500 lượt":** Sang Tầng 4 tự đấu, hai đội mạnh ngang nhau cùng sợ mất `-5.0` có thể đứng cách nhau 4–5 ô (vừa đủ nhìn thấy địch để ăn hết điểm dẫn đường mà đứng im không bị trừ điểm) rồi hòa hết 500 lượt! Nếu log báo trận dài trên `420` lượt hoặc hòa quá `15%`, ta mở Van #1: hạ phạt chết xuống `[-2.5, -3.5]` hoặc trừ rất nhẹ `-0.002` mỗi lượt câu giờ cộng thưởng nhẹ cuối ván cho đội nhiều quân sống hơn.
  - **Van #2 — Trợ lực khi `VDN`/`QMIX` học chậm trên 81 quân:** Vì gom thưởng của cả 81 lính vào đúng 1 con số điểm đội, nhiều lúc lính khó biết cú đánh vừa rồi có phải công của mình hay không. Nếu mở notebook mẫu `value-based-baseline` sáng Ngày 1 và chạy thử thấy `VDN`/`QMIX` tiến bộ quá chậm, ta mở Van #2: **kèm thêm một phần nhỏ (10–30%) bài tập tự chấm điểm riêng cho từng lính** giúp lính sớm biết bắn trúng địch trước khi học phối hợp đội.

#### ⚙️ Thông số chuẩn để code & trả lời vấn đáp
- **Tham số gốc truyền thẳng vào `bz.parallel_env` (bật từ Tầng 2 — không sửa bóc tách reward ở wrapper):**
  `step_reward = 0.0`, `dead_penalty = -5.0`, `attack_penalty = -0.02`, `attack_opponent_reward = +0.3`.
- **Thế năng dẫn đường tiến lại gần địch bảo toàn nghiệm tối ưu (định lý Ng et al., 1999 — `PBRS`):**
  $$F_i(o_i, o'_i) = c_{\text{app}}\big(\gamma\,\Phi(o'_i) - \Phi(o_i)\big), \qquad \Phi(o_i) = \frac{\min(\#\text{địch nhìn thấy}(o_i),\, 5)}{5} \in [0, 1], \quad \Phi(o_{\text{term}}) = 0$$
- **Kết quả Kiểm định 4 Ca Biên (Edge-Case Sanity Check):**
  1. *Chết / Kết ván:* Vì $\Phi(o) \ge 0$ ở mọi ô và $\Phi(o_{\text{term}}) = 0$, khi chết $F_i = -\Phi(o_i) \le 0$ → **không bao giờ tạo thưởng dương khi chết**.
  2. *Quân số sống giảm ($81 \to 1$):* Thưởng đội cho `VDN`/`QMIX` chia cho **hằng số cố định `81`**: $R_{\text{team},t} = \frac{1}{81}\sum_{i=1}^{81} m_{i,t} r_{i,t}$ — **cấm chia cho số quân đang sống $N_{\text{alive}}(t)$** (tránh tạo động cơ xấu để đồng đội chết cho phần thưởng trung bình của người sống tăng vọt!).
  3. *Ổn định số học:* Khóa nút ở mức `-1e4` bằng `float32`, nút đứng yên `6` luôn hợp lệ → không bao giờ sinh `NaN`/`-inf`.
  4. *Tối giản:* Tận dụng thẳng tham số sẵn có của môi trường, không hack đọc ngược reward C++.
- **Cách tính học từng họ & Công thức 2 Van an toàn:**
  - `MAPPO`: pha `80%` thưởng cá nhân + `20%` thưởng trung bình đội ($r_{i,t}^{\text{MAPPO}} = 0.8\, r_{i,t} + 0.2\, R_{\text{team},t}$), dùng phép chia công ngược (`GAE`, $\gamma=0.99, \lambda=0.95$) có che lính chết và **ước lượng tiếp phần điểm tương lai cho lính còn sống khi hết 500 lượt (`truncation bootstrap`)**.
  - `VDN`/`QMIX`: học trên $R_{\text{team},t}$ bằng cách **tự kiểm chứng 2 lượt tránh chấm điểm ảo (`Double-DQN`)**, cập nhật bản sao chuẩn từ từ cho đỡ rung (`Polyak target`, $\tau = 0.005$), dùng mục tiêu 1 bước ở Tầng 1 và gộp thưởng 3 bước ($n=3$) từ Tầng 3.
  - *Van #1 (kích hoạt nếu Tầng 4 có `mean_len > 420` hoặc `draw_rate > 15%`):* hạ `dead_penalty ∈ [-2.5, -3.5]` hoặc đặt `step_reward = -0.002` + thưởng nhẹ cuối ván $+1.5 \cdot \Delta N_T / 81$ cho lính sống ở bước cuối.
  - *Van #2 (kích hoạt nếu `VDN`/`QMIX` học chậm):* cộng thêm loss phụ trợ cá nhân $\mathcal{L} = \mathcal{L}_{\text{VDN/QMIX}} + \lambda_{\text{aux}}\,\mathcal{L}_{\text{IQL}}$ với $\lambda_{\text{aux}} \in [0.1, 0.3]$ *(ghi rõ thành 1 thí nghiệm đối chứng trong báo cáo nếu dùng)*.

---

### 2.4. Ngân sách 56 Phút Theo Đồng Hồ Thật & Quy Tắc Chống Học Vẹt

#### 💡 Giải thích cho người chưa biết gì
- **Điều khiển mọi thứ theo đồng hồ thật thay vì đếm số vòng:** Kaggle lúc cấp máy nhanh, lúc cấp máy chậm hơn 30%. Nếu đặt lịch *"chạy đủ 500 vòng mới tự đấu"*, gặp máy chậm sẽ hết giờ trước khi kịp bước vào tự đấu! Do đó mọi bước giảm tốc độ học hay chuyển pha tự đấu đều tính theo **tỷ lệ thời gian đồng hồ đã chạy** ($\rho = \text{giây đã trôi} / \text{tổng giây}$).
- **Khóa cứng 56 phút & Không để chấm thử cắn mất giờ học:** Ta chốt **14 phút cho `Easy` + 42 phút cho `Hard` = 56 phút** (dư 4 phút đệm dưới trần 60 phút để không bao giờ bị quá giờ lúc giảng viên chạy lại). Trong 56 phút đó, ta **tuyệt đối không chạy hàng chục ván đánh thử làm mất 5–10 phút GPU**; ở 20% thời gian cuối ta giảm tốc độ học thật êm để lấy bản lưu cuối ổn định nhất — và **cấm tuyệt đối dùng `base_policy_hard.pt` để lựa chọn bản lưu lúc train**.

#### ⚙️ Thông số chuẩn để code & trả lời vấn đáp
- **Phân bổ thời gian cứng:** `EASY_SEC = 840` (14 phút, 25%) và `HARD_SEC = 2520` (42 phút, 75%); tổng `3,360 giây` (56.0 phút). Bản đồ `Hard` học độc lập từ đầu (không chép trọng số từ `Easy` để giữ so sánh công bằng giữa `Hard → Hard` và `Easy → Hard`). Tự thoát vòng lặp sớm khi thời gian còn lại nhỏ hơn `1.5 ×` thời gian trung bình 1 vòng.
- **Tách rạch ròi 3 dải hạt giống (không rò rỉ dữ liệu chấm):** Dải tập luyện (`seed ≥ 10_000`), dải chọn siêu tham số nội bộ (`VAL_SEED = 900_000`), dải chấm nộp chính thức (`EVAL_SEED = 2026_12_16`).
- **Tập 3 bot kiểm định nội bộ $\mathcal{B}_{\text{val}}$** (viết bằng luật ngắn ~35 dòng Python, **chỉ đánh ngoài giờ train** trong Ngày 1–5 để kiểm tra độ tổng quát): *(1) Bot lao thẳng dồn đánh địch yếu máu (`FocusRusher`)*, *(2) Bot chạy vào chiếm giữ ô Xanh (`ZoneHolder`)*, *(3) Bot thấp máu tự lùi 2 ô (`LowHPKiter`)*.

---

### 2.5. Nguyên tắc Sửa Trực Tiếp trên Đúng Form 2 Notebook Mẫu (Không Tự Thêm Cell Mới)

Nhóm mở trực tiếp từ 2 notebook mẫu của giảng viên (`policy-based-baseline` cho `A_policy_based.ipynb` và `value-based-baseline` cho `A_value_based.ipynb`), giữ nguyên cấu trúc ô và chuẩn nộp bài của thầy — chỉ nâng cấp gọn gàng bên trong **5 phần có sẵn**:

| Phần sẵn có trong Notebook mẫu | Chỉnh sửa cụ thể theo 4 Tầng (Không tự đẻ thêm cell lạ) |
| :--- | :--- |
| **1. Phần Cài đặt & Cấu hình** | Thêm lệnh khóa mỗi bàn cờ chỉ dùng 1 luồng CPU (`OMP_NUM_THREADS=1`, đặt trước khi gọi game), chỉnh ngân sách tập luyện cứng thành `14 phút Easy + 42 phút Hard = 56 phút`, và cập nhật tham số điểm thưởng (ở Tầng 2). |
| **2. Phần Máy chấm chính thức** *(Giữ nguyên 100%)* | Tuyệt đối không sửa đổi `Policy`, `RandomPolicy`, `TorchPolicy`, `load_policy`, `run_episode`, `evaluate`, `EVAL_SEED` của giảng viên. |
| **3. Phần Mạng nơ-ron & Xuất `.pt`** | Nâng cấp mạng theo từng tầng: khóa tay nút vô nghĩa ở Tầng 2, thay "đôi mắt mới" (`ResConv`) và bộ trộn 2 lớp (`QMIX`) ở Tầng 3; bọc phép chia nhiệt độ `0.02` (ở số thực `32-bit`) cho nhánh Value-Based để máy chấm không bốc thăm bừa bãi. |
| **4. Phần Thu thập dữ liệu & Vòng lặp huấn luyện** | Nâng lên 4 bàn cờ song song qua ống truyền dữ liệu chuẩn của Python (`mp.Pipe`, nén ảnh 1 byte cho nhẹ), dùng sổ nén 1 byte (`Uint8RingBuffer`) cho `VDN`/`QMIX`, điều khiển lịch học theo % đồng hồ $\rho$, và bật tự đấu + kho bản sao quá khứ ở Tầng 4 (tuyệt đối không nạp `base_policy_hard.pt`). |
| **5. Phần Đánh giá chính thức, Nhật ký & Vẽ biểu đồ/GIF** | Giữ đúng chuẩn chạy 240 ván và xuất `results_A.json` của giảng viên; ghi thêm file nhật ký `.jsonl` và vẽ bổ sung các chỉ số chiến thuật vùng hồi máu / dồn hỏa lực / độ lệch chuyển giao (`Easy → Hard`) phục vụ báo cáo IEEE. |

### 2.6. Những hướng chủ động BỎ QUA (Để code gọn, ít lỗi & kịp 7 ngày)
1. **Bỏ qua mọi file `.pt` có sẵn từ bên ngoài lúc train** (cả `base_policy_hard.pt` lẫn file `.pt` của notebook kia) → tuyệt đối không phạm luật thi.
2. **Bỏ qua bộ nhớ chia sẻ thô tự chế (`SharedMemVecEnv`):** Rất dễ rò rỉ bộ nhớ và treo máy Kaggle; dùng ống truyền chuẩn của Python (`mp.Pipe`) gửi ảnh nén 1 byte (~110 KB/bước/bàn) chỉ tốn chưa tới 0.05 ms và cực dễ sửa lỗi.
3. **Bỏ qua mạng có trí nhớ ẩn (`GRU` / `LSTM`) trong file `.pt`:** Máy chấm chạy 50 ván liên tiếp không xóa trí nhớ giữa các ván và số lính đưa vào có thể thay đổi → giữ bộ não phản xạ trực tiếp theo ảnh hiện tại để không bao giờ sập lỗi.
4. **Bỏ qua `QTRAN`, `QPLEX`, `HAPPO`, `MADDPG`, `COMA` và biến thể lai tự đặt tên:** Quá nặng cho 56 phút hoặc khó bảo vệ lý thuyết bài báo gốc ở vòng vấn đáp (25%).
5. **Bỏ qua kỹ thuật ưu tiên bốc bài theo cây (`PER SumTree`) và thưởng thủ công từng ô Zone:** `PER` chậm trên CPU Python; thưởng thủ công từng ô dễ đẻ lỗi thưởng chết, trong khi phạt chết `-5.0` tự nhiên buộc lính biết giữ mạng và tận dụng ô Xanh.

---

## PHẦN 3. LỘ TRÌNH PHÂN TẦNG THEO DELTA (CẦM TAY CHỈ VIỆC TỪ DỄ → KHÓ)

Mỗi tầng dưới đây chỉ mở khóa đúng **1 nút thắt cốt lõi** của tầng trước và sửa gọn bên trong 5 phần sẵn có của 2 notebook mẫu (không thêm cell lạ). Từng bước viết ngắn gọn theo đúng 4 ý: **(1) Làm cụ thể**, **(2) Sửa ở đâu trong notebook mẫu**, **(3) Trị bệnh gì của quân lính**, **(4) Nhìn màn hình biết ĐẠT hay LỖI**.

---

### TẦNG 1 — Chạy Thông Notebook Mẫu, Tăng Tốc 4 Bàn Cờ & Chặn 3 Lỗi Chết Người (Ngày 1 – Ngày 2)
> **Tình huống mở đầu:** 2 notebook mẫu của giảng viên (`MAPPO` và `VDN`) đã có sẵn cấu trúc chạy và máy chấm chuẩn, nhưng còn 3 điểm yếu chết người: *(1)* chạy 1 bàn cờ quá chậm (~180 lượt/giây), *(2)* dễ tràn RAM Kaggle nếu lưu nhiều dữ liệu `VDN`, và *(3)* file `.pt` của `VDN` có thể bị biến thành đi ngẫu nhiên khi máy chấm `load_policy()` bốc thăm xác suất.

- **Bước 1 — Chạy kiểm tra nguyên trạng 2 notebook mẫu & Khóa đồng hồ 56 phút:**
  - *Làm cụ thể:*
    - Mở chạy thử bản gốc của cả 2 notebook mẫu ở chế độ ngắn (5–10 phút) để quen từng đoạn code và lấy điểm mốc đầu tiên.
    - Chỉnh phần cấu hình thời gian sẵn có thành **14 phút `Easy` + 42 phút `Hard` = 56 phút** (chừa 4 phút đệm dưới trần 60 phút), đồng thời cho các lịch giảm tốc độ học chạy theo **% đồng hồ thực $\rho$**.
    - Giữ nguyên 100% máy chấm và định dạng xuất `results_A.json` của giảng viên; bảo đảm `base_policy_hard.pt` chỉ nằm ở phần Đánh giá cuối notebook.
  - *Sửa ở đâu trong notebook mẫu:* **Phần Cài đặt & Cấu hình** và **Phần Vòng lặp huấn luyện**.
  - *Trị bệnh gì:* Chắc chắn không phá form nộp bài của thầy, không bao giờ quá trần 60 phút và có ngay số mốc đối chứng.
  - *ĐẠT / LỖI:* **ĐẠT** khi cả 2 notebook mẫu chạy thông từ đầu đến cuối, xuất đủ 2 file `.pt` và `results_A.json`. **LỖI** nếu báo thiếu thư viện hoặc sai đường dẫn → gắn lại đúng dataset `battle-zones` và model `base-policy` trên Kaggle.
- **Bước 2 — Tăng tốc 4 bàn cờ song song & Chặn tràn RAM / Hỏng file `.pt`:**
  - *Làm cụ thể:*
    - Thêm dòng khóa mỗi bàn cờ dùng 1 luồng CPU (`OMP_NUM_THREADS=1`) đặt ngay trước lệnh gọi thư viện game.
    - Nâng vòng chạy 1 bàn cờ trong hàm tập luyện lên **4 bàn cờ chạy song song** qua ống truyền dữ liệu chuẩn của Python (`mp.Pipe`), nén ảnh về số nguyên 1 byte trước khi gửi cho nhẹ.
    - *Với notebook `MAPPO`:* Kiểm tra ông thầy nhìn toàn bản đồ (`Critic`) đã có tự co giãn thang điểm cho mượt (`ValueNorm`), phép chia công ngược về các bước trước (`GAE`) che lính đã chết và ước lượng tiếp phần điểm tương lai ở bước 500 (`truncation bootstrap`) chưa — thiếu phần nào bổ sung gọn ngay trong hàm tập luyện.
    - *Với notebook `VDN`:* Đổi bộ nhớ sang **cuốn sổ lưu 40.000 lượt đánh nén bằng số nguyên 1 byte** (`Uint8RingBuffer`, cố định ~4.4 GB RAM); dùng chia hằng số `81`, tự kiểm chứng 2 lượt tránh chấm điểm ảo (`Double-DQN`) và cập nhật bản sao chuẩn từ từ cho đỡ rung (`Polyak target`); bọc sẵn **phép chia nhiệt độ `0.02`** bên trong hàm xuất `.pt` và thử chạy êm với nhóm 1, 17, 81 lính.
  - *Sửa ở đâu trong notebook mẫu:* **Phần Cài đặt & Cấu hình**, **Phần Mạng nơ-ron & Xuất `.pt`** và **Phần Thu thập dữ liệu & Vòng lặp huấn luyện**.
  - *Trị bệnh gì:* Tăng gấp ~3 lần lượng lượt đánh trong 56 phút, chặn đứng sập RAM Kaggle và chặn lỗi file `.pt` của `VDN` biến thành đi ngẫu nhiên dưới `load_policy()`.
  - *ĐẠT / LỖI:* **ĐẠT** khi tốc độ đạt **≥ 500 lượt môi trường/giây**, RAM đứng yên dưới 12 GB, và cả 2 file `.pt` nạp bằng `load_policy()` đều **thắng ≥ 95% đội đi bừa**. **LỖI** nếu chậm < 300 lượt/giây → kiểm tra lại đã đặt `OMP_NUM_THREADS=1` *trước* dòng `import battle_zones` chưa; nếu `VDN` chấm qua `load_policy()` tụt xuống 10% → kiểm tra phép chia nhiệt độ `0.02`; nếu `VDN` học quá chậm sau 15 phút → mở thử **Van #2** (cộng thêm 10–30% bài tập chấm điểm riêng từng lính).
- **Bước Kiểm Tra (Chốt Tầng 1):** Tốc độ ≥ 500 lượt/giây, cả 2 đội nạp lại bằng `load_policy()` đều thắng **≥ 95% đội đi bừa** trên dải hạt giống nội bộ (`VAL_SEED`, 30 ván `hard`), chênh lệch trước và sau đóng gói `.pt` ≤ 3%. Ghi lại điểm mốc khi chấm thử với `base_policy_hard.pt` (chỉ chấm) và 3 bot nội bộ $\mathcal{B}_{\text{val}}$.
- **Đóng góp Báo cáo & Vấn đáp:** Bảng đo tăng tốc (1 bàn cờ vs. 4 bàn cờ có/không khóa `OMP_NUM_THREADS=1`), mốc so sánh sạch cho câu hỏi nghiên cứu #1 (`MAPPO` vs. `VDN` trên cùng mặt bằng), và bằng chứng thực nghiệm vai trò sống còn của phép chia nhiệt độ `0.02`.

---

### TẦNG 2 — Khóa Nút Đánh Trượt & Dạy Lính Biết Quý Mạng (Sáng Ngày 3)
> **Tình huống sau Tầng 1:** Quân mình đã chạy nhanh và thắng đội đi bừa ≥ 95%, nhưng đem chấm thử với `base_policy_hard.pt` thì lộ ngay 2 tật "ngố": *(1)* cứ chém vào khoảng không/đồng đội mất lượt, và *(2)* lao lên đổi 3 quân mình lấy 1 quân địch nên cuối trận thua quân số.

- **Bước 1 — Chạy bài test 10 dòng xác nhận 8 hướng đánh (BẮT BUỘC trước khi khóa nút):**
  - *Làm cụ thể:*
    - Đặt 1 lính Đỏ và 1 lính Xanh (đã lật gương) đứng kề địch ở đủ 8 ô xung quanh.
    - Chạy hàm kiểm tra nút hợp lệ, rồi thử bấm thật từng hướng được mở vào game xem có trúng địch và trừ đúng `2.0` máu hay không.
  - *Sửa ở đâu trong notebook mẫu:* Chạy kiểm tra nhanh trên bản nháp trước khi dán vào **Phần Mạng nơ-ron & Xuất `.pt`** của cả 2 notebook mẫu.
  - *Trị bệnh gì:* Chặn lỗi cực nguy hiểm là nhầm hàng với cột `(y, x)` hoặc sai chiều lật gương (nếu nhầm sẽ khóa luôn đúng nút đánh trúng địch!).
  - *ĐẠT / LỖI:* **ĐẠT** khi bài test báo trúng đủ 8/8 hướng cho cả Đỏ và Xanh. **LỖI** nếu trượt dù chỉ 1 hướng → dừng lại sửa ngay bảng tọa độ `(6 + dy, 6 + dx)` trước khi sang Bước 2.
- **Bước 2 — Gắn khóa tay nút vô nghĩa & Chỉnh phạt chết về `-5.0`:**
  - *Làm cụ thể:*
    - Gắn lớp khóa nút vô nghĩa (che nút cấm bằng `-10.000` ở dạng số thực `32-bit`, luôn mở nút đứng yên `6`) ngay bên trong hàm `forward(obs)` của cả 2 đội.
    - Đổi tham số môi trường trong cấu hình sang phạt chết `-5.0`, thưởng đánh trúng `+0.3`, thưởng mỗi bước `0.0` và thế năng tiếp cận bị chặn `[0, 1]` (như Mục 2.3). Giữ nguyên mạng CNN cũ và đối thủ đi bừa.
  - *Sửa ở đâu trong notebook mẫu:* **Phần Cài đặt & Cấu hình** và **Phần Mạng nơ-ron & Xuất `.pt`** (chỉ ~25 dòng dùng chung cho cả 2 notebook).
  - *Trị bệnh gì:* Triệt tiêu hoàn toàn lượt chém hụt và dạy lính biết trân trọng sinh mạng 1-đổi-1 đúng theo công thức điểm $S_B$.
  - *ĐẠT / LỖI:* **ĐẠT** khi tỷ lệ đánh hụt về đúng **0.0%**, tỷ số hạ gục/tử vong (`K/D`) tăng tối thiểu **+30%**, và điểm $S_B$ trước `base_policy_hard.pt` (chỉ chấm) + 3 bot nội bộ tăng rõ so với Tầng 1. **LỖI** nếu lính sợ chết đến mức đứng im không chịu đánh → kiểm tra hệ số dẫn đường tiến lại gần địch (`c_app`) có bị đặt bằng 0 không, hoặc hạ nhẹ phạt chết xuống `-3.5`.
- **Bước Kiểm Tra (Chốt Tầng 2):** Đánh trượt = **0.0%**, thắng đội đi bừa ≥ 98%, điểm $S_B$ trước `base_policy_hard.pt` (chỉ chấm) và $\mathcal{B}_{\text{val}}$ tăng đồng loạt ở cả 2 đội.
- **Đóng góp Báo cáo & Vấn đáp:** Thí nghiệm đối chứng (Ablation) chứng minh hiệu quả của hàm thưởng đối xứng khớp $S_B$ và khóa nút theo vật lý game; tự động ghi thêm chỉ số tỷ lệ đánh trượt và tỷ số `K/D`.

---

### TẦNG 3 — Thay "Đôi Mắt Chống Học Vẹt" & Nâng `VDN` Lên `QMIX` (Chiều Ngày 3 – Sáng Ngày 4)
> **Tình huống sau Tầng 2:** Quân mình đã hết đánh trượt và biết quý mạng, nhưng khi mang đội học ở bản đồ `Easy` sang đánh `Hard` bị tụt điểm mạnh do mạng CNN trải phẳng cũ học vẹt vị trí cố định; đồng thời đội `VDN` chỉ cộng đều 81 con nên chưa tận dụng bản đồ toàn cục để phối hợp.

- **Bước 1 — Thay "đôi mắt mới" tách cận cảnh `5×5` & bao quát `13×13` cho cả 2 đội:**
  - *Làm cụ thể:*
    - Đổi phần thân CNN cũ trong 2 notebook mẫu sang kiến trúc khối nối tắt (`ResBlock`) tách 2 nhánh cận cảnh + bao quát (Mục 2.2).
    - Nâng ông thầy của `MAPPO` lên dùng bộ đọc toàn bản đồ gọn nhẹ mới.
  - *Sửa ở đâu trong notebook mẫu:* **Phần Mạng nơ-ron & Xuất `.pt`** (TV2 viết xong gửi cho TV3 dán chung).
  - *Trị bệnh gì:* Trị bệnh học vẹt tọa độ bản đồ `Easy`, giúp lính phản xạ tốt khi vị trí ô Đỏ/Xanh thay đổi ngẫu nhiên trên `Hard`.
  - *ĐẠT / LỖI:* **ĐẠT** khi tốc độ tập không giảm quá 15% so với Tầng 2 và kết quả chuyển giao `Easy → Hard` cải thiện rõ. **LỖI** nếu tốc độ tụt mạnh → kiểm tra số kênh tích chập không vượt quá 64.
- **Bước 2 — Nâng `VDN` lên `QMIX` (bộ trộn 2 lớp nhìn toàn bản đồ) + nhìn trước 3 bước:**
  - *Làm cụ thể:*
    - Thay phép cộng đều `VDN` bằng bộ trộn 2 lớp phi tuyến có trọng số luôn không âm của `QMIX` (đọc toàn bản đồ `env.state()`, có che lính đã chết).
    - Đổi cách tính điểm mục tiêu từ 1 bước sang **gộp phần thưởng của 3 lượt đánh liên tiếp ($n=3$)** ngay trên cuốn sổ nén 1 byte.
  - *Sửa ở đâu trong notebook mẫu:* **Phần Mạng nơ-ron & Xuất `.pt`** và **Phần Vòng lặp huấn luyện** của `A_value_based.ipynb`.
  - *Trị bệnh gì:* Giúp đội Value-Based hiểu thế trận cả bản đồ để ưu tiên lính ở điểm nóng và truyền tín hiệu hạ gục/hồi máu nhanh gấp 3 lần.
  - *ĐẠT / LỖI:* **ĐẠT** khi điểm đội $Q_{\text{tot}}$ tăng êm (không vọt lên hàng nghìn) và `QMIX` đánh hơn điểm `VDN` Tầng 2. **LỖI** nếu điểm bị bùng nổ hoặc rung mạnh → kiểm tra đã chia hằng số `/ 81` trước khi trộn và đã chặn độ lớn bước sửa (`max_grad_norm`) chưa; nếu vẫn học chậm thì mở **Van #2** (cộng thêm 20% bài tập chấm điểm riêng từng lính).
- **Bước Kiểm Tra (Chốt Tầng 3):** `QMIX` vượt `VDN` Tầng 2 tối thiểu **+0.05 điểm $S_B$** trước `base_policy_hard.pt` (chỉ chấm) và $\mathcal{B}_{\text{val}}$; bài test `Easy → Hard` giữ thắng ≥ 90% đội đi bừa và tăng điểm trước `base_policy_hard.pt`.
- **Đóng góp Báo cáo & Vấn đáp:** Trả lời câu hỏi nghiên cứu #2 (`VDN` vs. `QMIX` và khả năng tổng quát `Easy → Hard`); chạy thêm 1 thí nghiệm tắt 2 kênh ô Đỏ/Xanh (`obs[..., 5:7] = 0`) theo đúng yêu cầu báo cáo.

---

### TẦNG 4 — Tự Đấu Với Chính Mình & Kho Bản Sao Quá Khứ (Chiều Ngày 4 – Ngày 5, Mức SOTA)
> **Tình huống sau Tầng 3:** Quân mình đã có đôi mắt tốt và bộ não phối hợp chuẩn, nhưng do bị cấm tập đánh với `base_policy_hard.pt`, cả 2 đội suốt Tầng 1–3 chỉ tập đánh với đội đi bừa (`RandomPolicy`) nên vẫn chưa biết chống lại đối thủ biết dàn hàng, tập trung hỏa lực và chiếm ô Xanh ở Subtask B.

- **Bước 1 — Đổi đối thủ trong hàm train sang Tự đấu & Kho bản sao quá khứ (`PFSP-Lite`) theo đồng hồ $\rho$:**
  - *Làm cụ thể:*
    - **15% thời gian đầu:** vẫn cho đánh 100% đội đi bừa để nhanh biết hạ địch, rồi chụp lại phiên bản đầu tiên cất vào kho đối thủ.
    - **85% thời gian còn lại:** cứ sau mỗi `8%` thời gian lại chụp thêm 1 phiên bản cất vào kho (giữ tối đa 8 bản sao); bản sao nào mà quân ta đang thua nhiều nhất sẽ được bốc ra đấu lại nhiều nhất (`PFSP-Lite`).
    - Chia 4 bàn cờ song song: đội **`MAPPO`** dùng `50% tự đấu bản mới nhất + 40% bản sao quá khứ + 10% đội đi bừa` (chống quên bài cơ bản); đội **`QMIX`** dùng `60% bản sao quá khứ + 25% tự đấu mới nhất + 15% đội đi bừa` và thu sổ nén còn `35.000` lượt để dữ liệu cũ trôi ra nhanh.
  - *Sửa ở đâu trong notebook mẫu:* **Phần Thu thập dữ liệu & Vòng lặp huấn luyện** (TV2 viết khung kho đối thủ trước rồi gửi cho TV3 dùng chung).
  - *Trị bệnh gì:* Phá vỡ trần sức mạnh khi bị cấm tập đánh với baseline của giảng viên; tự rèn chiến thuật dàn quân, đánh hội đồng và tranh ô Xanh.
  - *ĐẠT / LỖI:* **ĐẠT** khi tỷ lệ thắng bản sao cũ lên 70–90% rồi kéo về ~50% mỗi khi nạp bản sao mới hơn. **LỖI** nếu log báo độ dài trận trung bình **> 420 lượt** hoặc tỷ lệ hòa **> 15%** (dính bệnh "2 đội đứng nhìn nhau hòa 500 lượt"!) → **mở ngay Van #1** (hạ phạt chết về `[-2.5, -3.5]` hoặc thêm `step_reward = -0.002` + thưởng nhẹ cuối ván).
- **Bước 2 — Gom kinh nghiệm cả 2 bên Đỏ & Xanh (`Dual-Side Rollout`) cho `MAPPO` & Chỉnh nút chắc tay:**
  - *Làm cụ thể:*
    - Trong các bàn cờ `MAPPO` tự đấu với chính mình, gom luôn bài học của **cả phe Đỏ lẫn phe Xanh** (vì game đã tự lật gương sẵn) để nhân đôi kinh nghiệm miễn phí!
    - Ở **20% thời gian cuối**, giảm tốc độ học thật êm để lấy bản lưu cuối ổn định (tuyệt đối không chạy chấm thử tốn giờ train và không dùng `base_policy_hard.pt` chọn bản lưu).
    - Sau khi hết giờ train, mới thử 4 mức độ chắc tay `{0.3, 0.5, 0.75, 1.0}` trên 3 bot nội bộ $\mathcal{B}_{\text{val}}$ cho `MAPPO` rồi chốt file `.pt`.
  - *Sửa ở đâu trong notebook mẫu:* **Phần Vòng lặp huấn luyện** và **Phần Xuất `.pt`** của `A_policy_based.ipynb`.
  - *Trị bệnh gì:* Nhân đôi hiệu quả của 42 phút train `Hard` cho đội chủ lực và giảm lỗi bấm trượt ngẫu nhiên khi ra thi thật.
  - *ĐẠT / LỖI:* **ĐẠT** khi mỗi lần cập nhật `MAPPO` có gần gấp đôi dữ liệu mà tốc độ chạy bàn cờ gần như không chậm đi.
- **Bước Kiểm Tra (Chốt Tầng 4 — Đạt chuẩn đi thi Subtask B):**
  - Cho Tầng 4 đấu trực tiếp 50 ván `hard` với chính bản Tầng 3 → phải **thắng ≥ 75%**.
  - Đem chấm thử (chỉ chấm, chưa bao giờ dùng lúc train!) với **`base_policy_hard.pt`** và **3 bot nội bộ $\mathcal{B}_{\text{val}}$**: đội chủ lực đạt **thắng ≥ 80–90% (điểm $S_B \ge 0.82$) trước `base_policy_hard.pt`**, trung bình **≥ 0.75** trên 3 bot nội bộ (không bot nào dưới `0.60`), và **thắng 100% đội đi bừa**. *(Nếu đến Ngày 4–5 vẫn thắng dưới 85% `base_policy_hard.pt`, bật thêm Bộ 3 Vũ khí Dự phòng ở Phần 5).*
- **Đóng góp Báo cáo & Vấn đáp:** Trả lời câu hỏi nghiên cứu #3 (sức mạnh tự tiến hóa bằng tự đấu khi không được đụng baseline lúc train) + Bảng nhiệt đối đầu chéo giữa các thế hệ Tầng 1 → Tầng 4 và `base_policy_hard.pt`.

---

### Ghi Nhật Ký & Phân Tích Chiến Thuật (Gắn gọn trong phần Đánh giá / Vẽ biểu đồ sẵn có — không thêm cell rườm rà)
Viết gọn trong ~80–90 dòng gắn trực tiếp vào phần Đánh giá / Vẽ biểu đồ cuối của notebook mẫu để tự động xuất `tactical_metrics.json` và 1 bảng ảnh tổng hợp `analysis_dashboard.png` (nét 300 DPI dán thẳng vào báo cáo IEEE):
1. **Cách lính dùng ô Xanh / ô Đỏ (`Zone Economy`):** Tỷ lệ % thời gian đứng trên ô Xanh, ô Thường, ô Đỏ tách theo lúc thấp máu (`HP ≤ 40%`) vs. lúc khỏe (`HP > 40%`) → chứng minh lính tự biết lùi về ô Xanh hồi máu.
2. **Chất lượng giao tranh (`Micro-Combat`):** Chỉ số dồn hỏa lực đánh chung 1 mục tiêu, tỷ lệ chuyển đòn đánh thành hạ gục, và tỷ lệ chết oan trên ô Đỏ.
3. **Diễn biến quân số theo thời gian (`Survival Curves`):** Đường cong số quân sống trung bình của 2 đội từ bước `0 → 500` qua 50 ván `hard`.
4. **Giải thích độ lệch `Easy → Hard` (`Transfer Gap Breakdown`):** Phân nhóm 50 bản đồ `hard` theo việc trung tâm có ô Đỏ hay ô Xanh để giải thích bằng số liệu vì sao đội học trên `Easy` hụt hơi khi trung tâm xuất hiện ô Xanh.

---

## PHẦN 4. KẾ HOẠCH GIAO VIỆC 7 NGÀY CHO 3 THÀNH VIÊN & QUẢN TRỊ RỦI RO

### 4.1. Phân vai cực rõ cho 3 thành viên (Đọc phát biết ngay việc của mình)

| Thành viên | Hình ảnh vai trò dễ nhớ | Tài khoản Kaggle | Việc sau ngày 08/12 |
| :--- | :--- | :---: | :--- |
| **TV1** | **Người phụ trách "Tăng tốc 4 bàn cờ, Kiểm định, Đối chứng & Biểu đồ"**<br>*(Không phải dựng khung mới hay code thuật toán RL! Lo tải & kiểm tra 2 notebook mẫu, viết sẵn đoạn chạy 4 bàn cờ song song qua ống truyền dữ liệu chuẩn (`mp.Pipe` + `OMP_NUM_THREADS=1`), viết 3 bot kiểm định nội bộ và hàm test file `.pt` để TV2 & TV3 dán gọn vào 2 notebook mẫu; từ Ngày 3–6 chạy thí nghiệm đối chứng, vẽ biểu đồ chiến thuật gắn vào phần đánh giá sẵn có, ghép `results_A.json` và kiểm tra chéo bài 2 bạn kia).* | **Acc #1**<br>*(Đo tốc độ, chạy thí nghiệm so sánh & kiểm tra chéo bản chạy)* | Chấm Subtask B theo hướng dẫn của giảng viên (09–12/12), xuất biểu đồ đẹp cho báo cáo và viết phần *Đặt vấn đề, Quy trình thí nghiệm & Phân tích chiến thuật*. |
| **TV2** | **Người nuôi đội quân chủ lực `MAPPO`**<br>*(Mở thẳng notebook mẫu `policy-based-baseline` của giảng viên, giữ nguyên form và nâng cấp tuần tự Tầng 1 → Tầng 4 tự đấu. Viết trước phần khóa nút vô nghĩa, "đôi mắt mới" và kho tự đấu để gửi TV3 dùng chung).* | **Acc #2**<br>*(Tập luyện, tinh chỉnh & chạy Commit `A_policy_based.ipynb`)* | Chạy bổ sung thí nghiệm cho `MAPPO` nếu cần và viết phần *Thuật toán MAPPO, Tự đấu & Thảo luận Subtask B*. |
| **TV3** | **Người nuôi đội quân thứ hai `VDN → QMIX`**<br>*(Mở thẳng notebook mẫu `value-based-baseline` của giảng viên; **tận dụng lại toàn bộ phần khóa nút, điểm thưởng, "đôi mắt mới" và kho tự đấu của TV2** để không code trùng — chỉ tập trung vào cuốn sổ nén 1 byte, phép chia nhiệt độ `0.02` và bộ trộn `VDN → QMIX`).* | **Acc #3**<br>*(Tập luyện, tinh chỉnh & chạy Commit `A_value_based.ipynb`)* | Chạy thí nghiệm `VDN vs QMIX` & tắt 2 kênh ô Đỏ/Xanh; viết phần *Lý thuyết VDN/QMIX, Chia công & Hạn chế*. |

### 4.2. Lịch trình 7 Ngày & Đúng 3 Lần Họp Ghép Hàng Bắt Buộc

Cả nhóm chỉ cần **đúng 3 lần họp ngắn** nhưng bắt buộc phải có mặt đủ cả 3 người:
- **🤝 Lần họp #1 — 21:00 Ngày 1 (Ghép đoạn chạy 4 bàn cờ song song vào đúng form 2 notebook mẫu):** Cả 3 ghép đoạn chạy 4 bàn cờ song song của TV1 vào thẳng 2 notebook mẫu của TV2 và TV3, đồng thời chốt chung định dạng ghi nhật ký `.jsonl`; từ sáng Ngày 2, TV2 và TV3 chạy song song không vướng nhau.
- **🤝 Lần họp #2 — 20:00 Ngày 5 (Đấu loại chọn đội quân đi thi Subtask B):** Mang file `.pt` mạnh nhất của TV2 và TV3 ra đấu chéo với nhau, với 3 bot nội bộ và với `base_policy_hard.pt` (chỉ chấm điểm) để chốt đúng 1 đại diện đi thi Subtask B.
- **🤝 Lần họp #3 — 15:00–17:30 Ngày 7 (Họp "tráo vai" ôn Vấn đáp cá nhân 25%):** TV2 tự giảng lại toàn bộ cách hoạt động của đội `QMIX` (bài TV3); TV3 tự giảng lại toàn bộ đội `MAPPO` (bài TV2); TV1 hỏi xoáy cả hai về luật game và 4 ca biên để chắc chắn cả 3 đều tự tin ăn trọn 25% Vấn đáp!

| Ngày | Mục tiêu | Việc chạy song song trên 3 máy Kaggle (bám thẳng 2 notebook mẫu, có quỹ sửa lỗi) | Mốc chốt cuối ngày |
| :--- | :---: | :--- | :--- |
| **Ngày 1** *(T4 02/12)* | **Khởi động Tầng 1** + **🤝 Họp #1** | Cả 3 tải & chạy thử bản gốc 2 notebook mẫu (5–10p). TV1 viết đoạn **4 bàn cờ song song (`mp.Pipe` + `OMP_NUM_THREADS=1`)** + **3 bot kiểm định nội bộ** + **bài test `.pt`**; TV2 rà soát `MAPPO` mẫu + viết bài test 8 hướng; TV3 viết sổ nén 1 byte + phép chia nhiệt độ `0.02`. **21:00 Họp #1 ghép 4 bàn cờ vào thẳng 2 notebook mẫu.** | 2 notebook mẫu chạy được với 4 bàn cờ ≥ 500 lượt/giây, giữ đúng nguyên form mẫu. |
| **Ngày 2** *(T5 03/12)* | **Chốt sạch Tầng 1** | Hoàn thiện & sửa sạch lỗi **Tầng 1** trên cả 2 notebook mẫu (khóa đồng hồ 56 phút, mặt nạ lính chết, sổ nén 1 byte, nhiệt độ `0.02`); TV1 viết đoạn vẽ biểu đồ phân tích chiến thuật gắn gọn vào phần Đánh giá / Vẽ biểu đồ sẵn có. | Cả 2 đội chấm qua `load_policy()` thắng bot đi bừa ≥ 95%, RAM < 12 GB. |
| **Ngày 3** *(T6 04/12)* | **Tầng 2** & mở **Tầng 3** | *Sáng:* TV2 & TV3 chạy pass bài test 8 hướng rồi cùng bật khóa nút vô nghĩa + phạt chết `-5.0` (~25 dòng dùng chung) ngay trong 2 notebook mẫu.<br>*Chiều–Tối:* TV2 viết "đôi mắt mới" gửi cho TV3 dán chung; TV3 lắp bộ trộn `QMIX` + nhìn trước 3 bước; TV1 chạy đối chứng Tầng 1 vs Tầng 2 trên Acc #1. | Đánh trượt = 0%, tỷ số `K/D` tăng mạnh; code Tầng 3 chạy thông vòng đầu. |
| **Ngày 4** *(T7 05/12)* | **Chốt Tầng 3** & viết **Tầng 4** | *Sáng (Quỹ sửa lỗi Tầng 3):* Kiểm tra điểm `QMIX` tăng êm không bị nổ; kiểm tra độ chuyển giao `Easy → Hard` của đôi mắt mới.<br>*Chiều–Tối:* TV2 viết kho tự đấu quá khứ + thu dữ liệu 2 bên cho `MAPPO` rồi gửi khung kho đối thủ cho TV3 lắp vào `QMIX`; TV1 chạy đối chứng `VDN vs QMIX` & tắt kênh Zone trên Acc #1. | `QMIX` vượt `VDN`; Tầng 4 bắt đầu chạy thử nghiệm qua đêm. |
| **Ngày 5** *(CN 06/12)* | **Tinh chỉnh Tầng 4** + **🤝 Họp #2** | *Ban ngày (Trọn 1 ngày tinh chỉnh):* Cả 3 tài khoản dò tham số Tầng 4 (nếu hòa > 15% thì mở Van #1; **chỉ bật Bộ 3 Vũ khí Phần 5 cho `MAPPO` nếu thắng `base_policy_hard.pt` < 85%**), mở GIF các ván thua để soi lỗi thật.<br>*20:00 Họp #2:* Đấu loại chọn 1 đội quân đi thi Subtask B. | Đội chủ lực đạt điểm $S_B \ge 0.82$ trước `base_policy_hard.pt` (dù chưa từng tập chung!). |
| **Ngày 6** *(T2 07/12 — trước hạn 30h)* | **CHẠY THỬ `SAVE & RUN ALL` LẦN 1** | *10:00 sáng:* Bấm **`Save Version → Save & Run All (Commit)`** chạy trọn 56 phút (`14p Easy + 42p Hard`) trên đúng form 2 notebook mẫu (Acc #2 và Acc #3).<br>*Chiều–Tối (Quỹ xử lý sự cố):* TV1 tải file kết quả về Acc #1 kiểm tra đồng hồ ≤ 60 phút, kiểm tra 4 file `.pt` nạp mượt qua `load_policy()` và kiểm tra đúng chuẩn `results_A.json` của giảng viên. | Đã có sẵn 2 bản Commit chạy hoàn chỉnh 100% đúng form mẫu dự phòng nộp bất cứ lúc nào. |
| **Ngày 7** *(T3 08/12 — Hạn 23:59)* | **🤝 Họp #3 (Vấn đáp)** & **NỘP BÀI** | *09:00–12:00:* Chỉ bấm chạy Commit lại nếu tối Ngày 6 phát hiện lỗi nhỏ (**tuyệt đối không bấm Commit sau 16:00** tránh kẹt hàng đợi GPU Kaggle). TV1 ghép `results_A.json` đủ 480 ván.<br>**15:00–17:30 Họp #3 ("Tráo vai" ôn Vấn đáp).**<br>*Trước 21:00:* Nộp 2 link phiên bản Commit + 4 file `.pt` + `results_A.json` + tên đội đi thi Subtask B. | Nộp sớm trước hạn 3 tiếng; chờ hướng dẫn Subtask B của thầy ngày 09/12. |

**Sau khi đóng băng code:** **09/12–12/12:** Làm đúng hướng dẫn chạy & nộp Subtask B mà giảng viên công bố ngày 09/12 trên đúng 2 notebook đã đóng băng (tuyệt đối không sửa code đã đóng băng), nộp `results_B.json`. **13/12–16/12:** Viết Báo cáo IEEE ≤ 8 trang từ kho nhật ký & biểu đồ đã xuất sẵn (ghi rõ đóng góp từng người, link Kaggle và khai báo công cụ AI) + họp thêm **1 buổi vấn đáp thử 90 phút** trước ngày thi.

### 4.3. Bảng Quản trị 8 Rủi ro Kỹ thuật Chí mạng (Chặn từ Ngày 1)

| # | Rủi ro lớn nhất | Hậu quả nếu dính | Cơ chế chặn đứng ngay từ Ngày 1 |
| :-: | :--- | :--- | :--- |
| **1** | Dùng `base_policy_hard.pt` hoặc file `.pt` từ notebook khác để train / chọn bản lưu | Vi phạm luật học thuật, bị loại kết quả | Khóa cứng đường dẫn `base_policy_hard.pt` **chỉ xuất hiện ở phần Đánh giá cuối notebook mẫu**; đối thủ lúc train 100% là đội đi bừa hoặc bản sao tự sinh trong chính notebook đó. |
| **2** | Vượt trần **60.0 phút** khi chấm lại trên GPU chậm hơn | Vi phạm ngân sách tính toán | Khóa trần train cứng **56.0 phút (`3,360s`)**; tự dừng vòng lặp khi còn `< 1.5 ×` thời gian 1 vòng; **không chạy chấm thử nặng trong giờ train**. |
| **3** | Bẫy "đình chiến hòa 500 lượt" khi tự đấu với phạt chết `-5.0` | Hai đội đứng nhìn nhau không đánh, điểm $S_B$ kẹt ở `0.50` | Theo dõi `mean_len` & `draw_rate` trong log Tầng 4; vượt `420` lượt hoặc `15%` hòa lập tức mở **Van #1** (hạ phạt chết về `[-2.5, -3.5]` hoặc thêm `step_reward = -0.002`). |
| **4** | Máy chấm `load_policy()` bốc thăm xác suất làm hỏng đội `VDN`/`QMIX` | Điểm thực tế tụt như đi ngẫu nhiên khi chấm | Bọc phép chia nhiệt độ `0.02` + khóa nút mức `-1e4` ở `float32` ngay bên trong file `.pt`; bắt buộc qua bài test xuất file `.pt`. |
| **5** | Nhầm hàng/cột `(y, x)` hoặc sai lật gương khi khóa nút vô nghĩa | Khóa nhầm đúng nút đánh trúng địch, quân bất lực | Chạy **bài kiểm tra 10 dòng thử đủ 8 hướng đánh** cho cả Đỏ lẫn Xanh trước khi bật khóa nút ở Tầng 2. |
| **6** | Tràn 29 GB RAM Kaggle ở sổ lưu lịch sử hoặc `QMIX` học quá chậm | Sập máy ở phút 30–40 hoặc điểm nhánh Value-Based thấp | Cấp phát sẵn sổ nén 1 byte `uint8` (`35k–40k` lượt → **< 5 GB RAM**); giữ sẵn **Van #2** (cộng thêm 10–30% bài tập chấm điểm riêng từng lính) nếu học chậm. |
| **7** | Xung đột chia luồng CPU (`OpenMP`) làm 4 bàn cờ chậm hơn 1 bàn cờ | Hụt 3× dữ liệu trong 56 phút | Khóa `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `torch.set_num_threads(1)` ngay ở đầu phần cài đặt và trong từng tiến trình `mp.Pipe`. |
| **8** | Sai form nộp bài hoặc lệch điểm Vấn đáp cá nhân (25%) | Mất điểm Codebase / bị trừ điểm cá nhân | Giữ nguyên 100% form notebook mẫu của thầy (không tự chế cell lạ), dùng chung đôi mắt mới & kho tự đấu, họp "tráo vai" 2 lần (Ngày 7 & trước buổi thi). |

---

## PHẦN 5. BỘ 3 VŨ KHÍ DỰ PHÒNG SOTA (CHỈ BẬT Ở NGÀY 4–5 NẾU CẦN)

> **Nguyên tắc kỷ luật:** Tuyệt đối **KHÔNG** nhồi 3 vũ khí này vào Tầng 1–3 để giữ code ban đầu gọn và dễ sửa lỗi. Chỉ bật chọn lọc cho đội chủ lực **`MAPPO`** vào **Ngày 4–5** nếu kết quả chấm thử với `base_policy_hard.pt` (chỉ chấm điểm) vẫn **dưới 85% thắng**.

1. **Vũ khí #1 — Lật dọc bản đồ (`Vertical Flip Augmentation`, `y ↔ 12 - y`, `dy → -dy`):**
   - *Trực giác:* Đánh bọc sườn cánh trên hay cánh dưới bản đồ có quy luật giống hệt nhau; lật ngược ảnh theo chiều dọc trong lúc học giúp lính có **gấp đôi kinh nghiệm đánh cánh hoàn toàn miễn phí**.
   - *Cách thêm (~6 dòng code ở bước cập nhật `MAPPO`):* Khai báo bảng đổi hướng dọc `FLIP_Y_ACTION` 21 phần tử (kiểm tra lật 2 lần về y cũ). Mỗi đợt cập nhật lật dọc ngẫu nhiên 50% số mẫu (lật đồng bộ ảnh tầm nhìn, bản đồ toàn cục cho ông thầy và nút bấm tương ứng).
2. **Vũ khí #2 — Tăng tốc GPU bằng tính toán nửa độ chính xác (`fp16` với `torch.amp.autocast`) + Nối thẳng ô ngay dưới chân `obs[:, 6, 6, :]`:**
   - *Trực giác:* Tính toán nửa độ chính xác giúp GPU T4/P100 cập nhật mạng nhanh hơn ~30–40% để nhồi thêm hàng triệu bước đánh trong 42 phút; còn đưa thẳng 7 thông số ngay ô dưới chân lính `(6, 6)` vào lớp cuối giúp lính phản xạ tức thì với máu mình và ô Đỏ/Xanh đang đứng mà không bị mờ qua nhiều lớp ảnh.
   - *Cách thêm:* Bọc phần tính cập nhật mạng `MAPPO` bằng `torch.amp.autocast("cuda", dtype=torch.float16)` kèm bộ co giãn gradient (`GradScaler`) — **luôn đổi điểm đầu ra về `float32` trước khi khóa nút `-1e4` và bốc thăm xác suất** để không bao giờ tràn số! Nối thêm 7 số tại ô `(6, 6)` vào trước lớp đầu ra cuối cùng.
3. **Vũ khí #3 — Đổi tính cách đối thủ quá khứ ($\tau_{\text{opp}} \in \{0.3, 1.0, 1.2\}$) + Soi ảnh động GIF các trận thua:**
   - *Trực giác:* Nếu các bản sao quá khứ chỉ đánh đúng 1 kiểu, quân ta dễ học theo lối mòn; cho bản sao quá khứ lúc thì đánh cực gắt như bắn tỉa (`0.3`), lúc thì đi khó lường (`1.2`) sẽ giúp quân ta lì đòn trước mọi đối thủ lạ ở Subtask B. Kết hợp mở xem trực tiếp GIF 3 trận thua `base_policy_hard.pt` ở Ngày 5 giúp bắt đúng bệnh thật (kẹt góc, đứng lỳ trên ô Đỏ hay tách lẻ đội hình) thay vì đoán mò.
   - *Cách thêm:* Khi bốc bản sao quá khứ ở kho tự đấu, chọn ngẫu nhiên 1 trong 3 mức nhiệt độ `{0.3, 1.0, 1.2}` chia vào điểm nút bấm của đối thủ cho mỗi ván; dùng ảnh GIF xuất sẵn từ phần xuất GIF sẵn có của notebook mẫu để cả nhóm cùng xem tối Ngày 5.

---

## BẮT ĐẦU NGAY HÔM NAY — CHECKLIST 3 GIỜ ĐẦU CỦA NGÀY 1

Mở máy lên là mỗi người làm lần lượt từ `1 → 5` trên tài khoản Kaggle của mình, không cần đợi nhau:

### Việc của TV1 — Người phụ trách "Tăng tốc 4 bàn cờ, Kiểm định, Đối chứng & Biểu đồ" (Kaggle Acc #1)
1. Tải và gắn đủ 4 tài nguyên Kaggle vào **Acc #1** (bộ game `battle-zones`, file `base_policy_hard.pt`, mở 2 notebook mẫu `value-based-baseline` và `policy-based-baseline`).
2. Mở xem 2 notebook mẫu trong 30 phút đầu: ghi lại chính xác tên các cột trong file `results_A.json`, số hạt giống chấm thi (`EVAL_SEED`) và xem máy chấm `load_policy()` đang bốc thăm xác suất hay chọn max, rồi báo ngay vào nhóm chat.
3. Viết độc lập đoạn **4 bàn cờ song song qua ống truyền dữ liệu chuẩn của Python (`mp.Pipe`) có khóa mỗi bàn 1 luồng CPU (`OMP_NUM_THREADS=1`)**, chạy đo thử trên Kaggle xác nhận đạt **≥ 500 lượt/giây**.
4. Viết **3 bot luật ngắn** (~35 dòng mỗi bot: lao thẳng đánh địch ít máu nhất, chạy vào giữ ô Xanh, thấp máu thì lùi 2 ô) dùng chung cho khâu kiểm tra ngoài giờ train.
5. Viết hàm test nhanh file `.pt` (chạy thử với 1, 17 và 81 lính) và chấm thử `base_policy_hard.pt` đấu đội đi bừa (20 ván `easy`, 50 ván `hard`) để lấy mốc tham chiếu đầu tiên cho cả nhóm.

### Việc của TV2 — Người nuôi đội chủ lực `MAPPO` (Kaggle Acc #2)
1. Gắn bộ game `battle-zones` và file `base_policy_hard.pt` vào **Acc #2**, mở thẳng notebook mẫu `policy-based-baseline` của giảng viên.
2. Bấm chạy thử nguyên bản notebook mẫu ở mức ngắn (5–10 phút) để hiểu từng đoạn code và lấy điểm gốc ban đầu.
3. Chỉnh cấu hình thời gian sẵn có thành **14 phút `Easy` + 42 phút `Hard` = 56 phút** chạy theo % đồng hồ $\rho$; rà soát lại phần tự co giãn thang điểm (`ValueNorm`), phép chia công ngược (`GAE`) che lính chết và ước lượng bước 500 (`truncation bootstrap`).
4. Viết sẵn **bài kiểm tra 10 dòng cho 8 hướng tấn công** (thử cả lính Đỏ lẫn lính Xanh lật gương đánh trúng địch trừ đúng `2.0` máu) để dành cho sáng Ngày 3 bật khóa nút không bị sai hướng.
5. Chờ 21:00 tối ghép gọn đoạn chạy 4 bàn cờ song song của TV1 vào thẳng notebook mẫu đang mở.

### Việc của TV3 — Người nuôi đội thứ hai `VDN → QMIX` (Kaggle Acc #3)
1. Gắn bộ game `battle-zones` và file `base_policy_hard.pt` vào **Acc #3**, mở thẳng notebook mẫu `value-based-baseline` của giảng viên và báo nhóm chat trong 45 phút đầu cách họ tính sai số huấn luyện và lưu bộ nhớ.
2. Bấm chạy thử nguyên bản notebook mẫu ở mức ngắn (5–10 phút) để lấy điểm gốc và đo lượng RAM tiêu thụ thực tế.
3. Viết **cuốn sổ lưu 40.000 lượt đánh nén bằng số nguyên nhỏ 1 byte** (`Uint8RingBuffer`) rồi chạy thử xác nhận RAM chiếm **< 5 GB** và nén vào/mở ra không lệch số nào.
4. Kiểm tra máy chấm `load_policy()` và bọc **phép chia nhiệt độ `0.02`** (kèm khóa nút `-10.000` dạng số thực `32-bit`) vào hàm xuất `.pt` của `VDN`, xác nhận chọn khớp > 99.5% với nút điểm cao nhất.
5. Chỉnh cấu hình đồng hồ 56 phút, sẵn sàng 21:00 tối ghép gọn đoạn chạy 4 bàn cờ song song của TV1 vào thẳng notebook mẫu đang mở.

---
*Kiểm tra nhất quán cuối tài liệu: Lộ trình 4 Tầng bám đúng 100% form 2 notebook mẫu của giảng viên (không tự chế thêm cell lạ) | Tổng giờ train khóa cứng `14 phút Easy + 42 phút Hard = 56 phút` (≤ 60 phút) | Cấm tuyệt đối `base_policy_hard.pt` và mọi file `.pt` ngoài lúc train hay chọn bản lưu | Không chạy chấm thử nặng trong 56 phút train | Đã đồng bộ kiểm định 4 ca biên, Van #1 chống hòa 500 lượt, Van #2 dự phòng bài tập chấm điểm riêng cho `VDN`/`QMIX`, bài test 8 hướng, Bộ 3 vũ khí dự phòng SOTA, 3 lần họp ghép hàng và Checklist 3 giờ đầu Ngày 1.*