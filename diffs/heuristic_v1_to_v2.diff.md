# Heuristic: v1 (Original) -> v2 (2-Turn Contact-Horizon Risk)

- **Bản cũ:** `notebooks/heuristic/heuristic_policy_reconstructed.ipynb` (10 cells)
- **Bản mới:** `notebooks/heuristic/heuristic_policy_v2_duel.ipynb` (10 cells)
- **Tổng thay đổi:** **6 cell** (`+172` / `-198` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+161` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 0` | `markdown` | `+7 / -6` | `# 'HeuristicPolicy v2' — 1-Lever Upgrade ('2-Turn Contact-Horizon Risk')` |
| `Cell 4` | `markdown` | `+4 / -9` | `## Chẩn đoán DFS & Đòn bẩy 'v2' ('risk_horizon = 2')` |
| `Cell 6` | `code` | `+23 / -17` | `V1_PATH = os.path.join(OUT_DIR, "heuristic_policy_v1.pt")` |
| `Cell 7` | `code` | `+72 / -95` | `def _discover_pt(env_var, search_roots, patterns, exclude_paths=()):` |
| `Cell 8` | `code` | `+56 / -56` | `def _to_jsonable(v):` |
| `Cell 9` | `code` | `+10 / -15` | `def _record_replay_gif(setting, red_policy, opp_policy, gif_name, tag):` |

## Cell 0 (`markdown`) — `+7 / -6`

```diff
--- old/cell_0
+++ new/cell_0
@@ -1,8 +1,9 @@
-# Reverse-Engineered `HeuristicPolicy` — Verification & Mirror Duel on Battle-Zones
+# `HeuristicPolicy v2` — 1-Lever Upgrade (`2-Turn Contact-Horizon Risk`) & Official Kaggle Duel vs `v1`
 
-Notebook này khôi phục lại toàn bộ mã nguồn PyTorch sạch của **`HeuristicPolicy`** (từ file nhị phân TorchScript `heuristic_policy.pt`), đồng bộ với khung đánh giá chính thức (`EVAL_SEED = 2026_12_16`), công thức điểm Subtask B ($S_B$) và bộ sinh ảnh động GIF của các notebook nhánh **Policy-Based (`MAPPO`)** và **Value-Based (`VDN`)**.
+Notebook này thử nghiệm phiên bản **`HeuristicPolicy v2`** được tinh chỉnh đúng **1 đòn bẩy duy nhất** (theo quy trình [WORKFLOW.md](../../WORKFLOW.md) & [v1_to_v2.md](../../reports/heuristic/v1_to_v2.md)) và cho đấu đối kháng chính thức trên C++ `battle_zones` với bản **`v1` / `heuristic_policy.pt` gốc**.
 
-### Mục tiêu kiểm chứng trên Kaggle
-1. **Xuất lại file TorchScript `heuristic_policy_reconstructed.pt`** đúng chuẩn contract `load_policy()` — đầu vào `(N, 13, 13, 7)` chỉ dùng quan sát cục bộ, đầu ra `(N, 21)` logits.
-2. **Kiểm chứng tương đương bit-level (nếu đính kèm `heuristic_policy.pt` gốc):** so sánh 12 thuộc tính vô hướng, 29 buffer precomputed và sai số logits trên cả observation thực tế của môi trường lẫn tập stress test biên.
-3. **Đấu đối kháng trực tiếp (`Mirror Duel` — "đánh nhau hòa"):** cho bản khôi phục đấu cả 2 phe (`Red vs Blue` và đảo phe `Blue vs Red`) với bản gốc (hoặc tự đấu với chính mình) trên cả `easy` và `hard`, cùng kiểm tra đối chiếu với `RandomPolicy` và `base_policy_hard.pt`.
+### Tóm tắt 1 thay đổi duy nhất (`v1 → v2`)
+- **Nút thắt gốc ($P_1^*$):** Bảng `risk` của `v1` dùng chân trời tử vong 1 lượt $\mathrm{Bin}(a, 0.5) + \mathrm{Bin}(b, 0.25)$, làm lính đầy máu (`k=5`) gần như mù trước rủi ro (`risk ≈ 0.037`) khi lao mũi nhọn vào ổ `3` địch kề cạnh + `6` địch tiếp viện, dẫn tới thua hỏa lực khai cuộc `9 : 16`.
+- **1 Đòn bẩy duy nhất (`risk_horizon=2`):** Thay công thức khởi tạo bảng `risk` bằng chân trời tiếp xúc 2 lượt:
+  $$\mathrm{risk}[a, b, k] = \mathbb{P}\big(\mathrm{Bin}(2a + b,\, 0.5) \ge k + 1\big)$$
+  *(Giữ nguyên 100% 12 trọng số vô hướng, kiến trúc `forward()` / `_moves()` / `_attacks()` và 0 dòng sai khác trong TorchScript `code/__torch__.py`.)*
```

## Cell 4 (`markdown`) — `+4 / -9`

```diff
--- old/cell_4
+++ new/cell_4
@@ -1,10 +1,5 @@
-## Kiến trúc & 6 cơ chế chiến thuật của `HeuristicPolicy` (đã dịch ngược)
+## Chẩn đoán DFS & Đòn bẩy `v2` (`risk_horizon = 2`)
 
-Phân tích toàn bộ đồ thị TorchScript và 29 buffer của `heuristic_policy.pt` cho thấy agent là một **bộ lập kế hoạch chiến thuật thuần cục bộ** (`(N, 13, 13, 7) -> (N, 21)`) gồm 6 thành phần:
-
-1. **Lọc nước đi hợp lệ (`score_actions`)**: Kiểm tra cờ sống (`hp > 0` hoặc `my_presence > 0`), chặn ô có tường/địch (`cells[..., 0] <= 0` & `cells[..., 3] <= 0`), và chặn bước nhảy 2 ô (`long_move`) nếu bị tường chắn ở trung điểm (`midpoint`) kèm hai ô cạnh (`border_left` / `border_right`). Nếu có ≥ 1 địch kề cạnh (`targets.sum(1) > 0`), lính chuyển sang chế độ tấn công; ngược lại chuyển sang di chuyển.
-2. **Phân bổ hỏa lực tập trung phi tập trung (`_attacks`)**: Khi có ≥ 2 mục tiêu kề cạnh, lính dùng bảng xác suất kết liễu nhị thức `Binomial(support, 0.5)` (`finish` & `marginal`), đồng thời mô phỏng thứ tự chọn mục tiêu của các đồng minh trong vùng `5x5` lân cận (`neighbor_ids`, ưu tiên đồng minh có ít mục tiêu hơn / slot nhỏ hơn, giảm sát thương đóng góp bởi `w_reserve_hits = 0.16` nếu đồng minh yếu máu `< 0.36`). Mục tiêu còn dư lượng sát thương phù hợp nhất được cộng thưởng `w_allocation = 3.4` để tránh bắn trùng dư thừa (overkill).
-3. **Đánh giá rủi ro & cân bằng lực lượng (`_moves`)**: Trên đĩa tầm nhìn `113` ô (`r <= 6`), lính tính tương quan lực lượng `balance = (hp + friendly - hostile) / (1 + hp + friendly + hostile)` với trọng số Manhattan `strength_kernel`, và tra bảng `risk[a, b, hit_bin]` — xác suất hứng tối thiểu `hit_bin + 1` đòn đánh từ `a` địch kề cạnh (xác suất đánh `0.5`) và `b` địch có thể áp sát sau 1 bước nhảy (xác suất `0.25`).
-4. **Di chuyển áp sát / giữ đội hình (`_moves`)**: Khi thấy địch (`seen=True`), lính tiến theo hiệu khoảng cách Chebyshev `distance[:, 6:7] - distance`; khi chưa thấy địch, dùng vector tìm kiếm `search = 0.44 * dx + 0.13 * |dy|` đẩy đội hình ép thẳng trung lộ. Trừ điểm tụ đám/dẫm ô đồng minh (`crowd`) và cộng điểm hỗ trợ (`w_support`).
-5. **Rút lui & hồi phục ở ô Xanh (`_recovery`)**: Khi `hp < 0.8` và rủi ro đứng yên `risk[:, 6] < 0.45`, lính tìm đường an toàn nhất né ô Đỏ (`red_zone`) và tránh bị tường kẹt (`_inside`), ưu tiên bước tới hoặc đứng giữ ô Xanh (`green_zone`) khi `risk < 0.08` và (`green` hoặc `hp < 0.38`).
-6. **Phá vỡ thế hòa đối xứng chính xác (`_selection_logits`)**: Mô phỏng phân phối đồng dạng `U[0, 1e-5]` cộng thêm vào mỗi hành động hợp lệ, tính xác suất thắng chính xác bằng **cầu phương Gauss-Legendre 11 điểm** (`nodes`, `integration_weights`) rồi lấy `log(prob)` để giữ nguyên tính đối xứng khi nhiều hướng có điểm ngang nhau.
+Toàn bộ phần luận giải toán học và phép thử loại trừ chi tiết xem tại [reports/heuristic/v1_to_v2.md](../../reports/heuristic/v1_to_v2.md):
+- Ở lượt $t+1$, `b` địch cách 1 bước không thể chém ngay — chúng tiến lên ở $t+1$ và chém ở $t+2$, cùng lúc `a` địch đang kề cạnh đã chém đủ **2 lượt** ($2a + b$ đòn tiềm năng).
+- Chỉ đổi 1 dòng tính buffer `risk` từ `convolve(Bin(a, 0.5), Bin(b, 0.25))` sang `Bin(2a + b, 0.5)` giữ `risk = 0.000` ở thế an toàn / tay đôi `1v1` (`a <= 1, b = 0, k = 5`) nhưng nâng tín hiệu rủi ro khi nhảy mũi lồi (`a=3, b=6, k=5`) từ `0.037 → 0.613`, buộc hàng đầu dàn tuyến lõm thay vì lao lẻ.
```

## Cell 6 (`code`) — `+23 / -17`

```diff
--- old/cell_6
+++ new/cell_6
@@ -1,20 +1,26 @@
-RECONSTRUCTED_PATH = os.path.join(OUT_DIR, "heuristic_policy_reconstructed.pt")
-reconstructed_ts = build_scripted_policy()
-reconstructed_ts.save(RECONSTRUCTED_PATH)
-print("Saved TorchScript policy:", RECONSTRUCTED_PATH)
+V1_PATH = os.path.join(OUT_DIR, "heuristic_policy_v1.pt")
+V2_PATH = os.path.join(OUT_DIR, "heuristic_policy_v2.pt")
 
-# Exact Cell 17 contract compatibility test
-exported = torch.jit.load(RECONSTRUCTED_PATH, map_location="cpu").eval()
-reconstructed_policy = load_policy(RECONSTRUCTED_PATH)
-reconstructed_det = load_policy(RECONSTRUCTED_PATH, deterministic=True)
+v1_ts = build_scripted_policy(risk_horizon=1)
+v2_ts = build_scripted_policy(risk_horizon=2)
+v1_ts.save(V1_PATH)
+v2_ts.save(V2_PATH)
+print("Saved TorchScript v1:", V1_PATH)
+print("Saved TorchScript v2:", V2_PATH)
 
-for bs in (1, 17, 81):
-    with torch.no_grad():
-        x = torch.zeros((bs, 13, 13, 7), dtype=torch.float32)
-        logits = exported(x)
-    assert logits.shape == (bs, 21), (bs, logits.shape)
-    assert torch.isfinite(logits).all(), bs
-    acts = reconstructed_policy.act(np.zeros((bs, 13, 13, 7), dtype=np.float32))
-    assert acts.shape == (bs,) and np.all((acts >= 0) & (acts < 21)), (bs, acts)
+# Exact Cell 17 contract compatibility test on both v1 and v2
+v1_exported = torch.jit.load(V1_PATH, map_location="cpu").eval()
+v2_exported = torch.jit.load(V2_PATH, map_location="cpu").eval()
+v1_policy = load_policy(V1_PATH)
+v2_policy = load_policy(V2_PATH)
 
-print("PASS TorchScript + load_policy interface: batches=(1, 17, 81)")
+for tag, mod, pol in [("v1", v1_exported, v1_policy), ("v2", v2_exported, v2_policy)]:
+    for bs in (1, 17, 81):
+        with torch.no_grad():
+            x = torch.zeros((bs, 13, 13, 7), dtype=torch.float32)
+            logits = mod(x)
+        assert logits.shape == (bs, 21), (tag, bs, logits.shape)
+        assert torch.isfinite(logits).all(), (tag, bs)
+        acts = pol.act(np.zeros((bs, 13, 13, 7), dtype=np.float32))
+        assert acts.shape == (bs,) and np.all((acts >= 0) & (acts < 21)), (tag, bs, acts)
+    print(f"PASS TorchScript + load_policy interface [{tag}]: batches=(1, 17, 81)")
```

## Cell 7 (`code`) — `+72 / -95`

```diff
--- old/cell_7
+++ new/cell_7
@@ -15,26 +15,6 @@
     return ""
 
 
-ORIG_HEURISTIC_PATH = _discover_pt(
-    "HEURISTIC_POLICY_PATH",
-    ["/kaggle/input", ".", ".."],
-    ["*heuristic*.pt"],
-    exclude_paths=[RECONSTRUCTED_PATH],
-)
-BASE_POLICY_PATH = _discover_pt(
-    "BASE_POLICY_PATH",
-    ["/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1", "/kaggle/input", ".", ".."],
-    ["base_policy_hard.pt"],
-)
-
-print("Original heuristic_policy.pt:", ORIG_HEURISTIC_PATH or "NOT ATTACHED (set HEURISTIC_POLICY_PATH or attach as Kaggle Dataset)")
-print("Staff base_policy_hard.pt   :", BASE_POLICY_PATH or "not attached")
-
-orig_ts = torch.jit.load(ORIG_HEURISTIC_PATH, map_location="cpu").eval() if ORIG_HEURISTIC_PATH else None
-orig_policy = load_policy(ORIG_HEURISTIC_PATH) if ORIG_HEURISTIC_PATH else None
-orig_det = load_policy(ORIG_HEURISTIC_PATH, deterministic=True) if ORIG_HEURISTIC_PATH else None
-base_policy = load_policy(BASE_POLICY_PATH) if BASE_POLICY_PATH else None
-
 def _read_ts_ir(pt_path):
     with zipfile.ZipFile(pt_path, "r") as zf:
         py_files = [n for n in zf.namelist() if "/code/" in n and n.endswith(".py")]
@@ -46,85 +26,82 @@
     return []
 
 
+ORIG_HEURISTIC_PATH = _discover_pt(
+    "HEURISTIC_POLICY_PATH",
+    ["/kaggle/input", ".", ".."],
+    ["*heuristic*.pt"],
+    exclude_paths=[V1_PATH, V2_PATH],
+)
+BASE_POLICY_PATH = _discover_pt(
+    "BASE_POLICY_PATH",
+    ["/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1", "/kaggle/input", ".", ".."],
+    ["base_policy_hard.pt"],
+)
+
+print("Original heuristic_policy.pt:", ORIG_HEURISTIC_PATH or "NOT ATTACHED (using bit-exact v1 export as opponent)")
+print("Staff base_policy_hard.pt   :", BASE_POLICY_PATH or "not attached")
+
+orig_ts = torch.jit.load(ORIG_HEURISTIC_PATH, map_location="cpu").eval() if ORIG_HEURISTIC_PATH else None
+orig_policy = load_policy(ORIG_HEURISTIC_PATH) if ORIG_HEURISTIC_PATH else None
+base_policy = load_policy(BASE_POLICY_PATH) if BASE_POLICY_PATH else None
+
+# Verify v2 preserves 100% TorchScript IR and changes ONLY the risk buffer vs v1
+ir_diff_v1_v2 = len(list(difflib.unified_diff(_read_ts_ir(V1_PATH), _read_ts_ir(V2_PATH), lineterm="")))
+assert ir_diff_v1_v2 == 0, ir_diff_v1_v2
+v1_bufs = dict(v1_exported.named_buffers())
+v2_bufs = dict(v2_exported.named_buffers())
+changed_bufs = {
+    k: (float((v1_bufs[k] ^ v2_bufs[k]).sum().item()) if v1_bufs[k].dtype == torch.bool else float((v1_bufs[k] - v2_bufs[k]).abs().max().item()))
+    for k in v1_bufs
+}
+nonzero_bufs = {k: v for k, v in changed_bufs.items() if v > 1e-12}
+assert list(nonzero_bufs.keys()) == ["risk"], nonzero_bufs
+print(f"Single-delta check v1 vs v2: IR diff lines={ir_diff_v1_v2} | changed buffers={nonzero_bufs}")
+
+print("\nKey risk[a, b, k] comparison (v1 1-turn vs v2 2-turn contact horizon):")
+for a, b, k in [(0, 0, 5), (1, 0, 5), (3, 0, 5), (3, 6, 5), (3, 8, 5), (1, 4, 2), (3, 8, 2)]:
+    print(f"  (a={a:2d}, b={b:2d}, k={k}): v1={v1_bufs['risk'][a, b, k].item():.3f} -> v2={v2_bufs['risk'][a, b, k].item():.3f}")
+
 verification_report = None
 if orig_ts is not None:
-    ir_diff_lines = len(list(difflib.unified_diff(_read_ts_ir(ORIG_HEURISTIC_PATH), _read_ts_ir(RECONSTRUCTED_PATH), lineterm="")))
-    scalar_names = [
-        "center", "w_hit", "w_finish", "w_risk", "w_approach", "w_support",
-        "w_crowd", "w_recovery", "w_marginal_mix", "w_allocation", "w_coverage", "w_reserve_hits",
-    ]
-    scalar_diffs = {k: (getattr(orig_ts, k), getattr(exported, k)) for k in scalar_names if getattr(orig_ts, k) != getattr(exported, k)}
-    rec_bufs = dict(exported.named_buffers())
-    buf_diffs = {}
-    for k, b_orig in orig_ts.named_buffers():
-        b_rec = rec_bufs[k]
-        buf_diffs[k] = float((b_orig ^ b_rec).sum().item()) if b_orig.dtype == torch.bool else float((b_orig - b_rec).abs().max().item())
+    ir_diff_orig_v1 = len(list(difflib.unified_diff(_read_ts_ir(ORIG_HEURISTIC_PATH), _read_ts_ir(V1_PATH), lineterm="")))
+    orig_bufs = dict(orig_ts.named_buffers())
+    max_orig_buf_diff = max(
+        float((orig_bufs[k] ^ v1_bufs[k]).sum().item()) if orig_bufs[k].dtype == torch.bool else float((orig_bufs[k] - v1_bufs[k]).abs().max().item())
+        for k in orig_bufs
+    )
+    assert max_orig_buf_diff < 1e-12, max_orig_buf_diff
 
-    # Collect real Battle-Zones rollout observations on both easy and hard maps
-    real_obs_chunks = []
-    for setting_idx, setting in enumerate(["easy", "hard"]):
-        env = bz.parallel_env(setting, max_cycles=120)
-        try:
-            for ep in range(2):
-                obs_dict, _ = env.reset(seed=EVAL_SEED + 100 * setting_idx + ep)
-                R, B = team_names(env, "red"), team_names(env, "blue")
-                while env.agents:
-                    live = set(env.agents)
-                    xr, mr = stack_obs(obs_dict, R, live)
-                    xb, mb = stack_obs(obs_dict, B, live)
-                    if mr.sum() > 0:
-                        real_obs_chunks.append(xr[mr > 0])
-                    if mb.sum() > 0:
-                        real_obs_chunks.append(xb[mb > 0])
-                    ar, ab = reconstructed_policy.act(xr), orig_policy.act(xb)
-                    actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
-                    actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
-                    obs_dict, *_ = env.step(actions)
-        finally:
-            env.close()
-
-    real_obs_all = np.concatenate(real_obs_chunks, axis=0)
-    if len(real_obs_all) > 4096:
-        idx = np.linspace(0, len(real_obs_all) - 1, 4096, dtype=np.int64)
-        real_obs_sample = real_obs_all[idx]
-    else:
-        real_obs_sample = real_obs_all
-    real_obs = torch.from_numpy(real_obs_sample).float()
+    # Also verify forward logits of v1 vs attached original on real rollout obs
+    chk_obs = []
+    chk_env = bz.parallel_env("easy", max_cycles=40)
+    try:
+        od, _ = chk_env.reset(seed=EVAL_SEED)
+        R, B = team_names(chk_env, "red"), team_names(chk_env, "blue")
+        while chk_env.agents:
+            live = set(chk_env.agents)
+            xr, mr = stack_obs(od, R, live)
+            xb, mb = stack_obs(od, B, live)
+            if mr.sum() > 0:
+                chk_obs.append(xr[mr > 0])
+            ar, ab = v1_policy.act(xr), orig_policy.act(xb)
+            acts = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
+            acts.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
+            od, *_ = chk_env.step(acts)
+    finally:
+        chk_env.close()
+    obs_arr = np.concatenate(chk_obs, axis=0)
+    if len(obs_arr) > 256:
+        obs_arr = obs_arr[np.linspace(0, len(obs_arr) - 1, 256, dtype=np.int64)]
+    obs_t = torch.from_numpy(obs_arr).float()
     with torch.no_grad():
-        lo_chunks, lr_chunks = [], []
-        for s in range(0, real_obs.size(0), 1024):
-            batch = real_obs[s : s + 1024]
-            lo_chunks.append(orig_ts(batch))
-            lr_chunks.append(exported(batch))
-        lo = torch.cat(lo_chunks, dim=0)
-        lr = torch.cat(lr_chunks, dim=0)
-        diff = (lo - lr).abs()
-        prob_diff = (torch.softmax(lo, -1) - torch.softmax(lr, -1)).abs()
-        argmax_eq = float((lo.argmax(-1) == lr.argmax(-1)).float().mean().item())
-
-        # Direct near-tie quadrature test (< 1e-5 gap triggers Gauss-Legendre integration)
-        tie_s = torch.tensor(
-            [[1.0, 1.0 - 2e-6, 1.0 - 5e-6, 1.0 - 9e-6, 0.5] + [0.0] * 16],
-            dtype=torch.float32,
-        )
-        tie_l = torch.ones((1, 21), dtype=torch.bool)
-        tie_diff = float((orig_ts._selection_logits(tie_s, tie_l) - exported._selection_logits(tie_s, tie_l)).abs().max().item())
+        v1_vs_orig_logit_diff = float((orig_ts(obs_t) - v1_exported(obs_t)).abs().max().item())
+    assert v1_vs_orig_logit_diff < 1e-5, v1_vs_orig_logit_diff
 
     verification_report = {
-        "ir_diff_lines": ir_diff_lines,
-        "scalar_exact": len(scalar_diffs) == 0,
-        "max_buffer_diff": max(buf_diffs.values()),
-        "real_obs_count": int(real_obs.size(0)),
-        "logit_max_abs_diff": float(diff.max().item()),
-        "logit_mean_abs_diff": float(diff.mean().item()),
-        "prob_max_abs_diff": float(prob_diff.max().item()),
-        "argmax_match": argmax_eq,
-        "near_tie_logit_max_diff": tie_diff,
+        "orig_vs_v1_ir_diff_lines": ir_diff_orig_v1,
+        "orig_vs_v1_max_buffer_diff": max_orig_buf_diff,
+        "orig_vs_v1_logit_max_abs_diff": v1_vs_orig_logit_diff,
+        "obs_checked": int(obs_t.size(0)),
     }
-    print("Verification vs original heuristic_policy.pt:")
-    print(json.dumps(verification_report, indent=2))
-    assert verification_report["scalar_exact"], scalar_diffs
-    assert verification_report["max_buffer_diff"] < 1e-12, buf_diffs
-    assert verification_report["logit_max_abs_diff"] < 1e-5
-    assert verification_report["argmax_match"] == 1.0
-    print("PASS: Reconstructed module matches original heuristic_policy.pt!")
+    print("PASS: Attached original heuristic_policy.pt matches v1:", verification_report)
```

## Cell 8 (`code`) — `+56 / -56`

```diff
--- old/cell_8
+++ new/cell_8
@@ -8,72 +8,72 @@
     return v
 
 
+opp_v1 = orig_policy if orig_policy is not None else v1_policy
+opp_name = "original_heuristic.pt" if orig_policy is not None else "heuristic_v1.pt"
+
 results = {
     "eval_seed": EVAL_SEED,
+    "opponent_v1": opp_name,
     "verification": verification_report,
-    "mirror_duel": {},
-    "benchmarks": {},
+    "duels_v2_vs_v1": {},
+    "benchmarks_v2": {},
 }
 
-if orig_policy is not None:
-    print("=== 1. OFFICIAL STOCHASTIC MIRROR DUEL (Reconstructed vs Original) ===")
-    for setting, neps in [("easy", 20), ("hard", 50)]:
-        r_ro = evaluate(reconstructed_policy, orig_policy, setting, n_episodes=neps, seed=EVAL_SEED)
-        r_or = evaluate(orig_policy, reconstructed_policy, setting, n_episodes=neps, seed=EVAL_SEED)
-        comb_win = 0.5 * (r_ro["win"] + r_or["loss"])
-        comb_draw = 0.5 * (r_ro["draw"] + r_or["draw"])
-        comb_loss = 0.5 * (r_ro["loss"] + r_or["win"])
-        comb_sb = 0.5 * (r_ro["sb_red"] + r_or["sb_blue"])
-        print(f"  Reconstructed(Red) vs Original(Blue) : {fmt(r_ro)}")
-        print(f"  Original(Red)      vs Reconstructed(Blue): {fmt(r_or)}")
-        print(
-            f"  -> Side-averaged ({2*neps} eps, {setting}): "
-            f"Reconstructed {100*comb_win:5.1f}% | Draw {100*comb_draw:5.1f}% | "
-            f"Original {100*comb_loss:5.1f}% | S_B(Rec) {comb_sb:.3f}"
-        )
-        results["mirror_duel"][f"official_{setting}"] = {
-            "rec_vs_orig": r_ro,
-            "orig_vs_rec": r_or,
-            "side_averaged": {"rec_win": comb_win, "draw": comb_draw, "orig_win": comb_loss, "sb_rec": comb_sb},
-        }
+print(f"=== 1. OFFICIAL KAGGLE DUEL: Heuristic v2 vs {opp_name} (EVAL_SEED={EVAL_SEED}) ===")
+for setting, neps in [("easy", 20), ("hard", 50)]:
+    r_v2_red = evaluate(v2_policy, opp_v1, setting, n_episodes=neps, seed=EVAL_SEED)
+    r_v2_blue = evaluate(opp_v1, v2_policy, setting, n_episodes=neps, seed=EVAL_SEED)
+    comb_win = 0.5 * (r_v2_red["win"] + r_v2_blue["loss"])
+    comb_draw = 0.5 * (r_v2_red["draw"] + r_v2_blue["draw"])
+    comb_loss = 0.5 * (r_v2_red["loss"] + r_v2_blue["win"])
+    v2_kill_pct = 0.5 * (r_v2_red["kill_pct"] + r_v2_blue["death_pct"])
+    v2_death_pct = 0.5 * (r_v2_red["death_pct"] + r_v2_blue["kill_pct"])
+    comb_kd = v2_kill_pct / max(1e-9, v2_death_pct)
+    comb_sb = 0.5 * (r_v2_red["sb_red"] + r_v2_blue["sb_blue"])
+    comb_len = 0.5 * (r_v2_red["mean_len"] + r_v2_blue["mean_len"])
+    comb_dn = 81.0 * (v2_kill_pct - v2_death_pct) / 100.0
 
-    print("\n=== 2. PAIRED-SEED EXACT SYMMETRY DUEL (Per-episode seed sync) ===")
-    for setting in ("easy", "hard"):
-        paired = evaluate_paired_mirror(reconstructed_policy, orig_policy, setting, n_episodes=10, seed=EVAL_SEED)
-        c = paired["combined"]
-        print(
-            f"  [{setting}] Identical swapped pairs={c['identical_episodes']}/{c['n_pairs']} | "
-            f"Rec {100*c['a_win']:5.1f}% | Draw {100*c['draw']:5.1f}% | Orig {100*c['b_win']:5.1f}% | S_B(Rec) {c['a_sb']:.4f}"
-        )
-        results["mirror_duel"][f"paired_{setting}"] = paired
+    print(f"\n[{setting}] ({neps} eps/side = {2*neps} games)")
+    print(f"  v2 (Red)      vs v1 (Blue): {fmt(r_v2_red)}")
+    print(f"  v1 (Red)      vs v2 (Blue): {fmt(r_v2_blue)}")
+    print(
+        f"  -> COMBINED v2 ({2*neps} eps): win {100*comb_win:5.1f}% | draw {100*comb_draw:5.1f}% | "
+        f"loss {100*comb_loss:5.1f}% | kill {v2_kill_pct:5.1f}% | death {v2_death_pct:5.1f}% | "
+        f"K/D {comb_kd:.2f} | len {comb_len:.0f} | S_B {comb_sb:.3f} | dN {comb_dn:+.1f}"
+    )
+    results["duels_v2_vs_v1"][setting] = {
+        "v2_red_vs_v1_blue": r_v2_red,
+        "v1_red_vs_v2_blue": r_v2_blue,
+        "combined_v2": {
+            "episodes": 2 * neps,
+            "win": comb_win,
+            "draw": comb_draw,
+            "loss": comb_loss,
+            "kill_pct": v2_kill_pct,
+            "death_pct": v2_death_pct,
+            "kd_ratio": comb_kd,
+            "mean_len": comb_len,
+            "sb": comb_sb,
+            "mean_dn": comb_dn,
+        },
+    }
 
-    print("\n=== 3. DETERMINISTIC (argmax) MIRROR DUEL ===")
-    for setting in ("easy", "hard"):
-        paired_det = evaluate_paired_mirror(reconstructed_det, orig_det, setting, n_episodes=10, seed=EVAL_SEED)
-        c = paired_det["combined"]
-        print(
-            f"  [{setting} argmax] Identical swapped pairs={c['identical_episodes']}/{c['n_pairs']} | "
-            f"Rec {100*c['a_win']:5.1f}% | Draw {100*c['draw']:5.1f}% | Orig {100*c['b_win']:5.1f}% | S_B(Rec) {c['a_sb']:.4f}"
-        )
-        results["mirror_duel"][f"deterministic_{setting}"] = paired_det
-else:
-    print("=== 1. SELF-MIRROR DUEL (Reconstructed vs Reconstructed) ===")
-    for setting in ("easy", "hard"):
-        r_self = evaluate(reconstructed_policy, reconstructed_policy, setting, n_episodes=20, seed=EVAL_SEED)
-        print("  Self-mirror:", fmt(r_self))
-        results["mirror_duel"][f"self_{setting}"] = r_self
+print("\n=== 2. SELF-MIRROR & STANDARD BENCHMARKS FOR Heuristic v2 ===")
+for setting in ("easy", "hard"):
+    r_self = evaluate(v2_policy, v2_policy, setting, n_episodes=10, seed=EVAL_SEED)
+    print("  v2 vs v2 (self):", fmt(r_self))
+    results["benchmarks_v2"][f"{setting}_self_mirror"] = r_self
 
-print("\n=== 4. BENCHMARK VS RANDOM & BASE POLICY ===")
-for setting in ("easy", "hard"):
-    r_rand = evaluate(reconstructed_policy, RandomPolicy(seed=928), setting, n_episodes=20, seed=EVAL_SEED)
-    print("  vs random     :", fmt(r_rand))
-    results["benchmarks"][f"{setting}_vs_random"] = r_rand
+    r_rand = evaluate(v2_policy, RandomPolicy(seed=928), setting, n_episodes=20, seed=EVAL_SEED)
+    print("  v2 vs random   :", fmt(r_rand))
+    results["benchmarks_v2"][f"{setting}_vs_random"] = r_rand
+
     if base_policy is not None:
-        r_base = evaluate(reconstructed_policy, base_policy, setting, n_episodes=20, seed=EVAL_SEED)
-        print("  vs base_policy:", fmt(r_base))
-        results["benchmarks"][f"{setting}_vs_base_policy"] = r_base
+        r_base = evaluate(v2_policy, base_policy, setting, n_episodes=20, seed=EVAL_SEED)
+        print("  v2 vs base     :", fmt(r_base))
+        results["benchmarks_v2"][f"{setting}_vs_base_policy"] = r_base
 
-results_path = os.path.join(OUT_DIR, "heuristic_reconstruction_results.json")
+results_path = os.path.join(OUT_DIR, "heuristic_v2_duel_results.json")
 with open(results_path, "w", encoding="utf-8") as f:
     json.dump(_to_jsonable(results), f, indent=2, ensure_ascii=False)
 print("\nSaved results:", results_path)
```

## Cell 9 (`code`) — `+10 / -15`

```diff
--- old/cell_9
+++ new/cell_9
@@ -5,7 +5,7 @@
     finally:
         gif_env.close()
     stats_str = ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items())
-    print(f"[heuristic_reconstructed] replay {tag} | {stats_str}")
+    print(f"[heuristic_v2] replay {tag} | {stats_str}")
     if frames:
         gif_path = os.path.join(OUT_DIR, gif_name)
         bz.save_gif(frames[::2], gif_path, fps=10)
@@ -13,23 +13,18 @@
         display(Image(filename=gif_path))
 
 
-opp_mirror = orig_policy if orig_policy is not None else reconstructed_policy
-opp_label = "original_heuristic" if orig_policy is not None else "self_mirror"
-
 for setting in ("easy", "hard"):
     _record_replay_gif(
         setting,
-        reconstructed_policy,
-        opp_mirror,
-        f"heuristic_reconstructed_{setting}_vs_{opp_label}.gif",
-        f"{setting}: Reconstructed vs {opp_label}",
+        v2_policy,
+        opp_v1,
+        f"heuristic_v2_red_vs_v1_blue_{setting}.gif",
+        f"{setting}: v2 (Red) vs v1 (Blue)",
     )
-
-if base_policy is not None:
     _record_replay_gif(
-        "hard",
-        reconstructed_policy,
-        base_policy,
-        "heuristic_reconstructed_hard_vs_base.gif",
-        "hard: Reconstructed vs base_policy",
+        setting,
+        opp_v1,
+        v2_policy,
+        f"heuristic_v1_red_vs_v2_blue_{setting}.gif",
+        f"{setting}: v1 (Red) vs v2 (Blue)",
     )
```
