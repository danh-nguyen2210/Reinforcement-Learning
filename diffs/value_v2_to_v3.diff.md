# Value-Based (VDN): v2 -> v3 (Self-Play PFSP-Lite)

- **Bản cũ:** `notebooks/value/A_value_based_v2.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v3.ipynb` (22 cells)
- **Tổng thay đổi:** **3 cell** (`+81` / `-7` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+81` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 9` | `code` | `+1 / -1` | `# === STUDENT-EDITABLE CONFIGURATION ===` |
| `Cell 11` | `code` | `+1 / -1` | `ALG_NAME='vdn_v3'; ALG_FAMILY='value-based'` |
| `Cell 13` | `code` | `+79 / -5` | `import multiprocessing as mp` |

## Cell 9 (`code`) — `+1 / -1`

```diff
--- old/cell_9
+++ new/cell_9
@@ -6,7 +6,7 @@
 TRAINING_LIMIT_SECONDS = 60 * 60
 
 TRAIN_SEEDS = {'easy': 123, 'hard': 456}
-TRAIN_OPPONENT_MODE = 'random'  # 'random' (Ver1) or 'selfplay_pfsp' (Ver2); base_policy is EVAL-ONLY
+TRAIN_OPPONENT_MODE = 'selfplay_pfsp'  # 'random' (Ver1) or 'selfplay_pfsp' (Ver2); base_policy is EVAL-ONLY
 BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH', '')
 
 # Staff base-policy is strictly reserved for Cell 19 official evaluation (NEVER used in training).
```

## Cell 11 (`code`) — `+1 / -1`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,4 +1,4 @@
-ALG_NAME='vdn_v2'; ALG_FAMILY='value-based'
+ALG_NAME='vdn_v3'; ALG_FAMILY='value-based'
 
 class AgentQ(nn.Module):
     """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
```

## Cell 13 (`code`) — `+79 / -5`

```diff
--- old/cell_13
+++ new/cell_13
@@ -316,7 +316,16 @@
     max_grad_norm=10.0, print_every=1000,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
     approach_coef=0.05,
+    pfsp_win_gate=0.90, pfsp_kill_gate=0.90, pfsp_min_eps=20, pfsp_fallback_rho=0.20,
+    snapshot_every_rho=0.09, max_snapshots=8, opp_eps=0.05,
 )
+
+def _clone_q_snapshot(q_net):
+    import copy
+    snap = copy.deepcopy(q_net).to(DEVICE).eval()
+    for p in snap.parameters():
+        p.requires_grad_(False)
+    return snap
 
 def train_one_setting(setting, seed, budget_seconds, cfg=VDN_CFG):
     seed_everything(seed)
@@ -328,7 +337,25 @@
     for p in target.parameters(): p.requires_grad_(False)
     optim = torch.optim.Adam(online.parameters(), lr=cfg['lr'])
     buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=False, store_indiv_r=True)
-    blue_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+    random_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+
+    # PFSP-Lite opponent pool (100% self-generated inside notebook; zero external weights)
+    pool, pool_ema_win = [], []
+    selfplay_active = False
+    last_snap_rho = -1.0
+    env_opp_id = [-2 for _ in range(K)]  # -2=random, -1=latest self-play, >=0=historical snapshot
+
+    def sample_opp():
+        if not selfplay_active:
+            return -2
+        u = rng.random()
+        if u < 0.50:
+            return -1
+        if u < 0.90 and len(pool) > 0:
+            w = np.array([(1.0 - ew + 0.05) ** 2 for ew in pool_ema_win], dtype=np.float64)
+            w /= w.sum()
+            return int(rng.choice(len(pool), p=w))
+        return -2
 
     history, episodes = [], []
     env_steps = vec_steps = updates = 0
@@ -346,12 +373,52 @@
             cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
             for pg in optim.param_groups: pg['lr'] = cur_lr
 
+            if not selfplay_active:
+                if len(episodes) >= cfg['pfsp_min_eps']:
+                    rec20 = episodes[-20:]
+                    recent_w = np.mean([e['winner'] == 'red' for e in rec20])
+                    recent_k = np.mean([e['red_kills'] / e['n_blue'] for e in rec20])
+                else:
+                    recent_w = recent_k = 0.0
+                if (recent_w >= cfg['pfsp_win_gate'] and recent_k >= cfg['pfsp_kill_gate']) or rho >= cfg['pfsp_fallback_rho']:
+                    selfplay_active = True
+
+            if selfplay_active and (len(pool) == 0 or (rho - last_snap_rho) >= cfg['snapshot_every_rho']):
+                if len(pool) >= cfg['max_snapshots']:
+                    evict = int(np.argmax(pool_ema_win[:-2])) if len(pool) > 2 else 0
+                    pool.pop(evict); pool_ema_win.pop(evict)
+                    for k in range(K):
+                        if env_opp_id[k] == evict: env_opp_id[k] = -1
+                        elif env_opp_id[k] > evict: env_opp_id[k] -= 1
+                pool.append(_clone_q_snapshot(online))
+                pool_ema_win.append(0.5)
+                last_snap_rho = rho
+
             with torch.no_grad():
                 xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE).reshape(K * N, 13, 13, 7) * 0.01
                 greedy = online(xt).reshape(K, N, -1).argmax(dim=-1).cpu().numpy()
             rng_a = rng.integers(0, bz.N_ACTIONS, size=(K, N))
             act = np.where(rng.random((K, N)) < eps, rng_a, greedy).astype(np.int64)
-            ab = np.stack([blue_opps[k].act(xb[k].astype(np.float32) * 0.01) for k in range(K)], axis=0)
+            ab = np.zeros((K, N), dtype=np.int64)
+            latest_ks = [k for k in range(K) if env_opp_id[k] == -1]
+            if latest_ks:
+                xb_lat = torch.as_tensor(xb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01
+                with torch.no_grad():
+                    greedy_b = online(xb_lat.reshape(len(latest_ks) * N, 13, 13, 7)).reshape(len(latest_ks), N, -1).argmax(dim=-1).cpu().numpy()
+                rng_b = rng.integers(0, bz.N_ACTIONS, size=(len(latest_ks), N))
+                ab_lat = np.where(rng.random((len(latest_ks), N)) < eps, rng_b, greedy_b).astype(np.int64)
+                for idx_s, k in enumerate(latest_ks):
+                    ab[k] = ab_lat[idx_s]
+            for k in range(K):
+                oid = env_opp_id[k]
+                if oid == -2:
+                    ab[k] = random_opps[k].act(xb[k].astype(np.float32) * 0.01)
+                elif oid >= 0:
+                    with torch.no_grad():
+                        xb_k = torch.as_tensor(xb[k], dtype=torch.float32, device=DEVICE) * 0.01
+                        greedy_b = pool[oid](xb_k).argmax(dim=-1).cpu().numpy()
+                    rng_b = rng.integers(0, bz.N_ACTIONS, size=N)
+                    ab[k] = np.where(rng.random(N) < cfg['opp_eps'], rng_b, greedy_b).astype(np.int64)
 
             (nxt_xr, nxt_mr, nxt_xb, nxt_mb, _, _,
              rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(act, ab)
@@ -370,10 +437,16 @@
 
             for k in range(K):
                 if finished[k]:
+                    oid = env_opp_id[k]
                     st = dict(infos[k]['stats'])
                     st['return'] = float(ep_return[k].mean())
+                    st['opp_id'] = oid
                     episodes.append(st)
                     ep_return[k, :] = 0.0
+                    if 0 <= oid < len(pool_ema_win):
+                        res_val = 1.0 if st['winner'] == 'red' else (0.5 if st['winner'] == 'draw' else 0.0)
+                        pool_ema_win[oid] = 0.9 * pool_ema_win[oid] + 0.1 * res_val
+                    env_opp_id[k] = sample_opp()
 
             xr, mr, xb, mb = nxt_xr, nxt_mr, nxt_xb, nxt_mb
 
@@ -422,12 +495,13 @@
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
                 )
                 history.append(h)
-                print(f'[VDN-v2 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
-                      f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% loss={last_loss:.4f}')
+                print(f'[VDN-v3 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                      f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% '
+                      f'pool={len(pool)} loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('VDN-v2', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('VDN-v3', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return online, history, episodes
```
