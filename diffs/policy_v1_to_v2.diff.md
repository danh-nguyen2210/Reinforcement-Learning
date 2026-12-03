# Policy-Based (MAPPO): v1 -> v2 (Self-Play PFSP-Lite)

- **Bản cũ:** `notebooks/policy/A_policy_based_v1.ipynb` (22 cells)
- **Bản mới:** `notebooks/policy/A_policy_based_v2.ipynb` (22 cells)
- **Tổng thay đổi:** **3 cell** (`+73` / `-7` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+73` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 9` | `code` | `+1 / -1` | `# === STUDENT-EDITABLE CONFIGURATION ===` |
| `Cell 11` | `code` | `+1 / -1` | `ALG_NAME='mappo_v2'; ALG_FAMILY='policy-based'` |
| `Cell 13` | `code` | `+71 / -5` | `import multiprocessing as mp` |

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
-ALG_NAME='mappo_v1'; ALG_FAMILY='policy-based'
+ALG_NAME='mappo_v2'; ALG_FAMILY='policy-based'
 
 class MAPPOActor(nn.Module):
     def __init__(self, hidden=256):
```

## Cell 13 (`code`) — `+71 / -5`

```diff
--- old/cell_13
+++ new/cell_13
@@ -198,7 +198,16 @@
     entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
     approach_coef=0.05, print_every=10,
+    pfsp_win_gate=0.90, pfsp_min_eps=20, pfsp_fallback_rho=0.20,
+    snapshot_every_rho=0.09, max_snapshots=8,
 )
+
+def _clone_actor_snapshot(actor):
+    import copy
+    snap = copy.deepcopy(actor).to(DEVICE).eval()
+    for p in snap.parameters():
+        p.requires_grad_(False)
+    return snap
 
 def _downsample_state_batch_torch(state_u8):
     # (..., 45, 45, 7) uint8 -> (..., 9, 9, 7) float32 on DEVICE
@@ -208,11 +217,30 @@
 
 def train_one_setting(setting, seed, budget_seconds, cfg=MAPPO_CFG):
     seed_everything(seed)
+    rng = np.random.default_rng(seed + 77)
     K, T, N = cfg['num_envs'], cfg['rollout_len'], 81
     vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=False)
     model = MAPPO().to(DEVICE)
     optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], eps=1e-5)
-    blue_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+    random_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+
+    # PFSP-Lite opponent pool (100% self-generated inside notebook; base_policy is NEVER used here)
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
 
     buf_o = torch.zeros((T, K, N, 13, 13, 7), device=DEVICE, dtype=torch.uint8)
     buf_s = torch.zeros((T, K, 9, 9, 7), device=DEVICE, dtype=torch.float32)
@@ -239,6 +267,22 @@
             for pg in optimizer.param_groups:
                 pg['lr'] = cur_lr
 
+            if not selfplay_active:
+                recent_w = np.mean([e['winner'] == 'red' for e in episodes[-20:]]) if len(episodes) >= cfg['pfsp_min_eps'] else 0.0
+                if recent_w >= cfg['pfsp_win_gate'] or rho >= cfg['pfsp_fallback_rho']:
+                    selfplay_active = True
+
+            if selfplay_active and (len(pool) == 0 or (rho - last_snap_rho) >= cfg['snapshot_every_rho']):
+                if len(pool) >= cfg['max_snapshots']:
+                    evict = int(np.argmax(pool_ema_win[:-2])) if len(pool) > 2 else 0
+                    pool.pop(evict); pool_ema_win.pop(evict)
+                    for k in range(K):
+                        if env_opp_id[k] == evict: env_opp_id[k] = -1
+                        elif env_opp_id[k] > evict: env_opp_id[k] -= 1
+                pool.append(_clone_actor_snapshot(model.actor))
+                pool_ema_win.append(0.5)
+                last_snap_rho = rho
+
             model.eval()
             for t in range(T):
                 xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE) * 0.01
@@ -259,7 +303,23 @@
                 buf_v[t] = values
                 buf_m[t] = torch.as_tensor(mr, device=DEVICE)
 
-                ab = np.stack([blue_opps[k].act(xb[k].astype(np.float32) * 0.01) for k in range(K)], axis=0)
+                ab = np.zeros((K, N), dtype=np.int64)
+                latest_ks = [k for k in range(K) if env_opp_id[k] == -1]
+                if latest_ks:
+                    xb_lat = torch.as_tensor(xb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01
+                    with torch.no_grad():
+                        lb = model.actor(xb_lat.reshape(len(latest_ks) * N, 13, 13, 7)).reshape(len(latest_ks), N, -1)
+                        ab_lat = torch.distributions.Categorical(logits=lb).sample().cpu().numpy()
+                    for idx_s, k in enumerate(latest_ks):
+                        ab[k] = ab_lat[idx_s]
+                for k in range(K):
+                    oid = env_opp_id[k]
+                    if oid == -2:
+                        ab[k] = random_opps[k].act(xb[k].astype(np.float32) * 0.01)
+                    elif oid >= 0:
+                        with torch.no_grad():
+                            xb_k = torch.as_tensor(xb[k], dtype=torch.float32, device=DEVICE) * 0.01
+                            ab[k] = torch.distributions.Categorical(logits=pool[oid](xb_k)).sample().cpu().numpy()
                 (nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, _,
                  rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(
                     action.cpu().numpy(), ab
@@ -284,10 +344,16 @@
                                     tr_v = model.vnorm.denormalize(model.critic(tr_x, tr_g)).cpu().numpy()
                                 r_step[k] += cfg['gamma'] * tr_v * tr_mask
                         d_step[k] = np.maximum(d_step[k], mr[k])
+                        oid = env_opp_id[k]
                         st = dict(infos[k]['stats'])
                         st['return'] = float(ep_return[k].mean())
+                        st['opp_id'] = oid
                         episodes.append(st)
                         ep_return[k, :] = 0.0
+                        if 0 <= oid < len(pool_ema_win):
+                            res_val = 1.0 if st['winner'] == 'red' else (0.5 if st['winner'] == 'draw' else 0.0)
+                            pool_ema_win[oid] = 0.9 * pool_ema_win[oid] + 0.1 * res_val
+                        env_opp_id[k] = sample_opp()
 
                 buf_r[t] = torch.as_tensor(r_step * mr, device=DEVICE)
                 buf_d[t] = torch.as_tensor(d_step * mr, device=DEVICE)
@@ -365,13 +431,13 @@
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v1 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                print(f'[MAPPO-v2 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
                       f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
-                      f'vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
+                      f'pool={len(pool)} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('MAPPO-v1', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('MAPPO-v2', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return model, history, episodes
```
