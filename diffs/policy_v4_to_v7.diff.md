# Policy-Based (MAPPO): v4 -> v7 (Live-Hit Kill-Pool Sharing & Vertical-Flip Symmetry)

- **Bản cũ:** `notebooks/policy/A_policy_based_v4.ipynb` (22 cells)
- **Bản mới:** `notebooks/policy/A_policy_based_v7.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+68` / `-16` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+68` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+19 / -9` | `from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS` |
| `Cell 13` | `code` | `+49 / -7` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+19 / -9`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,5 +1,5 @@
 from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS
-ALG_NAME='mappo_v4'; ALG_FAMILY='policy-based'
+ALG_NAME='mappo_v7'; ALG_FAMILY='policy-based'
 
 class MAPPOActor(nn.Module):
     def __init__(self, hidden=256):
@@ -7,9 +7,12 @@
         self.features = nn.Sequential(
             nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 32, 3), nn.ReLU(),
             nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU())
-        self.logits = nn.Linear(hidden, bz.N_ACTIONS)
-        nn.init.orthogonal_(self.logits.weight, 0.01)
-        nn.init.zeros_(self.logits.bias)
+        self.move_logits = nn.Linear(hidden, len(MOVE_OFFSETS))
+        self.atk_scorer = nn.Sequential(
+            nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 1, 1))
+        for head in (self.move_logits, self.atk_scorer[-1]):
+            nn.init.orthogonal_(head.weight, 0.01)
+            nn.init.zeros_(head.bias)
         r, w = VIEW_RADIUS, 2 * VIEW_RADIUS + 1
         self.register_buffer('move_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in MOVE_OFFSETS], dtype=torch.long))
@@ -20,14 +23,21 @@
             [[dx == 0 and dy == 0 for dx, dy in MOVE_OFFSETS]], dtype=torch.bool))
         self.register_buffer('atk_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
+        self.register_buffer('atk_local_idx', torch.tensor(
+            [(1 + dy) * 3 + (1 + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
 
     def forward(self, obs):
-        raw = self.logits(self.features(obs.permute(0, 3, 1, 2).contiguous()))
+        x = obs.permute(0, 3, 1, 2).contiguous()
+        m_logits = self.move_logits(self.features(x))
+        a_logits = self.atk_scorer(x[:, :, 4:9, 4:9].contiguous()).flatten(1).index_select(1, self.atk_local_idx)
+        raw = torch.cat([m_logits, a_logits], dim=-1)
         flat = obs.flatten(1, 2)
-        wall = flat[..., 0]
-        move_ok = ((wall.index_select(1, self.move_idx) < 0.5)
-                   & (wall.index_select(1, self.move_mid_idx) < 0.5)) | self.stay_mask
-        atk_ok = flat[..., 3].index_select(1, self.atk_idx) > 0.5
+        wall, enemy = flat[..., 0], flat[..., 3]
+        atk_ok = enemy.index_select(1, self.atk_idx) > 0.5
+        has_adj = atk_ok.any(dim=-1, keepdim=True)
+        move_ok = (((wall.index_select(1, self.move_idx) < 0.5)
+                    & (wall.index_select(1, self.move_mid_idx) < 0.5)
+                    & (enemy.index_select(1, self.move_idx) < 0.5)) | self.stay_mask) & (~has_adj)
         valid = torch.cat([move_ok, atk_ok], dim=-1)
         return raw.masked_fill(~valid, -1e8)
 
```

## Cell 13 (`code`) — `+49 / -7`

```diff
--- old/cell_13
+++ new/cell_13
@@ -1,5 +1,11 @@
 
 import multiprocessing as mp
+
+_ALL_OFFSETS = MOVE_OFFSETS + ATTACK_OFFSETS
+VFLIP_ACTION = np.array([
+    (MOVE_OFFSETS if i < 13 else ATTACK_OFFSETS).index((dx, -dy)) + (0 if i < 13 else 13)
+    for i, (dx, dy) in enumerate(_ALL_OFFSETS)
+], dtype=np.int64)
 
 class _SingleEnvWorker:
     """Single-env wrapper quantizing obs/state to uint8 and computing truncation info cleanly."""
@@ -11,6 +17,8 @@
         self.need_blue_state = need_blue_state
         self.live = set()
         self.phi_r = np.zeros(self.N, dtype=np.float32)
+        self.rng = np.random.default_rng(seed + 313)
+        self.vflip = False
 
     def _pack_obs(self, obs_dict, names, live):
         x = np.zeros((self.N, 13, 13, 7), dtype=np.uint8)
@@ -30,16 +38,26 @@
 
     def reset(self):
         obs, _ = self.env.reset()
+        self.vflip = bool(self.rng.integers(0, 2))
         self.live = set(self.env.agents)
         xr, mr = self._pack_obs(obs, self.R, self.live)
         xb, mb = self._pack_obs(obs, self.B, self.live)
         sr = self._pack_state('red')
         sb = self._pack_state('blue') if self.need_blue_state else np.zeros((1,), dtype=np.uint8)
+        if self.vflip:
+            xr = xr[:, ::-1, :, :].copy()
+            xb = xb[:, ::-1, :, :].copy()
+            sr = sr[::-1, :, :].copy()
+            if self.need_blue_state:
+                sb = sb[::-1, :, :].copy()
         self.phi_r = self._enemy_phi(xr)
         self.phi_b = self._enemy_phi(xb)
         return xr, mr, xb, mb, sr, sb
 
     def step(self, act_r, act_b):
+        if self.vflip:
+            act_r = VFLIP_ACTION[act_r]
+            act_b = VFLIP_ACTION[act_b]
         actions = {n: int(act_r[i]) for i, n in enumerate(self.R) if n in self.live}
         actions.update({n: int(act_b[i]) for i, n in enumerate(self.B) if n in self.live})
         nxt, rewards, terms, truncs, _ = self.env.step(actions)
@@ -75,12 +93,20 @@
             true_term_ep = (st['red_alive'] == 0 or st['blue_alive'] == 0)
             if not true_term_ep:
                 tr_obs_r, _ = self._pack_obs(nxt, self.R, set(nxt.keys()))
+                tr_state_r = self._pack_state('red')
+                if self.vflip:
+                    tr_obs_r = tr_obs_r[:, ::-1, :, :].copy()
+                    tr_state_r = tr_state_r[::-1, :, :].copy()
                 info['trunc_obs_r_u8'] = tr_obs_r
-                info['trunc_state_r_u8'] = self._pack_state('red')
+                info['trunc_state_r_u8'] = tr_state_r
                 if self.need_blue_state:
                     tr_obs_b, _ = self._pack_obs(nxt, self.B, set(nxt.keys()))
+                    tr_state_b = self._pack_state('blue')
+                    if self.vflip:
+                        tr_obs_b = tr_obs_b[:, ::-1, :, :].copy()
+                        tr_state_b = tr_state_b[::-1, :, :].copy()
                     info['trunc_obs_b_u8'] = tr_obs_b
-                    info['trunc_state_b_u8'] = self._pack_state('blue')
+                    info['trunc_state_b_u8'] = tr_state_b
             xr, mr, xb, mb, sr, sb = self.reset()
         else:
             self.live = nxt_live
@@ -88,6 +114,12 @@
             xb, mb = self._pack_obs(nxt, self.B, nxt_live)
             sr = self._pack_state('red')
             sb = self._pack_state('blue') if self.need_blue_state else np.zeros((1,), dtype=np.uint8)
+            if self.vflip:
+                xr = xr[:, ::-1, :, :].copy()
+                xb = xb[:, ::-1, :, :].copy()
+                sr = sr[::-1, :, :].copy()
+                if self.need_blue_state:
+                    sb = sb[::-1, :, :].copy()
             self.phi_r = phi_next_r
             self.phi_b = phi_next_b
 
@@ -194,8 +226,8 @@
 
 MAPPO_CFG = dict(
     num_envs=4, max_cycles=500, rollout_len=64, gamma=0.99, gae_lambda=0.95,
-    lr=3e-4, lr_end_frac=0.15, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
-    entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
+    lr=3e-4, lr_end_frac=0.10, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
+    entropy_coef=0.01, entropy_end=0.004, entropy_decay_start=0.55, vf_coef=0.5, max_grad_norm=0.5,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
     approach_coef=0.05, print_every=10,
     pfsp_win_gate=0.90, pfsp_min_eps=20, pfsp_fallback_rho=0.20,
@@ -264,6 +296,8 @@
             iteration += 1
             rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
             cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
+            ent_prog = min(1.0, max(0.0, (rho - cfg['entropy_decay_start']) / max(1e-6, 1.0 - cfg['entropy_decay_start'])))
+            cur_ent_coef = cfg['entropy_coef'] + (cfg['entropy_end'] - cfg['entropy_coef']) * ent_prog
             for pg in optimizer.param_groups:
                 pg['lr'] = cur_lr
 
@@ -328,6 +362,14 @@
 
                 r_step = rew_r.copy()
                 ep_return += rew_r * mr
+                for k in range(K):
+                    live_hit = (rew_r[k] > 0.05) & (mr[k] > 0.5)
+                    h_cnt = int(live_hit.sum())
+                    if h_cnt > 0:
+                        kill_bonus = np.where(live_hit & (rew_r[k] > 1.0), rew_r[k] - np.float32(0.18), np.float32(0.0))
+                        k_pool = float(kill_bonus.sum())
+                        if k_pool > 0.0:
+                            r_step[k] = r_step[k] - kill_bonus + np.float32(k_pool / h_cnt) * live_hit
                 if cfg['approach_coef']:
                     for k in range(K):
                         r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
@@ -411,7 +453,7 @@
                         (v_clipped - target_norm_all[k_idx]).pow(2),
                     ).mean()
                     entropy = dist.entropy().mean()
-                    loss = pgloss + cfg['vf_coef'] * vloss - cfg['entropy_coef'] * entropy
+                    loss = pgloss + cfg['vf_coef'] * vloss - cur_ent_coef * entropy
                     optimizer.zero_grad()
                     loss.backward()
                     nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
@@ -431,13 +473,13 @@
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v4 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                print(f'[MAPPO-v7 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
                       f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
                       f'pool={len(pool)} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('MAPPO-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('MAPPO-v7', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return model, history, episodes
```
