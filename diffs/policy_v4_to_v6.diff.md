# Policy-Based (MAPPO): v4 -> v6 (Hierarchical Combat Mask & Entropy/LR Cooling)

- **Bản cũ:** `notebooks/policy/A_policy_based_v4.ipynb` (22 cells)
- **Bản mới:** `notebooks/policy/A_policy_based_v6.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+26` / `-14` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+19 / -9` | `from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS` |
| `Cell 13` | `code` | `+7 / -5` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+19 / -9`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,5 +1,5 @@
 from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS
-ALG_NAME='mappo_v4'; ALG_FAMILY='policy-based'
+ALG_NAME='mappo_v6'; ALG_FAMILY='policy-based'
 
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

## Cell 13 (`code`) — `+7 / -5`

```diff
--- old/cell_13
+++ new/cell_13
@@ -194,8 +194,8 @@
 
 MAPPO_CFG = dict(
     num_envs=4, max_cycles=500, rollout_len=64, gamma=0.99, gae_lambda=0.95,
-    lr=3e-4, lr_end_frac=0.15, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
-    entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
+    lr=3e-4, lr_end_frac=0.05, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
+    entropy_coef=0.01, entropy_end=0.001, entropy_decay_start=0.25, vf_coef=0.5, max_grad_norm=0.5,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
     approach_coef=0.05, print_every=10,
     pfsp_win_gate=0.90, pfsp_min_eps=20, pfsp_fallback_rho=0.20,
@@ -264,6 +264,8 @@
             iteration += 1
             rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
             cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
+            ent_prog = min(1.0, max(0.0, (rho - cfg['entropy_decay_start']) / max(1e-6, 1.0 - cfg['entropy_decay_start'])))
+            cur_ent_coef = cfg['entropy_coef'] + (cfg['entropy_end'] - cfg['entropy_coef']) * ent_prog
             for pg in optimizer.param_groups:
                 pg['lr'] = cur_lr
 
@@ -411,7 +413,7 @@
                         (v_clipped - target_norm_all[k_idx]).pow(2),
                     ).mean()
                     entropy = dist.entropy().mean()
-                    loss = pgloss + cfg['vf_coef'] * vloss - cfg['entropy_coef'] * entropy
+                    loss = pgloss + cfg['vf_coef'] * vloss - cur_ent_coef * entropy
                     optimizer.zero_grad()
                     loss.backward()
                     nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
@@ -431,13 +433,13 @@
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v4 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                print(f'[MAPPO-v6 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
                       f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
                       f'pool={len(pool)} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('MAPPO-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('MAPPO-v6', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return model, history, episodes
```
