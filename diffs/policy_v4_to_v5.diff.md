# Policy-Based (MAPPO): v4 -> v5 (Target-Shared Attack Scorer)

- **Bản cũ:** `c:/Users/Danh/Desktop/RL/notebooks/policy/A_policy_based_v4.ipynb` (22 cells)
- **Bản mới:** `c:/Users/Danh/Desktop/RL/notebooks/policy/A_policy_based_v5.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+18` / `-7` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+16 / -5` | `from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS` |
| `Cell 13` | `code` | `+2 / -2` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+16 / -5`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,5 +1,5 @@
 from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS
-ALG_NAME='mappo_v4'; ALG_FAMILY='policy-based'
+ALG_NAME='mappo_v5'; ALG_FAMILY='policy-based'
 
 class MAPPOActor(nn.Module):
     def __init__(self, hidden=256):
@@ -7,9 +7,13 @@
         self.features = nn.Sequential(
             nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 32, 3), nn.ReLU(),
             nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU())
-        self.logits = nn.Linear(hidden, bz.N_ACTIONS)
-        nn.init.orthogonal_(self.logits.weight, 0.01)
-        nn.init.zeros_(self.logits.bias)
+        self.move_logits = nn.Linear(hidden, len(MOVE_OFFSETS))
+        self.atk_base = nn.Linear(hidden, 1)
+        self.atk_scorer = nn.Sequential(
+            nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 1, 1))
+        for head in (self.move_logits, self.atk_base, self.atk_scorer[-1]):
+            nn.init.orthogonal_(head.weight, 0.01)
+            nn.init.zeros_(head.bias)
         r, w = VIEW_RADIUS, 2 * VIEW_RADIUS + 1
         self.register_buffer('move_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in MOVE_OFFSETS], dtype=torch.long))
@@ -20,9 +24,16 @@
             [[dx == 0 and dy == 0 for dx, dy in MOVE_OFFSETS]], dtype=torch.bool))
         self.register_buffer('atk_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
+        self.register_buffer('atk_local_idx', torch.tensor(
+            [(1 + dy) * 3 + (1 + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
 
     def forward(self, obs):
-        raw = self.logits(self.features(obs.permute(0, 3, 1, 2).contiguous()))
+        x = obs.permute(0, 3, 1, 2).contiguous()
+        h = self.features(x)
+        m_logits = self.move_logits(h)
+        a_scores = self.atk_scorer(x[:, :, 4:9, 4:9].contiguous()).flatten(1).index_select(1, self.atk_local_idx)
+        a_logits = self.atk_base(h) + a_scores
+        raw = torch.cat([m_logits, a_logits], dim=-1)
         flat = obs.flatten(1, 2)
         wall = flat[..., 0]
         move_ok = ((wall.index_select(1, self.move_idx) < 0.5)
```

## Cell 13 (`code`) — `+2 / -2`

```diff
--- old/cell_13
+++ new/cell_13
@@ -431,13 +431,13 @@
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v4 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                print(f'[MAPPO-v5 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
                       f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
                       f'pool={len(pool)} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('MAPPO-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('MAPPO-v5', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return model, history, episodes
```
