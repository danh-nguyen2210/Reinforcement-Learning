# Policy-Based (MAPPO): v2 -> v4 (Invalid-Action Masking in MAPPOActor)

- **Bản cũ:** `c:/Users/Danh/Desktop/RL/notebooks/policy/A_policy_based_v2.ipynb` (22 cells)
- **Bản mới:** `c:/Users/Danh/Desktop/RL/notebooks/policy/A_policy_based_v4.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+22` / `-4` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+20 / -2` | `from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS` |
| `Cell 13` | `code` | `+2 / -2` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+20 / -2`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,4 +1,5 @@
-ALG_NAME='mappo_v2'; ALG_FAMILY='policy-based'
+from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS
+ALG_NAME='mappo_v4'; ALG_FAMILY='policy-based'
 
 class MAPPOActor(nn.Module):
     def __init__(self, hidden=256):
@@ -9,9 +10,26 @@
         self.logits = nn.Linear(hidden, bz.N_ACTIONS)
         nn.init.orthogonal_(self.logits.weight, 0.01)
         nn.init.zeros_(self.logits.bias)
+        r, w = VIEW_RADIUS, 2 * VIEW_RADIUS + 1
+        self.register_buffer('move_idx', torch.tensor(
+            [(r + dy) * w + (r + dx) for dx, dy in MOVE_OFFSETS], dtype=torch.long))
+        self.register_buffer('move_mid_idx', torch.tensor(
+            [(r + (dy // 2 if abs(dy) == 2 else dy)) * w + (r + (dx // 2 if abs(dx) == 2 else dx))
+             for dx, dy in MOVE_OFFSETS], dtype=torch.long))
+        self.register_buffer('stay_mask', torch.tensor(
+            [[dx == 0 and dy == 0 for dx, dy in MOVE_OFFSETS]], dtype=torch.bool))
+        self.register_buffer('atk_idx', torch.tensor(
+            [(r + dy) * w + (r + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
 
     def forward(self, obs):
-        return self.logits(self.features(obs.permute(0, 3, 1, 2).contiguous()))
+        raw = self.logits(self.features(obs.permute(0, 3, 1, 2).contiguous()))
+        flat = obs.flatten(1, 2)
+        wall = flat[..., 0]
+        move_ok = ((wall.index_select(1, self.move_idx) < 0.5)
+                   & (wall.index_select(1, self.move_mid_idx) < 0.5)) | self.stay_mask
+        atk_ok = flat[..., 3].index_select(1, self.atk_idx) > 0.5
+        valid = torch.cat([move_ok, atk_ok], dim=-1)
+        return raw.masked_fill(~valid, -1e8)
 
 def downsample_state(state):
     return np.asarray(state, dtype=np.float32).reshape(9, 5, 9, 5, 7).mean(axis=(1, 3))
```

## Cell 13 (`code`) — `+2 / -2`

```diff
--- old/cell_13
+++ new/cell_13
@@ -431,13 +431,13 @@
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v2 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                print(f'[MAPPO-v4 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
                       f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
                       f'pool={len(pool)} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('MAPPO-v2', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('MAPPO-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return model, history, episodes
```
