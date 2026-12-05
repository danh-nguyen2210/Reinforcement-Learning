# Value-Based: QMIX v4 -> QMIX v7 (Physical Invalid-Action Masking)

- **Bản cũ:** `notebooks/value/A_value_based_v4.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v7.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+50` / `-18` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+27 / -4` | `from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS` |
| `Cell 13` | `code` | `+23 / -14` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+27 / -4`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,7 +1,8 @@
-ALG_NAME='qmix_v4'; ALG_FAMILY='value-based'
+from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS
+ALG_NAME='qmix_v7'; ALG_FAMILY='value-based'
 
 class AgentQ(nn.Module):
-    """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
+    """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values + exact physical valid_mask."""
     def __init__(self, hidden=256):
         super().__init__()
         self.net = nn.Sequential(
@@ -9,23 +10,45 @@
             nn.Conv2d(32, 32, 3), nn.ReLU(),
             nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU(),
             nn.Linear(hidden, bz.N_ACTIONS))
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
         return self.net(obs.permute(0, 3, 1, 2).contiguous())
+
+    def valid_mask(self, obs):
+        flat = obs.flatten(1, 2)
+        wall, enemy = flat[..., 0], flat[..., 3]
+        move_ok = ((wall.index_select(1, self.move_idx) < 0.5)
+                   & (wall.index_select(1, self.move_mid_idx) < 0.5)
+                   & (enemy.index_select(1, self.move_idx) < 0.5)) | self.stay_mask
+        atk_ok = enemy.index_select(1, self.atk_idx) > 0.5
+        return torch.cat([move_ok, atk_ok], dim=-1)
+
+    def masked_q(self, obs):
+        return self.forward(obs).masked_fill(~self.valid_mask(obs), -1e9)
 
     def q_and_feat(self, obs):
         feat = self.net[:-1](obs.permute(0, 3, 1, 2).contiguous())
         return self.net[-1](feat), feat
 
 class QToLogits(nn.Module):
-    """Convert greedy Q action to logits for official Categorical policy wrapper (>99.9999% greedy)."""
+    """Convert masked greedy Q action to logits for official Categorical policy wrapper (>99.9999% greedy)."""
     def __init__(self, q_network, greedy_logit=25.0):
         super().__init__()
         self.q = q_network
         self.greedy_logit = float(greedy_logit)
 
     def forward(self, obs):
-        q = self.q(obs).float()
+        q = self.q.masked_q(obs).float()
         greedy = q.argmax(dim=-1)
         return F.one_hot(greedy, num_classes=q.shape[-1]).float() * self.greedy_logit
 
```

## Cell 13 (`code`) — `+23 / -14`

```diff
--- old/cell_13
+++ new/cell_13
@@ -327,6 +327,11 @@
         p.requires_grad_(False)
     return snap
 
+def _eps_greedy_valid(greedy_np, valid_np, eps_prob, rng):
+    u = np.where(valid_np, rng.random(valid_np.shape), -1.0)
+    rand_valid = u.argmax(axis=-1)
+    return np.where(rng.random(greedy_np.shape) < eps_prob, rand_valid, greedy_np).astype(np.int64)
+
 def train_one_setting(setting, seed, budget_seconds, cfg=VDN_CFG):
     seed_everything(seed)
     rng = np.random.default_rng(seed + 55)
@@ -399,17 +404,19 @@
 
             with torch.no_grad():
                 xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE).reshape(K * N, 13, 13, 7) * 0.01
-                greedy = online(xt).reshape(K, N, -1).argmax(dim=-1).cpu().numpy()
-            rng_a = rng.integers(0, bz.N_ACTIONS, size=(K, N))
-            act = np.where(rng.random((K, N)) < eps, rng_a, greedy).astype(np.int64)
+                val_t = online.valid_mask(xt)
+                greedy = online(xt).masked_fill(~val_t, -1e9).reshape(K, N, -1).argmax(dim=-1).cpu().numpy()
+                val_r = val_t.reshape(K, N, -1).cpu().numpy()
+            act = _eps_greedy_valid(greedy, val_r, eps, rng)
             ab = np.zeros((K, N), dtype=np.int64)
             latest_ks = [k for k in range(K) if env_opp_id[k] == -1]
             if latest_ks:
-                xb_lat = torch.as_tensor(xb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01
+                xb_lat = (torch.as_tensor(xb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01).reshape(len(latest_ks) * N, 13, 13, 7)
                 with torch.no_grad():
-                    greedy_b = online(xb_lat.reshape(len(latest_ks) * N, 13, 13, 7)).reshape(len(latest_ks), N, -1).argmax(dim=-1).cpu().numpy()
-                rng_b = rng.integers(0, bz.N_ACTIONS, size=(len(latest_ks), N))
-                ab_lat = np.where(rng.random((len(latest_ks), N)) < eps, rng_b, greedy_b).astype(np.int64)
+                    val_bt = online.valid_mask(xb_lat)
+                    greedy_b = online(xb_lat).masked_fill(~val_bt, -1e9).reshape(len(latest_ks), N, -1).argmax(dim=-1).cpu().numpy()
+                    val_b = val_bt.reshape(len(latest_ks), N, -1).cpu().numpy()
+                ab_lat = _eps_greedy_valid(greedy_b, val_b, eps, rng)
                 for idx_s, k in enumerate(latest_ks):
                     ab[k] = ab_lat[idx_s]
             for k in range(K):
@@ -419,9 +426,10 @@
                 elif oid >= 0:
                     with torch.no_grad():
                         xb_k = torch.as_tensor(xb[k], dtype=torch.float32, device=DEVICE) * 0.01
-                        greedy_b = pool[oid](xb_k).argmax(dim=-1).cpu().numpy()
-                    rng_b = rng.integers(0, bz.N_ACTIONS, size=N)
-                    ab[k] = np.where(rng.random(N) < cfg['opp_eps'], rng_b, greedy_b).astype(np.int64)
+                        val_bk = pool[oid].valid_mask(xb_k)
+                        greedy_b = pool[oid](xb_k).masked_fill(~val_bk, -1e9).argmax(dim=-1).cpu().numpy()
+                        val_bk_np = val_bk.cpu().numpy()
+                    ab[k] = _eps_greedy_valid(greedy_b, val_bk_np, cfg['opp_eps'], rng)
 
             (nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, _,
              rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(act, ab)
@@ -474,8 +482,9 @@
                     chosen = q_all.reshape(bsize, N, -1).gather(-1, ac.unsqueeze(-1)).squeeze(-1)
                     q_total = mixer(chosen, mk, st, feat.reshape(bsize, N, -1))
                     with torch.no_grad():
-                        next_a = online(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).argmax(dim=-1)
-                        tq_all, tfeat = target.q_and_feat(no.reshape(-1, 13, 13, 7))
+                        no_flat = no.reshape(-1, 13, 13, 7)
+                        next_a = online.masked_q(no_flat).reshape(bsize, N, -1).argmax(dim=-1)
+                        tq_all, tfeat = target.q_and_feat(no_flat)
                         tq = tq_all.reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
                         td_target = rw + disc * target_mixer(tq, nm, nst, tfeat.reshape(bsize, N, -1))
                         td_target_ind = rw_ind + disc_ind * tq
@@ -504,13 +513,13 @@
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
                 )
                 history.append(h)
-                print(f'[QMIX-v4 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                print(f'[QMIX-v7 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
                       f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% '
                       f'pool={len(pool)} loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('QMIX-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('QMIX-v7', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return online, history, episodes
```
