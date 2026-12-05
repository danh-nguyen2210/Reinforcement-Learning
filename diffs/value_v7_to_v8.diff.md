# Value-Based (QMIX): v7 -> v8 (Melee Fire Allocation Core)

- **Bản cũ:** `notebooks/value/A_value_based_v7.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v8.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+151` / `-21` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+151` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+105 / -14` | `from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS` |
| `Cell 13` | `code` | `+46 / -7` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+105 / -14`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,15 +1,89 @@
 from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS
-ALG_NAME='qmix_v7'; ALG_FAMILY='value-based'
+ALG_NAME='qmix_v8'; ALG_FAMILY='value-based'
+
+class LocalBipartiteCavityHead(nn.Module):
+    """Decentralized 9x9 L=3 Bipartite Cavity Message Passing head for smart fire allocation."""
+    def __init__(self, d=16, h_dim=16):
+        super().__init__()
+        self.d = int(d)
+        self.h_dim = int(h_dim)
+        # Enemy node features: [enemy_hp, red_zone, green_zone] gated by enemy_mask
+        self.enemy_enc = nn.Conv2d(3, self.d, kernel_size=1)
+        # Ally node features: [ally_pres, ally_hp, enemy_pres, enemy_hp, red_zone, green_zone] gated by ally_mask
+        self.ally_enc = nn.Conv2d(6, self.d, kernel_size=3, padding=1)
+        self.surv_head = nn.Conv2d(self.d, 1, kernel_size=1)
+        nn.init.constant_(self.surv_head.bias, 1.5)  # initial attack survival confidence ~0.82
+
+        self.w_u = nn.Conv2d(self.d, self.h_dim, kernel_size=1)
+        self.w_z = nn.Conv2d(self.d, self.h_dim, kernel_size=1, bias=False)
+        self.w_load = nn.Parameter(torch.randn(1, self.h_dim, 1, 1, 1) * 0.4)
+        self.w_out = nn.Parameter(torch.randn(1, self.h_dim, 1, 1, 1) / math.sqrt(self.h_dim))
+        self.lam_logit = nn.Parameter(torch.zeros(1))  # lambda = 0.5 initial damping
+
+        # 3x3 unfold slot ordering (dx, dy) matching ATTACK_OFFSETS (center slot 4 excluded)
+        self.register_buffer('neigh_slots', torch.tensor([0, 1, 2, 3, 5, 6, 7, 8], dtype=torch.long))
+        scatter_k = torch.zeros(1, 8, 3, 3, dtype=torch.float32)
+        gather_k = torch.zeros(8, 1, 3, 3, dtype=torch.float32)
+        tie = torch.zeros(1, 8, 1, 1, dtype=torch.float32)
+        for k, (dx, dy) in enumerate(ATTACK_OFFSETS):
+            scatter_k[0, k, 1 - dy, 1 - dx] = 1.0
+            gather_k[k, 0, 1 + dy, 1 + dx] = 1.0
+            # Tiny symmetry-preserving geometric tie-breaker (prefers ortho over diag; separates twins cleanly)
+            tie[0, k, 0, 0] = 1e-3 * (-(abs(dx) + abs(dy)) + 0.1 * (abs(dy) - abs(dx)) + 0.02 * (dx * dy))
+        self.register_buffer('scatter_kernel', scatter_k)
+        self.register_buffer('gather_kernel', gather_k)
+        self.register_buffer('tie_bias', tie)
+
+    def forward(self, obs):
+        p_chw = obs[:, 2:11, 2:11, :].permute(0, 3, 1, 2).contiguous()
+        ally_m = (p_chw[:, 1:2] > 0.5).float()
+        enemy_m = (p_chw[:, 3:4] > 0.5).float()
+
+        z_e = F.relu(self.enemy_enc(p_chw[:, 4:7])) * enemy_m
+        u_a = F.relu(self.ally_enc(p_chw[:, 1:7])) * ally_m
+        p_surv = torch.sigmoid(self.surv_head(u_a)) * ally_m
+
+        enemy_neigh = F.conv2d(enemy_m, self.gather_kernel, padding=1)
+        edge_ok = (ally_m > 0.5) & (enemy_neigh > 0.5)
+        edge_f = edge_ok.float()
+
+        hu = self.w_u(u_a).unsqueeze(2)
+        hz = self.w_z(z_e)
+        hz_neigh = F.unfold(F.pad(hz, (1, 1, 1, 1)), 3).reshape(
+            -1, self.h_dim, 9, 9, 9
+        ).index_select(2, self.neigh_slots)
+        base_h = hu + hz_neigh
+
+        other_load = torch.zeros_like(enemy_neigh)
+        lam = torch.sigmoid(self.lam_logit)
+        s = torch.zeros_like(enemy_neigh)
+        for t in range(3):
+            h = F.relu(base_h + self.w_load * other_load.unsqueeze(1))
+            s_new = (h * self.w_out).sum(dim=1)
+            if t == 0:
+                s = s_new + self.tie_bias
+            else:
+                s = (1.0 - lam) * s + lam * s_new
+            if t < 2:
+                alpha = F.softmax(s.masked_fill(~edge_ok, -1e4), dim=1) * edge_f
+                w_alpha = p_surv * alpha
+                total_load = F.conv2d(w_alpha, self.scatter_kernel, padding=1)
+                other_load = (F.conv2d(total_load, self.gather_kernel, padding=1) - w_alpha).clamp(min=0.0) * edge_f
+        return s[:, :, 4, 4] + self.tie_bias[:, :, 0, 0]
+
 
 class AgentQ(nn.Module):
-    """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values + exact physical valid_mask."""
+    """Shared local Q-network: 13x13 trunk + 13 move Qs + atk_base + 9x9 Cavity attack Qs + hierarchical mask."""
     def __init__(self, hidden=256):
         super().__init__()
-        self.net = nn.Sequential(
+        self.trunk = nn.Sequential(
             nn.Conv2d(7, 32, 3), nn.ReLU(),
             nn.Conv2d(32, 32, 3), nn.ReLU(),
-            nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU(),
-            nn.Linear(hidden, bz.N_ACTIONS))
+            nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU())
+        self.move_head = nn.Linear(hidden, 13)
+        self.atk_base = nn.Linear(hidden, 1)
+        self.cavity = LocalBipartiteCavityHead(d=16, h_dim=16)
+
         r, w = VIEW_RADIUS, 2 * VIEW_RADIUS + 1
         self.register_buffer('move_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in MOVE_OFFSETS], dtype=torch.long))
@@ -21,24 +95,41 @@
         self.register_buffer('atk_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
 
+    def _eval_q(self, obs, sparse=False):
+        feat = self.trunk(obs.permute(0, 3, 1, 2).contiguous())
+        move_q = self.move_head(feat)
+        atk_off = self.atk_base(feat)
+        if sparse:
+            has_adj = (obs.flatten(1, 2)[..., 3].index_select(1, self.atk_idx) > 0.5).any(dim=-1)
+            idx = torch.nonzero(has_adj).flatten()
+            atk_rel = torch.zeros((obs.size(0), 8), dtype=move_q.dtype, device=move_q.device)
+            if idx.numel() > 0:
+                atk_rel = atk_rel.index_put((idx,), self.cavity(obs[idx]))
+        else:
+            atk_rel = self.cavity(obs)
+        return torch.cat([move_q, atk_off + atk_rel], dim=-1), feat
+
     def forward(self, obs):
-        return self.net(obs.permute(0, 3, 1, 2).contiguous())
+        q, _ = self._eval_q(obs, sparse=False)
+        return q
 
     def valid_mask(self, obs):
         flat = obs.flatten(1, 2)
         wall, enemy = flat[..., 0], flat[..., 3]
-        move_ok = ((wall.index_select(1, self.move_idx) < 0.5)
-                   & (wall.index_select(1, self.move_mid_idx) < 0.5)
-                   & (enemy.index_select(1, self.move_idx) < 0.5)) | self.stay_mask
         atk_ok = enemy.index_select(1, self.atk_idx) > 0.5
+        has_adj = atk_ok.any(dim=-1, keepdim=True)
+        move_phys = ((wall.index_select(1, self.move_idx) < 0.5)
+                     & (wall.index_select(1, self.move_mid_idx) < 0.5)
+                     & (enemy.index_select(1, self.move_idx) < 0.5)) | self.stay_mask
+        move_ok = move_phys & (~has_adj)
         return torch.cat([move_ok, atk_ok], dim=-1)
 
-    def masked_q(self, obs):
-        return self.forward(obs).masked_fill(~self.valid_mask(obs), -1e9)
+    def masked_q(self, obs, sparse=False):
+        q, _ = self._eval_q(obs, sparse=sparse)
+        return q.masked_fill(~self.valid_mask(obs), -1e9)
 
     def q_and_feat(self, obs):
-        feat = self.net[:-1](obs.permute(0, 3, 1, 2).contiguous())
-        return self.net[-1](feat), feat
+        return self._eval_q(obs, sparse=True)
 
 class QToLogits(nn.Module):
     """Convert masked greedy Q action to logits for official Categorical policy wrapper (>99.9999% greedy)."""
@@ -48,7 +139,7 @@
         self.greedy_logit = float(greedy_logit)
 
     def forward(self, obs):
-        q = self.q.masked_q(obs).float()
+        q = self.q.masked_q(obs, sparse=False).float()
         greedy = q.argmax(dim=-1)
         return F.one_hot(greedy, num_classes=q.shape[-1]).float() * self.greedy_logit
 
```

## Cell 13 (`code`) — `+46 / -7`

```diff
--- old/cell_13
+++ new/cell_13
@@ -10,7 +10,23 @@
         self.N = len(self.R)
         self.need_blue_state = need_blue_state
         self.live = set()
+        self._red_name_to_idx = {n: i for i, n in enumerate(self.R)}
         self.phi_r = np.zeros(self.N, dtype=np.float32)
+
+    def _red_positions(self):
+        pos_r = np.full((self.N, 2), -999, dtype=np.int32)
+        h0 = self.env.handles[0]
+        if self.env.env.get_num(h0) > 0:
+            ids = self.env.env.get_agent_id(h0)
+            coords = self.env.env.get_pos(h0)
+            alive = self.env.env.get_alive(h0)
+            pa = self.env.possible_agents
+            for idx, xy, al in zip(ids, coords, alive):
+                if al:
+                    ri = self._red_name_to_idx.get(pa[int(idx)])
+                    if ri is not None:
+                        pos_r[ri] = xy
+        return pos_r
 
     def _pack_obs(self, obs_dict, names, live):
         x = np.zeros((self.N, 13, 13, 7), dtype=np.uint8)
@@ -40,6 +56,7 @@
         return xr, mr, xb, mb, sr, sb
 
     def step(self, act_r, act_b):
+        pos_r = self._red_positions()
         actions = {n: int(act_r[i]) for i, n in enumerate(self.R) if n in self.live}
         actions.update({n: int(act_b[i]) for i, n in enumerate(self.B) if n in self.live})
         nxt, rewards, terms, truncs, _ = self.env.step(actions)
@@ -67,7 +84,7 @@
         finished = (len(nxt_live) == 0)
         true_term_ep = False
         info = {'phi_cur_r': phi_cur_r, 'phi_nxt_r': phi_next_r,
-                'phi_cur_b': phi_cur_b, 'phi_nxt_b': phi_next_b}
+                'phi_cur_b': phi_cur_b, 'phi_nxt_b': phi_next_b, 'pos_r': pos_r}
 
         if finished:
             st = self.env.get_stats()
@@ -332,6 +349,26 @@
     rand_valid = u.argmax(axis=-1)
     return np.where(rng.random(greedy_np.shape) < eps_prob, rand_valid, greedy_np).astype(np.int64)
 
+_ATK_OFFSETS_NP = np.array(ATTACK_OFFSETS, dtype=np.int32)
+
+def _apply_local_kill_pool(r_step, rew_r, mr, act_r, pos_r):
+    """Local Enemy-Centered Live-Hit Kill-Pool C(e): ||p_i - p_e||_inf <= 2 (zero team-sum drift)."""
+    live_hit = (mr > 0.5) & ((rew_r > 0.05) | ((rew_r > -0.90) & (rew_r < -0.70)))
+    killers = np.where(live_hit & (rew_r > 1.0))[0]
+    if len(killers) == 0:
+        return r_step
+    lh_idx = np.where(live_hit)[0]
+    lh_pos = pos_r[lh_idx]
+    for j in killers:
+        a = int(act_r[j])
+        pe = pos_r[j] + _ATK_OFFSETS_NP[a - 13] if a >= 13 else pos_r[j]
+        dist = np.maximum(np.abs(lh_pos[:, 0] - pe[0]), np.abs(lh_pos[:, 1] - pe[1]))
+        local = lh_idx[dist <= 2]
+        if len(local) > 0:
+            r_step[j] -= 5.0
+            r_step[local] += 5.0 / float(len(local))
+    return r_step
+
 def train_one_setting(setting, seed, budget_seconds, cfg=VDN_CFG):
     seed_everything(seed)
     rng = np.random.default_rng(seed + 55)
@@ -405,7 +442,7 @@
             with torch.no_grad():
                 xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE).reshape(K * N, 13, 13, 7) * 0.01
                 val_t = online.valid_mask(xt)
-                greedy = online(xt).masked_fill(~val_t, -1e9).reshape(K, N, -1).argmax(dim=-1).cpu().numpy()
+                greedy = online.masked_q(xt, sparse=True).reshape(K, N, -1).argmax(dim=-1).cpu().numpy()
                 val_r = val_t.reshape(K, N, -1).cpu().numpy()
             act = _eps_greedy_valid(greedy, val_r, eps, rng)
             ab = np.zeros((K, N), dtype=np.int64)
@@ -414,7 +451,7 @@
                 xb_lat = (torch.as_tensor(xb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01).reshape(len(latest_ks) * N, 13, 13, 7)
                 with torch.no_grad():
                     val_bt = online.valid_mask(xb_lat)
-                    greedy_b = online(xb_lat).masked_fill(~val_bt, -1e9).reshape(len(latest_ks), N, -1).argmax(dim=-1).cpu().numpy()
+                    greedy_b = online.masked_q(xb_lat, sparse=True).reshape(len(latest_ks), N, -1).argmax(dim=-1).cpu().numpy()
                     val_b = val_bt.reshape(len(latest_ks), N, -1).cpu().numpy()
                 ab_lat = _eps_greedy_valid(greedy_b, val_b, eps, rng)
                 for idx_s, k in enumerate(latest_ks):
@@ -427,7 +464,7 @@
                     with torch.no_grad():
                         xb_k = torch.as_tensor(xb[k], dtype=torch.float32, device=DEVICE) * 0.01
                         val_bk = pool[oid].valid_mask(xb_k)
-                        greedy_b = pool[oid](xb_k).masked_fill(~val_bk, -1e9).argmax(dim=-1).cpu().numpy()
+                        greedy_b = pool[oid].masked_q(xb_k, sparse=True).argmax(dim=-1).cpu().numpy()
                         val_bk_np = val_bk.cpu().numpy()
                     ab[k] = _eps_greedy_valid(greedy_b, val_bk_np, cfg['opp_eps'], rng)
 
@@ -438,6 +475,8 @@
 
             r_step = rew_r.copy()
             ep_return += rew_r * mr
+            for k in range(K):
+                _apply_local_kill_pool(r_step[k], rew_r[k], mr[k], act[k], infos[k]['pos_r'])
             if cfg['approach_coef']:
                 for k in range(K):
                     r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
@@ -483,7 +522,7 @@
                     q_total = mixer(chosen, mk, st, feat.reshape(bsize, N, -1))
                     with torch.no_grad():
                         no_flat = no.reshape(-1, 13, 13, 7)
-                        next_a = online.masked_q(no_flat).reshape(bsize, N, -1).argmax(dim=-1)
+                        next_a = online.masked_q(no_flat, sparse=True).reshape(bsize, N, -1).argmax(dim=-1)
                         tq_all, tfeat = target.q_and_feat(no_flat)
                         tq = tq_all.reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
                         td_target = rw + disc * target_mixer(tq, nm, nst, tfeat.reshape(bsize, N, -1))
@@ -513,13 +552,13 @@
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
                 )
                 history.append(h)
-                print(f'[QMIX-v7 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                print(f'[QMIX-v8 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
                       f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% '
                       f'pool={len(pool)} loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('QMIX-v7', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('QMIX-v8', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return online, history, episodes
```
