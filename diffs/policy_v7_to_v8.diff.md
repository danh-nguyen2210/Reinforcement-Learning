# Policy-Based (MAPPO): v7 -> v8 (Alive-Gated Precedence Cavity & Local Priority Kill-Pool)

- **Bản cũ:** `c:/Users/Danh/Desktop/RL/notebooks/policy/A_policy_based_v7.ipynb` (22 cells)
- **Bản mới:** `c:/Users/Danh/Desktop/RL/notebooks/policy/A_policy_based_v8.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+252` / `-35` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+252` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+153 / -9` | `from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS` |
| `Cell 13` | `code` | `+99 / -26` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+153 / -9`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,5 +1,152 @@
 from battle_zones.env import VIEW_RADIUS, MOVE_OFFSETS, ATTACK_OFFSETS
-ALG_NAME='mappo_v7'; ALG_FAMILY='policy-based'
+import torch.nn.functional as F
+
+ALG_NAME='mappo_v8'; ALG_FAMILY='policy-based'
+
+class V8CavityHeadScaled(nn.Module):
+    """3-Round Alive-Gated Opportunity-Cost Precedence Cavity Fire-Allocation Head (11x11 -> 9x9 -> 5x5 -> 1x1)."""
+    def __init__(self, d_h: int = 24):
+        super().__init__()
+        self.d_h = d_h
+
+        w_shift = torch.zeros(8, 1, 3, 3, dtype=torch.float32)
+        w_gather = torch.zeros(1, 8, 3, 3, dtype=torch.float32)
+        w_inc8 = torch.zeros(8, 1, 3, 3, dtype=torch.float32)
+        w_out8 = torch.zeros(8, 1, 3, 3, dtype=torch.float32)
+        for k, (dx, dy) in enumerate(ATTACK_OFFSETS):
+            w_shift[k, 0, 1 + dy, 1 + dx] = 1.0
+            w_gather[0, k, 1 - dy, 1 - dx] = 1.0
+            w_inc8[k, 0, 1 - dy, 1 - dx] = 1.0
+            w_out8[k, 0, 1 + dy, 1 + dx] = 1.0
+
+        self.register_buffer('w_shift', w_shift)
+        self.register_buffer('w_gather', w_gather)
+        self.register_buffer('w_inc8', w_inc8)
+        self.register_buffer('w_out8', w_out8)
+        self.register_buffer('dir_idx', torch.arange(8, dtype=torch.long).view(1, 8, 1, 1))
+        self.register_buffer('off_diag', (1.0 - torch.eye(8, dtype=torch.float32)).view(1, 8, 8, 1, 1))
+        self.register_buffer('atk_scale', torch.tensor(1.0, dtype=torch.float32))
+
+        order_rank = {1: 7, 3: 6, 4: 5, 6: 4, 0: 3, 2: 2, 5: 1, 7: 0}
+        tie = [0.20 * order_rank[k] for k in range(8)]
+        self.register_buffer('tie_break', torch.tensor(tie, dtype=torch.float32).view(1, 8, 1, 1))
+        stie = [0.012 * order_rank[k] for k in range(8)]
+        self.register_buffer('score_tie', torch.tensor(stie, dtype=torch.float32).view(1, 8, 1, 1))
+
+        self.ally_net = nn.Sequential(
+            nn.Conv2d(7, 16, 3, padding=1), nn.ReLU(),
+            nn.Conv2d(16, 2, 1),
+        )
+        nn.init.zeros_(self.ally_net[-1].weight)
+        with torch.no_grad():
+            self.ally_net[-1].bias[0] = 2.5
+            self.ally_net[-1].bias[1] = 0.0
+
+        self.log_slope = nn.Parameter(torch.full((3,), 3.7, dtype=torch.float32))
+        self.corpse_pen = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
+
+        self.e_pre = nn.Conv2d(4, d_h, 1)
+        self.a_pre = nn.Conv2d(1, d_h, 1, bias=False)
+        self.res_pre = nn.Conv2d(5, d_h, 1, bias=False)
+        self.edge_out = nn.Sequential(
+            nn.ReLU(),
+            nn.Conv2d(d_h, d_h, 1), nn.ReLU(),
+            nn.Conv2d(d_h, 1, 1),
+        )
+        nn.init.orthogonal_(self.edge_out[-1].weight, 0.01)
+        nn.init.zeros_(self.edge_out[-1].bias)
+
+    def _shift8(self, z1: torch.Tensor) -> torch.Tensor:
+        return F.conv2d(z1, self.w_shift)
+
+    def _gather8(self, f8: torch.Tensor) -> torch.Tensor:
+        return F.conv2d(f8, self.w_gather)
+
+    def _st_bullet_and_margin(self, s: torch.Tensor, eadj: torch.Tensor, active_ally: torch.Tensor):
+        s_t = s + self.score_tie
+        s_mask = s_t.masked_fill(~eadj, -1e8)
+        soft = torch.softmax(2.0 * s_mask, dim=1)
+        hard = F.one_hot(s_mask.argmax(dim=1), num_classes=8).permute(0, 3, 1, 2).to(s.dtype)
+        alpha = (hard + soft - soft.detach()) * (active_ally * eadj.to(s.dtype))
+
+        n_opts = eadj.to(s.dtype).sum(dim=1, keepdim=True)
+        s_m = s.masked_fill(~eadj, -20.0)
+        top2_v, top2_i = s_m.topk(2, dim=1)
+        is_best = (self.dir_idx == top2_i[:, 0:1])
+        alt = torch.where(is_best, top2_v[:, 1:2], top2_v[:, 0:1])
+        margin = torch.tanh((s - alt) * 0.5) * 3.0 + (n_opts <= 1.5).to(s.dtype) * 10.0 + self.tie_break
+        return alpha, margin
+
+    def _prec_cavity(self, eff_src: torch.Tensor, margin_src: torch.Tensor):
+        inc_f = F.conv2d(eff_src, self.w_inc8, groups=8)
+        inc_m = F.conv2d(margin_src, self.w_inc8, groups=8)
+        diff = inc_m.unsqueeze(1) - inc_m.unsqueeze(2)
+        prec = torch.sigmoid(25.0 * diff) * self.off_diag
+        prior_e = (prec * inc_f.unsqueeze(1)).sum(dim=2)
+        tot_other_e = (self.off_diag * inc_f.unsqueeze(1)).sum(dim=2)
+        return F.conv2d(prior_e, self.w_out8, groups=8), F.conv2d(tot_other_e, self.w_out8, groups=8)
+
+    def _eval_edges(self, static_flat: torch.Tensor, hp_sh: torch.Tensor, pot_sh: torch.Tensor,
+                    prior: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
+        H, W = hp_sh.shape[-2], hp_sh.shape[-1]
+        slopes = self.log_slope.clamp(1.5, 4.5).exp()
+        hp_before = hp_sh - 0.20 * prior
+        g_alive = torch.sigmoid(slopes[0] * (hp_before + 0.002))
+        g_ego_fin = torch.sigmoid(slopes[1] * (0.20 - hp_before - 0.002))
+        g_grp_kill = torch.sigmoid(slopes[2] * (0.20 * (other + 1.0) - hp_sh - 0.002))
+        hp_res = hp_before.clamp(0.0, 1.0)
+        dyn = torch.stack([g_ego_fin, g_grp_kill, hp_res, 0.20 * other, 0.20 * pot_sh], dim=2).reshape(-1, 5, H, W)
+        raw_live = self.edge_out(static_flat + self.res_pre(dyn)).reshape(-1, 8, H, W)
+        return g_alive * F.softplus(raw_live + 1.0) - (1.0 - g_alive) * F.softplus(self.corpse_pen)
+
+    def forward(self, x: torch.Tensor) -> torch.Tensor:
+        p11 = x[:, :, 1:12, 1:12]
+        p9 = p11[:, :, 1:10, 1:10]
+
+        ally13 = (x[:, 1:2] > 0.5).float()
+        ally9 = ally13[:, :, 2:11, 2:11]
+        enemy11 = (p11[:, 3:4] > 0.5).float()
+
+        a_out = self.ally_net(p9)
+        psurv9 = torch.sigmoid(a_out[:, 0:1] + 1.0) * ally9
+        afeat9 = a_out[:, 1:2] * ally9
+
+        pot_sup11 = self._gather8(ally13.expand(-1, 8, -1, -1)) * enemy11
+        eadj9_f = self._shift8(enemy11)
+        eadj9 = eadj9_f > 0.5
+
+        hp9_sh = self._shift8(p11[:, 4:5] * enemy11)
+        pot9_sh = self._shift8(pot_sup11)
+        e11_in = torch.cat([p11[:, 4:5], p11[:, 5:6], p11[:, 6:7], pot_sup11 * 0.2], dim=1) * enemy11
+        e11_emb = self.e_pre(e11_in) * enemy11
+        e9_sh = F.conv2d(e11_emb.reshape(-1, 1, 11, 11), self.w_shift).reshape(-1, self.d_h, 8, 9, 9).transpose(1, 2)
+        a9_emb = self.a_pre(afeat9).unsqueeze(1)
+
+        other0 = (pot9_sh - ally9 * eadj9_f).clamp(min=0.0)
+        z0 = torch.zeros_like(hp9_sh)
+        static9 = (e9_sh + a9_emb).reshape(-1, self.d_h, 9, 9)
+        s0 = self._eval_edges(static9, hp9_sh, pot9_sh, z0, other0)
+        alpha0, m0 = self._st_bullet_and_margin(s0, eadj9, ally9)
+        eff0 = psurv9 * alpha0
+        prior5, other5 = self._prec_cavity(eff0, m0)
+
+        eadj5 = eadj9[:, :, 2:7, 2:7]
+        ally5 = ally9[:, :, 2:7, 2:7]
+        psurv5 = psurv9[:, :, 2:7, 2:7]
+        hp5_sh = hp9_sh[:, :, 2:7, 2:7]
+        pot5_sh = pot9_sh[:, :, 2:7, 2:7]
+        static5 = (e9_sh[:, :, :, 2:7, 2:7] + a9_emb[:, :, :, 2:7, 2:7]).reshape(-1, self.d_h, 5, 5)
+        s1 = self._eval_edges(static5, hp5_sh, pot5_sh, prior5, other5)
+        alpha1, m1 = self._st_bullet_and_margin(s1, eadj5, ally5)
+        eff1 = psurv5 * alpha1
+        prior_ego, other_ego = self._prec_cavity(eff1, m1)
+
+        hp_ego = hp9_sh[:, :, 4:5, 4:5]
+        pot_ego = pot9_sh[:, :, 4:5, 4:5]
+        static_ego = (e9_sh[:, :, :, 4:5, 4:5] + a9_emb[:, :, :, 4:5, 4:5]).reshape(-1, self.d_h, 1, 1)
+        s2_ego = self._eval_edges(static_ego, hp_ego, pot_ego, prior_ego, other_ego).reshape(-1, 8) + self.score_tie.view(1, 8)
+        return s2_ego * self.atk_scale
+
 
 class MAPPOActor(nn.Module):
     def __init__(self, hidden=256):
@@ -8,11 +155,10 @@
             nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 32, 3), nn.ReLU(),
             nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU())
         self.move_logits = nn.Linear(hidden, len(MOVE_OFFSETS))
-        self.atk_scorer = nn.Sequential(
-            nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 1, 1))
-        for head in (self.move_logits, self.atk_scorer[-1]):
-            nn.init.orthogonal_(head.weight, 0.01)
-            nn.init.zeros_(head.bias)
+        nn.init.orthogonal_(self.move_logits.weight, 0.01)
+        nn.init.zeros_(self.move_logits.bias)
+        self.atk_head = V8CavityHeadScaled(d_h=24)
+
         r, w = VIEW_RADIUS, 2 * VIEW_RADIUS + 1
         self.register_buffer('move_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in MOVE_OFFSETS], dtype=torch.long))
@@ -23,13 +169,11 @@
             [[dx == 0 and dy == 0 for dx, dy in MOVE_OFFSETS]], dtype=torch.bool))
         self.register_buffer('atk_idx', torch.tensor(
             [(r + dy) * w + (r + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
-        self.register_buffer('atk_local_idx', torch.tensor(
-            [(1 + dy) * 3 + (1 + dx) for dx, dy in ATTACK_OFFSETS], dtype=torch.long))
 
     def forward(self, obs):
         x = obs.permute(0, 3, 1, 2).contiguous()
         m_logits = self.move_logits(self.features(x))
-        a_logits = self.atk_scorer(x[:, :, 4:9, 4:9].contiguous()).flatten(1).index_select(1, self.atk_local_idx)
+        a_logits = self.atk_head(x)
         raw = torch.cat([m_logits, a_logits], dim=-1)
         flat = obs.flatten(1, 2)
         wall, enemy = flat[..., 0], flat[..., 3]
```

## Cell 13 (`code`) — `+99 / -26`

```diff
--- old/cell_13
+++ new/cell_13
@@ -6,9 +6,54 @@
     (MOVE_OFFSETS if i < 13 else ATTACK_OFFSETS).index((dx, -dy)) + (0 if i < 13 else 13)
     for i, (dx, dy) in enumerate(_ALL_OFFSETS)
 ], dtype=np.int64)
+_ATK_DELTA_NP = np.array(ATTACK_OFFSETS, dtype=np.int32)
+
+def _local_priority_kill_pool(rew_r, term_r, mr_pre, pos_r, act_r, local_radius=2):
+    """
+    100% Zero-Sum Conservative Local Combat-Cluster Kill-Pool (dist <= 2):
+    - Exact GridWorld.h:213 live-hit & corpse-shot detection.
+    - Clean kill (q_corpse == 0): shares +5.00 among local live hitters (dist <= 2).
+    - Overkill collision (q_corpse >= 1): routes +5.00 to local neighbors who switched to OTHER live targets
+      (or equalizes across all attackers on (kx, ky) when isolated to eliminate the +/-2.60 KS coin-flip jackpot).
+    """
+    alive_mask = mr_pre > 0.5
+    is_atk = alive_mask & (act_r >= 13)
+    got_kill = is_atk & (~term_r) & (rew_r > 1.0)
+    if not got_kill.any():
+        return rew_r
+
+    live_hit = is_atk & ((~term_r & (rew_r > 0.05)) | (term_r & (rew_r > -0.90)))
+    corpse_hit = is_atk & (~term_r) & (rew_r < -0.005)
+
+    r_out = rew_r.copy()
+    tgt_xy = np.full((len(rew_r), 2), -999, dtype=np.int32)
+    atk_idx = np.nonzero(is_atk)[0]
+    tgt_xy[atk_idx] = pos_r[atk_idx] + _ATK_DELTA_NP[act_r[atk_idx] - 13]
+
+    for ki in np.nonzero(got_kill)[0]:
+        kbonus = rew_r[ki] - np.float32(0.18)
+        r_out[ki] -= kbonus
+        kx, ky = int(tgt_xy[ki, 0]), int(tgt_xy[ki, 1])
+        same_cell = is_atk & (tgt_xy[:, 0] == kx) & (tgt_xy[:, 1] == ky)
+        q_corpse = int((corpse_hit & same_cell).sum())
+
+        if q_corpse == 0:
+            pool_mask = live_hit & same_cell
+        else:
+            in_rad = np.maximum(np.abs(pos_r[:, 0] - kx), np.abs(pos_r[:, 1] - ky)) <= local_radius
+            clean_neighbors = live_hit & (~same_cell) & in_rad
+            pool_mask = clean_neighbors if clean_neighbors.any() else ((live_hit | corpse_hit) & same_cell)
+
+        cnt = int(pool_mask.sum())
+        if cnt > 0:
+            r_out[pool_mask] += np.float32(kbonus / cnt)
+        else:
+            r_out[ki] += kbonus
+    return r_out
+
 
 class _SingleEnvWorker:
-    """Single-env wrapper quantizing obs/state to uint8 and computing truncation info cleanly."""
+    """Single-env wrapper quantizing obs/state to uint8 and computing local kill-pool & truncation info cleanly."""
     def __init__(self, setting, max_cycles, seed, reward_args, need_blue_state=False):
         self.env = bz.parallel_env(setting, max_cycles=max_cycles, seed=seed, **reward_args)
         self.R = team_names(self.env, 'red')
@@ -58,15 +103,29 @@
         if self.vflip:
             act_r = VFLIP_ACTION[act_r]
             act_b = VFLIP_ACTION[act_b]
+
+        pos_r = np.full((self.N, 2), -999, dtype=np.int32)
+        mr_pre = np.zeros(self.N, dtype=np.float32)
+        r_handle = self.env.handles[0]
+        if self.env.env.get_num(r_handle) > 0:
+            r_ids = self.env.env.get_agent_id(r_handle)
+            r_pos = self.env.env.get_pos(r_handle)
+            r_alv = self.env.env.get_alive(r_handle)
+            valid_id = (r_ids >= 0) & (r_ids < self.N) & r_alv
+            pos_r[r_ids[valid_id]] = r_pos[valid_id]
+            mr_pre[r_ids[valid_id]] = 1.0
+
         actions = {n: int(act_r[i]) for i, n in enumerate(self.R) if n in self.live}
         actions.update({n: int(act_b[i]) for i, n in enumerate(self.B) if n in self.live})
         nxt, rewards, terms, truncs, _ = self.env.step(actions)
-        rew_r = np.array([rewards.get(n, 0.0) for n in self.R], dtype=np.float32)
+        raw_rew_r = np.array([rewards.get(n, 0.0) for n in self.R], dtype=np.float32)
         rew_b = np.array([rewards.get(n, 0.0) for n in self.B], dtype=np.float32)
         term_r = np.array([bool(terms.get(n, False)) for n in self.R], dtype=bool)
         term_b = np.array([bool(terms.get(n, False)) for n in self.B], dtype=bool)
         trunc_r = np.array([bool(truncs.get(n, False)) for n in self.R], dtype=bool)
         trunc_b = np.array([bool(truncs.get(n, False)) for n in self.B], dtype=bool)
+
+        rew_r = _local_priority_kill_pool(raw_rew_r, term_r, mr_pre, pos_r, act_r, local_radius=2)
 
         nxt_live = set(self.env.agents)
         phi_next_r = np.array([
@@ -79,13 +138,13 @@
             if (n in nxt and not terms.get(n, False)) else 0.0
             for n in self.B
         ], dtype=np.float32)
-        dphi_r = (0.99 * phi_next_r - self.phi_r)  # caller scales by approach_coef (using cfg gamma below)
         phi_cur_r, phi_cur_b = self.phi_r, self.phi_b
 
         finished = (len(nxt_live) == 0)
         true_term_ep = False
         info = {'phi_cur_r': phi_cur_r, 'phi_nxt_r': phi_next_r,
-                'phi_cur_b': phi_cur_b, 'phi_nxt_b': phi_next_b}
+                'phi_cur_b': phi_cur_b, 'phi_nxt_b': phi_next_b,
+                'raw_rew_r': raw_rew_r}
 
         if finished:
             st = self.env.get_stats()
@@ -226,8 +285,12 @@
 
 MAPPO_CFG = dict(
     num_envs=4, max_cycles=500, rollout_len=64, gamma=0.99, gae_lambda=0.95,
-    lr=3e-4, lr_end_frac=0.10, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
-    entropy_coef=0.01, entropy_end=0.004, entropy_decay_start=0.55, vf_coef=0.5, max_grad_norm=0.5,
+    lr=3e-4, lr_end_frac=0.10, atk_lr_mult=3.5,
+    epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
+    entropy_coef=0.01, entropy_end=0.004, entropy_decay_start=0.55,
+    atk_entropy_end=0.0005, atk_entropy_start_rho=0.40,
+    atk_scale_start_rho=0.75, atk_scale_end_rho=1.00, atk_scale_train_max=1.5, atk_scale_export=20.0,
+    vf_coef=0.5, max_grad_norm=0.5,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
     approach_coef=0.05, print_every=10,
     pfsp_win_gate=0.90, pfsp_min_eps=20, pfsp_fallback_rho=0.20,
@@ -242,7 +305,6 @@
     return snap
 
 def _downsample_state_batch_torch(state_u8):
-    # (..., 45, 45, 7) uint8 -> (..., 9, 9, 7) float32 on DEVICE
     s = torch.as_tensor(state_u8, dtype=torch.float32, device=DEVICE) * 0.01
     lead = s.shape[:-3]
     return s.reshape(*lead, 9, 5, 9, 5, 7).mean(dim=(-4, -2))
@@ -253,14 +315,20 @@
     K, T, N = cfg['num_envs'], cfg['rollout_len'], 81
     vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=False)
     model = MAPPO().to(DEVICE)
-    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], eps=1e-5)
+
+    atk_param_ids = {id(p) for p in model.actor.atk_head.parameters()}
+    base_params = [p for p in model.parameters() if id(p) not in atk_param_ids]
+    atk_params = list(model.actor.atk_head.parameters())
+    optimizer = torch.optim.Adam([
+        {'params': base_params, 'lr': cfg['lr']},
+        {'params': atk_params, 'lr': cfg['lr'] * cfg['atk_lr_mult']},
+    ], eps=1e-5)
     random_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
 
-    # PFSP-Lite opponent pool (100% self-generated inside notebook; base_policy is NEVER used here)
     pool, pool_ema_win = [], []
     selfplay_active = False
     last_snap_rho = -1.0
-    env_opp_id = [-2 for _ in range(K)]  # -2=random, -1=latest self-play, >=0=historical snapshot
+    env_opp_id = [-2 for _ in range(K)]
 
     def sample_opp():
         if not selfplay_active:
@@ -298,8 +366,15 @@
             cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
             ent_prog = min(1.0, max(0.0, (rho - cfg['entropy_decay_start']) / max(1e-6, 1.0 - cfg['entropy_decay_start'])))
             cur_ent_coef = cfg['entropy_coef'] + (cfg['entropy_end'] - cfg['entropy_coef']) * ent_prog
-            for pg in optimizer.param_groups:
-                pg['lr'] = cur_lr
+
+            atk_ent_prog = min(1.0, max(0.0, (rho - cfg['atk_entropy_start_rho']) / max(1e-6, 1.0 - cfg['atk_entropy_start_rho'])))
+            cur_atk_ent = cfg['entropy_coef'] + (cfg['atk_entropy_end'] - cfg['entropy_coef']) * atk_ent_prog
+            atk_prog = min(1.0, max(0.0, (rho - cfg['atk_scale_start_rho']) / max(1e-6, cfg['atk_scale_end_rho'] - cfg['atk_scale_start_rho'])))
+            cur_atk_scale = 1.0 + (cfg['atk_scale_train_max'] - 1.0) * atk_prog
+            model.actor.atk_head.atk_scale.fill_(cur_atk_scale)
+
+            optimizer.param_groups[0]['lr'] = cur_lr
+            optimizer.param_groups[1]['lr'] = cur_lr * cfg['atk_lr_mult']
 
             if not selfplay_active:
                 recent_w = np.mean([e['winner'] == 'red' for e in episodes[-20:]]) if len(episodes) >= cfg['pfsp_min_eps'] else 0.0
@@ -361,15 +436,8 @@
                 env_steps += K
 
                 r_step = rew_r.copy()
-                ep_return += rew_r * mr
                 for k in range(K):
-                    live_hit = (rew_r[k] > 0.05) & (mr[k] > 0.5)
-                    h_cnt = int(live_hit.sum())
-                    if h_cnt > 0:
-                        kill_bonus = np.where(live_hit & (rew_r[k] > 1.0), rew_r[k] - np.float32(0.18), np.float32(0.0))
-                        k_pool = float(kill_bonus.sum())
-                        if k_pool > 0.0:
-                            r_step[k] = r_step[k] - kill_bonus + np.float32(k_pool / h_cnt) * live_hit
+                    ep_return[k] += infos[k]['raw_rew_r'] * mr[k]
                 if cfg['approach_coef']:
                     for k in range(K):
                         r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
@@ -452,11 +520,14 @@
                         (new_vnorm - target_norm_all[k_idx]).pow(2),
                         (v_clipped - target_norm_all[k_idx]).pow(2),
                     ).mean()
-                    entropy = dist.entropy().mean()
-                    loss = pgloss + cfg['vf_coef'] * vloss - cur_ent_coef * entropy
+                    ent_vec = dist.entropy()
+                    ent_w = torch.where(aall[k_idx] >= 13, cur_atk_ent, cur_ent_coef)
+                    entropy = ent_vec.mean()
+                    loss = pgloss + cfg['vf_coef'] * vloss - (ent_w * ent_vec).mean()
                     optimizer.zero_grad()
                     loss.backward()
-                    nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
+                    nn.utils.clip_grad_norm_(base_params, cfg['max_grad_norm'])
+                    nn.utils.clip_grad_norm_(atk_params, cfg['max_grad_norm'])
                     optimizer.step()
 
             iter_dt = time.monotonic() - t_it0
@@ -473,13 +544,15 @@
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v7 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                print(f'[MAPPO-v8 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
                       f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
-                      f'pool={len(pool)} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
+                      f'pool={len(pool)} scale={cur_atk_scale:.1f} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
+    # Lock sharp attack selection scale cleanly before saving TorchScript checkpoint (keeps move_logits at tau=1.0)!
+    model.actor.atk_head.atk_scale.fill_(cfg['atk_scale_export'])
     elapsed = time.monotonic() - start
-    print('MAPPO-v7', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('MAPPO-v8', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return model, history, episodes
```
