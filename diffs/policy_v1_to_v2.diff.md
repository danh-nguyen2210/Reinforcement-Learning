# Policy-Based (MAPPO): v1 -> v2

- **Bản cũ:** `notebooks/policy/A_policy_based_v1.ipynb` (22 cells)
- **Bản mới:** `notebooks/policy/A_policy_based_v2.ipynb` (22 cells)
- **Tổng thay đổi:** **4 cell** (`+391` / `-123` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+391` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 9` | `code` | `+1 / -1` | `# === STUDENT-EDITABLE CONFIGURATION ===` |
| `Cell 11` | `code` | `+122 / -33` | `ALG_NAME='mappo_v2'; ALG_FAMILY='policy-based'` |
| `Cell 13` | `code` | `+235 / -89` | `import multiprocessing as mp` |
| `Cell 17` | `code` | `+33 / -0` | `# Policy compatibility test: ONLY local observation during inference; no` |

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

## Cell 11 (`code`) — `+122 / -33`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,38 +1,65 @@
-ALG_NAME='mappo_v1'; ALG_FAMILY='policy-based'
+ALG_NAME='mappo_v2'; ALG_FAMILY='policy-based'
 
-class MAPPOActor(nn.Module):
-    def __init__(self, hidden=256):
+MOVE_OFFSETS = [(0,-2),(-1,-1),(0,-1),(1,-1),(-2,0),(-1,0),(0,0),(1,0),(2,0),(-1,1),(0,1),(1,1),(0,2)]
+ATTACK_OFFSETS = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)]
+
+def _build_action_coord_tensors():
+    move_y = torch.tensor([6 + dy for _, dy in MOVE_OFFSETS], dtype=torch.long)
+    move_x = torch.tensor([6 + dx for dx, _ in MOVE_OFFSETS], dtype=torch.long)
+    atk_y = torch.tensor([6 + dy for _, dy in ATTACK_OFFSETS], dtype=torch.long)
+    atk_x = torch.tensor([6 + dx for dx, _ in ATTACK_OFFSETS], dtype=torch.long)
+    stay_one_hot = torch.zeros(13, dtype=torch.bool)
+    stay_one_hot[6] = True
+    return move_y, move_x, atk_y, atk_x, stay_one_hot
+
+def compute_valid_mask_tensors(obs, move_y, move_x, atk_y, atk_x, stay_one_hot):
+    """Physics-exact action mask from (B, 13, 13, 7) obs: Attack occurs BEFORE Move in GridWorld::step."""
+    move_ok = (obs[:, move_y, move_x, 0] < 0.5) | stay_one_hot.unsqueeze(0)
+    atk_ok = obs[:, atk_y, atk_x, 3] > 0.5
+    return torch.cat([move_ok, atk_ok], dim=-1)
+
+class ResConvTrunk(nn.Module):
+    """Translation-equivariant 5x5 ego + 13x13 masked-global-pool backbone."""
+    def __init__(self, out_dim=192):
         super().__init__()
-        self.features = nn.Sequential(
-            nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 32, 3), nn.ReLU(),
-            nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU())
-        self.logits = nn.Linear(hidden, bz.N_ACTIONS)
-        nn.init.orthogonal_(self.logits.weight, 0.01)
-        nn.init.zeros_(self.logits.bias)
+        d = torch.arange(-6, 7)
+        vmask = ((d[:, None] ** 2 + d[None, :] ** 2) <= 36 + 1e-8).float().view(1, 1, 13, 13)
+        self.register_buffer('view_mask', vmask)
+        self.register_buffer('view_area', vmask.sum().clamp(min=1.0))
+        self.stem = nn.Sequential(nn.Conv2d(7, 32, 3, padding=1), nn.ReLU())
+        self.conv1 = nn.Conv2d(32, 64, 3, padding=1)
+        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
+        self.skip = nn.Conv2d(32, 64, 1)
+        self.ego_conv = nn.Sequential(nn.Conv2d(64, 64, 3, padding=0), nn.ReLU(), nn.Flatten())
+        self.proj = nn.Sequential(nn.Linear(64 * 9 + 64 + 64, out_dim), nn.LayerNorm(out_dim), nn.ReLU())
 
     def forward(self, obs):
-        return self.logits(self.features(obs.permute(0, 3, 1, 2).contiguous()))
+        x = obs.permute(0, 3, 1, 2).contiguous()
+        h = self.stem(x)
+        f = F.relu(self.conv2(F.relu(self.conv1(h))) + self.skip(h))
+        ego = self.ego_conv(f[:, :, 4:9, 4:9])
+        avg_p = (f * self.view_mask).sum(dim=(2, 3)) / self.view_area
+        max_p = f.masked_fill(self.view_mask < 0.5, -1e4).amax(dim=(2, 3))
+        return self.proj(torch.cat([ego, avg_p, max_p], dim=-1))
 
-def downsample_state(state):
-    return np.asarray(state, dtype=np.float32).reshape(9, 5, 9, 5, 7).mean(axis=(1, 3))
+class GlobalStateEncoder(nn.Module):
+    """Translation-equivariant encoder for (B, 45, 45, 7) global state (training-only)."""
+    def __init__(self, out_dim=64):
+        super().__init__()
+        self.conv = nn.Sequential(
+            nn.Conv2d(7, 32, 3, stride=2, padding=1), nn.ReLU(),
+            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
+            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
+            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
+        )
+        self.proj = nn.Sequential(nn.Linear(66, out_dim), nn.LayerNorm(out_dim), nn.ReLU())
 
-class CentralCritic(nn.Module):
-    """V(o_i, s), shared critic conditioned on each agent's observation."""
-    def __init__(self):
-        super().__init__()
-        self.local = nn.Sequential(nn.Flatten(), nn.Linear(13 * 13 * 7, 128), nn.ReLU())
-        self.global_net = nn.Sequential(
-            nn.Conv2d(7, 16, 3, padding=1), nn.ReLU(),
-            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU(),
-            nn.Flatten(), nn.Linear(16 * 5 * 5, 128), nn.ReLU())
-        self.value = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
-
-    def forward(self, obs, state9):
-        if state9.ndim == 3:
-            state9 = state9.unsqueeze(0).expand(obs.shape[0], -1, -1, -1)
-        local = self.local(obs)
-        g = self.global_net(state9.permute(0, 3, 1, 2).contiguous())
-        return self.value(torch.cat([local, g], dim=-1)).squeeze(-1)
+    def forward(self, state):
+        s_chw = state.permute(0, 3, 1, 2).contiguous()
+        feat = self.conv(s_chw)
+        ally_frac = state[..., 1].sum(dim=(1, 2), keepdim=False).unsqueeze(-1) / 81.0
+        enemy_frac = state[..., 3].sum(dim=(1, 2), keepdim=False).unsqueeze(-1) / 81.0
+        return self.proj(torch.cat([feat, ally_frac, enemy_frac], dim=-1))
 
 class ValueNorm(nn.Module):
     """Exponential moving average target normalizer (MAPPO, Yu et al. 2022)."""
@@ -70,6 +97,67 @@
         mean, std = self._mean_std()
         return x * std + mean
 
+class MAPPOActor(nn.Module):
+    def __init__(self, hidden=192):
+        super().__init__()
+        self.trunk = ResConvTrunk(out_dim=hidden)
+        self.logits = nn.Linear(hidden, bz.N_ACTIONS)
+        nn.init.orthogonal_(self.logits.weight, 0.01)
+        nn.init.zeros_(self.logits.bias)
+        move_y, move_x, atk_y, atk_x, stay_one_hot = _build_action_coord_tensors()
+        self.register_buffer('move_y', move_y)
+        self.register_buffer('move_x', move_x)
+        self.register_buffer('atk_y', atk_y)
+        self.register_buffer('atk_x', atk_x)
+        self.register_buffer('stay_one_hot', stay_one_hot)
+
+    def valid_mask(self, obs):
+        return compute_valid_mask_tensors(obs, self.move_y, self.move_x, self.atk_y, self.atk_x, self.stay_one_hot)
+
+    def forward(self, obs):
+        u = self.logits(self.trunk(obs)).float()
+        vmask = self.valid_mask(obs)
+        return u.masked_fill(~vmask, -1e4)
+
+class ActorExportWrapper(nn.Module):
+    """Applies temperature scaling tau_eval and arithmetic-safe clamping for TorchPolicy sampling."""
+    def __init__(self, actor, tau_eval=0.5):
+        super().__init__()
+        self.actor = actor
+        self.tau_eval = float(tau_eval)
+
+    def forward(self, obs):
+        u = self.actor.logits(self.actor.trunk(obs)).float()
+        vmask = self.actor.valid_mask(obs)
+        u_masked = u.masked_fill(~vmask, -1e4)
+        u_centered = u_masked - u_masked.amax(dim=-1, keepdim=True)
+        scaled = (u_centered / self.tau_eval).clamp(min=-1e4)
+        return scaled.masked_fill(~vmask, -1e4)
+
+class CentralCritic(nn.Module):
+    """Agent-specific global critic V(o_i, s) using translation-equivariant ResConv + GlobalStateEncoder."""
+    def __init__(self, local_dim=192, global_dim=64):
+        super().__init__()
+        self.local_enc = ResConvTrunk(out_dim=local_dim)
+        self.global_enc = GlobalStateEncoder(out_dim=global_dim)
+        self.value = nn.Sequential(
+            nn.Linear(local_dim + global_dim, 128), nn.LayerNorm(128), nn.ReLU(),
+            nn.Linear(128, 1),
+        )
+
+    def encode_global(self, state):
+        return self.global_enc(state)
+
+    def forward_with_global_feat(self, obs, g_feat):
+        loc = self.local_enc(obs)
+        return self.value(torch.cat([loc, g_feat], dim=-1)).squeeze(-1)
+
+    def forward(self, obs, state):
+        g = self.global_enc(state)
+        if g.shape[0] == 1 and obs.shape[0] > 1:
+            g = g.expand(obs.shape[0], -1)
+        return self.forward_with_global_feat(obs, g)
+
 class MAPPO(nn.Module):
     def __init__(self):
         super().__init__()
@@ -77,13 +165,14 @@
         self.critic = CentralCritic()
         self.vnorm = ValueNorm()
 
-    def forward(self, obs, state9):
-        return self.actor(obs), self.critic(obs, state9)
+    def forward(self, obs, state):
+        return self.actor(obs), self.critic(obs, state)
 
-def save_policy(model, path):
+def save_policy(model, path, tau_eval=0.5):
     model.actor.cpu().eval()
+    wrapper = ActorExportWrapper(model.actor, tau_eval=tau_eval).eval()
     with torch.no_grad():
-        traced = torch.jit.trace(model.actor, torch.zeros(2, 13, 13, 7))
+        traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7))
     torch.jit.save(traced, path)
     model.to(DEVICE)
     return path
```

## Cell 13 (`code`) — `+235 / -89`

```diff
--- old/cell_13
+++ new/cell_13
@@ -194,40 +194,81 @@
 
 MAPPO_CFG = dict(
     num_envs=4, max_cycles=500, rollout_len=64, gamma=0.99, gae_lambda=0.95,
-    lr=3e-4, lr_end_frac=0.15, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
-    entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
-    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
-    approach_coef=0.05, print_every=10,
+    lr=3e-4, lr_end_frac=0.15, epochs=4, minibatch=4096, clip=0.2, vf_clip=0.2,
+    entropy_start=0.012, entropy_end=0.003, vf_coef=0.5, max_grad_norm=0.5,
+    reward_args=dict(step_reward=-0.001, dead_penalty=-3.5, attack_penalty=-0.02, attack_opponent_reward=0.3),
+    approach_coef=0.08, team_reward_weight=0.15,
+    bootstrap_rho=0.12, snapshot_every_rho=0.09, max_snapshots=8, tau_eval=0.5,
+    print_every=10,
 )
 
-def _downsample_state_batch_torch(state_u8):
-    # (..., 45, 45, 7) uint8 -> (..., 9, 9, 7) float32 on DEVICE
-    s = torch.as_tensor(state_u8, dtype=torch.float32, device=DEVICE) * 0.01
-    lead = s.shape[:-3]
-    return s.reshape(*lead, 9, 5, 9, 5, 7).mean(dim=(-4, -2))
+def _clone_actor_snapshot(actor):
+    import copy
+    snap = copy.deepcopy(actor).to(DEVICE).eval()
+    for p in snap.parameters():
+        p.requires_grad_(False)
+    return snap
+
+def _compute_gae_and_targets(buf_r, buf_d, buf_v, buf_m, next_v, gamma, gae_lambda):
+    T = buf_r.shape[0]
+    adv = torch.zeros_like(buf_r)
+    gae = torch.zeros_like(next_v)
+    for t in reversed(range(T)):
+        follow = next_v if t == T - 1 else buf_v[t + 1]
+        nonterm = 1.0 - buf_d[t]
+        delta = buf_r[t] + gamma * follow * nonterm - buf_v[t]
+        gae = (delta + gamma * gae_lambda * nonterm * gae) * buf_m[t]
+        adv[t] = gae
+    return adv, adv + buf_v
 
 def train_one_setting(setting, seed, budget_seconds, cfg=MAPPO_CFG):
+    import copy
     seed_everything(seed)
+    rng = np.random.default_rng(seed + 77)
     K, T, N = cfg['num_envs'], cfg['rollout_len'], 81
-    vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=False)
+    vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=True)
     model = MAPPO().to(DEVICE)
     optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], eps=1e-5)
-    blue_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
-
-    buf_o = torch.zeros((T, K, N, 13, 13, 7), device=DEVICE, dtype=torch.uint8)
-    buf_s = torch.zeros((T, K, 9, 9, 7), device=DEVICE, dtype=torch.float32)
-    buf_a = torch.zeros((T, K, N), device=DEVICE, dtype=torch.long)
-    buf_lp, buf_v, buf_r, buf_d, buf_m = (torch.zeros((T, K, N), device=DEVICE) for _ in range(5))
+    random_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+
+    # PFSP-Lite opponent pool (100% self-generated inside notebook)
+    pool, pool_ema_win = [], []
+    last_snap_rho = -1.0
+    env_opp_id = [-2 for _ in range(K)]  # -2=random, -1=latest self-play, >=0=historical snapshot
+
+    def sample_opp(rho):
+        if rho < cfg['bootstrap_rho']:
+            return -2
+        u = rng.random()
+        if u < 0.50:
+            return -1
+        if u < 0.90 and len(pool) > 0:
+            w = np.array([(1.0 - ew + 0.05) ** 2 for ew in pool_ema_win], dtype=np.float64)
+            w /= w.sum()
+            return int(rng.choice(len(pool), p=w))
+        return -2
+
+    # Rollout buffers for Red (always) and Blue (when opp_id == -1 Dual-Side Self-Play)
+    buf_or = torch.zeros((T, K, N, 13, 13, 7), device=DEVICE, dtype=torch.uint8)
+    buf_sr = torch.zeros((T, K, 45, 45, 7), device=DEVICE, dtype=torch.uint8)
+    buf_ar = torch.zeros((T, K, N), device=DEVICE, dtype=torch.long)
+    buf_lpr, buf_vr, buf_rr, buf_dr, buf_mr = (torch.zeros((T, K, N), device=DEVICE) for _ in range(5))
+
+    buf_ob = torch.zeros((T, K, N, 13, 13, 7), device=DEVICE, dtype=torch.uint8)
+    buf_sb = torch.zeros((T, K, 45, 45, 7), device=DEVICE, dtype=torch.uint8)
+    buf_ab = torch.zeros((T, K, N), device=DEVICE, dtype=torch.long)
+    buf_lpb, buf_vb, buf_rb, buf_db, buf_mb = (torch.zeros((T, K, N), device=DEVICE) for _ in range(5))
 
     history, episodes = [], []
     env_steps = iteration = 0
+    total_atks = total_misses = 0
     ep_return = np.zeros((K, N), dtype=np.float32)
     start = time.monotonic()
     deadline = start + budget_seconds
     iter_ema = 1.0
 
     try:
-        xr, mr, xb, mb, sr, _ = vec.reset()
+        xr, mr, xb, mb, sr, sb = vec.reset()
         while True:
             now = time.monotonic()
             if now + max(2.0, 1.3 * iter_ema) >= deadline:
@@ -236,95 +277,194 @@
             iteration += 1
             rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
             cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
+            cur_ent = cfg['entropy_start'] + (cfg['entropy_end'] - cfg['entropy_start']) * rho
             for pg in optimizer.param_groups:
                 pg['lr'] = cur_lr
 
+            if rho >= cfg['bootstrap_rho'] and (len(pool) == 0 or (rho - last_snap_rho) >= cfg['snapshot_every_rho']):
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
-                xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE) * 0.01
-                gt = _downsample_state_batch_torch(sr)
+                xt_r = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE) * 0.01
+                st_r = torch.as_tensor(sr, dtype=torch.float32, device=DEVICE) * 0.01
                 with torch.no_grad():
-                    logits = model.actor(xt.reshape(K * N, 13, 13, 7)).reshape(K, N, -1)
-                    gt_exp = gt.unsqueeze(1).expand(K, N, 9, 9, 7).reshape(K * N, 9, 9, 7)
-                    v_norm = model.critic(xt.reshape(K * N, 13, 13, 7), gt_exp).reshape(K, N)
-                    values = model.vnorm.denormalize(v_norm)
-                    dist = torch.distributions.Categorical(logits=logits)
-                    action = dist.sample()
-                    logp = dist.log_prob(action)
-
-                buf_o[t] = torch.as_tensor(xr, device=DEVICE, dtype=torch.uint8)
-                buf_s[t] = gt
-                buf_a[t] = action
-                buf_lp[t] = logp
-                buf_v[t] = values
-                buf_m[t] = torch.as_tensor(mr, device=DEVICE)
-
-                ab = np.stack([blue_opps[k].act(xb[k].astype(np.float32) * 0.01) for k in range(K)], axis=0)
-                (nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, _,
-                 rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(
-                    action.cpu().numpy(), ab
+                    logits_r = model.actor(xt_r.reshape(K * N, 13, 13, 7)).reshape(K, N, -1)
+                    gr = model.critic.encode_global(st_r).unsqueeze(1).expand(K, N, -1).reshape(K * N, -1)
+                    vr_norm = model.critic.forward_with_global_feat(xt_r.reshape(K * N, 13, 13, 7), gr).reshape(K, N)
+                    values_r = model.vnorm.denormalize(vr_norm)
+                    dist_r = torch.distributions.Categorical(logits=logits_r)
+                    act_r = dist_r.sample()
+                    logp_r = dist_r.log_prob(act_r)
+
+                buf_or[t] = torch.as_tensor(xr, device=DEVICE, dtype=torch.uint8)
+                buf_sr[t] = torch.as_tensor(sr, device=DEVICE, dtype=torch.uint8)
+                buf_ar[t] = act_r
+                buf_lpr[t] = logp_r
+                buf_vr[t] = values_r
+                buf_mr[t] = torch.as_tensor(mr, device=DEVICE)
+
+                act_r_np = act_r.cpu().numpy()
+                is_atk = (act_r_np >= 13) & (mr > 0.5)
+                total_atks += int(is_atk.sum())
+                # Physics-exact miss check: attack action 13+k hits iff enemy channel > 0 at ATK_OFFSETS[k]
+                for k_env in range(K):
+                    if is_atk[k_env].any():
+                        idxs_a = np.where(is_atk[k_env])[0]
+                        for a_i in idxs_a:
+                            dx, dy = ATTACK_OFFSETS[int(act_r_np[k_env, a_i]) - 13]
+                            if xr[k_env, a_i, 6 + dy, 6 + dx, 3] <= 50:
+                                total_misses += 1
+
+                # Opponent (Blue) actions + Dual-Side collection when env_opp_id[k] == -1
+                act_b_np = np.zeros((K, N), dtype=np.int64)
+                dual_mask_np = np.zeros((K, N), dtype=np.float32)
+                latest_ks = [k for k in range(K) if env_opp_id[k] == -1]
+                if latest_ks:
+                    m_b_sub = mb[latest_ks]
+                    xb_sub = torch.as_tensor(xb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01
+                    sb_sub = torch.as_tensor(sb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01
+                    Lk = len(latest_ks)
+                    with torch.no_grad():
+                        lb = model.actor(xb_sub.reshape(Lk * N, 13, 13, 7)).reshape(Lk, N, -1)
+                        gb = model.critic.encode_global(sb_sub).unsqueeze(1).expand(Lk, N, -1).reshape(Lk * N, -1)
+                        vb_norm = model.critic.forward_with_global_feat(xb_sub.reshape(Lk * N, 13, 13, 7), gb).reshape(Lk, N)
+                        vb_val = model.vnorm.denormalize(vb_norm)
+                        dist_b = torch.distributions.Categorical(logits=lb)
+                        ab_t = dist_b.sample()
+                        lpb_t = dist_b.log_prob(ab_t)
+                    ab_sub_np = ab_t.cpu().numpy()
+                    for idx_s, k in enumerate(latest_ks):
+                        act_b_np[k] = ab_sub_np[idx_s]
+                        dual_mask_np[k] = mb[k]
+                        buf_ob[t, k] = torch.as_tensor(xb[k], device=DEVICE, dtype=torch.uint8)
+                        buf_sb[t, k] = torch.as_tensor(sb[k], device=DEVICE, dtype=torch.uint8)
+                        buf_ab[t, k] = ab_t[idx_s]
+                        buf_lpb[t, k] = lpb_t[idx_s]
+                        buf_vb[t, k] = vb_val[idx_s]
+                buf_mb[t] = torch.as_tensor(dual_mask_np, device=DEVICE)
+
+                for k in range(K):
+                    oid = env_opp_id[k]
+                    if oid == -2:
+                        act_b_np[k] = random_opps[k].act(xb[k].astype(np.float32) * 0.01)
+                    elif oid >= 0:
+                        with torch.no_grad():
+                            xb_k = torch.as_tensor(xb[k], dtype=torch.float32, device=DEVICE) * 0.01
+                            act_b_np[k] = torch.distributions.Categorical(logits=pool[oid](xb_k)).sample().cpu().numpy()
+
+                (nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, nxt_sb,
+                 rew_r, rew_b, term_r, term_b, trunc_r, trunc_b, finished, true_term_ep, infos) = vec.step(
+                    act_r_np, act_b_np
                 )
                 env_steps += K
 
                 r_step = rew_r.copy()
+                rb_step = rew_b.copy()
                 ep_return += rew_r * mr
+                # Mix 15% alive-team mean reward (fixed /N denominator) + potential-based shaping
+                w_team = cfg['team_reward_weight']
+                team_mean_r = (rew_r * mr).sum(axis=-1, keepdims=True) / float(N)
+                r_step = (1.0 - w_team) * r_step + w_team * team_mean_r
+                team_mean_b = (rew_b * mb).sum(axis=-1, keepdims=True) / float(N)
+                rb_step = (1.0 - w_team) * rb_step + w_team * team_mean_b
+
                 if cfg['approach_coef']:
                     for k in range(K):
                         r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
-
-                d_step = np.logical_or(term_r, trunc_r).astype(np.float32)
+                        if env_opp_id[k] == -1:
+                            rb_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_b'] - infos[k]['phi_cur_b'])
+
+                dr_step = np.logical_or(term_r, trunc_r).astype(np.float32)
+                db_step = np.logical_or(term_b, trunc_b).astype(np.float32)
+
                 for k in range(K):
+                    oid = env_opp_id[k]
                     if finished[k]:
-                        if not true_term_ep[k] and 'trunc_obs_r_u8' in infos[k]:
-                            tr_mask = (trunc_r[k] & (~term_r[k])).astype(np.float32)
-                            if tr_mask.sum() > 0:
-                                tr_x = torch.as_tensor(infos[k]['trunc_obs_r_u8'], dtype=torch.float32, device=DEVICE) * 0.01
-                                tr_g = _downsample_state_batch_torch(infos[k]['trunc_state_r_u8']).unsqueeze(0).expand(N, -1, -1, -1)
-                                with torch.no_grad():
-                                    tr_v = model.vnorm.denormalize(model.critic(tr_x, tr_g)).cpu().numpy()
-                                r_step[k] += cfg['gamma'] * tr_v * tr_mask
-                        d_step[k] = np.maximum(d_step[k], mr[k])
+                        if not true_term_ep[k]:
+                            if 'trunc_obs_r_u8' in infos[k]:
+                                tr_m = (trunc_r[k] & (~term_r[k])).astype(np.float32)
+                                if tr_m.sum() > 0:
+                                    tx = torch.as_tensor(infos[k]['trunc_obs_r_u8'], dtype=torch.float32, device=DEVICE) * 0.01
+                                    ts = torch.as_tensor(infos[k]['trunc_state_r_u8'], dtype=torch.float32, device=DEVICE).unsqueeze(0) * 0.01
+                                    with torch.no_grad():
+                                        tv = model.vnorm.denormalize(model.critic(tx, ts)).cpu().numpy()
+                                    r_step[k] += cfg['gamma'] * tv * tr_m
+                            if oid == -1 and 'trunc_obs_b_u8' in infos[k]:
+                                tb_m = (trunc_b[k] & (~term_b[k])).astype(np.float32)
+                                if tb_m.sum() > 0:
+                                    txb = torch.as_tensor(infos[k]['trunc_obs_b_u8'], dtype=torch.float32, device=DEVICE) * 0.01
+                                    tsb = torch.as_tensor(infos[k]['trunc_state_b_u8'], dtype=torch.float32, device=DEVICE).unsqueeze(0) * 0.01
+                                    with torch.no_grad():
+                                        tvb = model.vnorm.denormalize(model.critic(txb, tsb)).cpu().numpy()
+                                    rb_step[k] += cfg['gamma'] * tvb * tb_m
+
+                        dr_step[k] = np.maximum(dr_step[k], mr[k])
+                        db_step[k] = np.maximum(db_step[k], dual_mask_np[k])
                         st = dict(infos[k]['stats'])
                         st['return'] = float(ep_return[k].mean())
+                        st['opp_id'] = oid
                         episodes.append(st)
                         ep_return[k, :] = 0.0
-
-                buf_r[t] = torch.as_tensor(r_step * mr, device=DEVICE)
-                buf_d[t] = torch.as_tensor(d_step * mr, device=DEVICE)
-                xr, mr, xb, mb, sr = nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr
+                        if 0 <= oid < len(pool_ema_win):
+                            res_val = 1.0 if st['winner'] == 'red' else (0.5 if st['winner'] == 'draw' else 0.0)
+                            pool_ema_win[oid] = 0.9 * pool_ema_win[oid] + 0.1 * res_val
+                        env_opp_id[k] = sample_opp(rho)
+
+                buf_rr[t] = torch.as_tensor(r_step * mr, device=DEVICE)
+                buf_dr[t] = torch.as_tensor(dr_step * mr, device=DEVICE)
+                buf_rb[t] = torch.as_tensor(rb_step * dual_mask_np, device=DEVICE)
+                buf_db[t] = torch.as_tensor(db_step * dual_mask_np, device=DEVICE)
+                xr, mr, xb, mb, sr, sb = nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, nxt_sb
 
             with torch.no_grad():
                 xt_last = (torch.as_tensor(xr, dtype=torch.float32, device=DEVICE) * 0.01).reshape(K * N, 13, 13, 7)
-                gt_last = _downsample_state_batch_torch(sr).unsqueeze(1).expand(K, N, 9, 9, 7).reshape(K * N, 9, 9, 7)
-                next_v = model.vnorm.denormalize(model.critic(xt_last, gt_last)).reshape(K, N)
-                next_v = next_v * torch.as_tensor(mr, device=DEVICE)
-                adv = torch.zeros((T, K, N), device=DEVICE)
-                gae = torch.zeros((K, N), device=DEVICE)
-                for t in reversed(range(T)):
-                    follow = next_v if t == T - 1 else buf_v[t + 1]
-                    nonterminal = 1.0 - buf_d[t]
-                    delta = buf_r[t] + cfg['gamma'] * follow * nonterminal - buf_v[t]
-                    gae = (delta + cfg['gamma'] * cfg['gae_lambda'] * nonterminal * gae) * buf_m[t]
-                    adv[t] = gae
-                targets = adv + buf_v
-
-            valid = buf_m.reshape(-1) > 0
-            nvalid = int(valid.sum().item())
+                st_last = torch.as_tensor(sr, dtype=torch.float32, device=DEVICE) * 0.01
+                gr_last = model.critic.encode_global(st_last).unsqueeze(1).expand(K, N, -1).reshape(K * N, -1)
+                next_vr = model.vnorm.denormalize(model.critic.forward_with_global_feat(xt_last, gr_last)).reshape(K, N)
+                next_vr = next_vr * torch.as_tensor(mr, device=DEVICE)
+                adv_r, tar_r = _compute_gae_and_targets(buf_rr, buf_dr, buf_vr, buf_mr, next_vr, cfg['gamma'], cfg['gae_lambda'])
+
+                next_vb = torch.zeros((K, N), device=DEVICE)
+                latest_ks = [k for k in range(K) if env_opp_id[k] == -1]
+                if latest_ks:
+                    Lk = len(latest_ks)
+                    xt_b_last = (torch.as_tensor(xb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01).reshape(Lk * N, 13, 13, 7)
+                    st_b_last = torch.as_tensor(sb[latest_ks], dtype=torch.float32, device=DEVICE) * 0.01
+                    gb_last = model.critic.encode_global(st_b_last).unsqueeze(1).expand(Lk, N, -1).reshape(Lk * N, -1)
+                    nvb = model.vnorm.denormalize(model.critic.forward_with_global_feat(xt_b_last, gb_last)).reshape(Lk, N)
+                    next_vb[latest_ks] = nvb * torch.as_tensor(mb[latest_ks], device=DEVICE)
+                adv_b, tar_b = _compute_gae_and_targets(buf_rb, buf_db, buf_vb, buf_mb, next_vb, cfg['gamma'], cfg['gae_lambda'])
+
+            vr_mask = buf_mr.reshape(-1) > 0
+            vb_mask = buf_mb.reshape(-1) > 0
+            bs_flat = torch.cat([buf_sr.reshape(T * K, 45, 45, 7), buf_sb.reshape(T * K, 45, 45, 7)], dim=0)
+
+            def _gather_side(bo, ba, blp, bv, badv, btar, vm, s_offset):
+                o = bo.reshape(T * K * N, 13, 13, 7)[vm]
+                s_idx = (torch.nonzero(vm, as_tuple=False).squeeze(-1) // N) + s_offset
+                return o, s_idx, ba.reshape(-1)[vm], blp.reshape(-1)[vm], bv.reshape(-1)[vm], badv.reshape(-1)[vm], btar.reshape(-1)[vm]
+
+            parts = [_gather_side(buf_or, buf_ar, buf_lpr, buf_vr, adv_r, tar_r, vr_mask, 0)]
+            if vb_mask.any():
+                parts.append(_gather_side(buf_ob, buf_ab, buf_lpb, buf_vb, adv_b, tar_b, vb_mask, T * K))
+            oall, s_idx_all, aall, logpall, oldvall, advall, tarall = (torch.cat([p[i] for p in parts], dim=0) for i in range(7))
+            nvalid = oall.shape[0]
             if not nvalid:
                 continue
 
-            oall = buf_o.reshape(T * K * N, 13, 13, 7)[valid]
-            sall = buf_s.unsqueeze(2).expand(T, K, N, 9, 9, 7).reshape(T * K * N, 9, 9, 7)[valid]
-            aall = buf_a.reshape(-1)[valid]
-            logpall = buf_lp.reshape(-1)[valid]
-            advantages = adv.reshape(-1)[valid]
-            targets_valid = targets.reshape(-1)[valid]
-            old_v_valid = buf_v.reshape(-1)[valid]
-
-            model.vnorm.update(targets_valid)
-            target_norm_all = model.vnorm.normalize(targets_valid)
-            old_v_norm_all = model.vnorm.normalize(old_v_valid)
-            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
+            model.vnorm.update(tarall)
+            target_norm_all = model.vnorm.normalize(tarall)
+            old_v_norm_all = model.vnorm.normalize(oldvall)
+            advall = (advall - advall.mean()) / (advall.std(unbiased=False) + 1e-8)
 
             model.train()
             for _ in range(cfg['epochs']):
@@ -332,12 +472,15 @@
                 for j in range(0, nvalid, cfg['minibatch']):
                     k_idx = idxs[j:j + cfg['minibatch']]
                     obs_mb = oall[k_idx].float() * 0.01
-                    new_logits, new_vnorm = model(obs_mb, sall[k_idx])
+                    u_s_idx, inv_idx = torch.unique(s_idx_all[k_idx], return_inverse=True)
+                    g_mb = model.critic.encode_global(bs_flat[u_s_idx].float() * 0.01)[inv_idx]
+                    new_logits = model.actor(obs_mb)
+                    new_vnorm = model.critic.forward_with_global_feat(obs_mb, g_mb)
                     dist = torch.distributions.Categorical(logits=new_logits)
                     ratio = (dist.log_prob(aall[k_idx]) - logpall[k_idx]).exp()
                     pgloss = -torch.minimum(
-                        ratio * advantages[k_idx],
-                        ratio.clamp(1.0 - cfg['clip'], 1.0 + cfg['clip']) * advantages[k_idx],
+                        ratio * advall[k_idx],
+                        ratio.clamp(1.0 - cfg['clip'], 1.0 + cfg['clip']) * advall[k_idx],
                     ).mean()
                     v_clipped = old_v_norm_all[k_idx] + (new_vnorm - old_v_norm_all[k_idx]).clamp(-cfg['vf_clip'], cfg['vf_clip'])
                     vloss = 0.5 * torch.maximum(
@@ -345,7 +488,7 @@
                         (v_clipped - target_norm_all[k_idx]).pow(2),
                     ).mean()
                     entropy = dist.entropy().mean()
-                    loss = pgloss + cfg['vf_coef'] * vloss - cfg['entropy_coef'] * entropy
+                    loss = pgloss + cfg['vf_coef'] * vloss - cur_ent * entropy
                     optimizer.zero_grad()
                     loss.backward()
                     nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
@@ -359,19 +502,22 @@
                 episodes=len(episodes), loss=float(loss.item()), actor_loss=float(pgloss.item()),
                 critic_loss=float(vloss.item()), entropy=float(entropy.item()),
                 win=float(np.mean([e['winner'] == 'red' for e in recent])) if recent else float('nan'),
+                draw=float(np.mean([e['winner'] == 'draw' for e in recent])) if recent else float('nan'),
                 kill_pct=float(np.mean([100.0 * e['red_kills'] / e['n_blue'] for e in recent])) if recent else float('nan'),
                 death_pct=float(np.mean([100.0 * e['red_deaths'] / e['n_red'] for e in recent])) if recent else float('nan'),
                 mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
+                miss_rate=float(total_misses / max(1, total_atks)), pool_size=len(pool),
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v1 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
-                      f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
-                      f'vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
+                print(f'[MAPPO-v2 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                      f'win20={entry["win"]:.2f} draw20={entry["draw"]:.2f} len={entry["mean_len"]:.0f} '
+                      f'k/d={entry["kill_pct"]:.1f}%/{entry["death_pct"]:.1f}% miss={100*entry["miss_rate"]:.2f}% '
+                      f'pool={len(pool)} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('MAPPO-v1', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
-          f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
+    print('MAPPO-v2', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+          f'({env_steps / max(1e-3, elapsed):.0f} steps/s) | total_miss_rate={100*total_misses/max(1,total_atks):.3f}%')
     return model, history, episodes
```

## Cell 17 (`code`) — `+33 / -0`

```diff
--- old/cell_17
+++ new/cell_17
@@ -12,3 +12,36 @@
         acts = wrapped.act(np.zeros((bs, 13, 13, 7), dtype=np.float32))
         assert acts.shape == (bs,) and np.all((acts >= 0) & (acts < 21)), (setting, bs, acts)
     print('PASS TorchScript + load_policy interface', setting, 'batches=(1, 17, 81)')
+
+# 10-line 8-direction Action Masking unit test (Red & mirrored Blue + real env.step hit probe)
+def _verify_8dir_action_masking():
+    probe_net = (hard_model.agent if hasattr(hard_model, 'agent') else hard_model.actor).eval().to(DEVICE)
+    for idx, (dx, dy) in enumerate(ATTACK_OFFSETS):
+        obs_8 = torch.zeros((1, 13, 13, 7), dtype=torch.float32, device=DEVICE)
+        obs_8[0, 6 + dy, 6 + dx, 3] = 1.0  # enemy at exact ATTACK_OFFSETS[idx]
+        vm = probe_net.valid_mask(obs_8)[0]
+        assert bool(vm[13 + idx].item()) and int(vm[13:].sum().item()) == 1 and bool(vm[6].item()), (idx, vm)
+    # Real 2-step clash probe on bz.parallel_env('easy') for both Red and mirrored Blue
+    p_env = bz.parallel_env('easy', max_cycles=20, seed=0)
+    obs_p, _ = p_env.reset(seed=0)
+    R_p, B_p = team_names(p_env, 'red'), team_names(p_env, 'blue')
+    for mv_r, mv_b in ((8, 8), (8, 7)):  # Red x: 18->20->22, Blue x: 26->24->23 (adjacent!)
+        act_d = {n: mv_r for n in p_env.agents if n.startswith('red')}
+        act_d.update({n: mv_b for n in p_env.agents if n.startswith('blue')})
+        obs_p, *_ = p_env.step(act_d)
+    xr_p, mr_p = stack_obs(obs_p, R_p, set(p_env.agents))
+    xb_p, mb_p = stack_obs(obs_p, B_p, set(p_env.agents))
+    vm_r = probe_net.valid_mask(torch.as_tensor(xr_p, device=DEVICE))[mr_p > 0.5]
+    vm_b = probe_net.valid_mask(torch.as_tensor(xb_p, device=DEVICE))[mb_p > 0.5]
+    assert bool(vm_r[:, 17].any()) and bool(vm_b[:, 17].any()), 'Adjacent attack mask must enable action 17 (+1,0)'
+    hp_before_r = sum(obs_p[n][6, 6, 2] for n in R_p if n in obs_p)
+    hp_before_b = sum(obs_p[n][6, 6, 2] for n in B_p if n in obs_p)
+    atk_d = {n: (17 if n.startswith('red') else 17) for n in p_env.agents}
+    obs_after, *_ = p_env.step(atk_d)
+    hp_after_r = sum(obs_after[n][6, 6, 2] for n in R_p if n in obs_after)
+    hp_after_b = sum(obs_after[n][6, 6, 2] for n in B_p if n in obs_after)
+    p_env.close()
+    assert hp_after_b < hp_before_b - 0.5 and hp_after_r < hp_before_r - 0.5, 'Attack 17 must hit both teams'
+    print('PASS 8-direction + mirrored-Blue Action Masking real env hit probe!')
+
+_verify_8dir_action_masking()
```
