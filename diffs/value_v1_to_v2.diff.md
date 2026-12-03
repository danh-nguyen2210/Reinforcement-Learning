# Value-Based (VDN -> QMIX): v1 -> v2

- **Bản cũ:** `notebooks/value/A_value_based_v1.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v2.ipynb` (22 cells)
- **Tổng thay đổi:** **4 cell** (`+278` / `-52` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+278` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 9` | `code` | `+1 / -1` | `# === STUDENT-EDITABLE CONFIGURATION ===` |
| `Cell 11` | `code` | `+110 / -15` | `ALG_NAME='qmix_v2'; ALG_FAMILY='value-based'` |
| `Cell 13` | `code` | `+134 / -36` | `import multiprocessing as mp` |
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

## Cell 11 (`code`) — `+110 / -15`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,20 +1,87 @@
-ALG_NAME='vdn_v1'; ALG_FAMILY='value-based'
+ALG_NAME='qmix_v2'; ALG_FAMILY='value-based'
+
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
+        super().__init__()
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
+
+    def forward(self, obs):
+        x = obs.permute(0, 3, 1, 2).contiguous()
+        h = self.stem(x)
+        f = F.relu(self.conv2(F.relu(self.conv1(h))) + self.skip(h))
+        ego = self.ego_conv(f[:, :, 4:9, 4:9])
+        avg_p = (f * self.view_mask).sum(dim=(2, 3)) / self.view_area
+        max_p = f.masked_fill(self.view_mask < 0.5, -1e4).amax(dim=(2, 3))
+        return self.proj(torch.cat([ego, avg_p, max_p], dim=-1))
+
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
+
+    def forward(self, state):
+        s_chw = state.permute(0, 3, 1, 2).contiguous()
+        feat = self.conv(s_chw)
+        ally_frac = state[..., 1].sum(dim=(1, 2), keepdim=False).unsqueeze(-1) / 81.0
+        enemy_frac = state[..., 3].sum(dim=(1, 2), keepdim=False).unsqueeze(-1) / 81.0
+        return self.proj(torch.cat([feat, ally_frac, enemy_frac], dim=-1))
 
 class AgentQ(nn.Module):
-    """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
-    def __init__(self, hidden=256):
+    """Shared local Q-network with ResConvTrunk and exact valid-action masking."""
+    def __init__(self, hidden=192):
         super().__init__()
-        self.net = nn.Sequential(
-            nn.Conv2d(7, 32, 3), nn.ReLU(),
-            nn.Conv2d(32, 32, 3), nn.ReLU(),
-            nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU(),
-            nn.Linear(hidden, bz.N_ACTIONS))
+        self.trunk = ResConvTrunk(out_dim=hidden)
+        self.q_head = nn.Linear(hidden, bz.N_ACTIONS)
+        move_y, move_x, atk_y, atk_x, stay_one_hot = _build_action_coord_tensors()
+        self.register_buffer('move_y', move_y)
+        self.register_buffer('move_x', move_x)
+        self.register_buffer('atk_y', atk_y)
+        self.register_buffer('atk_x', atk_x)
+        self.register_buffer('stay_one_hot', stay_one_hot)
+
+    def valid_mask(self, obs):
+        return compute_valid_mask_tensors(obs, self.move_y, self.move_x, self.atk_y, self.atk_x, self.stay_one_hot)
 
     def forward(self, obs):
-        return self.net(obs.permute(0, 3, 1, 2).contiguous())
+        return self.q_head(self.trunk(obs))
 
 class QToLogits(nn.Module):
-    """Convert greedy Q action to logits for official Categorical policy wrapper (>99.9999% greedy)."""
+    """Masks invalid actions (-1e4 in fp32), then converts greedy Q action to near-deterministic logits (25.0)."""
     def __init__(self, q_network, greedy_logit=25.0):
         super().__init__()
         self.q = q_network
@@ -22,15 +89,43 @@
 
     def forward(self, obs):
         q = self.q(obs).float()
-        greedy = q.argmax(dim=-1)
+        vmask = self.q.valid_mask(obs)
+        q_masked = q.masked_fill(~vmask, -1e4)
+        greedy = q_masked.argmax(dim=-1)
         return F.one_hot(greedy, num_classes=q.shape[-1]).float() * self.greedy_logit
 
-def vdn_mix(agent_q, alive_mask):
-    return (agent_q * alive_mask).sum(dim=-1) / agent_q.shape[-1]
+class QMIXMixer(nn.Module):
+    """Canonical QMIX 2-layer monotonic hypernetwork (Rashid et al., ICML 2018) on GlobalStateEncoder."""
+    def __init__(self, n_agents=81, state_dim=64, mix_dim=32):
+        super().__init__()
+        self.n_agents, self.mix_dim = n_agents, mix_dim
+        self.state_enc = GlobalStateEncoder(out_dim=state_dim)
+        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, state_dim), nn.ReLU(), nn.Linear(state_dim, n_agents * mix_dim))
+        self.hyper_b1 = nn.Linear(state_dim, mix_dim)
+        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, state_dim), nn.ReLU(), nn.Linear(state_dim, mix_dim))
+        self.hyper_v = nn.Sequential(nn.Linear(state_dim, state_dim), nn.ReLU(), nn.Linear(state_dim, 1))
+
+    def forward(self, agent_q, alive_mask, state):
+        B = agent_q.shape[0]
+        h_s = self.state_enc(state)
+        q_in = ((agent_q * alive_mask) / float(self.n_agents)).unsqueeze(1)  # (B, 1, 81)
+        w1 = torch.abs(self.hyper_w1(h_s)).view(B, self.n_agents, self.mix_dim)
+        b1 = self.hyper_b1(h_s).view(B, 1, self.mix_dim)
+        w2 = torch.abs(self.hyper_w2(h_s)).view(B, self.mix_dim, 1)
+        v = self.hyper_v(h_s).view(B, 1)
+        hidden = F.elu(torch.bmm(q_in, w1) + b1)
+        return torch.bmm(hidden, w2).squeeze(-1).squeeze(-1) + v.squeeze(-1)
+
+class QMIXLearner(nn.Module):
+    def __init__(self):
+        super().__init__()
+        self.agent = AgentQ()
+        self.mixer = QMIXMixer()
 
 def save_policy(model, path):
-    model.eval().cpu()
-    wrapper = QToLogits(model, greedy_logit=25.0).eval()
+    q_net = model.agent if hasattr(model, 'agent') else model
+    q_net.eval().cpu()
+    wrapper = QToLogits(q_net, greedy_logit=25.0).eval()
     with torch.no_grad():
         traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7))
     torch.jit.save(traced, path)
```

## Cell 13 (`code`) — `+134 / -36`

```diff
--- old/cell_13
+++ new/cell_13
@@ -307,37 +307,66 @@
             out['disc_ind'] = (gamma ** n_step) * alive_ind * nm
         return out
 
-VDN_CFG = dict(
-    num_envs=4, max_cycles=500, gamma=0.99, lr=3e-4, lr_end_frac=0.15,
-    batch_size=32, cap_per_env=10_000, warmup=500,
+QMIX_CFG = dict(
+    num_envs=4, max_cycles=500, n_step=3, gamma=0.99, lr=3e-4, lr_end_frac=0.15,
+    batch_size=32, cap_per_env=8_750, warmup=500,
     train_every=4, updates_per_train=2, polyak_tau=0.005,
-    epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_rho=0.60,
+    aux_iql_coef=0.2,
+    epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_rho=0.55,
     max_grad_norm=10.0, print_every=1000,
-    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
-    approach_coef=0.05,
+    reward_args=dict(step_reward=-0.001, dead_penalty=-3.5, attack_penalty=-0.02, attack_opponent_reward=0.3),
+    approach_coef=0.08,
+    bootstrap_rho=0.15, snapshot_every_rho=0.09, max_snapshots=8,
 )
 
-def train_one_setting(setting, seed, budget_seconds, cfg=VDN_CFG):
+def _clone_q_snapshot(agent_q):
+    import copy
+    snap = copy.deepcopy(agent_q).to(DEVICE).eval()
+    for p in snap.parameters():
+        p.requires_grad_(False)
+    return snap
+
+def train_one_setting(setting, seed, budget_seconds, cfg=QMIX_CFG):
+    import copy
     seed_everything(seed)
-    rng = np.random.default_rng(seed + 55)
+    rng = np.random.default_rng(seed + 66)
     K, N = cfg['num_envs'], 81
     vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=False)
-    online = AgentQ().to(DEVICE)
-    target = AgentQ().to(DEVICE); target.load_state_dict(online.state_dict()); target.eval()
+
+    online = QMIXLearner().to(DEVICE)
+    target = QMIXLearner().to(DEVICE); target.load_state_dict(online.state_dict()); target.eval()
     for p in target.parameters(): p.requires_grad_(False)
     optim = torch.optim.Adam(online.parameters(), lr=cfg['lr'])
-    buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=False, store_indiv_r=False)
-    blue_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+    buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=True, store_indiv_r=True)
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
+        if u < 0.60 and len(pool) > 0:
+            w = np.array([(1.0 - ew + 0.05) ** 2 for ew in pool_ema_win], dtype=np.float64)
+            w /= w.sum()
+            return int(rng.choice(len(pool), p=w))
+        if u < 0.85:
+            return -1
+        return -2
 
     history, episodes = [], []
     env_steps = vec_steps = updates = 0
+    total_atks = total_misses = 0
     ep_return = np.zeros((K, N), dtype=np.float32)
     last_loss = float('nan')
     start = time.monotonic()
     deadline = start + budget_seconds
 
     try:
-        xr, mr, xb, mb, _, _ = vec.reset()
+        xr, mr, xb, mb, sr, _ = vec.reset()
         while time.monotonic() + 2.0 < deadline:
             now = time.monotonic()
             rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
@@ -345,14 +374,58 @@
             cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
             for pg in optim.param_groups: pg['lr'] = cur_lr
 
+            if rho >= cfg['bootstrap_rho'] and (len(pool) == 0 or (rho - last_snap_rho) >= cfg['snapshot_every_rho']):
+                if len(pool) >= cfg['max_snapshots']:
+                    evict = int(np.argmax(pool_ema_win[:-2])) if len(pool) > 2 else 0
+                    pool.pop(evict); pool_ema_win.pop(evict)
+                    for k in range(K):
+                        if env_opp_id[k] == evict: env_opp_id[k] = -1
+                        elif env_opp_id[k] > evict: env_opp_id[k] -= 1
+                pool.append(_clone_q_snapshot(online.agent))
+                pool_ema_win.append(0.5)
+                last_snap_rho = rho
+
             with torch.no_grad():
-                xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE).reshape(K * N, 13, 13, 7) * 0.01
-                greedy = online(xt).reshape(K, N, -1).argmax(dim=-1).cpu().numpy()
-            rng_a = rng.integers(0, bz.N_ACTIONS, size=(K, N))
-            act = np.where(rng.random((K, N)) < eps, rng_a, greedy).astype(np.int64)
-            ab = np.stack([blue_opps[k].act(xb[k].astype(np.float32) * 0.01) for k in range(K)], axis=0)
-
-            (nxt_xr, nxt_mr, nxt_xb, nxt_mb, _, _,
+                xt = (torch.as_tensor(xr, dtype=torch.float32, device=DEVICE) * 0.01).reshape(K * N, 13, 13, 7)
+                q_vals = online.agent(xt).float()
+                vmask = online.agent.valid_mask(xt)
+                greedy = q_vals.masked_fill(~vmask, -1e4).argmax(dim=-1).reshape(K, N).cpu().numpy()
+                # Sample exploratory random actions strictly from valid actions
+                vmask_np = vmask.reshape(K, N, bz.N_ACTIONS).cpu().numpy()
+                rand_scores = rng.random((K, N, bz.N_ACTIONS))
+                rand_scores[~vmask_np] = -1.0
+                rng_valid_a = rand_scores.argmax(axis=-1)
+            act = np.where(rng.random((K, N)) < eps, rng_valid_a, greedy).astype(np.int64)
+
+            is_atk = (act >= 13) & (mr > 0.5)
+            total_atks += int(is_atk.sum())
+            for k_env in range(K):
+                if is_atk[k_env].any():
+                    for a_i in np.where(is_atk[k_env])[0]:
+                        dx, dy = ATTACK_OFFSETS[int(act[k_env, a_i]) - 13]
+                        if xr[k_env, a_i, 6 + dy, 6 + dx, 3] <= 50:
+                            total_misses += 1
+
+            ab = np.zeros((K, N), dtype=np.int64)
+            for k in range(K):
+                oid = env_opp_id[k]
+                if oid == -2:
+                    ab[k] = random_opps[k].act(xb[k].astype(np.float32) * 0.01)
+                else:
+                    q_net = online.agent if oid == -1 else pool[oid]
+                    with torch.no_grad():
+                        xb_k = torch.as_tensor(xb[k], dtype=torch.float32, device=DEVICE) * 0.01
+                        qb = q_net(xb_k).float()
+                        vmb = q_net.valid_mask(xb_k)
+                        ab_greedy = qb.masked_fill(~vmb, -1e4).argmax(dim=-1).cpu().numpy()
+                        if rng.random() < 0.05:
+                            vmb_np = vmb.cpu().numpy()
+                            rs = rng.random((N, bz.N_ACTIONS)); rs[~vmb_np] = -1.0
+                            mask_eps = rng.random(N) < 0.05
+                            ab_greedy = np.where(mask_eps, rs.argmax(axis=-1), ab_greedy)
+                        ab[k] = ab_greedy
+
+            (nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, _,
              rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(act, ab)
             vec_steps += 1
             env_steps += K
@@ -364,37 +437,58 @@
                     r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
 
             team_r = (r_step * mr).sum(axis=-1) / float(N)
-            buf.push(xr, act.astype(np.uint8), mr, team_r, finished, true_term_ep)
+            buf.push(xr, act.astype(np.uint8), mr, team_r, finished, true_term_ep,
+                     state_u8=sr, indiv_r=r_step, term_indiv=term_r)
 
             for k in range(K):
                 if finished[k]:
+                    oid = env_opp_id[k]
                     st = dict(infos[k]['stats'])
                     st['return'] = float(ep_return[k].mean())
+                    st['opp_id'] = oid
                     episodes.append(st)
                     ep_return[k, :] = 0.0
-
-            xr, mr, xb, mb = nxt_xr, nxt_mr, nxt_xb, nxt_mb
+                    if 0 <= oid < len(pool_ema_win):
+                        res_val = 1.0 if st['winner'] == 'red' else (0.5 if st['winner'] == 'draw' else 0.0)
+                        pool_ema_win[oid] = 0.9 * pool_ema_win[oid] + 0.1 * res_val
+                    env_opp_id[k] = sample_opp(rho)
+
+            xr, mr, xb, mb, sr = nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr
 
             if vec_steps % cfg['train_every'] == 0 and buf.size >= cfg['warmup'] and (time.monotonic() + 2.0 < deadline):
                 for _ in range(cfg['updates_per_train']):
-                    b = buf.sample_nstep(cfg['batch_size'], n_step=1, gamma=cfg['gamma'], rng=rng)
+                    b = buf.sample_nstep(cfg['batch_size'], n_step=cfg['n_step'], gamma=cfg['gamma'], rng=rng)
                     if b is None: continue
                     ob = torch.as_tensor(b['obs'], device=DEVICE)
+                    st_t = torch.as_tensor(b['state'], device=DEVICE)
                     ac = torch.as_tensor(b['act'], device=DEVICE)
                     mk = torch.as_tensor(b['mask'], device=DEVICE)
-                    rw = torch.as_tensor(b['rew_tot'], device=DEVICE)
+                    rw_tot = torch.as_tensor(b['rew_tot'], device=DEVICE)
+                    rw_ind = torch.as_tensor(b['rew_ind'], device=DEVICE)
                     no = torch.as_tensor(b['next_obs'], device=DEVICE)
+                    nst = torch.as_tensor(b['next_state'], device=DEVICE)
                     nm = torch.as_tensor(b['next_mask'], device=DEVICE)
-                    disc = torch.as_tensor(b['disc_tot'], device=DEVICE)
+                    disc_tot = torch.as_tensor(b['disc_tot'], device=DEVICE)
+                    disc_ind = torch.as_tensor(b['disc_ind'], device=DEVICE)
                     bsize = ob.shape[0]
 
-                    chosen = online(ob.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, ac.unsqueeze(-1)).squeeze(-1)
-                    q_total = vdn_mix(chosen, mk)
+                    q_all = online.agent(ob.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1)
+                    chosen = q_all.gather(-1, ac.unsqueeze(-1)).squeeze(-1)
+                    q_total = online.mixer(chosen, mk, st_t)
+
                     with torch.no_grad():
-                        next_a = online(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).argmax(dim=-1)
-                        tq = target(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
-                        td_target = rw + disc * vdn_mix(tq, nm)
-                    loss = F.smooth_l1_loss(q_total, td_target)
+                        no_flat = no.reshape(-1, 13, 13, 7)
+                        n_vmask = online.agent.valid_mask(no_flat)
+                        next_q_on = online.agent(no_flat).float().masked_fill(~n_vmask, -1e4)
+                        next_a = next_q_on.argmax(dim=-1).reshape(bsize, N)
+                        tq = target.agent(no_flat).reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
+                        td_target_tot = rw_tot + disc_tot * target.mixer(tq, nm, nst)
+                        td_target_ind = rw_ind + disc_ind * tq
+
+                    loss_qmix = F.smooth_l1_loss(q_total, td_target_tot)
+                    loss_iql = (F.smooth_l1_loss(chosen, td_target_ind, reduction='none') * mk).sum() / mk.sum().clamp(min=1.0)
+                    loss = loss_qmix + cfg['aux_iql_coef'] * loss_iql
+
                     optim.zero_grad(); loss.backward()
                     nn.utils.clip_grad_norm_(online.parameters(), cfg['max_grad_norm'])
                     optim.step(); updates += 1; last_loss = float(loss.item())
@@ -410,17 +504,21 @@
                     env_steps=env_steps, minutes=(time.monotonic() - start) / 60.0,
                     episodes=len(episodes), epsilon=eps, loss=last_loss, updates=updates,
                     win=float(np.mean([e['winner'] == 'red' for e in recent])) if recent else float('nan'),
+                    draw=float(np.mean([e['winner'] == 'draw' for e in recent])) if recent else float('nan'),
                     kill_pct=float(np.mean([100.0 * e['red_kills'] / e['n_blue'] for e in recent])) if recent else float('nan'),
                     death_pct=float(np.mean([100.0 * e['red_deaths'] / e['n_red'] for e in recent])) if recent else float('nan'),
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
+                    miss_rate=float(total_misses / max(1, total_atks)), pool_size=len(pool),
                 )
                 history.append(h)
-                print(f'[VDN-v1 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
-                      f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% loss={last_loss:.4f}')
+                print(f'[QMIX-v2 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                      f'win20={h["win"]:.2f} draw20={h["draw"]:.2f} len={h["mean_len"]:.0f} '
+                      f'k/d={h["kill_pct"]:.1f}%/{h["death_pct"]:.1f}% miss={100*h["miss_rate"]:.2f}% '
+                      f'pool={len(pool)} loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('VDN-v1', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
-          f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
+    print('QMIX-v2', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+          f'({env_steps / max(1e-3, elapsed):.0f} steps/s) | total_miss_rate={100*total_misses/max(1,total_atks):.3f}%')
     return online, history, episodes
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
