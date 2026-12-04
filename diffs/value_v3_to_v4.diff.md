# Value-Based: VDN v3 -> QMIX v4 (Monotonic Global-State Mixing)

- **Bản cũ:** `notebooks/value/A_value_based_v3.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v4.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+60` / `-21` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+33 / -3` | `ALG_NAME='qmix_v4'; ALG_FAMILY='value-based'` |
| `Cell 13` | `code` | `+27 / -18` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+33 / -3`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,4 +1,4 @@
-ALG_NAME='vdn_v3'; ALG_FAMILY='value-based'
+ALG_NAME='qmix_v4'; ALG_FAMILY='value-based'
 
 class AgentQ(nn.Module):
     """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
@@ -13,6 +13,10 @@
     def forward(self, obs):
         return self.net(obs.permute(0, 3, 1, 2).contiguous())
 
+    def q_and_feat(self, obs):
+        feat = self.net[:-1](obs.permute(0, 3, 1, 2).contiguous())
+        return self.net[-1](feat), feat
+
 class QToLogits(nn.Module):
     """Convert greedy Q action to logits for official Categorical policy wrapper (>99.9999% greedy)."""
     def __init__(self, q_network, greedy_logit=25.0):
@@ -25,8 +29,34 @@
         greedy = q.argmax(dim=-1)
         return F.one_hot(greedy, num_classes=q.shape[-1]).float() * self.greedy_logit
 
-def vdn_mix(agent_q, alive_mask):
-    return (agent_q * alive_mask).sum(dim=-1) / agent_q.shape[-1]
+class QMIXMixer(nn.Module):
+    """Permutation-equivariant monotonic QMIX mixer on (9,9,7) global state (Rashid et al., 2018)."""
+    def __init__(self, agent_feat_dim=256, state_dim=128, embed_dim=32, hyper_dim=64):
+        super().__init__()
+        self.state_enc = nn.Sequential(
+            nn.Conv2d(7, 16, 3, padding=1), nn.ReLU(),
+            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU(),
+            nn.Flatten(), nn.Linear(16 * 5 * 5, state_dim), nn.ReLU())
+        self.hyper_w1 = nn.Sequential(
+            nn.Linear(state_dim + agent_feat_dim, hyper_dim), nn.ReLU(), Linear1 := nn.Linear(hyper_dim, embed_dim))
+        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
+        self.hyper_w2 = nn.Sequential(
+            nn.Linear(state_dim, hyper_dim), nn.ReLU(), Linear2 := nn.Linear(hyper_dim, embed_dim))
+        self.hyper_v = nn.Sequential(
+            nn.Linear(state_dim, hyper_dim), nn.ReLU(), LinearV := nn.Linear(hyper_dim, 1))
+        b0 = math.log(math.exp(1.0 / math.sqrt(embed_dim)) - 1.0)
+        nn.init.normal_(Linear1.weight, std=0.02); nn.init.constant_(Linear1.bias, b0)
+        nn.init.normal_(Linear2.weight, std=0.02); nn.init.constant_(Linear2.bias, b0)
+        nn.init.zeros_(self.hyper_b1.weight); nn.init.zeros_(self.hyper_b1.bias)
+        nn.init.zeros_(LinearV.weight); nn.init.zeros_(LinearV.bias)
+
+    def forward(self, agent_q, alive_mask, state9, agent_feat):
+        B, N = agent_q.shape
+        g = self.state_enc(state9.permute(0, 3, 1, 2).contiguous())
+        w1 = F.softplus(self.hyper_w1(torch.cat([g.unsqueeze(1).expand(-1, N, -1), agent_feat.detach()], dim=-1)))
+        q_norm = (agent_q * alive_mask) / float(N)
+        hidden = F.elu((q_norm.unsqueeze(-1) * w1).sum(dim=1) + self.hyper_b1(g))
+        return (hidden * F.softplus(self.hyper_w2(g))).sum(dim=-1) + self.hyper_v(g).squeeze(-1)
 
 def save_policy(model, path):
     model.eval().cpu()
```

## Cell 13 (`code`) — `+27 / -18`

```diff
--- old/cell_13
+++ new/cell_13
@@ -22,7 +22,7 @@
         return x, m
 
     def _pack_state(self, team='red'):
-        s = self.env.state(team)
+        s = self.env.state(team).reshape(9, 5, 9, 5, 7).mean(axis=(1, 3))
         return np.clip(np.rint(s * 100.0), 0, 255).astype(np.uint8)
 
     def _enemy_phi(self, obs_u8):
@@ -207,7 +207,7 @@
         self.done_reset = np.zeros((self.cap, self.K), dtype=bool)
         self.true_term = np.zeros((self.cap, self.K), dtype=bool)
         if self.store_state:
-            self.state = np.zeros((self.cap, self.K, 45, 45, 7), dtype=np.uint8)
+            self.state = np.zeros((self.cap, self.K, 9, 9, 7), dtype=np.uint8)
         if self.store_indiv_r:
             self.indiv_r = np.zeros((self.cap, self.K, self.N), dtype=np.float16)
             self.term_indiv = np.zeros((self.cap, self.K, self.N), dtype=bool)
@@ -334,9 +334,12 @@
     vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=False)
     online = AgentQ().to(DEVICE)
     target = AgentQ().to(DEVICE); target.load_state_dict(online.state_dict()); target.eval()
-    for p in target.parameters(): p.requires_grad_(False)
-    optim = torch.optim.Adam(online.parameters(), lr=cfg['lr'])
-    buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=False, store_indiv_r=True)
+    mixer = QMIXMixer().to(DEVICE)
+    target_mixer = QMIXMixer().to(DEVICE); target_mixer.load_state_dict(mixer.state_dict()); target_mixer.eval()
+    for p in list(target.parameters()) + list(target_mixer.parameters()): p.requires_grad_(False)
+    train_params = list(online.parameters()) + list(mixer.parameters())
+    optim = torch.optim.Adam(train_params, lr=cfg['lr'])
+    buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=True, store_indiv_r=True)
     random_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
 
     # PFSP-Lite opponent pool (100% self-generated inside notebook; zero external weights)
@@ -365,7 +368,7 @@
     deadline = start + budget_seconds
 
     try:
-        xr, mr, xb, mb, _, _ = vec.reset()
+        xr, mr, xb, mb, sr, _ = vec.reset()
         while time.monotonic() + 2.0 < deadline:
             now = time.monotonic()
             rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
@@ -420,7 +423,7 @@
                     rng_b = rng.integers(0, bz.N_ACTIONS, size=N)
                     ab[k] = np.where(rng.random(N) < cfg['opp_eps'], rng_b, greedy_b).astype(np.int64)
 
-            (nxt_xr, nxt_mr, nxt_xb, nxt_mb, _, _,
+            (nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, _,
              rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(act, ab)
             vec_steps += 1
             env_steps += K
@@ -433,7 +436,7 @@
 
             team_r = (r_step * mr).sum(axis=-1) / float(N)
             buf.push(xr, act.astype(np.uint8), mr, team_r, finished, true_term_ep,
-                     indiv_r=r_step, term_indiv=term_r)
+                     state_u8=sr, indiv_r=r_step, term_indiv=term_r)
 
             for k in range(K):
                 if finished[k]:
@@ -448,7 +451,7 @@
                         pool_ema_win[oid] = 0.9 * pool_ema_win[oid] + 0.1 * res_val
                     env_opp_id[k] = sample_opp()
 
-            xr, mr, xb, mb = nxt_xr, nxt_mr, nxt_xb, nxt_mb
+            xr, mr, xb, mb, sr = nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr
 
             if vec_steps % cfg['train_every'] == 0 and buf.size >= cfg['warmup'] and (time.monotonic() + 2.0 < deadline):
                 for _ in range(cfg['updates_per_train']):
@@ -461,27 +464,33 @@
                     no = torch.as_tensor(b['next_obs'], device=DEVICE)
                     nm = torch.as_tensor(b['next_mask'], device=DEVICE)
                     disc = torch.as_tensor(b['disc_tot'], device=DEVICE)
+                    st = torch.as_tensor(b['state'], device=DEVICE)
+                    nst = torch.as_tensor(b['next_state'], device=DEVICE)
                     rw_ind = torch.as_tensor(b['rew_ind'], device=DEVICE)
                     disc_ind = torch.as_tensor(b['disc_ind'], device=DEVICE)
                     bsize = ob.shape[0]
 
-                    chosen = online(ob.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, ac.unsqueeze(-1)).squeeze(-1)
-                    q_total = vdn_mix(chosen, mk)
+                    q_all, feat = online.q_and_feat(ob.reshape(-1, 13, 13, 7))
+                    chosen = q_all.reshape(bsize, N, -1).gather(-1, ac.unsqueeze(-1)).squeeze(-1)
+                    q_total = mixer(chosen, mk, st, feat.reshape(bsize, N, -1))
                     with torch.no_grad():
                         next_a = online(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).argmax(dim=-1)
-                        tq = target(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
-                        td_target = rw + disc * vdn_mix(tq, nm)
+                        tq_all, tfeat = target.q_and_feat(no.reshape(-1, 13, 13, 7))
+                        tq = tq_all.reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
+                        td_target = rw + disc * target_mixer(tq, nm, nst, tfeat.reshape(bsize, N, -1))
                         td_target_ind = rw_ind + disc_ind * tq
-                    loss_vdn = F.smooth_l1_loss(q_total, td_target)
+                    loss_qmix = F.smooth_l1_loss(q_total, td_target)
                     loss_iql = (F.smooth_l1_loss(chosen, td_target_ind, reduction='none') * mk).sum() / mk.sum().clamp(min=1.0)
-                    loss = loss_vdn + cfg['aux_iql_coef'] * loss_iql
+                    loss = loss_qmix + cfg['aux_iql_coef'] * loss_iql
                     optim.zero_grad(); loss.backward()
-                    nn.utils.clip_grad_norm_(online.parameters(), cfg['max_grad_norm'])
+                    nn.utils.clip_grad_norm_(train_params, cfg['max_grad_norm'])
                     optim.step(); updates += 1; last_loss = float(loss.item())
 
                     with torch.no_grad():
                         tau = cfg['polyak_tau']
                         for tp, op in zip(target.parameters(), online.parameters()):
+                            tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)
+                        for tp, op in zip(target_mixer.parameters(), mixer.parameters()):
                             tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)
 
             if vec_steps % (cfg['print_every'] // K) == 0:
@@ -495,13 +504,13 @@
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
                 )
                 history.append(h)
-                print(f'[VDN-v3 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                print(f'[QMIX-v4 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
                       f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% '
                       f'pool={len(pool)} loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('VDN-v3', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('QMIX-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return online, history, episodes
```
