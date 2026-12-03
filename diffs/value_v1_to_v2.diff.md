# Value-Based (VDN): v1 -> v2 (Aux IQL Credit Anchor)

- **Bản cũ:** `notebooks/value/A_value_based_v1.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v2.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+13` / `-6` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+1 / -1` | `ALG_NAME='vdn_v2'; ALG_FAMILY='value-based'` |
| `Cell 13` | `code` | `+12 / -5` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+1 / -1`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,4 +1,4 @@
-ALG_NAME='vdn_v1'; ALG_FAMILY='value-based'
+ALG_NAME='vdn_v2'; ALG_FAMILY='value-based'
 
 class AgentQ(nn.Module):
     """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
```

## Cell 13 (`code`) — `+12 / -5`

```diff
--- old/cell_13
+++ new/cell_13
@@ -311,6 +311,7 @@
     num_envs=4, max_cycles=500, gamma=0.99, lr=3e-4, lr_end_frac=0.15,
     batch_size=32, cap_per_env=10_000, warmup=500,
     train_every=4, updates_per_train=2, polyak_tau=0.005,
+    aux_iql_coef=0.2,
     epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_rho=0.60,
     max_grad_norm=10.0, print_every=1000,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
@@ -326,7 +327,7 @@
     target = AgentQ().to(DEVICE); target.load_state_dict(online.state_dict()); target.eval()
     for p in target.parameters(): p.requires_grad_(False)
     optim = torch.optim.Adam(online.parameters(), lr=cfg['lr'])
-    buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=False, store_indiv_r=False)
+    buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=False, store_indiv_r=True)
     blue_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
 
     history, episodes = [], []
@@ -364,7 +365,8 @@
                     r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
 
             team_r = (r_step * mr).sum(axis=-1) / float(N)
-            buf.push(xr, act.astype(np.uint8), mr, team_r, finished, true_term_ep)
+            buf.push(xr, act.astype(np.uint8), mr, team_r, finished, true_term_ep,
+                     indiv_r=r_step, term_indiv=term_r)
 
             for k in range(K):
                 if finished[k]:
@@ -386,6 +388,8 @@
                     no = torch.as_tensor(b['next_obs'], device=DEVICE)
                     nm = torch.as_tensor(b['next_mask'], device=DEVICE)
                     disc = torch.as_tensor(b['disc_tot'], device=DEVICE)
+                    rw_ind = torch.as_tensor(b['rew_ind'], device=DEVICE)
+                    disc_ind = torch.as_tensor(b['disc_ind'], device=DEVICE)
                     bsize = ob.shape[0]
 
                     chosen = online(ob.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, ac.unsqueeze(-1)).squeeze(-1)
@@ -394,7 +398,10 @@
                         next_a = online(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).argmax(dim=-1)
                         tq = target(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
                         td_target = rw + disc * vdn_mix(tq, nm)
-                    loss = F.smooth_l1_loss(q_total, td_target)
+                        td_target_ind = rw_ind + disc_ind * tq
+                    loss_vdn = F.smooth_l1_loss(q_total, td_target)
+                    loss_iql = (F.smooth_l1_loss(chosen, td_target_ind, reduction='none') * mk).sum() / mk.sum().clamp(min=1.0)
+                    loss = loss_vdn + cfg['aux_iql_coef'] * loss_iql
                     optim.zero_grad(); loss.backward()
                     nn.utils.clip_grad_norm_(online.parameters(), cfg['max_grad_norm'])
                     optim.step(); updates += 1; last_loss = float(loss.item())
@@ -415,12 +422,12 @@
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
                 )
                 history.append(h)
-                print(f'[VDN-v1 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                print(f'[VDN-v2 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
                       f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('VDN-v1', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('VDN-v2', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return online, history, episodes
```
