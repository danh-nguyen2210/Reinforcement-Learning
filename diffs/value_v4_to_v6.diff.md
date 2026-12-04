# Value-Based: QMIX v4 -> QMIX v6 (Scale-Balanced QMIX & Annealed Aux-IQL)

- **Bản cũ:** `notebooks/value/A_value_based_v4.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v6.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+11` / `-9` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+5 / -4` | `ALG_NAME='qmix_v6'; ALG_FAMILY='value-based'` |
| `Cell 13` | `code` | `+6 / -5` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+5 / -4`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,4 +1,4 @@
-ALG_NAME='qmix_v4'; ALG_FAMILY='value-based'
+ALG_NAME='qmix_v6'; ALG_FAMILY='value-based'
 
 class AgentQ(nn.Module):
     """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
@@ -52,11 +52,12 @@
 
     def forward(self, agent_q, alive_mask, state9, agent_feat):
         B, N = agent_q.shape
+        inv_n = 1.0 / float(N)
         g = self.state_enc(state9.permute(0, 3, 1, 2).contiguous())
         w1 = F.softplus(self.hyper_w1(torch.cat([g.unsqueeze(1).expand(-1, N, -1), agent_feat.detach()], dim=-1)))
-        q_norm = (agent_q * alive_mask) / float(N)
-        hidden = F.elu((q_norm.unsqueeze(-1) * w1).sum(dim=1) + self.hyper_b1(g))
-        return (hidden * F.softplus(self.hyper_w2(g))).sum(dim=-1) + self.hyper_v(g).squeeze(-1)
+        q_norm = (agent_q * alive_mask) * inv_n
+        hidden = F.elu((q_norm.unsqueeze(-1) * w1).sum(dim=1) + self.hyper_b1(g) * inv_n)
+        return (hidden * F.softplus(self.hyper_w2(g))).sum(dim=-1) + self.hyper_v(g).squeeze(-1) * inv_n
 
 def save_policy(model, path):
     model.eval().cpu()
```

## Cell 13 (`code`) — `+6 / -5`

```diff
--- old/cell_13
+++ new/cell_13
@@ -311,7 +311,7 @@
     num_envs=4, max_cycles=500, gamma=0.99, lr=3e-4, lr_end_frac=0.15,
     batch_size=32, cap_per_env=10_000, warmup=500,
     train_every=4, updates_per_train=2, polyak_tau=0.005,
-    aux_iql_coef=0.2,
+    aux_iql_start=0.20, aux_iql_end=0.03, aux_iql_decay_rho=0.60,
     epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_rho=0.60,
     max_grad_norm=10.0, print_every=1000,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
@@ -373,6 +373,7 @@
             now = time.monotonic()
             rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
             eps = cfg['epsilon_end'] + (cfg['epsilon_start'] - cfg['epsilon_end']) * max(0.0, 1.0 - rho / cfg['epsilon_decay_rho'])
+            cur_aux = cfg['aux_iql_end'] + (cfg['aux_iql_start'] - cfg['aux_iql_end']) * max(0.0, 1.0 - rho / cfg['aux_iql_decay_rho'])
             cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
             for pg in optim.param_groups: pg['lr'] = cur_lr
 
@@ -479,9 +480,9 @@
                         tq = tq_all.reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
                         td_target = rw + disc * target_mixer(tq, nm, nst, tfeat.reshape(bsize, N, -1))
                         td_target_ind = rw_ind + disc_ind * tq
-                    loss_qmix = F.smooth_l1_loss(q_total, td_target)
+                    loss_qmix = F.smooth_l1_loss(q_total, td_target, beta=1.0 / float(N))
                     loss_iql = (F.smooth_l1_loss(chosen, td_target_ind, reduction='none') * mk).sum() / mk.sum().clamp(min=1.0)
-                    loss = loss_qmix + cfg['aux_iql_coef'] * loss_iql
+                    loss = loss_qmix + cur_aux * loss_iql
                     optim.zero_grad(); loss.backward()
                     nn.utils.clip_grad_norm_(train_params, cfg['max_grad_norm'])
                     optim.step(); updates += 1; last_loss = float(loss.item())
@@ -504,13 +505,13 @@
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
                 )
                 history.append(h)
-                print(f'[QMIX-v4 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                print(f'[QMIX-v6 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
                       f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% '
                       f'pool={len(pool)} loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('QMIX-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('QMIX-v6', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return online, history, episodes
```
