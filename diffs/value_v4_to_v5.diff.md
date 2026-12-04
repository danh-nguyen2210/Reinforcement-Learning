# Value-Based (QMIX): v4 -> v5 (3-Step TD Return n_step=3)

- **Bản cũ:** `notebooks/value/A_value_based_v4.ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v5.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+5` / `-5` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+1 / -1` | `ALG_NAME='qmix_v5'; ALG_FAMILY='value-based'` |
| `Cell 13` | `code` | `+4 / -4` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+1 / -1`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,4 +1,4 @@
-ALG_NAME='qmix_v4'; ALG_FAMILY='value-based'
+ALG_NAME='qmix_v5'; ALG_FAMILY='value-based'
 
 class AgentQ(nn.Module):
     """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
```

## Cell 13 (`code`) — `+4 / -4`

```diff
--- old/cell_13
+++ new/cell_13
@@ -311,7 +311,7 @@
     num_envs=4, max_cycles=500, gamma=0.99, lr=3e-4, lr_end_frac=0.15,
     batch_size=32, cap_per_env=10_000, warmup=500,
     train_every=4, updates_per_train=2, polyak_tau=0.005,
-    aux_iql_coef=0.2,
+    n_step=3, aux_iql_coef=0.2,
     epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_rho=0.60,
     max_grad_norm=10.0, print_every=1000,
     reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
@@ -455,7 +455,7 @@
 
             if vec_steps % cfg['train_every'] == 0 and buf.size >= cfg['warmup'] and (time.monotonic() + 2.0 < deadline):
                 for _ in range(cfg['updates_per_train']):
-                    b = buf.sample_nstep(cfg['batch_size'], n_step=1, gamma=cfg['gamma'], rng=rng)
+                    b = buf.sample_nstep(cfg['batch_size'], n_step=cfg['n_step'], gamma=cfg['gamma'], rng=rng)
                     if b is None: continue
                     ob = torch.as_tensor(b['obs'], device=DEVICE)
                     ac = torch.as_tensor(b['act'], device=DEVICE)
@@ -504,13 +504,13 @@
                     mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
                 )
                 history.append(h)
-                print(f'[QMIX-v4 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                print(f'[QMIX-v5 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
                       f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% '
                       f'pool={len(pool)} loss={last_loss:.4f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('QMIX-v4', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('QMIX-v5', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return online, history, episodes
```
