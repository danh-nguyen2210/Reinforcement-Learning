# Policy-Based (MAPPO): v2 -> v3 (dead_penalty -1.0 -> -4.0)

- **Bản cũ:** `notebooks/policy/A_policy_based_v2.ipynb` (22 cells)
- **Bản mới:** `notebooks/policy/A_policy_based_v3.ipynb` (22 cells)
- **Tổng thay đổi:** **2 cell** (`+4` / `-4` dòng)

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 11` | `code` | `+1 / -1` | `ALG_NAME='mappo_v3'; ALG_FAMILY='policy-based'` |
| `Cell 13` | `code` | `+3 / -3` | `import multiprocessing as mp` |

## Cell 11 (`code`) — `+1 / -1`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,4 +1,4 @@
-ALG_NAME='mappo_v2'; ALG_FAMILY='policy-based'
+ALG_NAME='mappo_v3'; ALG_FAMILY='policy-based'
 
 class MAPPOActor(nn.Module):
     def __init__(self, hidden=256):
```

## Cell 13 (`code`) — `+3 / -3`

```diff
--- old/cell_13
+++ new/cell_13
@@ -196,7 +196,7 @@
     num_envs=4, max_cycles=500, rollout_len=64, gamma=0.99, gae_lambda=0.95,
     lr=3e-4, lr_end_frac=0.15, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
     entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
-    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
+    reward_args=dict(step_reward=0.0, dead_penalty=-4.0, attack_penalty=-0.02),
     approach_coef=0.05, print_every=10,
     pfsp_win_gate=0.90, pfsp_min_eps=20, pfsp_fallback_rho=0.20,
     snapshot_every_rho=0.09, max_snapshots=8,
@@ -431,13 +431,13 @@
             )
             history.append(entry)
             if iteration % cfg['print_every'] == 0:
-                print(f'[MAPPO-v2 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                print(f'[MAPPO-v3 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
                       f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
                       f'pool={len(pool)} vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
     finally:
         vec.close()
 
     elapsed = time.monotonic() - start
-    print('MAPPO-v2', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+    print('MAPPO-v3', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
           f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
     return model, history, episodes
```
