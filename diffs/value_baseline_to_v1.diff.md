# Value-Based (VDN): Baseline (Kim Anh) -> v1

- **Bản cũ:** `value-based-baseline (2).ipynb` (22 cells)
- **Bản mới:** `notebooks/value/A_value_based_v1.ipynb` (22 cells)
- **Tổng thay đổi:** **7 cell** (`+544` / `-156` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+544` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 4` | `code` | `+6 / -0` | `import os` |
| `Cell 9` | `code` | `+11 / -17` | `# === STUDENT-EDITABLE CONFIGURATION ===` |
| `Cell 11` | `code` | `+26 / -26` | `ALG_NAME='vdn_v1'; ALG_FAMILY='value-based'` |
| `Cell 13` | `code` | `+418 / -91` | `import multiprocessing as mp` |
| `Cell 15` | `code` | `+14 / -6` | `# Train both settings; use a common budget shared by Easy and Hard.` |
| `Cell 17` | `code` | `+13 / -9` | `# Policy compatibility test: ONLY local observation during inference; no` |
| `Cell 21` | `code` | `+56 / -7` | `# Learning diagnostics; these are TRAINING metrics, not official evaluat` |

## Cell 4 (`code`) — `+6 / -0`

```diff
--- old/cell_4
+++ new/cell_4
@@ -1,3 +1,8 @@
+import os
+os.environ.setdefault("OMP_NUM_THREADS", "1")
+os.environ.setdefault("MKL_NUM_THREADS", "1")
+os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
+
 import json, time, math, random, warnings
 import numpy as np
 import torch
@@ -6,6 +11,7 @@
 import matplotlib.pyplot as plt
 from IPython.display import Image, display
 
+torch.set_num_threads(1)
 import battle_zones as bz
 
 warnings.filterwarnings("ignore", message=r".*torch\.jit.*", category=FutureWarning)
```

## Cell 9 (`code`) — `+11 / -17`

```diff
--- old/cell_9
+++ new/cell_9
@@ -1,34 +1,28 @@
 # === STUDENT-EDITABLE CONFIGURATION ===
-SMOKE_TEST = False           # first test: True (short), real baseline: False
-EASY_MINUTES = 25.0
-HARD_MINUTES = 30.0
+SMOKE_TEST = False           # first test: True (short), real run: False
+EASY_MINUTES = 15.0
+HARD_MINUTES = 40.0
 assert EASY_MINUTES + HARD_MINUTES <= 55.0, 'Leave a buffer under the 60-minute training limit'
 TRAINING_LIMIT_SECONDS = 60 * 60
 
 TRAIN_SEEDS = {'easy': 123, 'hard': 456}
-TRAIN_OPPONENT_MODE = 'random' # 'random' or 'mixed' (needs staff base-policy file)
-BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH','')
+TRAIN_OPPONENT_MODE = 'random'  # 'random' (Ver1) or 'selfplay_pfsp' (Ver2); base_policy is EVAL-ONLY
+BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH', '')
 
-# You may attach staff's base-policy as an Input dataset, or specify a path above.
+# Staff base-policy is strictly reserved for Cell 19 official evaluation (NEVER used in training).
 if not BASE_POLICY_PATH and Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').exists():
     found = list(Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').rglob('base_policy_hard.pt'))
     if found:
         BASE_POLICY_PATH = str(found[0])
 
 base_policy = load_policy(BASE_POLICY_PATH) if BASE_POLICY_PATH and Path(BASE_POLICY_PATH).is_file() else None
-print('Staff base policy:',BASE_POLICY_PATH if base_policy is not None else 'not attached (pending evaluations)')
+print('Staff base policy (eval-only):', BASE_POLICY_PATH if base_policy is not None else 'not attached (pending evaluations)')
 
 def make_opponent_sampler(seed):
-    rng = np.random.default_rng(seed + 900)
     random_policy = RandomPolicy(seed=seed + 901)
-    if TRAIN_OPPONENT_MODE == 'mixed':
-        if base_policy is None:
-            raise RuntimeError('mixed opponent training requires base_policy_hard.pt')
-        # Per-episode random choice; modify proportions if desired.
-        return lambda: base_policy if rng.random() < 0.5 else random_policy
-    if TRAIN_OPPONENT_MODE != 'random':
-        raise ValueError('Unrecognized TRAIN_OPPONENT_MODE')
-    return lambda: random_policy
+    if TRAIN_OPPONENT_MODE in ('random', 'selfplay_pfsp'):
+        return lambda: random_policy
+    raise ValueError(f'Disallowed or unrecognized TRAIN_OPPONENT_MODE: {TRAIN_OPPONENT_MODE}')
 
 # WALL-CLOCK BUDGET: only the train functions count, NOT the evaluation cells.
 train_seconds_used = 0.0
@@ -36,4 +30,4 @@
 def allowed_training_seconds(requested_minutes):
     left = TRAINING_LIMIT_SECONDS - train_seconds_used
     if left <= 0: raise RuntimeError('60-minute combined training budget exhausted')
-    return min(requested_minutes*60, left)
+    return min(requested_minutes * 60, left)
```

## Cell 11 (`code`) — `+26 / -26`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,38 +1,38 @@
-ALG_NAME='vdn'; ALG_FAMILY='value-based'
+ALG_NAME='vdn_v1'; ALG_FAMILY='value-based'
 
-# CHANGE THIS CELL to implement QMIX, QPLEX, QTRAN, etc.
-# For QMIX you must also collect global states in the training replay.
 class AgentQ(nn.Module):
     """Shared local Q-network, observation (B,13,13,7) -> 21 Q-values."""
-    def __init__(self,hidden=256):
+    def __init__(self, hidden=256):
         super().__init__()
-        self.net=nn.Sequential(
-            nn.Conv2d(7,32,3),nn.ReLU(),
-            nn.Conv2d(32,32,3),nn.ReLU(),
-            nn.Flatten(),nn.Linear(32*9*9,hidden),nn.ReLU(),
-            nn.Linear(hidden,bz.N_ACTIONS))
-    def forward(self,obs):
-        return self.net(obs.permute(0,3,1,2).contiguous())
+        self.net = nn.Sequential(
+            nn.Conv2d(7, 32, 3), nn.ReLU(),
+            nn.Conv2d(32, 32, 3), nn.ReLU(),
+            nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU(),
+            nn.Linear(hidden, bz.N_ACTIONS))
+
+    def forward(self, obs):
+        return self.net(obs.permute(0, 3, 1, 2).contiguous())
 
 class QToLogits(nn.Module):
-    """Convert greedy Q action to logits for official Categorical policy wrapper.
-       Use near-deterministic logits instead of treating unscaled Q-values as probabilities."""
-    def __init__(self,q_network,greedy_logit=25.0):
-        super().__init__();self.q=q_network;self.greedy_logit=float(greedy_logit)
-    def forward(self,obs):
-        q_values = self.q(obs)
-        greedy_action = q_values.argmax(dim=-1)
-        return F.one_hot(greedy_action, num_classes=q_values.shape[-1]).float() * self.greedy_logit
+    """Convert greedy Q action to logits for official Categorical policy wrapper (>99.9999% greedy)."""
+    def __init__(self, q_network, greedy_logit=25.0):
+        super().__init__()
+        self.q = q_network
+        self.greedy_logit = float(greedy_logit)
 
-# Pure VDN mixer: masked additive factorisation. Fixed N keeps scales consistent.
-def vdn_mix(agent_q,alive_mask):
-    return (agent_q * alive_mask).sum(dim=-1)/agent_q.shape[-1]
+    def forward(self, obs):
+        q = self.q(obs).float()
+        greedy = q.argmax(dim=-1)
+        return F.one_hot(greedy, num_classes=q.shape[-1]).float() * self.greedy_logit
 
-def save_policy(model,path):
+def vdn_mix(agent_q, alive_mask):
+    return (agent_q * alive_mask).sum(dim=-1) / agent_q.shape[-1]
+
+def save_policy(model, path):
     model.eval().cpu()
-    wrapper=QToLogits(model,greedy_logit=25.0).eval()
+    wrapper = QToLogits(model, greedy_logit=25.0).eval()
     with torch.no_grad():
-        traced=torch.jit.trace(wrapper,torch.zeros(2,13,13,7))
-    torch.jit.save(traced,path)
+        traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7))
+    torch.jit.save(traced, path)
     model.to(DEVICE)
     return path
```

## Cell 13 (`code`) — `+418 / -91`

```diff
--- old/cell_13
+++ new/cell_13
@@ -1,99 +1,426 @@
-from collections import deque
+
+import multiprocessing as mp
+
+class _SingleEnvWorker:
+    """Single-env wrapper quantizing obs/state to uint8 and computing truncation info cleanly."""
+    def __init__(self, setting, max_cycles, seed, reward_args, need_blue_state=False):
+        self.env = bz.parallel_env(setting, max_cycles=max_cycles, seed=seed, **reward_args)
+        self.R = team_names(self.env, 'red')
+        self.B = team_names(self.env, 'blue')
+        self.N = len(self.R)
+        self.need_blue_state = need_blue_state
+        self.live = set()
+        self.phi_r = np.zeros(self.N, dtype=np.float32)
+
+    def _pack_obs(self, obs_dict, names, live):
+        x = np.zeros((self.N, 13, 13, 7), dtype=np.uint8)
+        m = np.zeros(self.N, dtype=np.float32)
+        for i, n in enumerate(names):
+            if n in live:
+                x[i] = np.clip(np.rint(obs_dict[n] * 100.0), 0, 255).astype(np.uint8)
+                m[i] = 1.0
+        return x, m
+
+    def _pack_state(self, team='red'):
+        s = self.env.state(team)
+        return np.clip(np.rint(s * 100.0), 0, 255).astype(np.uint8)
+
+    def _enemy_phi(self, obs_u8):
+        return np.minimum(5.0, (obs_u8[..., 3] > 50).sum(axis=(-2, -1)).astype(np.float32)) / 5.0
+
+    def reset(self):
+        obs, _ = self.env.reset()
+        self.live = set(self.env.agents)
+        xr, mr = self._pack_obs(obs, self.R, self.live)
+        xb, mb = self._pack_obs(obs, self.B, self.live)
+        sr = self._pack_state('red')
+        sb = self._pack_state('blue') if self.need_blue_state else np.zeros((1,), dtype=np.uint8)
+        self.phi_r = self._enemy_phi(xr)
+        self.phi_b = self._enemy_phi(xb)
+        return xr, mr, xb, mb, sr, sb
+
+    def step(self, act_r, act_b):
+        actions = {n: int(act_r[i]) for i, n in enumerate(self.R) if n in self.live}
+        actions.update({n: int(act_b[i]) for i, n in enumerate(self.B) if n in self.live})
+        nxt, rewards, terms, truncs, _ = self.env.step(actions)
+        rew_r = np.array([rewards.get(n, 0.0) for n in self.R], dtype=np.float32)
+        rew_b = np.array([rewards.get(n, 0.0) for n in self.B], dtype=np.float32)
+        term_r = np.array([bool(terms.get(n, False)) for n in self.R], dtype=bool)
+        term_b = np.array([bool(terms.get(n, False)) for n in self.B], dtype=bool)
+        trunc_r = np.array([bool(truncs.get(n, False)) for n in self.R], dtype=bool)
+        trunc_b = np.array([bool(truncs.get(n, False)) for n in self.B], dtype=bool)
+
+        nxt_live = set(self.env.agents)
+        phi_next_r = np.array([
+            min(5.0, float((nxt[n][..., 3] > 0.5).sum())) / 5.0
+            if (n in nxt and not terms.get(n, False)) else 0.0
+            for n in self.R
+        ], dtype=np.float32)
+        phi_next_b = np.array([
+            min(5.0, float((nxt[n][..., 3] > 0.5).sum())) / 5.0
+            if (n in nxt and not terms.get(n, False)) else 0.0
+            for n in self.B
+        ], dtype=np.float32)
+        dphi_r = (0.99 * phi_next_r - self.phi_r)  # caller scales by approach_coef (using cfg gamma below)
+        phi_cur_r, phi_cur_b = self.phi_r, self.phi_b
+
+        finished = (len(nxt_live) == 0)
+        true_term_ep = False
+        info = {'phi_cur_r': phi_cur_r, 'phi_nxt_r': phi_next_r,
+                'phi_cur_b': phi_cur_b, 'phi_nxt_b': phi_next_b}
+
+        if finished:
+            st = self.env.get_stats()
+            info['stats'] = st
+            true_term_ep = (st['red_alive'] == 0 or st['blue_alive'] == 0)
+            if not true_term_ep:
+                tr_obs_r, _ = self._pack_obs(nxt, self.R, set(nxt.keys()))
+                info['trunc_obs_r_u8'] = tr_obs_r
+                info['trunc_state_r_u8'] = self._pack_state('red')
+                if self.need_blue_state:
+                    tr_obs_b, _ = self._pack_obs(nxt, self.B, set(nxt.keys()))
+                    info['trunc_obs_b_u8'] = tr_obs_b
+                    info['trunc_state_b_u8'] = self._pack_state('blue')
+            xr, mr, xb, mb, sr, sb = self.reset()
+        else:
+            self.live = nxt_live
+            xr, mr = self._pack_obs(nxt, self.R, nxt_live)
+            xb, mb = self._pack_obs(nxt, self.B, nxt_live)
+            sr = self._pack_state('red')
+            sb = self._pack_state('blue') if self.need_blue_state else np.zeros((1,), dtype=np.uint8)
+            self.phi_r = phi_next_r
+            self.phi_b = phi_next_b
+
+        return (xr, mr, xb, mb, sr, sb, rew_r, rew_b, term_r, term_b,
+                trunc_r, trunc_b, finished, true_term_ep, info)
+
+
+def _worker_process(conn, setting, max_cycles, seed, reward_args, need_blue_state):
+    os.environ["OMP_NUM_THREADS"] = "1"
+    os.environ["MKL_NUM_THREADS"] = "1"
+    os.environ["OPENBLAS_NUM_THREADS"] = "1"
+    w = _SingleEnvWorker(setting, max_cycles, seed, reward_args, need_blue_state)
+    try:
+        while True:
+            cmd, payload = conn.recv()
+            if cmd == 'reset':
+                conn.send(w.reset())
+            elif cmd == 'step':
+                conn.send(w.step(payload[0], payload[1]))
+            elif cmd == 'close':
+                w.env.close()
+                conn.send(True)
+                break
+    except EOFError:
+        pass
+    finally:
+        try:
+            w.env.close()
+        except Exception:
+            pass
+        conn.close()
+
+
+class FastVecEnv:
+    """Vectorized Battle-Zones using mp.Pipe (fork) on Linux/Kaggle and safe in-process fallback elsewhere."""
+    def __init__(self, setting, num_envs, max_cycles, seed, reward_args, need_blue_state=False):
+        self.num_envs = int(num_envs)
+        self.use_mp = (os.name == 'posix' and self.num_envs > 1)
+        self.procs, self.conns, self.local_envs = [], [], []
+        if self.use_mp:
+            ctx = mp.get_context('fork')
+            for k in range(self.num_envs):
+                parent_c, child_c = ctx.Pipe()
+                p = ctx.Process(
+                    target=_worker_process,
+                    args=(child_c, setting, max_cycles, seed + 1000 + k, reward_args, need_blue_state),
+                    daemon=True,
+                )
+                p.start()
+                child_c.close()
+                self.conns.append(parent_c)
+                self.procs.append(p)
+        else:
+            for k in range(self.num_envs):
+                self.local_envs.append(
+                    _SingleEnvWorker(setting, max_cycles, seed + 1000 + k, reward_args, need_blue_state)
+                )
+
+    def reset(self):
+        if self.use_mp:
+            for c in self.conns: c.send(('reset', None))
+            res = [c.recv() for c in self.conns]
+        else:
+            res = [w.reset() for w in self.local_envs]
+        return tuple(np.stack([r[i] for r in res], axis=0) for i in range(6))
+
+    def step(self, act_r_batch, act_b_batch):
+        if self.use_mp:
+            for k, c in enumerate(self.conns):
+                c.send(('step', (act_r_batch[k], act_b_batch[k])))
+            res = [c.recv() for c in self.conns]
+        else:
+            res = [w.step(act_r_batch[k], act_b_batch[k]) for k, w in enumerate(self.local_envs)]
+        stacked = tuple(np.stack([r[i] for r in res], axis=0) for i in range(12))
+        finished = np.array([r[12] for r in res], dtype=bool)
+        true_term_ep = np.array([r[13] for r in res], dtype=bool)
+        infos = [r[14] for r in res]
+        return (*stacked, finished, true_term_ep, infos)
+
+    def close(self):
+        if self.use_mp:
+            for c in self.conns:
+                try:
+                    c.send(('close', None))
+                    c.recv()
+                except Exception:
+                    pass
+                try:
+                    c.close()
+                except Exception:
+                    pass
+            for p in self.procs:
+                p.join(timeout=2.0)
+                if p.is_alive():
+                    p.terminate()
+            self.conns.clear(); self.procs.clear()
+        else:
+            for w in self.local_envs:
+                try:
+                    w.env.close()
+                except Exception:
+                    pass
+            self.local_envs.clear()
+
+class Uint8RingBuffer:
+    """Lossless uint8 sequential ring buffer (100x quantization -> exact float32 / 100.0, < 4.5 GB RAM)."""
+    def __init__(self, cap_per_env, num_envs, n_agents=81, store_state=False, store_indiv_r=False):
+        self.cap = int(cap_per_env)
+        self.K = int(num_envs)
+        self.N = int(n_agents)
+        self.store_state = bool(store_state)
+        self.store_indiv_r = bool(store_indiv_r)
+        self.obs = np.zeros((self.cap, self.K, self.N, 13, 13, 7), dtype=np.uint8)
+        self.act = np.zeros((self.cap, self.K, self.N), dtype=np.uint8)
+        self.mask = np.zeros((self.cap, self.K, self.N), dtype=bool)
+        self.team_r = np.zeros((self.cap, self.K), dtype=np.float32)
+        self.done_reset = np.zeros((self.cap, self.K), dtype=bool)
+        self.true_term = np.zeros((self.cap, self.K), dtype=bool)
+        if self.store_state:
+            self.state = np.zeros((self.cap, self.K, 45, 45, 7), dtype=np.uint8)
+        if self.store_indiv_r:
+            self.indiv_r = np.zeros((self.cap, self.K, self.N), dtype=np.float16)
+            self.term_indiv = np.zeros((self.cap, self.K, self.N), dtype=bool)
+        self.ptr = 0
+        self.size = 0
+
+    def push(self, obs_u8, act, mask, team_r, done_reset, true_term,
+             state_u8=None, indiv_r=None, term_indiv=None):
+        p = self.ptr
+        self.obs[p] = obs_u8
+        self.act[p] = act
+        self.mask[p] = mask > 0.5
+        self.team_r[p] = team_r
+        self.done_reset[p] = done_reset
+        self.true_term[p] = true_term
+        if self.store_state and state_u8 is not None:
+            self.state[p] = state_u8
+        if self.store_indiv_r and indiv_r is not None:
+            self.indiv_r[p] = indiv_r.astype(np.float16)
+            self.term_indiv[p] = term_indiv
+        self.ptr = (p + 1) % self.cap
+        self.size = min(self.size + 1, self.cap)
+
+    def sample_nstep(self, batch_size, n_step=1, gamma=0.99, rng=None):
+        if rng is None:
+            rng = np.random.default_rng()
+        cap, K, size, ptr = self.cap, self.K, self.size, self.ptr
+        ts, ks = [], []
+        attempts = 0
+        max_attempts = batch_size * 25
+        while len(ts) < batch_size and attempts < max_attempts:
+            attempts += 1
+            cand_n = min(batch_size * 4, (batch_size - len(ts)) * 6)
+            t_arr = rng.integers(0, size, size=cand_n)
+            k_arr = rng.integers(0, K, size=cand_n)
+            for t, k in zip(t_arr, k_arr):
+                t = int(t); k = int(k)
+                # Ensure t..t+n_step does not cross write head
+                if size < cap:
+                    if t + n_step >= size:
+                        continue
+                else:
+                    if ((ptr - 1 - t) % cap) < n_step:
+                        continue
+                # Reject if ANY step in t..t+n_step-1 ended via non-terminal step-500 truncation
+                bad = False
+                for s in range(n_step):
+                    idx = (t + s) % cap
+                    if self.done_reset[idx, k]:
+                        if not self.true_term[idx, k]:
+                            bad = True
+                        break
+                if not bad:
+                    ts.append(t); ks.append(k)
+                    if len(ts) == batch_size:
+                        break
+        if len(ts) == 0:
+            return None
+        ts = np.asarray(ts, dtype=np.int64)
+        ks = np.asarray(ks, dtype=np.int64)
+        B = len(ts)
+
+        ob = self.obs[ts, ks].astype(np.float32) * 0.01
+        ac = self.act[ts, ks].astype(np.int64)
+        mk = self.mask[ts, ks].astype(np.float32)
+
+        rew_tot = np.zeros(B, dtype=np.float32)
+        alive_tot = np.ones(B, dtype=np.float32)
+        boot_idx_tot = (ts + n_step) % cap
+        if self.store_indiv_r:
+            rew_ind = np.zeros((B, self.N), dtype=np.float32)
+            alive_ind = np.ones((B, self.N), dtype=np.float32)
+
+        for s in range(n_step):
+            idx = (ts + s) % cap
+            g_pow = gamma ** s
+            rew_tot += g_pow * alive_tot * self.team_r[idx, ks]
+            step_term_tot = (self.done_reset[idx, ks] & self.true_term[idx, ks]).astype(np.float32)
+            if self.store_indiv_r:
+                rew_ind += g_pow * alive_ind * self.indiv_r[idx, ks].astype(np.float32)
+                cont_ind = (1.0 - step_term_tot)[:, None] * (1.0 - self.term_indiv[idx, ks].astype(np.float32))
+                alive_ind = alive_ind * cont_ind
+            alive_tot = alive_tot * (1.0 - step_term_tot)
+
+        # Avoid indexing into reset obs when terminated early; alive_tot/alive_ind already zero it out
+        safe_boot_idx = np.where(alive_tot > 0.5, boot_idx_tot, ts)
+        no = self.obs[safe_boot_idx, ks].astype(np.float32) * 0.01
+        nm = self.mask[safe_boot_idx, ks].astype(np.float32)
+        disc_tot = (gamma ** n_step) * alive_tot
+
+        out = dict(obs=ob, act=ac, mask=mk, rew_tot=rew_tot, next_obs=no, next_mask=nm, disc_tot=disc_tot)
+        if self.store_state:
+            out['state'] = self.state[ts, ks].astype(np.float32) * 0.01
+            out['next_state'] = self.state[safe_boot_idx, ks].astype(np.float32) * 0.01
+        if self.store_indiv_r:
+            out['rew_ind'] = rew_ind
+            out['disc_ind'] = (gamma ** n_step) * alive_ind * nm
+        return out
 
 VDN_CFG = dict(
-    max_cycles=500, gamma=.99, lr=2e-4,
-    batch_size=8, replay_size=512, warmup=64,
-    train_every=4, target_every=150,
-    epsilon_start=1.0,epsilon_end=0.05,epsilon_decay_steps=50000,
+    num_envs=4, max_cycles=500, gamma=0.99, lr=3e-4, lr_end_frac=0.15,
+    batch_size=32, cap_per_env=10_000, warmup=500,
+    train_every=4, updates_per_train=2, polyak_tau=0.005,
+    epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_rho=0.60,
     max_grad_norm=10.0, print_every=1000,
-    reward_args=dict(step_reward=0.,dead_penalty=-1.,attack_penalty=-0.02),
+    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
     approach_coef=0.05,
 )
 
-# CHANGE THIS CELL for a new value-based learner (buffer, target/mixer, update).
-def train_one_setting(setting,seed,budget_seconds,cfg=VDN_CFG):
-    global train_seconds_used
+def train_one_setting(setting, seed, budget_seconds, cfg=VDN_CFG):
     seed_everything(seed)
-    env=bz.parallel_env(setting,max_cycles=cfg['max_cycles'],seed=seed,**cfg['reward_args'])
-    R,B=team_names(env,'red'),team_names(env,'blue')
-    N=len(R);assert N==81
-    online=AgentQ().to(DEVICE)
-    target=AgentQ().to(DEVICE);target.load_state_dict(online.state_dict());target.eval()
-    optim=torch.optim.Adam(online.parameters(),lr=cfg['lr'])
-    buffer=deque(maxlen=cfg['replay_size'])
-    sampler=make_opponent_sampler(seed)
-    opponent=sampler()
-    obs,_=env.reset(seed=seed)
-    live=set(env.agents)
-    x,m=stack_obs(obs,R,live)
-    history=[];episodes=[];env_steps=updates=0
-    episode_return=np.zeros(N,np.float32)
-    start=time.monotonic();deadline=start+budget_seconds
-    last_loss=float('nan')
-    while time.monotonic()+1.0<deadline:
-        eps=cfg['epsilon_end']+(cfg['epsilon_start']-cfg['epsilon_end'])*max(0.,1.-env_steps/cfg['epsilon_decay_steps'])
-        with torch.no_grad():
-            q=online(torch.as_tensor(x,dtype=torch.float32,device=DEVICE))
-            greedy=q.argmax(dim=-1).cpu().numpy()
-        rng_a=np.random.randint(bz.N_ACTIONS,size=N)
-        act=np.where(np.random.random(N)<eps,rng_a,greedy).astype(np.int64)
-        xb,mb=stack_obs(obs,B,live)
-        ab=opponent.act(xb)
-        actions={n:int(a) for n,a,on in zip(R,act,m) if on}
-        actions.update({n:int(a) for n,a,on in zip(B,ab,mb) if on})
-        nxt,rewards,terms,truncs,_=env.step(actions)
-        env_steps+=1
-        r=np.array([rewards.get(n,0.) for n in R],np.float32)
-        episode_return+=r*m
-        if cfg['approach_coef']:
-            phi=x[...,3].sum((1,2))
-            phi_next=np.array([nxt[n][...,3].sum() if n in nxt and not terms.get(n,False) else 0.
-                               for n in R],np.float32)
-            r += cfg['approach_coef']*(cfg['gamma']*phi_next-phi)
-        finished=not env.agents
-        xn,mn=stack_obs(nxt,R,set(env.agents))
-        # Fixed-size slots; HALF precision observations for a bounded RAM replay buffer.
-        team_r=float((r*m).sum()/N)
-        buffer.append((x.astype(np.float16),act.astype(np.uint8),m.astype(np.float32),
-                       team_r,xn.astype(np.float16),mn.astype(np.float32),float(finished)))
-        if (env_steps%cfg['train_every']==0 and len(buffer)>=cfg['warmup'] and
-            time.monotonic()+1.0<deadline):
-            batch=random.sample(buffer,min(cfg['batch_size'],len(buffer)))
-            ob=torch.as_tensor(np.stack([z[0] for z in batch]),device=DEVICE,dtype=torch.float32)
-            ac=torch.as_tensor(np.stack([z[1] for z in batch]),device=DEVICE,dtype=torch.long)
-            mask=torch.as_tensor(np.stack([z[2] for z in batch]),device=DEVICE,dtype=torch.float32)
-            reward=torch.as_tensor([z[3] for z in batch],device=DEVICE,dtype=torch.float32)
-            no=torch.as_tensor(np.stack([z[4] for z in batch]),device=DEVICE,dtype=torch.float32)
-            nextmask=torch.as_tensor(np.stack([z[5] for z in batch]),device=DEVICE,dtype=torch.float32)
-            ends=torch.as_tensor([z[6] for z in batch],device=DEVICE,dtype=torch.float32)
-            bsize=ob.shape[0]
-            chosen=online(ob.reshape(-1,13,13,7)).reshape(bsize,N,-1).gather(-1,ac.unsqueeze(-1)).squeeze(-1)
-            q_total=vdn_mix(chosen,mask)
+    rng = np.random.default_rng(seed + 55)
+    K, N = cfg['num_envs'], 81
+    vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=False)
+    online = AgentQ().to(DEVICE)
+    target = AgentQ().to(DEVICE); target.load_state_dict(online.state_dict()); target.eval()
+    for p in target.parameters(): p.requires_grad_(False)
+    optim = torch.optim.Adam(online.parameters(), lr=cfg['lr'])
+    buf = Uint8RingBuffer(cfg['cap_per_env'], K, n_agents=N, store_state=False, store_indiv_r=False)
+    blue_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+
+    history, episodes = [], []
+    env_steps = vec_steps = updates = 0
+    ep_return = np.zeros((K, N), dtype=np.float32)
+    last_loss = float('nan')
+    start = time.monotonic()
+    deadline = start + budget_seconds
+
+    try:
+        xr, mr, xb, mb, _, _ = vec.reset()
+        while time.monotonic() + 2.0 < deadline:
+            now = time.monotonic()
+            rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
+            eps = cfg['epsilon_end'] + (cfg['epsilon_start'] - cfg['epsilon_end']) * max(0.0, 1.0 - rho / cfg['epsilon_decay_rho'])
+            cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
+            for pg in optim.param_groups: pg['lr'] = cur_lr
+
             with torch.no_grad():
-                next_a=online(no.reshape(-1,13,13,7)).reshape(bsize,N,-1).argmax(-1)
-                tq=target(no.reshape(-1,13,13,7)).reshape(bsize,N,-1).gather(-1,next_a.unsqueeze(-1)).squeeze(-1)
-                next_total=vdn_mix(tq,nextmask)
-                td_target=reward+cfg['gamma']*(1.0-ends)*next_total
-            loss=F.smooth_l1_loss(q_total,td_target)
-            optim.zero_grad();loss.backward()
-            nn.utils.clip_grad_norm_(online.parameters(),cfg['max_grad_norm'])
-            optim.step();updates+=1;last_loss=float(loss.item())
-            if updates%cfg['target_every']==0:
-                target.load_state_dict(online.state_dict())
-        if finished:
-            stats=env.get_stats();stats['return']=float(episode_return.mean());episodes.append(stats)
-            episode_return[:]=0
-            nxt,_=env.reset();opponent=sampler()
-        obs=nxt;live=set(env.agents);x,m=stack_obs(obs,R,live)
-        if env_steps%cfg['print_every']==0:
-            recent=episodes[-10:]
-            h=dict(env_steps=env_steps,minutes=(time.monotonic()-start)/60,
-                   episodes=len(episodes),epsilon=eps,loss=last_loss,updates=updates,
-                   win=float(np.mean([e['winner']=='red' for e in recent])) if recent else float('nan'),
-                   death_pct=float(np.mean([100*e['red_deaths']/e['n_red'] for e in recent])) if recent else float('nan'))
-            history.append(h)
-            print(f'[VDN {setting}] steps={env_steps} eps={eps:.3f} updates={updates} '
-                  f'win10={h["win"]:.2f} death10={h["death_pct"]:.1f}% loss={last_loss:.4f}')
-    env.close()
-    print('VDN',setting,'elapsed',round(time.monotonic()-start,1),'sec / steps',env_steps)
-    return online,history,episodes
+                xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE).reshape(K * N, 13, 13, 7) * 0.01
+                greedy = online(xt).reshape(K, N, -1).argmax(dim=-1).cpu().numpy()
+            rng_a = rng.integers(0, bz.N_ACTIONS, size=(K, N))
+            act = np.where(rng.random((K, N)) < eps, rng_a, greedy).astype(np.int64)
+            ab = np.stack([blue_opps[k].act(xb[k].astype(np.float32) * 0.01) for k in range(K)], axis=0)
+
+            (nxt_xr, nxt_mr, nxt_xb, nxt_mb, _, _,
+             rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(act, ab)
+            vec_steps += 1
+            env_steps += K
+
+            r_step = rew_r.copy()
+            ep_return += rew_r * mr
+            if cfg['approach_coef']:
+                for k in range(K):
+                    r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
+
+            team_r = (r_step * mr).sum(axis=-1) / float(N)
+            buf.push(xr, act.astype(np.uint8), mr, team_r, finished, true_term_ep)
+
+            for k in range(K):
+                if finished[k]:
+                    st = dict(infos[k]['stats'])
+                    st['return'] = float(ep_return[k].mean())
+                    episodes.append(st)
+                    ep_return[k, :] = 0.0
+
+            xr, mr, xb, mb = nxt_xr, nxt_mr, nxt_xb, nxt_mb
+
+            if vec_steps % cfg['train_every'] == 0 and buf.size >= cfg['warmup'] and (time.monotonic() + 2.0 < deadline):
+                for _ in range(cfg['updates_per_train']):
+                    b = buf.sample_nstep(cfg['batch_size'], n_step=1, gamma=cfg['gamma'], rng=rng)
+                    if b is None: continue
+                    ob = torch.as_tensor(b['obs'], device=DEVICE)
+                    ac = torch.as_tensor(b['act'], device=DEVICE)
+                    mk = torch.as_tensor(b['mask'], device=DEVICE)
+                    rw = torch.as_tensor(b['rew_tot'], device=DEVICE)
+                    no = torch.as_tensor(b['next_obs'], device=DEVICE)
+                    nm = torch.as_tensor(b['next_mask'], device=DEVICE)
+                    disc = torch.as_tensor(b['disc_tot'], device=DEVICE)
+                    bsize = ob.shape[0]
+
+                    chosen = online(ob.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, ac.unsqueeze(-1)).squeeze(-1)
+                    q_total = vdn_mix(chosen, mk)
+                    with torch.no_grad():
+                        next_a = online(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).argmax(dim=-1)
+                        tq = target(no.reshape(-1, 13, 13, 7)).reshape(bsize, N, -1).gather(-1, next_a.unsqueeze(-1)).squeeze(-1)
+                        td_target = rw + disc * vdn_mix(tq, nm)
+                    loss = F.smooth_l1_loss(q_total, td_target)
+                    optim.zero_grad(); loss.backward()
+                    nn.utils.clip_grad_norm_(online.parameters(), cfg['max_grad_norm'])
+                    optim.step(); updates += 1; last_loss = float(loss.item())
+
+                    with torch.no_grad():
+                        tau = cfg['polyak_tau']
+                        for tp, op in zip(target.parameters(), online.parameters()):
+                            tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)
+
+            if vec_steps % (cfg['print_every'] // K) == 0:
+                recent = episodes[-20:]
+                h = dict(
+                    env_steps=env_steps, minutes=(time.monotonic() - start) / 60.0,
+                    episodes=len(episodes), epsilon=eps, loss=last_loss, updates=updates,
+                    win=float(np.mean([e['winner'] == 'red' for e in recent])) if recent else float('nan'),
+                    kill_pct=float(np.mean([100.0 * e['red_kills'] / e['n_blue'] for e in recent])) if recent else float('nan'),
+                    death_pct=float(np.mean([100.0 * e['red_deaths'] / e['n_red'] for e in recent])) if recent else float('nan'),
+                    mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
+                )
+                history.append(h)
+                print(f'[VDN-v1 {setting}] steps={env_steps} eps={eps:.3f} upd={updates} '
+                      f'win20={h["win"]:.2f} kill20={h["kill_pct"]:.1f}% death20={h["death_pct"]:.1f}% loss={last_loss:.4f}')
+    finally:
+        vec.close()
+
+    elapsed = time.monotonic() - start
+    print('VDN-v1', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+          f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
+    return online, history, episodes
```

## Cell 15 (`code`) — `+14 / -6`

```diff
--- old/cell_15
+++ new/cell_15
@@ -3,21 +3,29 @@
 EASY_BUDGET = 0.25 if SMOKE_TEST else EASY_MINUTES
 HARD_BUDGET = 0.25 if SMOKE_TEST else HARD_MINUTES
 
+def _dump_history_jsonl(hist, path):
+    with open(path, 'w', encoding='utf-8') as f:
+        for row in hist:
+            clean = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in row.items()}
+            f.write(json.dumps(clean) + '\n')
+
 train_easy_start = time.monotonic()
 easy_model, easy_history, easy_episodes = train_one_setting(
     'easy', TRAIN_SEEDS['easy'], allowed_training_seconds(EASY_BUDGET)
 )
-train_seconds_used += time.monotonic()-train_easy_start
+train_seconds_used += time.monotonic() - train_easy_start
 save_policy(easy_model, os.path.join(OUT_DIR, f'{ALG_NAME}_easy.pt'))
-torch.save(easy_model.state_dict(),os.path.join(OUT_DIR,f'{ALG_NAME}_easy_state.pt'))
+torch.save(easy_model.state_dict(), os.path.join(OUT_DIR, f'{ALG_NAME}_easy_state.pt'))
+_dump_history_jsonl(easy_history, os.path.join(OUT_DIR, f'{ALG_NAME}_easy_history.jsonl'))
 
 train_hard_start = time.monotonic()
 hard_model, hard_history, hard_episodes = train_one_setting(
     'hard', TRAIN_SEEDS['hard'], allowed_training_seconds(HARD_BUDGET)
 )
-train_seconds_used += time.monotonic()-train_hard_start
+train_seconds_used += time.monotonic() - train_hard_start
 save_policy(hard_model, os.path.join(OUT_DIR, f'{ALG_NAME}_hard.pt'))
-torch.save(hard_model.state_dict(),os.path.join(OUT_DIR,f'{ALG_NAME}_hard_state.pt'))
+torch.save(hard_model.state_dict(), os.path.join(OUT_DIR, f'{ALG_NAME}_hard_state.pt'))
+_dump_history_jsonl(hard_history, os.path.join(OUT_DIR, f'{ALG_NAME}_hard_history.jsonl'))
 
-print('Total training seconds: ',round(train_seconds_used,1))
-assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2, 'Training exceeded total budget'
+print('Total training seconds: ', round(train_seconds_used, 1))
+assert train_seconds_used <= TRAINING_LIMIT_SECONDS + 2, 'Training exceeded total budget' 
```

## Cell 17 (`code`) — `+13 / -9`

```diff
--- old/cell_17
+++ new/cell_17
@@ -1,10 +1,14 @@
 # Policy compatibility test: ONLY local observation during inference; no global state.
-for setting in ['easy','hard']:
-    path=os.path.join(OUT_DIR,f'{ALG_NAME}_{setting}.pt')
-    exported=torch.jit.load(path,map_location='cpu').eval()
-    with torch.no_grad():
-        x=torch.zeros((81,13,13,7),dtype=torch.float32)
-        logits=exported(x)
-    assert logits.shape==(81,21), (setting,logits.shape)
-    assert torch.isfinite(logits).all(), setting
-    print('PASS TorchScript interface',setting,tuple(logits.shape))
+for setting in ['easy', 'hard']:
+    path = os.path.join(OUT_DIR, f'{ALG_NAME}_{setting}.pt')
+    exported = torch.jit.load(path, map_location='cpu').eval()
+    wrapped = load_policy(path)
+    for bs in (1, 17, 81):
+        with torch.no_grad():
+            x = torch.zeros((bs, 13, 13, 7), dtype=torch.float32)
+            logits = exported(x)
+        assert logits.shape == (bs, 21), (setting, bs, logits.shape)
+        assert torch.isfinite(logits).all(), (setting, bs)
+        acts = wrapped.act(np.zeros((bs, 13, 13, 7), dtype=np.float32))
+        assert acts.shape == (bs,) and np.all((acts >= 0) & (acts < 21)), (setting, bs, acts)
+    print('PASS TorchScript + load_policy interface', setting, 'batches=(1, 17, 81)')
```

## Cell 21 (`code`) — `+56 / -7`

```diff
--- old/cell_21
+++ new/cell_21
@@ -1,11 +1,60 @@
 # Learning diagnostics; these are TRAINING metrics, not official evaluation metrics.
-fig,axes=plt.subplots(1,3,figsize=(16,4))
-for setting,h in [('easy',easy_history),('hard',hard_history)]:
+fig, axes = plt.subplots(1, 3, figsize=(16, 4))
+for setting, h in [('easy', easy_history), ('hard', hard_history)]:
     if not h: continue
-    for ax,key,label in zip(axes,['win','death_pct','loss'],['Train win (last 10 eps)','Train death % (last 10 eps)','Optimization loss']):
-        ax.plot([a['env_steps'] for a in h],[a.get(key,float('nan')) for a in h],label=setting)
-for ax,label in zip(axes,['Train win rate (recent)','Train death % (recent)','Optimization loss']):
-    ax.set_xlabel('Environment steps');ax.set_title(label);ax.legend();ax.grid(alpha=.2)
+    for ax, key, label in zip(axes, ['win', 'death_pct', 'loss'], ['Train win (recent)', 'Train death % (recent)', 'Optimization loss']):
+        ax.plot([a['env_steps'] for a in h], [a.get(key, float('nan')) for a in h], label=setting)
+for ax, label in zip(axes, ['Train win rate (recent)', 'Train death % (recent)', 'Optimization loss']):
+    ax.set_xlabel('Environment steps'); ax.set_title(label); ax.legend(); ax.grid(alpha=.2)
 plt.tight_layout()
-plt.savefig(os.path.join(OUT_DIR,f'{ALG_NAME}_training_curves.png'),dpi=130)
+plt.savefig(os.path.join(OUT_DIR, f'{ALG_NAME}_training_curves.png'), dpi=130)
 plt.show()
+
+if hard_history:
+    last_h = hard_history[-1]
+    print(f"[{ALG_NAME}] final hard stats | steps={last_h['env_steps']} eps={last_h['episodes']} "
+          f"win={last_h.get('win', float('nan')):.2f} kill={last_h.get('kill_pct', float('nan')):.1f}% "
+          f"death={last_h.get('death_pct', float('nan')):.1f}% len={last_h.get('mean_len', float('nan')):.0f}")
+
+# --- Replay GIF visualization (all 6 EVAL_PLAN matchups, evaluation only) ---
+pol_easy = globals().get('policy_easy')
+if pol_easy is None:
+    pol_easy = load_policy(os.path.join(OUT_DIR, f'{ALG_NAME}_easy.pt'))
+pol_hard = globals().get('policy_hard')
+if pol_hard is None:
+    pol_hard = load_policy(os.path.join(OUT_DIR, f'{ALG_NAME}_hard.pt'))
+
+def _record_replay_gif(setting, red_policy, opp_policy, gif_name, tag):
+    gif_env = bz.parallel_env(setting)
+    try:
+        stats, frames = run_episode(gif_env, red_policy, opp_policy, EVAL_SEED, record=True)
+    finally:
+        gif_env.close()
+    stats_str = ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in stats.items())
+    print(f"[{ALG_NAME}] replay {tag} | {stats_str}")
+    if frames:
+        gif_path = os.path.join(OUT_DIR, gif_name)
+        bz.save_gif(frames[::2], gif_path, fps=10)
+        print(f"Saved replay GIF: {gif_path}")
+        display(Image(filename=gif_path))
+    else:
+        print(f"[{ALG_NAME}] replay {tag}: no frames recorded.")
+
+REPLAY_PLAN = [
+    ('easy_to_easy', 'easy', pol_easy),
+    ('hard_to_hard', 'hard', pol_hard),
+    ('easy_to_hard', 'hard', pol_easy),
+]
+base_pol = globals().get('base_policy')
+for exp_name, setting, red_policy in REPLAY_PLAN:
+    _record_replay_gif(
+        setting, red_policy, RandomPolicy(seed=928),
+        f'{ALG_NAME}_replay_{exp_name}_vs_random.gif',
+        f'{exp_name} ({setting}) vs Random',
+    )
+    if base_pol is not None:
+        _record_replay_gif(
+            setting, red_policy, base_pol,
+            f'{ALG_NAME}_replay_{exp_name}_vs_base.gif',
+            f'{exp_name} ({setting}) vs Base',
+        )
```
