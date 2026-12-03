# Policy-Based (MAPPO): Baseline (Kim Anh) -> v1

- **Bản cũ:** `policy-based-baseline.ipynb` (22 cells)
- **Bản mới:** `notebooks/policy/A_policy_based_v1.ipynb` (22 cells)
- **Tổng thay đổi:** **7 cell** (`+543` / `-183` dòng)
- **Lưu ý kỷ luật (WORKFLOW.md):** Phần code thêm `+543` dòng (> 60 dòng) — kiểm tra lại để đảm bảo version này chỉ sửa đúng **1 đòn bẩy duy nhất**.

## Tóm tắt các cell thay đổi

| Cell | Loại | Thêm / Xóa | Dòng mở đầu |
| :---: | :---: | :---: | :--- |
| `Cell 4` | `code` | `+6 / -0` | `import os` |
| `Cell 9` | `code` | `+11 / -17` | `# === STUDENT-EDITABLE CONFIGURATION ===` |
| `Cell 11` | `code` | `+70 / -30` | `ALG_NAME='mappo_v1'; ALG_FAMILY='policy-based'` |
| `Cell 13` | `code` | `+373 / -114` | `import multiprocessing as mp` |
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

## Cell 11 (`code`) — `+70 / -30`

```diff
--- old/cell_11
+++ new/cell_11
@@ -1,49 +1,89 @@
-ALG_NAME='mappo';ALG_FAMILY='policy-based'
+ALG_NAME='mappo_v1'; ALG_FAMILY='policy-based'
 
-# CHANGE THIS CELL to implement HAPPO, COMA, MADDPG, etc. while preserving Actor inference.
 class MAPPOActor(nn.Module):
-    def __init__(self,hidden=256):
+    def __init__(self, hidden=256):
         super().__init__()
-        self.features=nn.Sequential(
-            nn.Conv2d(7,32,3),nn.ReLU(),nn.Conv2d(32,32,3),nn.ReLU(),
-            nn.Flatten(),nn.Linear(32*9*9,hidden),nn.ReLU())
-        self.logits=nn.Linear(hidden,bz.N_ACTIONS)
-        nn.init.orthogonal_(self.logits.weight,0.01)
+        self.features = nn.Sequential(
+            nn.Conv2d(7, 32, 3), nn.ReLU(), nn.Conv2d(32, 32, 3), nn.ReLU(),
+            nn.Flatten(), nn.Linear(32 * 9 * 9, hidden), nn.ReLU())
+        self.logits = nn.Linear(hidden, bz.N_ACTIONS)
+        nn.init.orthogonal_(self.logits.weight, 0.01)
         nn.init.zeros_(self.logits.bias)
-    def forward(self,obs):
-        return self.logits(self.features(obs.permute(0,3,1,2).contiguous()))
 
-# Training-only global state to 9x9 spatial summary.
+    def forward(self, obs):
+        return self.logits(self.features(obs.permute(0, 3, 1, 2).contiguous()))
+
 def downsample_state(state):
-    return np.asarray(state,dtype=np.float32).reshape(9,5,9,5,7).mean(axis=(1,3))
+    return np.asarray(state, dtype=np.float32).reshape(9, 5, 9, 5, 7).mean(axis=(1, 3))
 
 class CentralCritic(nn.Module):
     """V(o_i, s), shared critic conditioned on each agent's observation."""
     def __init__(self):
         super().__init__()
-        self.local=nn.Sequential(nn.Flatten(),nn.Linear(13*13*7,128),nn.ReLU())
-        self.global_net=nn.Sequential(
-            nn.Conv2d(7,16,3,padding=1),nn.ReLU(),
-            nn.Conv2d(16,16,3,stride=2,padding=1),nn.ReLU(),
-            nn.Flatten(),nn.Linear(16*5*5,128),nn.ReLU())
-        self.value=nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Linear(128,1))
-    def forward(self,obs,state9):
-        if state9.ndim==3:
-            state9=state9.unsqueeze(0).expand(obs.shape[0],-1,-1,-1)
-        local=self.local(obs)
-        g=self.global_net(state9.permute(0,3,1,2).contiguous())
-        return self.value(torch.cat([local,g],dim=-1)).squeeze(-1)
+        self.local = nn.Sequential(nn.Flatten(), nn.Linear(13 * 13 * 7, 128), nn.ReLU())
+        self.global_net = nn.Sequential(
+            nn.Conv2d(7, 16, 3, padding=1), nn.ReLU(),
+            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU(),
+            nn.Flatten(), nn.Linear(16 * 5 * 5, 128), nn.ReLU())
+        self.value = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
+
+    def forward(self, obs, state9):
+        if state9.ndim == 3:
+            state9 = state9.unsqueeze(0).expand(obs.shape[0], -1, -1, -1)
+        local = self.local(obs)
+        g = self.global_net(state9.permute(0, 3, 1, 2).contiguous())
+        return self.value(torch.cat([local, g], dim=-1)).squeeze(-1)
+
+class ValueNorm(nn.Module):
+    """Exponential moving average target normalizer (MAPPO, Yu et al. 2022)."""
+    def __init__(self, beta=0.995, eps=1e-5):
+        super().__init__()
+        self.beta, self.eps = beta, eps
+        self.register_buffer('running_mean', torch.zeros(1))
+        self.register_buffer('running_mean_sq', torch.zeros(1))
+        self.register_buffer('debiasing_term', torch.zeros(1))
+
+    @torch.no_grad()
+    def update(self, x):
+        if x.numel() == 0:
+            return
+        xf = x.detach().float()
+        bmean = xf.mean()
+        bmean_sq = (xf * xf).mean()
+        self.running_mean.mul_(self.beta).add_(bmean * (1.0 - self.beta))
+        self.running_mean_sq.mul_(self.beta).add_(bmean_sq * (1.0 - self.beta))
+        self.debiasing_term.mul_(self.beta).add_(1.0 - self.beta)
+
+    def _mean_std(self):
+        if self.debiasing_term.item() < self.eps:
+            return self.running_mean.new_zeros(1), self.running_mean.new_ones(1)
+        d = self.debiasing_term.clamp(min=self.eps)
+        mean = self.running_mean / d
+        var = (self.running_mean_sq / d - mean * mean).clamp(min=1e-2)
+        return mean, torch.sqrt(var)
+
+    def normalize(self, x):
+        mean, std = self._mean_std()
+        return (x - mean) / std
+
+    def denormalize(self, x):
+        mean, std = self._mean_std()
+        return x * std + mean
 
 class MAPPO(nn.Module):
     def __init__(self):
         super().__init__()
-        self.actor=MAPPOActor()
-        self.critic=CentralCritic()
-    def forward(self,obs,state9):
-        return self.actor(obs),self.critic(obs,state9)
+        self.actor = MAPPOActor()
+        self.critic = CentralCritic()
+        self.vnorm = ValueNorm()
 
-def save_policy(model,path):
+    def forward(self, obs, state9):
+        return self.actor(obs), self.critic(obs, state9)
+
+def save_policy(model, path):
     model.actor.cpu().eval()
-    torch.jit.save(torch.jit.trace(model.actor,torch.zeros(2,13,13,7)),path)
+    with torch.no_grad():
+        traced = torch.jit.trace(model.actor, torch.zeros(2, 13, 13, 7))
+    torch.jit.save(traced, path)
     model.to(DEVICE)
     return path
```

## Cell 13 (`code`) — `+373 / -114`

```diff
--- old/cell_13
+++ new/cell_13
@@ -1,118 +1,377 @@
-MAPPO_CFG=dict(
-    max_cycles=500,rollout_len=128,gamma=.99,gae_lambda=.95,
-    lr=3e-4,epochs=4,minibatch=2048,clip=.2,
-    entropy_coef=.01,vf_coef=.5,max_grad_norm=.5,
-    reward_args=dict(step_reward=0.,dead_penalty=-1.,attack_penalty=-0.02),
-    approach_coef=.05, print_every=10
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
+MAPPO_CFG = dict(
+    num_envs=4, max_cycles=500, rollout_len=64, gamma=0.99, gae_lambda=0.95,
+    lr=3e-4, lr_end_frac=0.15, epochs=4, minibatch=2048, clip=0.2, vf_clip=0.2,
+    entropy_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
+    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
+    approach_coef=0.05, print_every=10,
 )
 
-# CHANGE THIS CELL when replacing MAPPO with another policy-based algorithm.
-def train_one_setting(setting,seed,budget_seconds,cfg=MAPPO_CFG):
+def _downsample_state_batch_torch(state_u8):
+    # (..., 45, 45, 7) uint8 -> (..., 9, 9, 7) float32 on DEVICE
+    s = torch.as_tensor(state_u8, dtype=torch.float32, device=DEVICE) * 0.01
+    lead = s.shape[:-3]
+    return s.reshape(*lead, 9, 5, 9, 5, 7).mean(dim=(-4, -2))
+
+def train_one_setting(setting, seed, budget_seconds, cfg=MAPPO_CFG):
     seed_everything(seed)
-    env=bz.parallel_env(setting,max_cycles=cfg['max_cycles'],seed=seed,**cfg['reward_args'])
-    R,B=team_names(env,'red'),team_names(env,'blue')
-    N,T=len(R),cfg['rollout_len']; assert N==81
-    model=MAPPO().to(DEVICE)
-    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['lr'],eps=1e-5)
-    sampler=make_opponent_sampler(seed);opponent=sampler()
-    obs,_=env.reset(seed=seed)
-    live=set(env.agents)
-    x,m=stack_obs(obs,R,live)
-    g=downsample_state(env.state())
-    buf_o=torch.zeros((T,N,13,13,7),device=DEVICE)
-    buf_s=torch.zeros((T,9,9,7),device=DEVICE)
-    buf_a=torch.zeros((T,N),device=DEVICE,dtype=torch.long)
-    buf_lp,buf_v,buf_r,buf_d,buf_m=(torch.zeros((T,N),device=DEVICE) for _ in range(5))
-    history=[];episodes=[];env_steps=iteration=0
-    ep_return=np.zeros(N,np.float32)
-    start=time.monotonic();deadline=start+budget_seconds
-    while time.monotonic()+2.0<deadline:
-        iteration+=1
-        for t in range(T):
-            xt=torch.as_tensor(x,dtype=torch.float32,device=DEVICE)
-            gt=torch.as_tensor(g,dtype=torch.float32,device=DEVICE)
+    K, T, N = cfg['num_envs'], cfg['rollout_len'], 81
+    vec = FastVecEnv(setting, K, cfg['max_cycles'], seed, cfg['reward_args'], need_blue_state=False)
+    model = MAPPO().to(DEVICE)
+    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], eps=1e-5)
+    blue_opps = [RandomPolicy(seed=seed + 901 + k) for k in range(K)]
+
+    buf_o = torch.zeros((T, K, N, 13, 13, 7), device=DEVICE, dtype=torch.uint8)
+    buf_s = torch.zeros((T, K, 9, 9, 7), device=DEVICE, dtype=torch.float32)
+    buf_a = torch.zeros((T, K, N), device=DEVICE, dtype=torch.long)
+    buf_lp, buf_v, buf_r, buf_d, buf_m = (torch.zeros((T, K, N), device=DEVICE) for _ in range(5))
+
+    history, episodes = [], []
+    env_steps = iteration = 0
+    ep_return = np.zeros((K, N), dtype=np.float32)
+    start = time.monotonic()
+    deadline = start + budget_seconds
+    iter_ema = 1.0
+
+    try:
+        xr, mr, xb, mb, sr, _ = vec.reset()
+        while True:
+            now = time.monotonic()
+            if now + max(2.0, 1.3 * iter_ema) >= deadline:
+                break
+            t_it0 = now
+            iteration += 1
+            rho = min(1.0, max(0.0, (now - start) / max(1e-6, budget_seconds)))
+            cur_lr = cfg['lr'] * (1.0 - (1.0 - cfg['lr_end_frac']) * rho)
+            for pg in optimizer.param_groups:
+                pg['lr'] = cur_lr
+
+            model.eval()
+            for t in range(T):
+                xt = torch.as_tensor(xr, dtype=torch.float32, device=DEVICE) * 0.01
+                gt = _downsample_state_batch_torch(sr)
+                with torch.no_grad():
+                    logits = model.actor(xt.reshape(K * N, 13, 13, 7)).reshape(K, N, -1)
+                    gt_exp = gt.unsqueeze(1).expand(K, N, 9, 9, 7).reshape(K * N, 9, 9, 7)
+                    v_norm = model.critic(xt.reshape(K * N, 13, 13, 7), gt_exp).reshape(K, N)
+                    values = model.vnorm.denormalize(v_norm)
+                    dist = torch.distributions.Categorical(logits=logits)
+                    action = dist.sample()
+                    logp = dist.log_prob(action)
+
+                buf_o[t] = torch.as_tensor(xr, device=DEVICE, dtype=torch.uint8)
+                buf_s[t] = gt
+                buf_a[t] = action
+                buf_lp[t] = logp
+                buf_v[t] = values
+                buf_m[t] = torch.as_tensor(mr, device=DEVICE)
+
+                ab = np.stack([blue_opps[k].act(xb[k].astype(np.float32) * 0.01) for k in range(K)], axis=0)
+                (nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr, _,
+                 rew_r, _, term_r, _, trunc_r, _, finished, true_term_ep, infos) = vec.step(
+                    action.cpu().numpy(), ab
+                )
+                env_steps += K
+
+                r_step = rew_r.copy()
+                ep_return += rew_r * mr
+                if cfg['approach_coef']:
+                    for k in range(K):
+                        r_step[k] += cfg['approach_coef'] * (cfg['gamma'] * infos[k]['phi_nxt_r'] - infos[k]['phi_cur_r'])
+
+                d_step = np.logical_or(term_r, trunc_r).astype(np.float32)
+                for k in range(K):
+                    if finished[k]:
+                        if not true_term_ep[k] and 'trunc_obs_r_u8' in infos[k]:
+                            tr_mask = (trunc_r[k] & (~term_r[k])).astype(np.float32)
+                            if tr_mask.sum() > 0:
+                                tr_x = torch.as_tensor(infos[k]['trunc_obs_r_u8'], dtype=torch.float32, device=DEVICE) * 0.01
+                                tr_g = _downsample_state_batch_torch(infos[k]['trunc_state_r_u8']).unsqueeze(0).expand(N, -1, -1, -1)
+                                with torch.no_grad():
+                                    tr_v = model.vnorm.denormalize(model.critic(tr_x, tr_g)).cpu().numpy()
+                                r_step[k] += cfg['gamma'] * tr_v * tr_mask
+                        d_step[k] = np.maximum(d_step[k], mr[k])
+                        st = dict(infos[k]['stats'])
+                        st['return'] = float(ep_return[k].mean())
+                        episodes.append(st)
+                        ep_return[k, :] = 0.0
+
+                buf_r[t] = torch.as_tensor(r_step * mr, device=DEVICE)
+                buf_d[t] = torch.as_tensor(d_step * mr, device=DEVICE)
+                xr, mr, xb, mb, sr = nxt_xr, nxt_mr, nxt_xb, nxt_mb, nxt_sr
+
             with torch.no_grad():
-                logits,values=model(xt,gt)
-                dist=torch.distributions.Categorical(logits=logits)
-                action=dist.sample()
-                logp=dist.log_prob(action)
-            buf_o[t]=xt;buf_s[t]=gt;buf_a[t]=action;buf_lp[t]=logp
-            buf_v[t]=values;buf_m[t]=torch.as_tensor(m,device=DEVICE)
-            xb,mb=stack_obs(obs,B,live)
-            opponent_actions=opponent.act(xb)
-            actions={n:int(a) for n,a,on in zip(R,action.cpu().numpy(),m) if on}
-            actions.update({n:int(a) for n,a,on in zip(B,opponent_actions,mb) if on})
-            nxt,rewards,terms,truncs,_=env.step(actions)
-            env_steps+=1
-            raw_r=np.array([rewards.get(n,0.) for n in R],np.float32)
-            ep_return+=raw_r*m
-            r=raw_r.copy()
-            d=np.array([float(terms.get(n,False) or truncs.get(n,False)) for n in R],np.float32)
-            if cfg['approach_coef']:
-                phi=x[...,3].sum((1,2))
-                phi_next=np.array([nxt[n][...,3].sum() if n in nxt and not terms.get(n,False) else 0.
-                                   for n in R],np.float32)
-                r+=cfg['approach_coef']*(cfg['gamma']*phi_next-phi)
-            finished=not env.agents
-            # Important: no GAE propagation across env.reset() within a rollout.
-            if finished:d=np.maximum(d,m)
-            buf_r[t]=torch.as_tensor(r*m,device=DEVICE)
-            buf_d[t]=torch.as_tensor(d*m,device=DEVICE)
-            if finished:
-                st=env.get_stats();st['return']=float(ep_return.mean());episodes.append(st)
-                ep_return[:]=0
-                nxt,_=env.reset();opponent=sampler()
-            obs=nxt;live=set(env.agents);x,m=stack_obs(obs,R,live)
-            g=downsample_state(env.state())
-        with torch.no_grad():
-            next_v=model.critic(torch.as_tensor(x,device=DEVICE),
-                                torch.as_tensor(g,device=DEVICE))*torch.as_tensor(m,device=DEVICE)
-            adv=torch.zeros((T,N),device=DEVICE)
-            gae=torch.zeros(N,device=DEVICE)
-            for t in reversed(range(T)):
-                follow=next_v if t==T-1 else buf_v[t+1]
-                nonterminal=1.0-buf_d[t]
-                delta=buf_r[t]+cfg['gamma']*follow*nonterminal-buf_v[t]
-                gae=(delta+cfg['gamma']*cfg['gae_lambda']*nonterminal*gae)*buf_m[t]
-                adv[t]=gae
-            targets=adv+buf_v
-        valid=buf_m.flatten()>0
-        nvalid=int(valid.sum().item())
-        if not nvalid:continue
-        oall=buf_o.flatten(0,1)[valid]
-        sall=buf_s.repeat_interleave(N,dim=0)[valid]
-        aall=buf_a.flatten()[valid]
-        logpall=buf_lp.flatten()[valid]
-        advantages=adv.flatten()[valid]
-        targetall=targets.flatten()[valid]
-        advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-8)
-        model.train()
-        for _ in range(cfg['epochs']):
-            idxs=torch.randperm(nvalid,device=DEVICE)
-            for j in range(0,nvalid,cfg['minibatch']):
-                k=idxs[j:j+cfg['minibatch']]
-                new_logits,new_values=model(oall[k],sall[k])
-                distribution=torch.distributions.Categorical(logits=new_logits)
-                ratio=(distribution.log_prob(aall[k])-logpall[k]).exp()
-                pgloss=-torch.minimum(ratio*advantages[k],
-                    ratio.clamp(1-cfg['clip'],1+cfg['clip'])*advantages[k]).mean()
-                vloss=F.mse_loss(new_values,targetall[k])
-                entropy=distribution.entropy().mean()
-                loss=pgloss+cfg['vf_coef']*vloss-cfg['entropy_coef']*entropy
-                optimizer.zero_grad();loss.backward()
-                nn.utils.clip_grad_norm_(model.parameters(),cfg['max_grad_norm'])
-                optimizer.step()
-        recent=episodes[-10:]
-        entry=dict(env_steps=env_steps,minutes=(time.monotonic()-start)/60,
-                   episodes=len(episodes),loss=float(loss.item()),actor_loss=float(pgloss.item()),
-                   critic_loss=float(vloss.item()),entropy=float(entropy.item()),
-                   win=float(np.mean([e['winner']=='red' for e in recent])) if recent else float('nan'),
-                   death_pct=float(np.mean([100*e['red_deaths']/e['n_red'] for e in recent])) if recent else float('nan'))
-        history.append(entry)
-        if iteration%cfg['print_every']==0:
-            print(f'[MAPPO {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
-                  f'win10={entry["win"]:.2f} death10={entry["death_pct"]:.1f}% '
-                  f'critic_loss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f}')
-    env.close()
-    print('MAPPO',setting,'elapsed',round(time.monotonic()-start,1),'sec / steps',env_steps)
-    return model,history,episodes
+                xt_last = (torch.as_tensor(xr, dtype=torch.float32, device=DEVICE) * 0.01).reshape(K * N, 13, 13, 7)
+                gt_last = _downsample_state_batch_torch(sr).unsqueeze(1).expand(K, N, 9, 9, 7).reshape(K * N, 9, 9, 7)
+                next_v = model.vnorm.denormalize(model.critic(xt_last, gt_last)).reshape(K, N)
+                next_v = next_v * torch.as_tensor(mr, device=DEVICE)
+                adv = torch.zeros((T, K, N), device=DEVICE)
+                gae = torch.zeros((K, N), device=DEVICE)
+                for t in reversed(range(T)):
+                    follow = next_v if t == T - 1 else buf_v[t + 1]
+                    nonterminal = 1.0 - buf_d[t]
+                    delta = buf_r[t] + cfg['gamma'] * follow * nonterminal - buf_v[t]
+                    gae = (delta + cfg['gamma'] * cfg['gae_lambda'] * nonterminal * gae) * buf_m[t]
+                    adv[t] = gae
+                targets = adv + buf_v
+
+            valid = buf_m.reshape(-1) > 0
+            nvalid = int(valid.sum().item())
+            if not nvalid:
+                continue
+
+            oall = buf_o.reshape(T * K * N, 13, 13, 7)[valid]
+            sall = buf_s.unsqueeze(2).expand(T, K, N, 9, 9, 7).reshape(T * K * N, 9, 9, 7)[valid]
+            aall = buf_a.reshape(-1)[valid]
+            logpall = buf_lp.reshape(-1)[valid]
+            advantages = adv.reshape(-1)[valid]
+            targets_valid = targets.reshape(-1)[valid]
+            old_v_valid = buf_v.reshape(-1)[valid]
+
+            model.vnorm.update(targets_valid)
+            target_norm_all = model.vnorm.normalize(targets_valid)
+            old_v_norm_all = model.vnorm.normalize(old_v_valid)
+            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
+
+            model.train()
+            for _ in range(cfg['epochs']):
+                idxs = torch.randperm(nvalid, device=DEVICE)
+                for j in range(0, nvalid, cfg['minibatch']):
+                    k_idx = idxs[j:j + cfg['minibatch']]
+                    obs_mb = oall[k_idx].float() * 0.01
+                    new_logits, new_vnorm = model(obs_mb, sall[k_idx])
+                    dist = torch.distributions.Categorical(logits=new_logits)
+                    ratio = (dist.log_prob(aall[k_idx]) - logpall[k_idx]).exp()
+                    pgloss = -torch.minimum(
+                        ratio * advantages[k_idx],
+                        ratio.clamp(1.0 - cfg['clip'], 1.0 + cfg['clip']) * advantages[k_idx],
+                    ).mean()
+                    v_clipped = old_v_norm_all[k_idx] + (new_vnorm - old_v_norm_all[k_idx]).clamp(-cfg['vf_clip'], cfg['vf_clip'])
+                    vloss = 0.5 * torch.maximum(
+                        (new_vnorm - target_norm_all[k_idx]).pow(2),
+                        (v_clipped - target_norm_all[k_idx]).pow(2),
+                    ).mean()
+                    entropy = dist.entropy().mean()
+                    loss = pgloss + cfg['vf_coef'] * vloss - cfg['entropy_coef'] * entropy
+                    optimizer.zero_grad()
+                    loss.backward()
+                    nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
+                    optimizer.step()
+
+            iter_dt = time.monotonic() - t_it0
+            iter_ema = 0.8 * iter_ema + 0.2 * iter_dt if iteration > 1 else iter_dt
+            recent = episodes[-20:]
+            entry = dict(
+                iter=iteration, env_steps=env_steps, minutes=(time.monotonic() - start) / 60.0,
+                episodes=len(episodes), loss=float(loss.item()), actor_loss=float(pgloss.item()),
+                critic_loss=float(vloss.item()), entropy=float(entropy.item()),
+                win=float(np.mean([e['winner'] == 'red' for e in recent])) if recent else float('nan'),
+                kill_pct=float(np.mean([100.0 * e['red_kills'] / e['n_blue'] for e in recent])) if recent else float('nan'),
+                death_pct=float(np.mean([100.0 * e['red_deaths'] / e['n_red'] for e in recent])) if recent else float('nan'),
+                mean_len=float(np.mean([e['frames'] for e in recent])) if recent else float('nan'),
+            )
+            history.append(entry)
+            if iteration % cfg['print_every'] == 0:
+                print(f'[MAPPO-v1 {setting}] it={iteration} steps={env_steps} eps={len(episodes)} '
+                      f'win20={entry["win"]:.2f} kill20={entry["kill_pct"]:.1f}% death20={entry["death_pct"]:.1f}% '
+                      f'vloss={entry["critic_loss"]:.4f} ent={entry["entropy"]:.3f} sps={K*T/max(1e-3,iter_dt):.0f}')
+    finally:
+        vec.close()
+
+    elapsed = time.monotonic() - start
+    print('MAPPO-v1', setting, 'elapsed', round(elapsed, 1), 'sec / steps', env_steps,
+          f'({env_steps / max(1e-3, elapsed):.0f} steps/s)')
+    return model, history, episodes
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
