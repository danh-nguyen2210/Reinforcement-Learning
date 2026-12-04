---
name: pre-train-theoretical-audit
description: Audits every proposed Battle-Zones MARL change on paper (C++ engine physics, Nash incentives, gradient-traffic dominance, self-play/eval variance, and baseline non-regression) BEFORE editing notebooks or spending Kaggle GPU hours, killing flawed hypotheses without running wasteful training experiments. Activate automatically in Step 3.5 of marl-single-delta-iteration or whenever evaluating a candidate v_{k+1} change.
---

# Pre-Train Theoretical Audit (`Kill-Gate` Before GPU)

> **Core rule:** *"If a flaw can be proven by C++ engine semantics, game-theoretic payoff math, gradient-ratio arithmetic, or binomial variance bounds, it MUST be killed on paper immediately. Never say 'let's train v_{k+1} just to see'."*

Activate this skill during **Step 3.5** of [marl-single-delta-iteration](../marl-single-delta-iteration/SKILL.md) and [WORKFLOW.md](../../../WORKFLOW.md), after drafting candidate levers for `v_{k+1}` and **before** writing `notebooks/<branch>/A_<branch>_based_v{k+1}.ipynb` or launching Kaggle.

---

## The 5 Mandatory Pre-Train Theoretical Kill-Gates

Every candidate change must pass **all 5 gates**. Failure on **any** single gate triggers an immediate `KILL` on paper.

### Gate 1 — C++ Engine Physics, Action Execution Order & Trace Determinism
Verify against the exact engine source (`GridWorld.cc`, `GridWorld.h`, `Map.cc`, `env.py`) and TorchScript contract `(N, 13, 13, 7) -> (N, 21)`:
1. **Strict action dominance:** Check `OP_ATTACK` vs `OP_MOVE` execution order (`GridWorld.cc:482-513` attacks execute before starve/move; `Map.cc:319` `is_blank_area` blocks stepping onto enemy cells; `GridWorld.h:200-211` `be_attack` checks `if (hp < 0.0)` strictly, so `0.20 HP` receiving `-0.2` hits `0.0` and still needs a second hit to cross `< 0.0`).
   - *Kill criterion:* Allowing or wasting probability mass on an illegal or strictly dominated action (e.g., moving while an adjacent attack target is legal, or moving onto an occupied cell) when a clean deterministic mask eliminates it (`wasted_adj -> 0.00%`).
2. **Representation invariance & TorchScript dynamic tracing:** Verify `torch.jit.trace(..., torch.zeros(2, 13, 13, 7))` across arbitrary agent counts `N ∈ {1, 17, 81}` (agents die mid-episode so `N` varies dynamically at runtime).
   - *Kill criterion:* Hardcoded batch size, Python control flow depending on tensor data not traced properly, or `eval()`/`load_policy()` dependency on global map state instead of purely `(N, 13, 13, 7)`.

### Gate 2 — Individual Nash Equilibrium & Reward-Farming Audit
Compute the discounted/undiscounted expected payoff per agent — NOT just team zero-sum intuition — under actual engine reward constants (`attack_penalty`, `attack_opponent_reward`, `kill_reward = +5.0` at `Map.cc:284`, `dead_penalty = -1.0`, `step_recover`):
- Check whether the proposed reward or penalty creates a profitable suicidal/farming micro-policy (e.g., diving `1v5` if `k * attack_opponent_reward + dead_penalty > 0`, or spamming invalid attacks, or hoarding kills / fleeing early).
- *Kill criterion:* Raising any non-terminal shaping bonus (like `attack_opponent_reward`) enough that suicidal trading yields positive individual expected return, or distorting episode credit relative to actual win/kill objectives.

### Gate 3 — Regime-Weighted Gradient Flow & Structural Degeneracy
Partition the rollout buffer by decision regime and compute the exact sample/gradient share hitting each parameter block:
- In Battle-Zones, typical traffic splits across `(no adjacent enemy movement ~90%) : (1 adjacent enemy ~7%) : (2+ adjacent enemies melee ~3%)`.
- **Shared trunk pollution check:** If a shared convolution layer receives `~90%` movement gradients and only `~3%` multi-target focus-fire gradients (`30:1` dominance), movement updates overwrite tactical damage-comparison features unless decoupled or shielded.
- **Redundant parameter / gauge degeneracy check:** Verify softmax invariance! Adding a baseline scalar (e.g., `atk_base`) or shared offset to mutually exclusive logits on a disjoint simplex cancels identically under `softmax(logits + c) == softmax(logits)` when hierarchical masking prevents move-vs-attack co-existence.
- **CPU/GPU compute cost check:** Do not assume an architectural change is faster without timing a quick local synthetic benchmark (especially tiny layers inside dense batches where launch/indexing overhead dominates).
- *Kill criterion:* `>10:1` conflicting gradient domination on a small shared layer, identically cancelling parameters, or slower forward+backward throughput with no proven expressivity gain over an already-verified module.

### Gate 4 — Optimization Variance & Train-Eval Alignment (`tau = 1.0` & Self-Play Noise)
Check statistical signal-to-noise BEFORE choosing schedules or checkpoint selection rules:
1. **Eval sampling alignment (`tau = 1.0`):** Official Subtask A/B evaluation samples via `Categorical(logits=logits).sample()` (temperature `1.0`), NOT `argmax`.
   - *Kill criterion:* Leaving high entropy regularization (`entropy_coef >= 0.01`) through late training, which caps logit sharpness and leaks random suboptimal samples at `tau = 1.0`; or conversely collapsing entropy too early (`< 0.0005` at start) causing premature policy lock-in.
2. **Checkpoint selection variance bound:** Compute the exact Binomial 95% CI `±1.96 * sqrt(p(1-p)/n)` for any rolling checkpoint metric!
   - *Classic trap:* Selecting `best_actor` via `max(win20)` in `50%` symmetric Self-Play (`p = 0.5, n = 20`) has 95% CI `±22%` (`[33%, 77%]`). Taking the maximum over dozens of noisy rollouts systematically picks an early random spike on lucky seeds and discards the late `lr`/entropy cooling checkpoint.
   - *Kill criterion:* Any checkpoint-selection rule whose noise band exceeds the true signal gain, or any unscheduled learning rate / entropy that conflicts with final cooling convergence.

### Gate 5 — Baseline Non-Regression Proof (Preserve What Already Works)
Compare against the strongest clean prior baseline (`v_k` or clean ancestor):
- Identify every proven strength of existing modules (e.g., `v4` strong movement/positioning trunk + `v5` dedicated `5x5` `atk_scorer` with `200/200 (100.0%)` low-HP focus accuracy).
- Verify that fixing bottleneck $P^*$ does not silently break an already-solved sub-capability or stack an unisolated extra variable (respecting the `<= 56 min` `EASY + HARD` runtime budget and clean diff against the clean baseline).
- *Kill criterion:* Replacing a verified `100%` module with an unproven/slower variant, OR keeping known regressions instead of cutting cleanly from the sound ancestor.

---

## Required Audit Table Format (Paste into Report Part A)

Every `reports/<branch>/v{k}_to_v{k+1}.md` (see [TEMPLATE.md](../../../reports/TEMPLATE.md)) **PHẦN A — Section 4** must include this audit table **before** editing code:

```markdown
### Tự rà soát & Các phương án đã bác bỏ ngay trên lý thuyết (Bước 3.5)

| Ý tưởng nháp | Kill-Gate vi phạm | Bằng chứng lý thuyết / tính toán (`[G]`/`[M]`) | Quyết định |
| :--- | :--- | :--- | :--- |
| *(Idea A)* | Gate X (...) | *(Exact equation, C++ line, CI, or micro-benchmark)* | **KILLED** |
| *(Final lever)* | Passes Gates 1–5 | *(Proof of invariance, Nash safety, gradient isolation, variance)* | **KEPT** |
```
