---
name: marl-single-delta-iteration
description: >-
  Enforces the 5-step single-delta MARL iteration workflow ("1 Ver = 1 Root Cause = 1 Lever")
  for the Battle-Zones project. Activate whenever analyzing a completed version (v_k),
  diagnosing Subtask A/B gaps, proposing the next version (v_{k+1}), writing a lesson-learned
  .md report for the professor, modifying A_policy_based or A_value_based Kaggle notebooks,
  generating clean notebook diffs, or updating the README.md experiment board.
---

# MARL Single-Delta Iteration Skill

Follow this runbook strictly on every version cycle (`v_k -> v_{k+1}`). Full team rules and context live in [WORKFLOW.md](../../../WORKFLOW.md) and the live experiment board is [README.md](../../../README.md).

## Core Mandate

**1 Version = 1 Root Cause ($P^*$) = 1 Single Lever.**
Never bundle two or more independent axes (Reward, Opponent/Schedule, Architecture, Config/Optimizer) into the same version.

## Step-by-Step Procedure

### 1. Read Existing Evidence Only (Zero Metric Bloat)
- Inspect ONLY existing artifacts in `runs/<branch>_v{k}/`: `run.log`, `results_A.json`, `*_history.jsonl`, `*_training_curves.png` (and local replay GIFs if behavior inspection is needed).
- Do **not** add new evaluation metrics or custom logging hooks unless existing metrics genuinely cannot distinguish competing explanations.

### 2. Diagnose One Root Cause ($P^*$) via BFS-to-DFS
1. **Synthesize symptoms (brief BFS):** Summarize strengths/gaps across both **Subtask A** (`easy_to_easy`, `hard_to_hard`, `easy_to_hard` vs `random` and `base_policy`) and **Subtask B** (win-rate + alive-count margin $\Delta N$).
2. **Drill down one causal chain (human-intuitive DFS):** Connect the symptoms cleanly down a single vertical line:
   `Observed metric -> Agent behavior on the grid -> Underlying math/RL root cause (P*)`
3. **Verification experiment gate (default: SKIP):**
   - If the DFS chain cleanly explains `v_k` results -> go straight to Step 3.
   - Run a small verification probe (using existing `.pt` checkpoints, without full retraining) ONLY when 2+ plausible theories match the exact same metrics.

### 3. Design One Minimal Lever for `v_{k+1}`
Pick **one** intervention axis targeting $P^*$: `(A) Reward` OR `(B) Opponent/Schedule` OR `(C) Architecture` OR `(D) Config/Optimizer`.
Verify all 4 gates before editing code:
1. **Minimal diff:** Smallest clean edit; keep the standard **22-cell** notebook structure intact; zero heuristic patchwork.
2. **Clear theoretical basis:** Explainable in 3-5 clear sentences for the professor's report and oral defense.
3. **Subtask A & B alignment + hard rules:** Never use `base_policy_hard.pt` or external `.pt` weights during training or checkpoint selection; preserve the <= 56-minute total budget (`EASY + HARD`); keep the TorchScript `load_policy()` inference contract `(N, 13, 13, 7) -> (N, 21)` using local obs only.
4. **Falsifiable prediction:** State upfront which metric `X` must move in direction `Y` to mark `KEEP`, otherwise mark `REVERT`.

### 4. Produce Exactly Three Synchronized Files
1. **Lesson-learned report:** Copy [TEMPLATE.md](../../../reports/TEMPLATE.md) -> `reports/<branch>_v{k}_to_v{k+1}.md` (fill sections 1-6 before Kaggle runs).
2. **Kaggle notebook:** `notebooks/<branch>/A_<branch>_based_v{k+1}.ipynb` derived directly from `v_k` (and remind the user to title it `a-<branch>-based-v{k+1}` on Kaggle).
3. **Clean code diff:** Run:
   ```bash
   python scripts/make_nb_diff.py notebooks/<branch>/A_<branch>_based_v{k}.ipynb notebooks/<branch>/A_<branch>_based_v{k+1}.ipynb diffs/<branch>_v{k}_to_v{k+1}.diff.md --title "<Branch>: v{k} -> v{k+1}"
   ```

### 5. Close the Loop After Kaggle Finishes
1. Extract only lightweight artifacts (`run.log`, `results_A.json`, `*_history.jsonl`, `*_training_curves.png`) into `runs/<branch>_v{k+1}/`. Never commit `.pt`, `.zip`, `.tar.gz`, or `.gif` files to Git.
2. Fill section 7 of `reports/<branch>_v{k}_to_v{k+1}.md` with observed results, verdict (`KEEP` or `REVERT`), and lesson learned.
3. Update [README.md](../../../README.md) (status table + "Trạng thái hiện tại & Hướng sửa tiếp theo").

## Mandatory Verification Before Handoff
- Verify valid Python syntax across all code cells of the modified `.ipynb` notebook (`ast.parse`).
- Confirm the notebook preserves the 22-cell structure and TorchScript `load_policy()` contract.
- Confirm `diffs/<branch>_v{k}_to_v{k+1}.diff.md` was freshly generated and accurately reflects only the single intended lever.
- Confirm `git status` shows no tracked binaries (`.pt`, `.zip`, `.gif`, `.tar.gz`).
