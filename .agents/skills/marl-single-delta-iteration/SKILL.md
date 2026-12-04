---
name: marl-single-delta-iteration
description: >-
  Enforces the 2-phase, 5-step single-delta MARL iteration workflow ("1 Ver = 1 Root Cause = 1 Lever")
  for the Battle-Zones project. Activate whenever analyzing a completed version (v_k),
  diagnosing Subtask A/B gaps, proposing the next version (v_{k+1}), writing a lesson-learned
  .md report for the professor, modifying A_policy_based or A_value_based Kaggle notebooks,
  generating clean notebook diffs, or updating the README.md experiment board.
---

# MARL Single-Delta Iteration Skill

Follow this runbook strictly in **two sequential phases** on every version cycle (`v_k -> v_{k+1}`). Full team rules live in [WORKFLOW.md](../../../WORKFLOW.md) and the live experiment board is [README.md](../../../README.md).

## Core Mandate

1. **1 Version = 1 Root Cause ($P^*$) = 1 Single Lever.** Never bundle two or more independent axes (Reward, Opponent/Schedule, Architecture, Config/Optimizer) into the same version.
2. **Strict Chronological Order (Phase 1 -> Phase 2):** Always finish **Phase 1** (diagnose `v_k`'s failure -> write Section A of the report -> edit `v_{k+1}` notebook -> generate diff) **before** running `v_{k+1}` on Kaggle. Only fill **Phase 2** (compare `v_{k+1}` vs `v_k` -> `KEEP`/`REVERT` -> expose next bottleneck) **after** Kaggle results arrive.
3. **Separated Report Folders:** Store Policy-Based reports in `reports/policy/` and Value-Based reports in `reports/value/` (e.g., `reports/policy/v2_to_v3.md`, `reports/value/v2_to_v3.md`).

## Phase 1 — Before Running `v_{k+1}` on Kaggle

### Step 1: Read Existing Evidence Only (Zero Metric Bloat)
- Inspect ONLY existing artifacts in `runs/<branch>_v{k}/`: `run.log`, `results_A.json`, `*_history.jsonl`, `*_training_curves.png` (and local replay GIFs if behavior inspection is needed).
- Do **not** add new evaluation metrics or custom logging hooks unless existing metrics genuinely cannot distinguish competing explanations.

### Step 2: Diagnose `v_k`'s Root Cause ($P^*$) via BFS-to-DFS
1. **Synthesize symptoms (brief BFS):** Summarize strengths/gaps across both **Subtask A** (`easy_to_easy`, `hard_to_hard`, `easy_to_hard` vs `random` and `base_policy`) and **Subtask B** (win-rate + alive-count margin $\Delta N$).
2. **Drill down one causal chain (human-intuitive DFS):** Connect the symptoms cleanly down a single vertical line:
   `Observed metric of v_k -> Agent behavior on the grid -> Underlying math/RL root cause (P*) -> Exclusion check`
3. **Verification experiment gate (default: SKIP):**
   - If the DFS chain cleanly explains `v_k` results -> go straight to Step 3.
   - Run a small verification probe (using existing `.pt` checkpoints, without full retraining) ONLY when 2+ plausible theories match the exact same metrics.

### Step 3: Design One Minimal Lever for `v_{k+1}`
Pick **one** intervention axis targeting $P^*$: `(A) Reward` OR `(B) Opponent/Schedule` OR `(C) Architecture` OR `(D) Config/Optimizer`.
Verify all 4 gates before editing code:
1. **Minimal diff:** Smallest clean edit; keep the standard **22-cell** notebook structure intact; zero heuristic patchwork.
2. **Clear theoretical basis:** Explainable in 3-5 clear sentences for the professor's report and oral defense.
3. **Subtask A & B alignment + hard rules:** Never use `base_policy_hard.pt` or external `.pt` weights during training or checkpoint selection; preserve the <= 56-minute total budget (`EASY + HARD`); keep the TorchScript `load_policy()` inference contract `(N, 13, 13, 7) -> (N, 21)` using local obs only.
4. **Falsifiable prediction:** State upfront which metric `X` must move in direction `Y` to mark `KEEP`, otherwise mark `REVERT`.

### Step 3.5: Mandatory Pre-Train Theoretical Self-Audit
Before touching any `.ipynb` file or launching Kaggle, load and execute [pre-train-theoretical-audit](../pre-train-theoretical-audit/SKILL.md) across all 5 Kill-Gates (C++ engine physics & action dominance, individual Nash reward-farming check, `90:7:3` gradient flow & gauge redundancy, `win20` Binomial variance / `tau=1.0` eval alignment, and baseline non-regression). Any candidate failing a gate MUST be **KILLED on paper** and documented in Part A's Step 3.5 audit table so zero GPU hours are wasted testing theoretically flawed changes.

### Step 4: Write Part A Report, Edit Notebook, and Export Clean Diff
1. **Report Part A:** Copy [TEMPLATE.md](../../../reports/TEMPLATE.md) -> `reports/<branch>/v{k}_to_v{k+1}.md` and complete **PHẦN A** completely before running Kaggle.
2. **Kaggle notebook:** `notebooks/<branch>/A_<branch>_based_v{k+1}.ipynb` derived directly from `v_k` (and remind the user to title it `a-<branch>-based-v{k+1}` on Kaggle).
3. **Clean code diff:** Run:
   ```bash
   python scripts/make_nb_diff.py notebooks/<branch>/A_<branch>_based_v{k}.ipynb notebooks/<branch>/A_<branch>_based_v{k+1}.ipynb diffs/<branch>_v{k}_to_v{k+1}.diff.md --title "<Branch>: v{k} -> v{k+1}"
   ```

## Phase 2 — After Kaggle Finishes `v_{k+1}`

### Step 5: Compare vs `v_k`, Decide `KEEP/REVERT`, and Expose Next Bottleneck
1. Extract only lightweight artifacts (`run.log`, `results_A.json`, `*_history.jsonl`, `*_training_curves.png`) into `runs/<branch>_v{k+1}/`. Never commit `.pt`, `.zip`, `.tar.gz`, or `.gif` files to Git.
2. Fill **PHẦN B** of `reports/<branch>/v{k}_to_v{k+1}.md`: direct comparison `v_{k+1}` vs `v_k`, check against Part A prediction, verdict (`KEEP` or `REVERT`), newly exposed bottleneck ($P_{\text{next}}^*$), and professor/IEEE takeaways.
3. Update [README.md](../../../README.md) (table + current status section) and push.

## Mandatory Verification Before Handoff
- Verify valid Python syntax across all code cells of any modified `.ipynb` notebook (`ast.parse`).
- Confirm the notebook preserves the 22-cell structure and TorchScript `load_policy()` contract.
- Confirm `diffs/<branch>_v{k}_to_v{k+1}.diff.md` was freshly generated and accurately reflects only the single intended lever.
- Confirm relative links inside `reports/<branch>/...md` (using `../../`) and `README.md` all resolve cleanly, and `git status` shows no tracked binaries (`.pt`, `.zip`, `.gif`, `.tar.gz`).
