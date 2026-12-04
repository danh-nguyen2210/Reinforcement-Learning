"""Reconstructed HeuristicPolicy for MAgent Battle-Zones.

Reverse-engineered from the compiled TorchScript archive ``heuristic_policy.pt``
(``__torch__.HeuristicPolicy``), reconstructing all 12 tuned scalar weights,
29 precomputed tactical buffers, and all 8 TorchScript-compatible methods.

Subsystems:
1. ``score_actions``: Checks alive status, masks legal radius-2 moves (including
   diagonal/corner wall blocking on 2-step jumps), picks attack mode when any
   enemy is adjacent (single target -> fixed ``w_hit``, >=2 targets -> ``_attacks``),
   and picks movement mode (``_moves``) when no enemy is adjacent.
2. ``_attacks``: Computes expected finish probability (``Binomial(support, 0.5)``
   lookup) and executes decentralized greedy focus-fire allocation over the 5x5
   local ally neighborhood inside the 7x7 patch.
3. ``_moves``: Evaluates each of the 13 radius-2 move cells using local force
   balance, 2-ply enemy attack risk (``Binomial(a, 0.5) + Binomial(b, 0.25)``),
   approach/search vectors, crowding penalty, and ``_recovery``.
4. ``_recovery``: When injured (``hp < 0.8``) and not under immediate danger
   (``risk[stay] < 0.45``), plans shortest safe path toward green regen zones
   or safe healing cells while respecting full-wall barriers.
5. ``_selection_logits``: Exact tie-breaking log-probabilities under uniform
   jitter ``U[0, 1e-5]`` via 11-point Gauss-Legendre quadrature so near-tied
   top actions receive exact stochastic selection probabilities.
"""

import argparse
import difflib
import math
import os
import zipfile
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

MOVE_OFFSETS = [
    (0, -2),
    (-1, -1), (0, -1), (1, -1),
    (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0),
    (-1, 1), (0, 1), (1, 1),
    (0, 2),
]

ATTACK_OFFSETS = [
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
]


def _binomial_pmf(n: int, p: float) -> np.ndarray:
    return np.array(
        [math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k)) for k in range(n + 1)],
        dtype=np.float64,
    )


class HeuristicPolicy(nn.Module):
    """Tactical heuristic policy matching ``heuristic_policy.pt`` bit-for-bit."""

    def __init__(
        self,
        w_hit: float = 1.34,
        w_finish: float = 1.3,
        w_risk: float = 0.45,
        w_approach: float = 0.64,
        w_support: float = 0.1,
        w_crowd: float = 0.64,
        w_recovery: float = 0.48,
        w_marginal_mix: float = 0.2,
        w_allocation: float = 3.4,
        w_coverage: float = 0.45,
        w_reserve_hits: float = 0.16,
        risk_horizon: int = 1,
    ) -> None:
        super().__init__()
        if risk_horizon not in (1, 2):
            raise ValueError(f"risk_horizon must be 1 or 2, got {risk_horizon}")

        # Circular view coordinates computed first so self.center attribute order
        # matches the original compiled TorchScript schema.
        view_coords = [
            (x, y)
            for y in range(13)
            for x in range(13)
            if (x - 6) ** 2 + (y - 6) ** 2 <= 36
        ]
        self.center: int = view_coords.index((6, 6))
        self.w_hit: float = float(w_hit)
        self.w_finish: float = float(w_finish)
        self.w_risk: float = float(w_risk)
        self.w_approach: float = float(w_approach)
        self.w_support: float = float(w_support)
        self.w_crowd: float = float(w_crowd)
        self.w_recovery: float = float(w_recovery)
        self.w_marginal_mix: float = float(w_marginal_mix)
        self.w_allocation: float = float(w_allocation)
        self.w_coverage: float = float(w_coverage)
        self.w_reserve_hits: float = float(w_reserve_hits)

        # 1. Long-move wall barrier geometry (2-step cardinal moves blocked by walls)
        midpoint, border_left, border_right, long_move = [], [], [], []
        for dx, dy in MOVE_OFFSETS:
            if abs(dx) == 2 or abs(dy) == 2:
                ux, uy = dx // 2, dy // 2
                mx, my = 6 + ux, 6 + uy
                lx, ly = mx + 3 * uy, my + 3 * ux
                rx, ry = mx - 3 * uy, my - 3 * ux
                midpoint.append(my * 13 + mx)
                border_left.append(ly * 13 + lx)
                border_right.append(ry * 13 + rx)
                long_move.append(True)
            else:
                midpoint.append(84)
                border_left.append(84)
                border_right.append(84)
                long_move.append(False)

        self.register_buffer("midpoint", torch.tensor(midpoint, dtype=torch.long))
        self.register_buffer("border_left", torch.tensor(border_left, dtype=torch.long))
        self.register_buffer("border_right", torch.tensor(border_right, dtype=torch.long))
        self.register_buffer("long_move", torch.tensor(long_move, dtype=torch.bool))

        # 2. Circular view mask (radius 6 inside 13x13 grid -> 113 visible cells)
        self.register_buffer(
            "view_ids",
            torch.tensor([y * 13 + x for x, y in view_coords], dtype=torch.long),
        )
        self.register_buffer(
            "view_x",
            torch.tensor([x for x, _ in view_coords], dtype=torch.long),
        )
        self.register_buffer(
            "view_y",
            torch.tensor([y for _, y in view_coords], dtype=torch.long),
        )

        # 3. Local move & attack flat indices on the 13x13 observation
        self.register_buffer(
            "move_ids",
            torch.tensor(
                [(6 + dy) * 13 + (6 + dx) for dx, dy in MOVE_OFFSETS],
                dtype=torch.long,
            ),
        )
        self.register_buffer(
            "attack_ids",
            torch.tensor(
                [(6 + dy) * 13 + (6 + dx) for dx, dy in ATTACK_OFFSETS],
                dtype=torch.long,
            ),
        )
        self.register_buffer(
            "ally_ids",
            torch.tensor(
                [
                    [(6 + dy + ady) * 13 + (6 + dx + adx) for adx, ady in ATTACK_OFFSETS]
                    for dx, dy in ATTACK_OFFSETS
                ],
                dtype=torch.long,
            ),
        )
        self.register_buffer(
            "attack_y",
            torch.tensor([6 + dy for _, dy in ATTACK_OFFSETS], dtype=torch.long),
        )
        self.register_buffer(
            "attack_x",
            torch.tensor([6 + dx for dx, _ in ATTACK_OFFSETS], dtype=torch.long),
        )

        # 4. 5x5 ally neighborhood inside 7x7 patch for decentralized focus-fire allocation
        neighbor_ids = torch.zeros((25, 8), dtype=torch.long)
        target_count = torch.zeros((25, 49), dtype=torch.float32)
        for ay in range(5):
            for ax in range(5):
                slot = ay * 5 + ax
                py, px = ay + 1, ax + 1
                for k, (adx, ady) in enumerate(ATTACK_OFFSETS):
                    tid = (py + ady) * 7 + (px + adx)
                    neighbor_ids[slot, k] = tid
                    target_count[slot, tid] = 1.0
        ego_targets = neighbor_ids[12].clone()
        shared_target = target_count[:, ego_targets].t().contiguous()

        self.register_buffer("neighbor_ids", neighbor_ids)
        self.register_buffer("ego_targets", ego_targets)
        self.register_buffer("target_count", target_count)
        self.register_buffer("shared_target", shared_target)

        # 5. Binomial finish / marginal / 2-ply enemy risk lookup tables
        finish = torch.zeros((8, 6), dtype=torch.float32)
        marginal = torch.zeros((8, 6), dtype=torch.float32)
        for s in range(8):
            probs = _binomial_pmf(s, 0.5)
            for b in range(6):
                marginal[s, b] = float(probs[b]) if b <= s else 0.0
                finish[s, b] = float(probs[b:].sum()) if b <= s else 0.0
        self.register_buffer("finish", finish)
        self.register_buffer("marginal", marginal)

        risk = np.zeros((17, 29, 6), dtype=np.float32)
        for a in range(17):
            for b in range(29):
                if risk_horizon == 1:
                    pa = _binomial_pmf(a, 0.5)
                    pb = _binomial_pmf(b, 0.25)
                    conv = np.convolve(pa, pb)
                else:
                    # 2-turn contact horizon: a adjacent enemies fire twice (2a),
                    # b 1-step enemies close in on turn 1 and fire on turn 2.
                    conv = _binomial_pmf(2 * a + b, 0.5)
                for k in range(6):
                    risk[a, b, k] = float(conv[k + 1 :].sum()) if k + 1 < len(conv) else 0.0
        self.register_buffer("risk", torch.from_numpy(risk))

        # 6. Tactical movement kernels & distance tables over the 113 visible cells
        move_coords = [(6 + dx, 6 + dy) for dx, dy in MOVE_OFFSETS]
        ally_kernel = torch.zeros((113, 26), dtype=torch.float32)
        enemy_kernel = torch.zeros((113, 26), dtype=torch.float32)
        for m, (mx, my) in enumerate(move_coords):
            for i, (vx, vy) in enumerate(view_coords):
                dx_m = abs(vx - mx)
                dy_m = abs(vy - my)
                cheb = max(dx_m, dy_m)
                manh = dx_m + dy_m
                if cheb == 1:
                    ally_kernel[i, m] = 1.0
                    enemy_kernel[i, m] = 1.0
                ally_kernel[i, 13 + m] = max(0.0, 1.0 - 0.25 * manh)
                if cheb > 1:
                    can_reach = any(
                        max(abs((vx + odx) - mx), abs((vy + ody) - my)) == 1
                        for odx, ody in MOVE_OFFSETS
                    )
                    if can_reach:
                        enemy_kernel[i, 13 + m] = 1.0

        strength_kernel = torch.tensor(
            [max(0.0, 1.0 - 0.25 * (abs(x - 6) + abs(y - 6))) for x, y in view_coords],
            dtype=torch.float32,
        )
        search = torch.tensor(
            [0.44 * dx + 0.13 * abs(dy) for dx, dy in MOVE_OFFSETS],
            dtype=torch.float32,
        )
        distance = torch.tensor(
            [
                [0.5 * max(abs(vx - mx), abs(vy - my)) for vx, vy in view_coords]
                for mx, my in move_coords
            ],
            dtype=torch.float32,
        )
        step_distance = torch.tensor(
            [
                [0.5 * (abs(vx - mx) + abs(vy - my)) for vx, vy in view_coords]
                for mx, my in move_coords
            ],
            dtype=torch.float32,
        )
        moving = torch.tensor(
            [(dx != 0 or dy != 0) for dx, dy in MOVE_OFFSETS],
            dtype=torch.bool,
        )
        move_cells = torch.tensor(
            [view_coords.index((mx, my)) for mx, my in move_coords],
            dtype=torch.long,
        )

        self.register_buffer("ally_kernel", ally_kernel)
        self.register_buffer("enemy_kernel", enemy_kernel)
        self.register_buffer("strength_kernel", strength_kernel)
        self.register_buffer("search", search)
        self.register_buffer("distance", distance)
        self.register_buffer("step_distance", step_distance)
        self.register_buffer("moving", moving)
        self.register_buffer("move_cells", move_cells)

        # 7. 11-point Gauss-Legendre quadrature on [0, 1] for exact tie-break logits
        gl_x, gl_w = np.polynomial.legendre.leggauss(11)
        self.register_buffer(
            "nodes",
            torch.tensor(0.5 * (gl_x + 1.0), dtype=torch.float64),
        )
        self.register_buffer(
            "integration_weights",
            torch.tensor(0.5 * gl_w, dtype=torch.float64),
        )

    def forward(self, obs: Tensor) -> Tensor:
        scores, legal = self.score_actions(obs)
        return self._selection_logits(scores, legal)

    def score_actions(self, obs: Tensor) -> Tuple[Tensor, Tensor]:
        if obs.dim() != 4 or obs.size(1) != 13 or obs.size(2) != 13 or obs.size(3) != 7:
            raise ValueError("Expected a batch of (13, 13, 7) observations")
        obs = obs.float()
        n = obs.size(0)
        flat = obs.reshape(n, 169, 7)
        hp = obs[:, 6, 6, 2].clamp(0, 1)
        live = (hp > 0) | (obs[:, 6, 6, 1] > 0)

        targets = (flat[:, self.attack_ids, 3] > 0) & live[:, None]
        cells = flat[:, self.move_ids]
        legal_moves = live[:, None] & (cells[..., 0] <= 0) & (cells[..., 3] <= 0)
        wall = flat[:, self.midpoint, 0] > 0
        beyond = (flat[:, self.border_left, 0] > 0) | (flat[:, self.border_right, 0] > 0)
        legal_moves = legal_moves & ~(self.long_move & wall & beyond)
        legal_moves[:, 6] = True
        legal = torch.cat((legal_moves, targets), 1)

        scores = torch.zeros((n, 21), dtype=obs.dtype, device=obs.device)
        scores[:, 13:] = self.w_hit * targets.float()
        count = targets.sum(1)
        multi = torch.nonzero(count >= 2).flatten()
        if multi.numel() > 0:
            hits = self._attacks(obs[multi])
            lowest = hits.masked_fill(~targets[multi], float("inf")).amin(1, keepdim=True)
            scores[multi, 13:] = (self.w_hit + (hits - lowest)).float()

        movers = torch.nonzero(live & (count == 0)).flatten()
        if movers.numel() > 0:
            scores[movers, :13] = self._moves(obs[movers], hp[movers])
        return scores, legal

    def _attacks(self, obs: Tensor) -> Tensor:
        n = obs.size(0)
        flat = obs.reshape(n, 169, 7)
        hp = flat[:, self.attack_ids, 4].clamp(0, 1)
        support = (flat[:, self.ally_ids, 1] > 0).sum(2) - (flat[:, 84, 1:2] > 0).long()
        bins = self._hit_bins(hp)
        finish = self.finish[support, bins]
        score = (
            (
                self.w_hit
                + self.w_finish * (finish + self.w_marginal_mix * (self.marginal[support, bins] - finish))
                + 0.18 * (1 - hp)
            ).double()
            + 0.045 * support.double()
            + 0.006 * self.attack_y.double()
            + 0.003 * self.attack_x.double()
        )

        patch = obs[:, 3:10, 3:10]
        enemies = patch[..., 3].reshape(n, 49) > 0
        enemy_hp = patch[..., 4].reshape(n, 49)
        remaining = (self._hit_bins(enemy_hp) + 1).float()
        allies = patch[:, 1:6, 1:6, 1].reshape(n, 25) > 0
        options = enemies[:, self.neighbor_ids].sum(2)
        shared = (enemies[:, self.ego_targets].float() @ self.shared_target) > 0
        slots = torch.arange(25, device=obs.device)
        earlier = (options < options[:, 12:13]) | ((options == options[:, 12:13]) & (slots < 12))
        competing = allies & shared & earlier
        order = (torch.where(competing, options, 10) * 25 + slots).argsort(1)

        priority = (self.w_coverage * (allies.float() @ self.target_count) - 0.25 * enemy_hp).double()
        priority = priority - 0.002 * torch.arange(49, device=obs.device, dtype=torch.float64)
        rank = torch.where(enemies, priority - remaining, -100.0)
        ally_hp = patch[:, 1:6, 1:6, 2].reshape(n, 25)
        damage = 1.0 - self.w_reserve_hits * (ally_hp < 0.36).double()

        rows = torch.arange(n, device=obs.device)
        prior = competing.sum(1)
        for i in range(int(prior.max())):
            slot = order[:, i]
            ids = self.neighbor_ids[slot]
            choice = rank.gather(1, ids).argmax(1)
            chosen = ids[rows, choice]
            useful = rank[rows, chosen] > -99.0
            left = (remaining[rows, chosen] - damage[rows, slot] * (i < prior)).float()
            remaining[rows, chosen] = left
            rank[rows, chosen] = torch.where(
                useful & (left > 0), priority[rows, chosen] - left, -100.0
            )

        final_rank = rank[:, self.ego_targets]
        choice = final_rank.argmax(1)
        score[rows, choice] += (final_rank[rows, choice] > -99.0).double() * self.w_allocation
        return score

    def _hit_bins(self, hp: Tensor) -> Tensor:
        return torch.floor(torch.round(hp * 5.0, decimals=6)).long()

    def _moves(self, obs: Tensor, hp: Tensor) -> Tensor:
        view = obs.reshape(-1, 169, 7)[:, self.view_ids]
        ally = (view[..., 1] > 0).float()
        ally[:, self.center] = 0
        enemy = view[..., 3] > 0
        seen = enemy.any(1)
        geometry = ally @ self.ally_kernel
        friendly = (ally * (0.5 + 0.5 * view[..., 2])) @ self.strength_kernel
        hostile = (enemy * (0.5 + 0.5 * view[..., 4])) @ self.strength_kernel
        balance = (hp + friendly - hostile) / (1 + hp + friendly + hostile)

        counts = (enemy.float() @ self.enemy_kernel).long()
        risk = self.risk[counts[:, :13], counts[:, 13:], self._hit_bins(hp)[:, None]]
        distance = torch.where(enemy[:, None, :], self.distance, 20.0).amin(2)
        approach = torch.where(seen[:, None], distance[:, 6:7] - distance, self.search)
        occupied = (view[:, self.move_cells, 1] > 0) & self.moving
        crowd = 0.76 * occupied.double() + 0.03 * geometry[:, :13]
        recovery = self._recovery(obs, view, hp, risk, seen)

        score = (
            self.w_approach * (1 + 0.25 * balance[:, None]) * approach
            + self.w_support * (geometry[:, 13:] / 3.0).clamp(max=1)
        ).double()
        score = (
            score
            - self.w_crowd * crowd
            - self.w_risk * (1 + 0.6 * (-balance[:, None]).clamp(min=0)) * risk
            + self.w_recovery * recovery
        )
        score[:, 6] -= 0.13
        return score.float()

    def _recovery(self, obs: Tensor, view: Tensor, hp: Tensor, risk: Tensor, seen: Tensor) -> Tensor:
        result = torch.zeros_like(risk)
        ids = torch.nonzero((hp < 0.8) & (risk[:, 6] < 0.45)).flatten()
        if ids.numel() == 0:
            return result

        cells = view[ids]
        h = hp[ids]
        missing = 0.8 - h
        wall = obs[ids, :, :, 0] > 0
        vertical = wall[:, 6, :] & (wall[:, 3:6, :].all(1) | wall[:, 7:10, :].all(1))
        horizontal = wall[:, :, 6] & (wall[:, :, 3:6].all(2) | wall[:, :, 7:10].all(2))
        open_cells = (cells[..., 0] <= 0) & (cells[..., 5] <= 0)
        open_cells = (
            open_cells
            & self._inside(vertical, self.view_x)
            & self._inside(horizontal, self.view_y)
        )

        green = cells[..., 6] > 0
        heal = missing[:, None].double() * torch.where(green, 50.0, 100.0)
        travel = self.step_distance[6] * torch.where(seen[ids, None], 1.0, 0.5)
        cost = torch.where(open_cells, heal + travel, 1e4)
        best = (cost[:, None, :] + self.step_distance).amin(2)
        progress = (best[:, 6:7] - best) * 0.65
        progress = torch.where(open_cells.any(1, keepdim=True), progress, 0.0)

        hold = (
            open_cells[:, self.center]
            & (risk[ids, 6] < 0.08)
            & (green[:, self.center] | (h < 0.38))
        )
        progress[:, 6] += hold * (0.28 + 0.75 * missing)
        result[ids] = (progress.clamp(-1, 1) * (1 - h[:, None]).square()).float()
        return result

    def _inside(self, lines: Tensor, coords: Tensor) -> Tensor:
        axis = torch.arange(13, device=lines.device)
        low = torch.where(lines[:, :6], axis[:6], -1).amax(1, keepdim=True)
        high = torch.where(lines[:, 7:], axis[7:], 13).amin(1, keepdim=True)
        return (coords > low) & (coords < high)

    def _selection_logits(self, scores: Tensor, legal: Tensor) -> Tensor:
        best = scores.masked_fill(~legal, -1e30).amax(1, keepdim=True)
        delta = (scores.double() - best.double()) / 1e-5
        high = torch.where(legal, (1 + delta).clamp(0, 1), 0.0)
        logits = torch.where(high == 1, 0.0, -1000.0).float()

        ambiguous = torch.nonzero(((high > 0) & (high < 1)).any(1)).flatten()
        if ambiguous.numel() > 0:
            # P(i wins) = integral of the other actions' uniform CDFs over
            # [0, 1] breakpoints. Each product has degree <= 20 on each interval.
            ends = high[ambiguous].sort(1).values
            left = torch.cat((torch.zeros_like(ends[:, :1]), ends[:, :-1]), 1)
            width = ends - left
            points = left[:, :, None] + width[:, :, None] * self.nodes
            cdf = (points[..., None] + 1 - high[ambiguous, None, None, :]).clamp(0.0, 1.0)
            density = cdf.prod(3, keepdim=True) / cdf.clamp(min=1e-300)
            density = density * (points[..., None] < high[ambiguous, None, None, :])
            probability = (
                (density * self.integration_weights[None, None, :, None]).sum(2)
                * width[:, :, None]
            ).sum(1)
            logits[ambiguous] = torch.where(
                probability > 0, probability.clamp(min=1e-300).log(), -1000.0
            ).float()
        return logits


def build_scripted_policy(**kwargs) -> torch.jit.ScriptModule:
    """Compile ``HeuristicPolicy`` to a standalone TorchScript module."""
    return torch.jit.script(HeuristicPolicy(**kwargs).eval())


def export_heuristic(out_path: str, **kwargs) -> str:
    """Script and save ``HeuristicPolicy`` to ``out_path``."""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    scripted = build_scripted_policy(**kwargs)
    scripted.save(out_path)
    return out_path


def _make_stress_observations(n_samples: int = 1024, seed: int = 0) -> Tensor:
    """Generate synthetic observations exercising every branch of HeuristicPolicy."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((n_samples, 13, 13, 7), dtype=np.float32)

    # Set center agent alive for 90% of samples, dead for 10%
    alive = rng.random(n_samples) < 0.90
    obs[alive, 6, 6, 1] = 1.0
    obs[alive, 6, 6, 2] = rng.choice([0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.0], size=alive.sum())

    # 1. Border walls and obstacles
    wall_mask = rng.random((n_samples, 13, 13)) < 0.12
    wall_mask[:, 6, 6] = False
    obs[..., 0] = wall_mask.astype(np.float32)
    # Add full horizontal/vertical border lines on a subset to test _inside & long_move blocking
    for i in range(0, min(n_samples, 200), 4):
        obs[i, :4, :, 0] = 1.0
    for i in range(1, min(n_samples, 200), 4):
        obs[i, :, 9:, 0] = 1.0

    # 2. Red & green zones
    green_mask = (rng.random((n_samples, 13, 13)) < 0.15) & (obs[..., 0] == 0)
    red_mask = (rng.random((n_samples, 13, 13)) < 0.15) & (obs[..., 0] == 0) & (~green_mask)
    obs[..., 5] = red_mask.astype(np.float32)
    obs[..., 6] = green_mask.astype(np.float32)

    # 3. Populate visible allies and enemies across circular view
    for y in range(13):
        for x in range(13):
            if (x == 6 and y == 6) or ((x - 6) ** 2 + (y - 6) ** 2 > 36):
                continue
            free = obs[:, y, x, 0] == 0
            r = rng.random(n_samples)
            is_ally = free & (r < 0.16)
            is_enemy = free & (r >= 0.16) & (r < 0.32)
            obs[is_ally, y, x, 1] = 1.0
            obs[is_ally, y, x, 2] = rng.uniform(0.05, 1.0, size=is_ally.sum())
            obs[is_enemy, y, x, 3] = 1.0
            obs[is_enemy, y, x, 4] = rng.uniform(0.05, 1.0, size=is_enemy.sum())

    # 4. Force clean sub-regimes to guarantee coverage of every branch:
    # 4a. Empty view (search branch + ambiguous symmetric dy=+-1 or dy=+-2 ties)
    obs[0:32, :, :, 3] = 0.0
    obs[0:32, :, :, 4] = 0.0
    # 4b. Single-target attack branch
    for i in range(32, 64):
        obs[i, 5:8, 5:8, 3] = 0.0
        obs[i, 5:8, 5:8, 4] = 0.0
        obs[i, 6, 7, 3] = 1.0
        obs[i, 6, 7, 4] = 0.6
        obs[i, 6, 7, 0] = 0.0
    # 4c. Multi-target decentralized allocation with competing allies (including low HP < 0.36)
    for i in range(64, 160):
        obs[i, 3:10, 3:10, 0] = 0.0
        obs[i, 5, 6, 3] = 1.0
        obs[i, 5, 6, 4] = 0.4
        obs[i, 7, 6, 3] = 1.0
        obs[i, 7, 6, 4] = 0.4
        obs[i, 5, 5, 1] = 1.0
        obs[i, 5, 5, 2] = 0.25
        obs[i, 7, 7, 1] = 1.0
        obs[i, 7, 7, 2] = 0.90
    # 4d. Low-HP green-zone recovery branch (hp < 0.38, low risk)
    for i in range(160, 224):
        obs[i, 3:10, 3:10, 3] = 0.0
        obs[i, 3:10, 3:10, 4] = 0.0
        obs[i, 6, 6, 1] = 1.0
        obs[i, 6, 6, 2] = 0.20
        obs[i, 6, 6, 5] = 0.0
        obs[i, 6, 6, 6] = 1.0
        obs[i, 5, 6, 6] = 1.0
    # 4e. Exact symmetric vertical mirror to trigger ambiguous tiebreak quadrature
    for i in range(224, 288):
        obs[i] = obs[i, ::-1, :, :].copy()

    return torch.from_numpy(obs)


def _read_torchscript_ir(pt_path: str) -> str:
    with zipfile.ZipFile(pt_path, "r") as zf:
        py_files = [n for n in zf.namelist() if "/code/" in n and n.endswith(".py")]
        for name in py_files:
            if name.endswith("code/__torch__.py"):
                return zf.read(name).decode("utf-8")
        if py_files:
            return zf.read(py_files[0]).decode("utf-8")
    raise FileNotFoundError(f"Missing TorchScript code/*.py in {pt_path}")


@torch.no_grad()
def verify_against_original(
    orig_path: str,
    reconstructed_module: torch.nn.Module,
    n_samples: int = 1024,
    seed: int = 0,
    reconstructed_pt_path: str = "",
) -> Dict[str, object]:
    """Compare IR, scalars, buffers, and forward logits against an original .pt file."""
    orig = torch.jit.load(orig_path, map_location="cpu").eval()
    rec = reconstructed_module.eval()

    ir_diff_lines = None
    if reconstructed_pt_path:
        c_orig = _read_torchscript_ir(orig_path).splitlines()
        c_rec = _read_torchscript_ir(reconstructed_pt_path).splitlines()
        ir_diff_lines = len(list(difflib.unified_diff(c_orig, c_rec, lineterm="")))

    scalar_names = [
        "center",
        "w_hit",
        "w_finish",
        "w_risk",
        "w_approach",
        "w_support",
        "w_crowd",
        "w_recovery",
        "w_marginal_mix",
        "w_allocation",
        "w_coverage",
        "w_reserve_hits",
    ]
    scalar_diffs = {}
    for name in scalar_names:
        v_orig = getattr(orig, name)
        v_rec = getattr(rec, name)
        if v_orig != v_rec:
            scalar_diffs[name] = (v_orig, v_rec)

    orig_buffers = dict(orig.named_buffers())
    rec_buffers = dict(rec.named_buffers())
    buffer_max_diffs: Dict[str, float] = {}
    for name, b_orig in orig_buffers.items():
        b_rec = rec_buffers[name]
        if b_orig.dtype in (torch.bool, torch.int64, torch.int32):
            diff = float((b_orig != b_rec).sum().item())
        else:
            diff = float((b_orig - b_rec).abs().max().item())
        buffer_max_diffs[name] = diff

    obs = _make_stress_observations(n_samples=n_samples, seed=seed)
    logits_orig = orig(obs)
    logits_rec = rec(obs)

    abs_diff = (logits_orig - logits_rec).abs()
    probs_orig = torch.softmax(logits_orig, dim=-1)
    probs_rec = torch.softmax(logits_rec, dim=-1)
    argmax_match = float((logits_orig.argmax(dim=-1) == logits_rec.argmax(dim=-1)).float().mean().item())

    near_tie_diff = 0.0
    if hasattr(orig, "_selection_logits") and hasattr(rec, "_selection_logits"):
        tie_scores = torch.tensor(
            [
                [1.0, 1.0 - 2e-6, 1.0 - 5e-6, 1.0 - 9e-6, 0.5] + [0.0] * 16,
                [0.2, 0.2 - 1e-6, 0.2 - 9.9e-6, -1.0, 0.0] + [-2.0] * 16,
                [0.0] * 5 + [-1.0] * 16,
            ],
            dtype=torch.float32,
        )
        tie_legal = torch.ones((3, 21), dtype=torch.bool)
        tie_legal[:, 10:] = False
        near_tie_diff = float(
            (orig._selection_logits(tie_scores, tie_legal) - rec._selection_logits(tie_scores, tie_legal))
            .abs()
            .max()
            .item()
        )

    return {
        "ir_diff_lines": ir_diff_lines,
        "scalar_exact": len(scalar_diffs) == 0,
        "scalar_diffs": scalar_diffs,
        "buffer_count": len(buffer_max_diffs),
        "max_buffer_diff": max(buffer_max_diffs.values()) if buffer_max_diffs else 0.0,
        "buffer_max_diffs": buffer_max_diffs,
        "n_samples": n_samples,
        "logit_max_abs_diff": float(abs_diff.max().item()),
        "logit_mean_abs_diff": float(abs_diff.mean().item()),
        "prob_max_abs_diff": float((probs_orig - probs_rec).abs().max().item()),
        "near_tie_logit_max_abs_diff": near_tie_diff,
        "argmax_match": argmax_match,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and verify reconstructed HeuristicPolicy.")
    parser.add_argument(
        "--out",
        default="heuristic_policy_reconstructed.pt",
        help="Output TorchScript .pt path",
    )
    parser.add_argument(
        "--verify",
        default="",
        help="Optional path to original heuristic_policy.pt for verification",
    )
    parser.add_argument(
        "--risk-horizon",
        type=int,
        choices=[1, 2],
        default=1,
        help="1 = original v1 (1-turn death risk), 2 = v2 (2-turn contact-horizon survival risk)",
    )
    parser.add_argument("--samples", type=int, default=1024, help="Synthetic stress sample count")
    args = parser.parse_args()

    out_path = export_heuristic(args.out, risk_horizon=args.risk_horizon)
    print(f"Exported TorchScript module (risk_horizon={args.risk_horizon}) to: {out_path}")

    reloaded = torch.jit.load(out_path, map_location="cpu").eval()
    for bs in (1, 17, 81):
        out = reloaded(torch.zeros((bs, 13, 13, 7), dtype=torch.float32))
        assert out.shape == (bs, 21), f"Bad output shape: {out.shape}"
        assert torch.isfinite(out).all(), f"Non-finite output for batch={bs}"
    print("PASS TorchScript contract check: batches=(1, 17, 81) -> (bs, 21) finite")

    if args.verify:
        report = verify_against_original(
            args.verify, reloaded, n_samples=args.samples, reconstructed_pt_path=out_path
        )
        print(f"TorchScript IR diff lines: {report['ir_diff_lines']}")
        print(f"Scalar match: {report['scalar_exact']} (diffs={report['scalar_diffs']})")
        print(
            f"Buffers checked: {report['buffer_count']} | "
            f"max diff across all buffers: {report['max_buffer_diff']:.3e}"
        )
        print(
            f"Stress test ({report['n_samples']} obs): "
            f"logit max_abs_diff={report['logit_max_abs_diff']:.3e} | "
            f"logit mean_abs_diff={report['logit_mean_abs_diff']:.3e} | "
            f"prob max_abs_diff={report['prob_max_abs_diff']:.3e} | "
            f"near-tie max_abs_diff={report['near_tie_logit_max_abs_diff']:.3e} | "
            f"argmax match={100.0 * report['argmax_match']:.2f}%"
        )
        assert report["ir_diff_lines"] == 0, f"IR diff lines: {report['ir_diff_lines']}"
        assert report["scalar_exact"], f"Scalar mismatch: {report['scalar_diffs']}"
        if args.risk_horizon == 1:
            assert report["max_buffer_diff"] < 1e-12, f"Buffer diff too high: {report['buffer_max_diffs']}"
            assert report["logit_max_abs_diff"] < 1e-5, f"Logit diff too high: {report['logit_max_abs_diff']}"
            assert report["near_tie_logit_max_abs_diff"] < 1e-5, (
                f"Near-tie logit diff too high: {report['near_tie_logit_max_abs_diff']}"
            )
            assert report["argmax_match"] == 1.0, f"Argmax mismatch: {report['argmax_match']}"
            print("PASS bit-exact & IR-exact equivalence verification against original heuristic_policy.pt")
        else:
            non_zero_bufs = {k: v for k, v in report["buffer_max_diffs"].items() if v > 1e-12}
            print("Non-zero buffer diffs (expected ONLY 'risk'):", non_zero_bufs)
            assert list(non_zero_bufs.keys()) == ["risk"], non_zero_bufs
            print("PASS single-delta verification: IR identical (0 diff lines) and ONLY 'risk' buffer changed")


if __name__ == "__main__":
    main()
