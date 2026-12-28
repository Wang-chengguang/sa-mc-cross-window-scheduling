"""Deterministic, call-order-independent exogenous RNG for paired branch rollouts (Section 5.2).

Key property:
  Random draws are keyed by semantic identifiers (instance_id, scenario_id, job_id, op_id,
  machine_id, time_step, stage, agent_id) rather than global PRNG call order. Thus, branching
  at snapshot s (commit vs wait) preserves identical exogenous processing noise, failure shocks,
  and tie-breaking across both trajectories.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import random
from typing import Sequence, TypeVar

import numpy as np

T = TypeVar("T")


class ExogenousRNG:
    def __init__(self, instance_id: int, scenario_id: int = 0, base_seed: int = 2026):
        self.instance_id = int(instance_id)
        self.scenario_id = int(scenario_id)
        self.base_seed = int(base_seed)

    def _derive_seed(self, *keys) -> int:
        h = hashlib.blake2b(digest_size=8)
        payload = "|".join(
            [str(self.base_seed), str(self.instance_id), str(self.scenario_id)]
            + [str(k) for k in keys]
        )
        h.update(payload.encode("utf-8"))
        return int.from_bytes(h.digest(), "little")

    def _rng(self, *keys) -> random.Random:
        return random.Random(self._derive_seed(*keys))

    def processing_noise(self, job_id: int, op_id: int, machine_id: int, noise_half_width: int = 5) -> int:
        if noise_half_width <= 0:
            return 0
        return self._rng("proc_noise", job_id, op_id, machine_id).randint(
            -noise_half_width, noise_half_width
        )

    def machine_shock_roll(self, time_step: int, machine_id: int) -> float:
        return self._rng("shock", int(time_step), machine_id).random()

    def shuffle_items(self, time_step: int, stage: int, tag: str, items: Sequence[T]) -> list[T]:
        out = list(items)
        self._rng("shuffle", int(time_step), int(stage), tag).shuffle(out)
        return out

    def choose_tie(self, time_step: int, stage: int, agent_id: str, candidates: Sequence[T]) -> T:
        if len(candidates) == 1:
            return candidates[0]
        idx = self._rng("tie", int(time_step), int(stage), agent_id).randrange(len(candidates))
        return candidates[idx]

    @contextmanager
    def scoped_rng(self, *keys):
        """Temporarily seed global random & np.random deterministically by semantic keys,
        then restore previous PRNG states. Seals CRN leaks in third-party System/*.py calls.
        """
        seed64 = self._derive_seed(*keys)
        seed32 = seed64 & 0xFFFFFFFF
        py_state = random.getstate()
        np_state = np.random.get_state()
        random.seed(seed64)
        np.random.seed(seed32)
        try:
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
