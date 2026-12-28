"""Upper-level BoundaryController for cross-window early release (Sections 4.2 & 5.1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

from core.ledger import EventLog, OpKey, OperationLedger


@dataclass
class ReleaseCandidate:
    op_key: OpKey
    machine_id: int
    est_proc_time: float
    est_transport_time: float
    est_unload_time: float
    remaining_chain_time: float
    needs_transport: bool
    min_feasible_soc_margin: float


class BoundaryController:
    """Enumerates, verifies, scores, and atomically commits at most one next-window
    (op, machine) pair per physical step during tail intervals (h_t = 1).
    """

    def __init__(
        self,
        mode: str = "strict",
        max_candidates: int = 8,
        scorer: Optional[Callable[[List[ReleaseCandidate], dict], Optional[ReleaseCandidate]]] = None,
    ):
        """
        mode:
          - 'strict': B1 strict handover (always wait)
          - 'spt': choose candidate with minimum (est_proc_time + est_transport_time + est_unload_time)
          - 'lrc': choose candidate with maximum remaining_chain_time
          - 'custom': delegate to scorer(candidates, context)
        """
        self.mode = mode
        self.max_candidates = int(max_candidates)
        self.scorer = scorer

    def _estimate_remaining_chain(self, job, start_op_id: int) -> float:
        total = 0.0
        for op_idx in range(start_op_id, job.num_total_processing_operations):
            row = job.operations_matrix[op_idx]
            valid = row[row > 0]
            if len(valid) > 0:
                total += float(valid.min())
        return total

    def _check_transport_feasibility(
        self,
        factory_instance,
        job_location_name: str,
        machine_id: int,
    ) -> tuple[bool, float, float, float]:
        """Conservative pre-check (Section 4.2):
        Returns (feasible, est_unload_time, est_loaded_time, best_soc_margin).
        """
        graph = factory_instance.factory_graph
        loc_map = graph.location_index_map
        job_loc_idx = loc_map[job_location_name]
        loaded_dist = float(graph.unload_transport_time_matrix[job_loc_idx, machine_id])
        if loaded_dist <= 0:
            return True, 0.0, 0.0, 1.0

        job_coord = graph.pickup_dropoff_points[job_location_name]
        best_unload = float("inf")
        best_margin = -1.0
        any_feasible = False

        for agv in factory_instance.agv:
            if agv.agv_status not in (0, 1) or agv.is_for_charging or agv.current_task == -1:
                continue
            agv_coord = agv.current_location
            unload_dist = abs(agv_coord[0] - job_coord[0]) + abs(agv_coord[1] - job_coord[1])
            # Conservative energy consumption estimate (unloaded + loaded + safety buffer)
            est_discharge = (
                agv.battery.discharge_moving(unload_dist, load=0)
                + agv.battery.discharge_moving(loaded_dist, load=1)
                + 0.02
            )
            margin = float(agv.battery.soc) - float(agv.battery.low_power_threshold) - est_discharge
            if margin > 0.0:
                any_feasible = True
                if unload_dist < best_unload:
                    best_unload = float(unload_dist)
                    best_margin = margin

        if not any_feasible:
            return False, float("inf"), loaded_dist, -1.0
        return True, best_unload, loaded_dist, best_margin

    def enumerate_candidates(
        self,
        ledger: OperationLedger,
        factory_instance,
        scheduling_instance,
        current_time: float,
    ) -> List[ReleaseCandidate]:
        """Enumerate all physically feasible (op, machine) pairs in n(w) when h_t = 1."""
        if not ledger.is_tail():
            return []
        next_w = ledger.plan.next_window(ledger.current_window)
        if next_w is None:
            return []

        candidates: List[ReleaseCandidate] = []
        machines = factory_instance.machines
        jobs = scheduling_instance.jobs

        for op_key in sorted(ledger.plan.members[next_w]):
            j_id, k_id = op_key
            if ledger.state[op_key] != "open":
                continue
            if not ledger.predecessor_done(op_key):
                continue

            job = jobs[j_id]
            if float(job.arrival_time) > current_time:
                continue
            if job.job_status != 0 or job.assigned_machine is not None:
                continue
            if job.current_processing_operation != k_id:
                continue

            rem_chain = self._estimate_remaining_chain(job, k_id)

            for m_id, machine in enumerate(machines):
                proc_t = float(job.operations_matrix[k_id, m_id])
                if proc_t <= 0:
                    continue
                if machine.machine_status != 0:
                    continue
                if machine.current_processing_task is not None or machine.current_maintenance_method is not None:
                    continue
                if m_id in ledger.machine_op:
                    continue

                same_loc = (job.current_location == machine.location)
                if same_loc:
                    feasible, unload_t, loaded_t, soc_margin = True, 0.0, 0.0, 1.0
                else:
                    feasible, unload_t, loaded_t, soc_margin = self._check_transport_feasibility(
                        factory_instance, job.current_location, m_id
                    )
                if not feasible:
                    continue

                est_proc = proc_t / max(float(machine.reliability), 0.1)
                candidates.append(
                    ReleaseCandidate(
                        op_key=op_key,
                        machine_id=m_id,
                        est_proc_time=est_proc,
                        est_transport_time=loaded_t,
                        est_unload_time=unload_t,
                        remaining_chain_time=rem_chain,
                        needs_transport=not same_loc,
                        min_feasible_soc_margin=soc_margin,
                    )
                )

        return candidates

    def truncate_candidates(self, candidates: List[ReleaseCandidate]) -> List[ReleaseCandidate]:
        """Alternating selection by shortest (proc+transport) and longest remaining chain (Section 5.1)."""
        if self.max_candidates <= 0 or len(candidates) <= self.max_candidates:
            return candidates

        by_short = sorted(
            candidates,
            key=lambda c: (c.est_proc_time + c.est_transport_time + c.est_unload_time, c.op_key, c.machine_id),
        )
        by_chain = sorted(
            candidates,
            key=lambda c: (-c.remaining_chain_time, c.op_key, c.machine_id),
        )

        selected: List[ReleaseCandidate] = []
        seen = set()
        i_s, i_c = 0, 0
        take_short = True
        while len(selected) < self.max_candidates and (i_s < len(by_short) or i_c < len(by_chain)):
            if take_short and i_s < len(by_short):
                cand = by_short[i_s]
                i_s += 1
            elif i_c < len(by_chain):
                cand = by_chain[i_c]
                i_c += 1
            else:
                cand = by_short[i_s]
                i_s += 1
            key = (cand.op_key, cand.machine_id)
            if key not in seen:
                seen.add(key)
                selected.append(cand)
            take_short = not take_short
        return selected

    def select_action(
        self,
        candidates: List[ReleaseCandidate],
        context: Optional[dict] = None,
    ) -> Optional[ReleaseCandidate]:
        if self.mode == "strict" or not candidates:
            return None
        pool = self.truncate_candidates(candidates)
        if self.mode == "spt":
            return min(
                pool,
                key=lambda c: (c.est_proc_time + c.est_transport_time + c.est_unload_time, c.op_key, c.machine_id),
            )
        if self.mode == "lrc":
            return max(
                pool,
                key=lambda c: (c.remaining_chain_time, -c.est_proc_time, c.op_key, c.machine_id),
            )
        if self.mode == "custom" and self.scorer is not None:
            return self.scorer(pool, context or {})
        return None
