"""Continuous whole-order cross-window embodied multi-agent scheduling environment (Section 10).

Design principles:
  - Single reset() initializes the entire order once; windows roll continuously via OperationLedger.
  - Strictly preserves emadrl_scheduling physical dynamics (Weibull degradation, 4-level maintenance,
    AGV battery/charging, grid A* collision avoidance) without modifying original repository files.
  - Supports:
      * B1 strict handover (BoundaryController mode='strict')
      * Cross-window early release (BoundaryController mode='spt'/'lrc'/'custom')
      * Deterministic exogenous RNG (ExogenousRNG) for paired branch rollouts
      * Snapshot deepcopy for independent branch simulation
"""
from __future__ import annotations

import copy
import random
import time
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces

from core.boundary_controller import BoundaryController, ReleaseCandidate
from core.exogenous_rng import ExogenousRNG
from core.ledger import EventLog, OpKey, OperationLedger, WindowPlan


class CrossWindowEnv:
    """Whole-order continuous embodied scheduling environment."""

    def __init__(self, config: dict):
        from configs import dfjspt_params
        from System.FactoryInstance import FactoryInstance

        self.num_machines = int(config["n_machines"])
        self.num_transbots = int(config["n_transbots"])
        self.factory_instance_seed = int(config.get("factory_instance_seed", dfjspt_params.factory_instance_seed))
        self.time_window_size = int(config.get("time_window_size", dfjspt_params.time_window_size))
        self.noise_half_width = int(config.get("noise_half_width", 5))
        self.max_prcs_time = float(config.get("max_prcs_time", dfjspt_params.max_prcs_time))
        self.max_tspt_time = float(config.get("max_tspt_time", dfjspt_params.max_tspt_time))
        self.enable_event_log = bool(config.get("enable_event_log", True))
        self.check_invariants_each_step = bool(config.get("check_invariants_each_step", True))
        self.block_early_processing = bool(config.get("block_early_processing", False))

        # Agent IDs & spaces (identical interface to LocalSchedulingMultiAgentEnv_v3_4)
        self.machine_agents = [f"machine{i}" for i in range(self.num_machines)]
        self.transbot_agents = [f"transbot{i}" for i in range(self.num_transbots)]
        self.agents = self.possible_agents = self.machine_agents + self.transbot_agents

        self.n_jobs_handled_by_machine = 20
        self.n_neighbor_machines = min(5, max(0, self.num_machines - 1))
        self.num_machine_actions = self.n_jobs_handled_by_machine + 5
        self.n_job_features_for_machine = 7
        self.n_neighbor_machines_features = 6
        self.n_machine_features = 8

        self.n_jobs_handled_by_transbot = 20
        self.n_neighbor_transbots = min(5, max(0, self.num_transbots - 1))
        self.num_transbot_actions = self.n_jobs_handled_by_transbot + 2
        self.n_job_features_for_transbot = 8
        self.n_neighbor_transbots_features = 8
        self.n_transbot_features = 11

        self.jobs_handled_by_machines = -np.ones(
            (self.num_machines, self.n_jobs_handled_by_machine), dtype=np.int32
        )
        self.jobs_handled_by_transbots = -np.ones(
            (self.num_transbots, self.n_jobs_handled_by_transbot), dtype=np.int32
        )

        self.observation_spaces = {}
        self.action_spaces = {}
        for m_id in self.machine_agents:
            self.observation_spaces[m_id] = spaces.Dict({
                "action_mask": spaces.Box(0, 1, shape=(self.num_machine_actions,), dtype=np.int32),
                "observation": spaces.Dict({
                    "job_features": spaces.Box(
                        low=-1.0, high=float("inf"),
                        shape=(self.n_jobs_handled_by_machine, self.n_job_features_for_machine),
                    ),
                    "neighbor_machines_features": spaces.Box(
                        low=-float("inf"), high=float("inf"),
                        shape=(self.n_neighbor_machines, self.n_neighbor_machines_features),
                    ),
                    "machine_features": spaces.Box(
                        low=-float("inf"), high=float("inf"),
                        shape=(self.n_machine_features,),
                    ),
                }),
            })
            self.action_spaces[m_id] = spaces.Discrete(self.num_machine_actions)

        for t_id in self.transbot_agents:
            self.observation_spaces[t_id] = spaces.Dict({
                "action_mask": spaces.Box(0, 1, shape=(self.num_transbot_actions,), dtype=np.int32),
                "observation": spaces.Dict({
                    "job_features": spaces.Box(
                        low=-1.0, high=float("inf"),
                        shape=(self.n_jobs_handled_by_transbot, self.n_job_features_for_transbot),
                    ),
                    "neighbor_transbots_features": spaces.Box(
                        low=-float("inf"), high=float("inf"),
                        shape=(self.n_neighbor_transbots, self.n_neighbor_transbots_features),
                    ),
                    "transbot_features": spaces.Box(
                        low=-float("inf"), high=float("inf"),
                        shape=(self.n_transbot_features,),
                    ),
                }),
            })
            self.action_spaces[t_id] = spaces.Discrete(self.num_transbot_actions)

        # Runtime state initialized in reset()
        self.factory_instance = FactoryInstance(
            seed=self.factory_instance_seed,
            n_machines=self.num_machines,
            n_transbots=self.num_transbots,
        )
        self.scheduling_instance = None
        self.window_plan: Optional[WindowPlan] = None
        self.ledger: Optional[OperationLedger] = None
        self.event_log: Optional[EventLog] = None
        self.boundary_controller: BoundaryController = BoundaryController(mode="strict")
        self.exogenous_rng: Optional[ExogenousRNG] = None

        self.current_time_before_step: float = 0.0
        self.current_time_after_step: float = 0.0
        self.decision_stage: int = 0
        self.max_episode_time: float = 20000.0
        self.initial_estimated_makespan: float = 300.0
        self.remaining_operations: int = 0
        self.total_n_ops_for_curr_tw: int = 1
        self.time_deviation: float = 0.0

        self.machine_active_op: Dict[int, OpKey] = {}
        self.maintenance_costs = np.array([20.0, 50.0, 80.0, 100.0], dtype=np.float32)
        self.maintenance_cost_for_machines = np.zeros(self.num_machines, dtype=np.float32)
        self.maintenance_counts_for_machines = np.zeros(self.num_machines, dtype=np.int32)

        # Diagnostics & mechanism metrics (Section 8.2, exact 6-way conservation)
        self.tail_steps_total: int = 0
        self.tail_steps_with_candidates: int = 0
        self.early_commit_count: int = 0
        self.explicit_wait_count: int = 0
        self.tail_machine_total_steps: int = 0
        self.tail_machine_proc_steps: int = 0
        self.tail_machine_idle_steps: int = 0
        self.tail_machine_transport_wait_steps: int = 0
        self.tail_machine_boundary_wait_steps: int = 0
        self.tail_machine_maint_steps: int = 0
        self.tail_machine_failure_steps: int = 0
        # Backward-compatible aliases (avail = proc + idle + transport_wait + boundary_wait)
        self.tail_machine_avail_steps: int = 0
        self.tail_machine_waiting_material_steps: int = 0
        self.last_tail_candidates: List[ReleaseCandidate] = []
        self.allow_multi_commit_per_step: bool = bool(config.get("allow_multi_commit_per_step", False))
        self.rewards: Dict[str, float] = {}

    def reset(self, *, options: dict):
        from System.FactoryInstance import FactoryInstance

        global_schedule = options["global_schedule"]
        self.scheduling_instance = options["scheduling_instance"]
        self.factory_instance = options.get("factory_instance") or FactoryInstance(
            seed=self.factory_instance_seed,
            n_machines=self.num_machines,
            n_transbots=self.num_transbots,
        )
        self.boundary_controller = options.get("boundary_controller") or BoundaryController(mode="strict")
        self.exogenous_rng = options.get("exogenous_rng", None)
        instance_id = int(options.get("instance_id", 0))
        seed = int(options.get("seed", 0))
        self.max_episode_time = float(
            options.get("max_episode_time", max(2000.0, 5.0 * float(global_schedule.makespan)))
        )

        self.window_plan = WindowPlan(global_schedule, time_window_size=self.time_window_size)
        self.event_log = EventLog(instance_id=instance_id, seed=seed, enabled=self.enable_event_log)
        self.ledger = OperationLedger(self.window_plan, event_log=self.event_log)

        # Ensure every Job object tracks global completion rather than single-window cutoff
        for job in self.scheduling_instance.jobs:
            job.n_p_ops_for_curr_tw = job.num_total_processing_operations
            job.n_ops_up_to_prev_tw = 0
            job.is_completed_for_current_time_window = False
            job.job_progress_for_current_time_window = 0.0

        self.current_time_before_step = 0.0
        self.current_time_after_step = 0.0
        self.decision_stage = 0
        self.machine_active_op = {}
        self.maintenance_cost_for_machines = np.zeros(self.num_machines, dtype=np.float32)
        self.maintenance_counts_for_machines = np.zeros(self.num_machines, dtype=np.int32)
        self.tail_steps_total = 0
        self.tail_steps_with_candidates = 0
        self.early_commit_count = 0
        self.explicit_wait_count = 0
        self.tail_machine_total_steps = 0
        self.tail_machine_proc_steps = 0
        self.tail_machine_idle_steps = 0
        self.tail_machine_transport_wait_steps = 0
        self.tail_machine_boundary_wait_steps = 0
        self.tail_machine_maint_steps = 0
        self.tail_machine_failure_steps = 0
        self.tail_machine_avail_steps = 0
        self.tail_machine_waiting_material_steps = 0
        self.boundary_decision_wall_s = 0.0
        self.boundary_decision_calls = 0
        self.tail_rho_t_sum = 0.0
        self.tail_rho_t_samples = 0
        self.last_tail_candidates = []
        self.rewards = {a: 0.0 for a in self.agents}

        self._refresh_window_view()
        self._maybe_run_boundary_controller()
        obs = {m_id: self._get_machine_obs(m_id) for m_id in self.machine_agents}
        return obs, {"current_decision_stage": self.decision_stage, "window": self.ledger.current_window}

    def snapshot(self) -> "CrossWindowEnv":
        """Create a fully isolated deep copy for paired branch rollout (Section 5.2)."""
        return copy.deepcopy(self)

    def _refresh_window_view(self) -> None:
        """Project OperationLedger state onto current-window view fields for frozen lower policies."""
        w = self.ledger.current_window
        if w >= self.window_plan.num_windows:
            self.remaining_operations = 0
            self.total_n_ops_for_curr_tw = 1
            return

        w_start_actual = self.ledger.window_actual_start.get(w, self.current_time_after_step)
        self.time_deviation = w_start_actual - self.window_plan.planned_start[w]
        self.initial_estimated_makespan = self.window_plan.planned_end[w] + self.time_deviation
        self.total_n_ops_for_curr_tw = max(1, len(self.window_plan.members[w]))
        self.remaining_operations = self.ledger.n_not_started_in_window(w)

        w_job_ops = self.window_plan.job_ops_in_window[w]
        for job in self.scheduling_instance.jobs:
            ops_in_w = w_job_ops.get(job.job_id)
            if not ops_in_w:
                job.job_progress_for_current_time_window = 1.0
            else:
                started_or_done = sum(
                    1 for k in ops_in_w if self.ledger.state[(job.job_id, k)] in ("running", "done")
                )
                job.job_progress_for_current_time_window = float(started_or_done) / float(len(ops_in_w))

    def _maybe_run_boundary_controller(self, forced_commit: Optional[Tuple[OpKey, int]] = None) -> Optional[ReleaseCandidate]:
        """Run upper-level cross-window release before machine observation assembly (Section 10).
        If forced_commit=(op_key, machine_id) is given (for paired branch A), commit that exact pair.
        """
        self.last_tail_candidates = []
        if not self.ledger.is_tail():
            return None

        self.tail_steps_total += 1
        t_bc0 = time.perf_counter()
        candidates = self.boundary_controller.enumerate_candidates(
            ledger=self.ledger,
            factory_instance=self.factory_instance,
            scheduling_instance=self.scheduling_instance,
            current_time=self.current_time_after_step,
        )
        self.last_tail_candidates = candidates
        if candidates:
            self.tail_steps_with_candidates += 1
            # Record live transport bottleneck intensity rho_T for Priority 2 analysis
            n_avail_agv = sum(
                1 for a in self.factory_instance.agv
                if a.agv_status in (0, 1) and not a.is_for_charging and a.current_task != -1
            )
            rem_t = [
                max(0.0, float(self.factory_instance.machines[mid].estimated_remaining_time_to_finish))
                for mid, ok in self.machine_active_op.items()
                if self.window_plan.owner.get(ok) == self.ledger.current_window
            ]
            h_tail = max(10.0, max(rem_t) if rem_t else 10.0)
            seen_ops = {}
            for c in candidates:
                if c.op_key not in seen_ops:
                    seen_ops[c.op_key] = c
            sum_tr = sum(c.est_unload_time + c.est_transport_time for c in seen_ops.values())
            self.tail_rho_t_sum += min(5.0, sum_tr / (max(0.5, float(n_avail_agv)) * h_tail + 1e-6))
            self.tail_rho_t_samples += 1

        chosen: Optional[ReleaseCandidate] = None
        if forced_commit is not None:
            f_op, f_m = forced_commit
            for c in candidates:
                if c.op_key == f_op and c.machine_id == f_m:
                    chosen = c
                    break
            if chosen is None:
                if self.event_log:
                    self.event_log.record(
                        time=self.current_time_after_step,
                        stage=0,
                        event_type="early_commit_rejected",
                        op=f_op,
                        resource=f"machine{f_m}",
                        reason="forced_commit_infeasible",
                        window=self.ledger.current_window,
                    )
                return None
        else:
            chosen = self.boundary_controller.select_action(
                candidates,
                context={
                    "env": self,
                    "time": self.current_time_after_step,
                    "window": self.ledger.current_window,
                },
            )

        if chosen is None:
            if candidates:
                self.explicit_wait_count += 1
                self.boundary_decision_wall_s += time.perf_counter() - t_bc0
                self.boundary_decision_calls += 1
            return None

        def _commit_one(c_obj: ReleaseCandidate) -> bool:
            j_id, k_id = c_obj.op_key
            m_id = c_obj.machine_id
            machine = self.factory_instance.machines[m_id]
            job = self.scheduling_instance.jobs[j_id]
            if (
                machine.machine_status != 0
                or machine.current_processing_task is not None
                or machine.current_maintenance_method is not None
                or job.assigned_machine is not None
                or job.job_status != 0
                or job.current_processing_operation != k_id
            ):
                if self.event_log:
                    self.event_log.record(
                        time=self.current_time_after_step,
                        stage=0,
                        event_type="early_commit_rejected",
                        op=c_obj.op_key,
                        resource=f"machine{m_id}",
                        reason="reverify_failed",
                        window=self.ledger.current_window,
                    )
                return False
            ok = self.ledger.commit(
                c_obj.op_key,
                m_id,
                time=self.current_time_after_step,
                is_early=True,
                stage=0,
            )
            if not ok:
                return False
            machine.current_processing_task = j_id
            job.assigned_to_machine(m_id)
            self.early_commit_count += 1
            return True

        if not _commit_one(chosen):
            return None

        # B3_all_open mode: continue committing remaining feasible idle machines in the same step
        if self.allow_multi_commit_per_step and forced_commit is None:
            while True:
                rem_cands = self.boundary_controller.enumerate_candidates(
                    ledger=self.ledger,
                    factory_instance=self.factory_instance,
                    scheduling_instance=self.scheduling_instance,
                    current_time=self.current_time_after_step,
                )
                if not rem_cands:
                    break
                nxt = self.boundary_controller.select_action(
                    rem_cands,
                    context={"env": self, "time": self.current_time_after_step, "window": self.ledger.current_window},
                )
                if nxt is None:
                    self.explicit_wait_count += 1
                    break
                if not _commit_one(nxt):
                    break

        if candidates:
            self.boundary_decision_wall_s += time.perf_counter() - t_bc0
            self.boundary_decision_calls += 1
        return chosen

    def force_early_commit_at_snapshot(self, op_key: OpKey, machine_id: int) -> bool:
        """Apply a single forced early commit on a cloned tail snapshot (Branch A in Section 5.2),
        then refresh machine observations so lower-level policies see the updated reservation.
        """
        chosen = self._maybe_run_boundary_controller(forced_commit=(op_key, machine_id))
        return chosen is not None

    # ------------------------------------------------------------------
    # Observation construction (compatible with original frozen policies)
    # ------------------------------------------------------------------
    def _is_job_eligible_for_machine(self, job, machine_index: int) -> bool:
        w = self.ledger.current_window
        if w >= self.window_plan.num_windows:
            return False
        k = job.current_processing_operation
        if k >= job.num_total_processing_operations:
            return False
        op_key = (job.job_id, k)
        if self.window_plan.owner.get(op_key) != w:
            return False
        if self.ledger.state[op_key] != "open":
            return False
        if job.assigned_machine is not None or job.job_progress >= 1.0:
            return False
        if float(job.arrival_time) > self.current_time_after_step:
            return False
        if job.operations_matrix[k, machine_index] <= 0:
            return False
        return True

    def _update_job_index_queue_for_machines(self, machine_index: int) -> None:
        job_scores = {}
        factory_graph = self.factory_instance.factory_graph
        unload_time_matrix = factory_graph.unload_transport_time_matrix
        location_map = factory_graph.location_index_map
        w = self.ledger.current_window
        w_jobs = self.window_plan.job_ops_in_window[w] if w < self.window_plan.num_windows else {}

        for job_id in w_jobs:
            this_job = self.scheduling_instance.jobs[job_id]
            if not self._is_job_eligible_for_machine(this_job, machine_index):
                job_scores[job_id] = -1e5
            else:
                k = this_job.current_processing_operation
                job_scores[job_id] = (
                    -(
                        this_job.operations_matrix[k, machine_index]
                        + unload_time_matrix[location_map[this_job.current_location], machine_index]
                    )
                    / (self.max_prcs_time + self.max_tspt_time)
                    - this_job.job_progress_for_current_time_window
                )

        ranked = sorted(job_scores.keys(), key=lambda j: job_scores[j], reverse=True)
        self.jobs_handled_by_machines[machine_index, :] = -1
        take = min(len(ranked), self.n_jobs_handled_by_machine)
        if take > 0:
            self.jobs_handled_by_machines[machine_index, :take] = ranked[:take]

    def _machine_kendall_tau(self, m1: int, m2: int) -> float:
        r1 = self.jobs_handled_by_machines[m1]
        r2 = self.jobs_handled_by_machines[m2]
        concordant, discordant = 0, 0
        for i, j in combinations(range(len(r1)), 2):
            d1 = r1[i] - r1[j]
            d2 = r2[i] - r2[j]
            if d1 * d2 > 0:
                concordant += 1
            elif d1 * d2 < 0:
                discordant += 1
        return (concordant - discordant) / (concordant + discordant) if (concordant + discordant) > 0 else 0.0

    def _find_top_n_similar_machines(self, m1: int):
        if self.n_neighbor_machines == 0:
            return []
        sims = np.full(self.num_machines, -1.0)
        for m2 in range(self.num_machines):
            if m2 != m1:
                sims[m2] = self._machine_kendall_tau(m1, m2)
        return np.argsort(sims)[-self.n_neighbor_machines:][::-1]

    def _get_machine_obs(self, machine_agent_id: str) -> dict:
        m_idx = int(machine_agent_id.lstrip("machine"))
        machine = self.factory_instance.machines[m_idx]

        mask = np.zeros((self.num_machine_actions,), dtype=np.int32)
        if machine.machine_status == 0:
            mask[self.n_jobs_handled_by_machine : self.n_jobs_handled_by_machine + 3] = 1
            mask[self.n_jobs_handled_by_machine + 4] = 1
        elif machine.machine_status in (1, 2):
            mask[self.n_jobs_handled_by_machine + 4] = 1
        elif machine.machine_status == 3:
            mask[self.n_jobs_handled_by_machine + 3 :] = 1

        if machine.reliability >= 0.8:
            mask[self.n_jobs_handled_by_machine : self.n_jobs_handled_by_machine + 4] = 0

        self._update_job_index_queue_for_machines(m_idx)

        job_features = np.full(
            (self.n_jobs_handled_by_machine, self.n_job_features_for_machine), -1.0, dtype=np.float32
        )

        if machine.current_processing_task is None and machine.machine_status != 3:
            factory_graph = self.factory_instance.factory_graph
            unload_time_matrix = factory_graph.unload_transport_time_matrix
            location_map = factory_graph.location_index_map
            w_start = self.ledger.window_actual_start.get(self.ledger.current_window, 0.0)

            for slot_idx, job_id in enumerate(self.jobs_handled_by_machines[m_idx]):
                if job_id < 0:
                    continue
                this_job = self.scheduling_instance.jobs[job_id]
                if not self._is_job_eligible_for_machine(this_job, m_idx):
                    continue
                k = this_job.current_processing_operation
                if this_job.job_status == 0:
                    rem_t = 0.0
                    prev_fin = this_job.scheduled_results[-1][3] if this_job.scheduled_results else w_start
                    wait_t = self.current_time_after_step - prev_fin
                elif this_job.job_status == 1:
                    prev_m = int(this_job.scheduled_results[-1][2].lstrip("machine"))
                    rem_t = self.factory_instance.machines[prev_m].estimated_remaining_time_to_finish
                    wait_t = 0.0
                else:
                    continue

                job_features[slot_idx] = [
                    job_id,
                    this_job.job_status,
                    this_job.job_progress_for_current_time_window,
                    rem_t,
                    this_job.operations_matrix[k, m_idx],
                    unload_time_matrix[location_map[this_job.current_location], m_idx],
                    wait_t,
                ]
                mask[slot_idx] = 1

        neighbor_feats = np.zeros(
            (self.n_neighbor_machines, self.n_neighbor_machines_features), dtype=np.float32
        )
        machines = self.factory_instance.machines
        for i, n_idx in enumerate(self._find_top_n_similar_machines(m_idx)):
            nm = machines[n_idx]
            neighbor_feats[i] = [
                nm.machine_id,
                nm.machine_status,
                -1 if nm.current_processing_task is None else nm.current_processing_task,
                nm.reliability,
                nm.estimated_remaining_time_to_finish,
                nm.cumulative_tasks,
            ]

        m_feats = np.array(
            [
                machine.machine_status,
                machine.reliability,
                -1 if machine.current_processing_task is None else machine.current_processing_task,
                machine.estimated_remaining_time_to_finish,
                machine.dummy_work_time / max(machine.dummy_total_time, 1.0),
                machine.cumulative_tasks,
                self.initial_estimated_makespan - self.current_time_after_step,
                self.remaining_operations,
            ],
            dtype=np.float32,
        )
        return {
            "action_mask": mask,
            "observation": {
                "job_features": job_features,
                "neighbor_machines_features": neighbor_feats,
                "machine_features": m_feats,
            },
        }

    def _get_transport_candidate_job_ids(self) -> List[int]:
        """Include BOTH current-window and early-committed next-window reserved jobs."""
        eligible = []
        for job in self.scheduling_instance.jobs:
            if job.assigned_machine is None or job.assigned_transbot is not None:
                continue
            if job.job_status in (2, 3):
                continue
            k = job.current_processing_operation
            if k >= job.num_total_processing_operations:
                continue
            op_key = (job.job_id, k)
            if self.ledger.state.get(op_key) != "reserved":
                continue
            eligible.append(job.job_id)
        return eligible

    def _update_job_index_queue_for_transbots(self, transbot_index: int) -> None:
        current_transbot = self.factory_instance.agv[transbot_index]
        graph = self.factory_instance.factory_graph
        loc_map = graph.location_index_map
        unload_mat = graph.unload_transport_time_matrix
        pd_points = graph.pickup_dropoff_points

        job_scores = {}
        for job_id in self._get_transport_candidate_job_ids():
            this_job = self.scheduling_instance.jobs[job_id]
            job_to_m = unload_mat[loc_map[this_job.current_location], this_job.assigned_machine]
            if job_to_m <= 0:
                continue
            j_coord = pd_points[this_job.current_location]
            t_to_j = abs(current_transbot.current_location[0] - j_coord[0]) + abs(
                current_transbot.current_location[1] - j_coord[1]
            )
            if this_job.job_status == 0:
                rem_t = 0.0
            elif this_job.job_status == 1:
                prev_m = int(this_job.scheduled_results[-1][2].lstrip("machine"))
                rem_t = self.factory_instance.machines[prev_m].estimated_remaining_time_to_finish
            else:
                continue
            job_scores[job_id] = (
                -1.0 * max(t_to_j, rem_t) / (self.max_prcs_time + self.max_tspt_time)
                - 1.0 * this_job.job_progress_for_current_time_window
            )

        ranked = sorted(job_scores.keys(), key=lambda j: job_scores[j], reverse=True)
        self.jobs_handled_by_transbots[transbot_index, :] = -1
        take = min(len(ranked), self.n_jobs_handled_by_transbot)
        if take > 0:
            self.jobs_handled_by_transbots[transbot_index, :take] = ranked[:take]

    def _transbot_kendall_tau(self, t1: int, t2: int) -> float:
        r1 = self.jobs_handled_by_transbots[t1]
        r2 = self.jobs_handled_by_transbots[t2]
        concordant, discordant = 0, 0
        for i, j in combinations(range(len(r1)), 2):
            d1 = r1[i] - r1[j]
            d2 = r2[i] - r2[j]
            if d1 * d2 > 0:
                concordant += 1
            elif d1 * d2 < 0:
                discordant += 1
        return (concordant - discordant) / (concordant + discordant) if (concordant + discordant) > 0 else 0.0

    def _find_top_n_similar_transbots(self, t1: int):
        if self.n_neighbor_transbots == 0:
            return []
        sims = np.full(self.num_transbots, -1.0)
        for t2 in range(self.num_transbots):
            if t2 != t1:
                sims[t2] = self._transbot_kendall_tau(t1, t2)
        return np.argsort(sims)[-self.n_neighbor_transbots:][::-1]

    def _get_transbot_obs(self, transbot_agent_id: str) -> dict:
        t_idx = int(transbot_agent_id.lstrip("transbot"))
        transbot = self.factory_instance.agv[t_idx]

        mask = np.zeros((self.num_transbot_actions,), dtype=np.int32)
        if transbot.agv_status in (0, 1):
            mask[self.n_jobs_handled_by_transbot :] = 1
        elif transbot.agv_status in (2, 3):
            mask[self.n_jobs_handled_by_transbot + 1] = 1
        elif transbot.agv_status == 4:
            mask[self.n_jobs_handled_by_transbot] = 1

        if transbot.battery.soc >= 0.8:
            mask[self.n_jobs_handled_by_transbot] = 0

        self._update_job_index_queue_for_transbots(t_idx)

        job_features = np.full(
            (self.n_jobs_handled_by_transbot, self.n_job_features_for_transbot), -1.0, dtype=np.float32
        )

        if transbot.agv_status in (0, 1):
            graph = self.factory_instance.factory_graph
            loc_map = graph.location_index_map
            unload_mat = graph.unload_transport_time_matrix
            pd_points = graph.pickup_dropoff_points
            w_start = self.ledger.window_actual_start.get(self.ledger.current_window, 0.0)

            for slot_idx, job_id in enumerate(self.jobs_handled_by_transbots[t_idx]):
                if job_id < 0:
                    continue
                job = self.scheduling_instance.jobs[job_id]
                if job.job_status in (2, 3) or job.assigned_machine is None or job.assigned_transbot is not None:
                    continue
                if unload_mat[loc_map[job.current_location], job.assigned_machine] <= 0:
                    continue
                j_coord = pd_points[job.current_location]
                t_to_j = abs(transbot.current_location[0] - j_coord[0]) + abs(
                    transbot.current_location[1] - j_coord[1]
                )
                if job.job_status == 0:
                    rem_t = 0.0
                    prev_fin = job.scheduled_results[-1][3] if job.scheduled_results else w_start
                    wait_t = self.current_time_after_step - prev_fin
                elif job.job_status == 1:
                    prev_m = int(job.scheduled_results[-1][2].lstrip("machine"))
                    rem_t = self.factory_instance.machines[prev_m].estimated_remaining_time_to_finish
                    wait_t = 0.0
                else:
                    continue

                job_features[slot_idx] = [
                    job_id,
                    job.job_status,
                    job.job_progress_for_current_time_window,
                    rem_t,
                    j_coord[0],
                    j_coord[1],
                    t_to_j,
                    wait_t,
                ]
                if not transbot.is_for_charging and not transbot.finish_unload:
                    mask[slot_idx] = 1

        neighbor_feats = np.zeros(
            (self.n_neighbor_transbots, self.n_neighbor_transbots_features), dtype=np.float32
        )
        for i, n_idx in enumerate(self._find_top_n_similar_transbots(t_idx)):
            tk = self.factory_instance.agv[n_idx]
            neighbor_feats[i] = [
                tk.agv_id,
                tk.agv_status,
                -1 if tk.current_task is None else tk.current_task,
                tk.current_location[0],
                tk.current_location[1],
                tk.battery.soc,
                tk.estimated_remaining_time_to_finish,
                tk.cumulative_tasks,
            ]

        t_feats = np.array(
            [
                transbot.agv_status,
                -1 if transbot.current_task is None else transbot.current_task,
                transbot.current_location[0],
                transbot.current_location[1],
                transbot.battery.soc,
                transbot.estimated_remaining_time_to_finish,
                transbot.t_since_prev_r,
                transbot.dummy_work_time / max(transbot.dummy_total_time, 1.0),
                transbot.cumulative_tasks,
                self.initial_estimated_makespan - self.current_time_after_step,
                self.remaining_operations,
            ],
            dtype=np.float32,
        )
        return {
            "action_mask": mask,
            "observation": {
                "job_features": job_features,
                "neighbor_transbots_features": neighbor_feats,
                "transbot_features": t_feats,
            },
        }

    # ------------------------------------------------------------------
    # Step & Physical Execution
    # ------------------------------------------------------------------
    def _shuffle(self, tag: str, items):
        if self.exogenous_rng is not None:
            return self.exogenous_rng.shuffle_items(
                int(self.current_time_after_step), self.decision_stage, tag, items
            )
        out = list(items)
        random.shuffle(out)
        return out

    def step(self, action_dict: Dict[str, int]):
        observations, terminated, truncated = {}, {}, {}
        shuffled_items = self._shuffle("actions", list(action_dict.items()))

        if self.decision_stage == 0:
            for agent_id, action in shuffled_items:
                m_idx = int(agent_id.lstrip("machine"))
                self._handle_machine_action(m_idx, int(action))

            for t_id in self.transbot_agents:
                observations[t_id] = self._get_transbot_obs(t_id)

            self.decision_stage = 1
            for a in self.agents:
                terminated[a] = False
                truncated[a] = False
            terminated["__all__"] = False
            truncated["__all__"] = False
            return observations, self.rewards, terminated, truncated, {
                "current_decision_stage": self.decision_stage,
                "window": self.ledger.current_window,
            }

        # Stage 1: Transbot decisions + 1 unit physical simulation
        is_tail_before_step = self.ledger.is_tail()
        # Capture pre-step machine work/maint/fault counters for exact 6-way time conservation (P0-1)
        pre_work_time = [float(m.dummy_work_time) for m in self.factory_instance.machines]
        pre_status = [int(m.machine_status) for m in self.factory_instance.machines]

        self.current_time_after_step += 1.0

        for agent_id, action in shuffled_items:
            t_idx = int(agent_id.lstrip("transbot"))
            self._handle_transbot_action(t_idx, int(action))

        for m_id in self._shuffle("step_machines", self.machine_agents):
            self._step_a_machine_for_one_step(int(m_id.lstrip("machine")))

        for t_id in self._shuffle("step_transbots", self.transbot_agents):
            self._step_a_transbot_for_one_step(int(t_id.lstrip("transbot")))

        # Exact 6-way tail resource accounting: T_total = T_proc + T_idle + T_trans_wait + T_bound_wait + T_maint + T_fail
        if is_tail_before_step:
            for m_idx, m in enumerate(self.factory_instance.machines):
                self.tail_machine_total_steps += 1
                did_process = (float(m.dummy_work_time) - pre_work_time[m_idx]) > 0.5
                if did_process:
                    self.tail_machine_proc_steps += 1
                    self.tail_machine_avail_steps += 1
                elif pre_status[m_idx] == 2 or m.machine_status == 2:
                    self.tail_machine_maint_steps += 1
                elif pre_status[m_idx] == 3 or m.machine_status == 3:
                    self.tail_machine_failure_steps += 1
                else:
                    # Machine was idle during this physical unit
                    self.tail_machine_avail_steps += 1
                    if m.current_processing_task is None:
                        self.tail_machine_idle_steps += 1
                    else:
                        j = self.scheduling_instance.jobs[m.current_processing_task]
                        op_key = (j.job_id, j.current_processing_operation)
                        is_barrier_blocked = (
                            self.block_early_processing
                            and j.current_location == m.location
                            and j.job_status == 0
                            and self.window_plan.owner.get(op_key) != self.ledger.current_window
                        )
                        if is_barrier_blocked:
                            # Job already at machine and genuinely blocked by strict window barrier (B4 transport-only)
                            self.tail_machine_boundary_wait_steps += 1
                        else:
                            self.tail_machine_transport_wait_steps += 1
                        self.tail_machine_waiting_material_steps += 1
            # Exact conservation invariant (P0-1 / R2-M1)
            assert (
                self.tail_machine_proc_steps
                + self.tail_machine_idle_steps
                + self.tail_machine_transport_wait_steps
                + self.tail_machine_boundary_wait_steps
                + self.tail_machine_maint_steps
                + self.tail_machine_failure_steps
            ) == self.tail_machine_total_steps, "6-way tail resource time conservation violated!"

        self.current_time_before_step = self.current_time_after_step

        # Advance windows ONLY after all same-timestamp events have been written to ledger
        self.ledger.advance_windows(self.current_time_after_step)
        if self.check_invariants_each_step:
            self.ledger.check_invariants()

        is_done = self.ledger.is_all_done()
        is_trunc = (not is_done) and (self.current_time_after_step >= self.max_episode_time)

        self._refresh_window_view()
        self.decision_stage = 0

        if not is_done and not is_trunc:
            self._maybe_run_boundary_controller()
            for m_id in self.machine_agents:
                observations[m_id] = self._get_machine_obs(m_id)
        else:
            for m_id in self.machine_agents:
                observations[m_id] = self._get_machine_obs(m_id)
            for t_id in self.transbot_agents:
                observations[t_id] = self._get_transbot_obs(t_id)

        for a in self.agents:
            terminated[a] = is_done
            truncated[a] = is_trunc
        terminated["__all__"] = is_done
        truncated["__all__"] = is_trunc

        return observations, self.rewards, terminated, truncated, {
            "current_decision_stage": self.decision_stage,
            "window": self.ledger.current_window,
            "is_tail": self.ledger.is_tail(),
        }

    def _handle_machine_action(self, m_idx: int, action: int) -> None:
        machine = self.factory_instance.machines[m_idx]
        if 0 <= action < self.n_jobs_handled_by_machine:
            job_id = int(self.jobs_handled_by_machines[m_idx][action])
            if job_id < 0 or machine.current_processing_task is not None:
                return
            job = self.scheduling_instance.jobs[job_id]
            if not self._is_job_eligible_for_machine(job, m_idx):
                return
            op_key = (job_id, job.current_processing_operation)
            if self.ledger.commit(op_key, m_idx, time=self.current_time_after_step, is_early=False, stage=0):
                machine.current_processing_task = job_id
                job.assigned_to_machine(m_idx)
        elif self.n_jobs_handled_by_machine <= action < self.n_jobs_handled_by_machine + 4:
            if machine.machine_status in (1, 2):
                return
            maint_method = action - self.n_jobs_handled_by_machine
            if machine.machine_status == 0 and maint_method == 3:
                return
            if machine.machine_status == 3 and maint_method != 3:
                return
            machine.current_maintenance_method = maint_method

    def _handle_transbot_action(self, t_idx: int, action: int) -> None:
        transbot = self.factory_instance.agv[t_idx]
        if 0 <= action < self.n_jobs_handled_by_transbot:
            job_id = int(self.jobs_handled_by_transbots[t_idx][action])
            if job_id < 0:
                return
            if transbot.agv_status not in (0, 1) or transbot.is_for_charging or transbot.current_task == -1:
                return
            job = self.scheduling_instance.jobs[job_id]
            if job.job_status in (2, 3) or job.assigned_machine is None or job.assigned_transbot is not None:
                return
            loc_map = self.factory_instance.factory_graph.location_index_map
            if self.factory_instance.factory_graph.unload_transport_time_matrix[
                loc_map[job.current_location], job.assigned_machine
            ] <= 0:
                return

            if transbot.current_task is not None and transbot.current_task != job_id:
                old_job = self.scheduling_instance.jobs[transbot.current_task]
                old_job.assigned_transbot = None
                if transbot.agv_status == 1:
                    transbot.finish_unload_transporting(finish_time=self.current_time_before_step)
            transbot.current_task = job_id
            transbot.t_since_choose_job = self.current_time_before_step
            job.assigned_to_transbot(t_idx)

        elif action == self.n_jobs_handled_by_transbot:
            if transbot.agv_status not in (0, 1, 4):
                return
            if transbot.current_task is not None and transbot.current_task >= 0:
                old_job = self.scheduling_instance.jobs[transbot.current_task]
                old_job.assigned_transbot = None
                if transbot.agv_status == 1:
                    transbot.finish_unload_transporting(finish_time=self.current_time_before_step)
            transbot.current_task = -1

    def _on_op_finish(self, m_idx: int, machine, job) -> None:
        op_key = self.machine_active_op.pop(m_idx)
        if self.exogenous_rng is not None:
            with self.exogenous_rng.scoped_rng("m_shock", int(self.current_time_after_step), m_idx):
                machine.finish_processing(finish_time=self.current_time_after_step)
        else:
            machine.finish_processing(finish_time=self.current_time_after_step)
        job.finish_processing(finish_time=self.current_time_after_step)
        self.ledger.mark_done(op_key, m_idx, time=self.current_time_after_step)

    def _step_a_machine_for_one_step(self, m_idx: int) -> None:
        machine = self.factory_instance.machines[m_idx]

        if machine.machine_status == 0:
            if machine.current_maintenance_method is not None:
                machine.start_maintenance(start_time=self.current_time_before_step)
                self.maintenance_cost_for_machines[m_idx] += self.maintenance_costs[
                    machine.current_maintenance_method
                ]
                self.maintenance_counts_for_machines[m_idx] += 1
                machine.update_maintenance_process()
                if self.current_time_after_step >= machine.start_time_of_the_task + machine.actual_processing_duration:
                    machine.finish_maintenance(finish_time=self.current_time_after_step)

            elif machine.current_processing_task is not None:
                job = self.scheduling_instance.jobs[machine.current_processing_task]
                if job.job_status == 0 and job.current_location == machine.location:
                    op_id = job.current_processing_operation
                    op_key = (job.job_id, op_id)
                    if not self.ledger.predecessor_done(op_key):
                        machine.update_waiting_process()
                        return
                    # B4 (transport-only): hold off starting early-committed op until formal handover
                    if (
                        self.block_early_processing
                        and self.window_plan.owner[op_key] > self.ledger.current_window
                    ):
                        machine.update_waiting_process()
                        return
                    proc_dur = job.operations_matrix[op_id, m_idx]
                    est_dur = int(proc_dur / machine.reliability)
                    if self.exogenous_rng is not None:
                        raw_noise = self.exogenous_rng.processing_noise(
                            job.job_id, op_id, m_idx, noise_half_width=self.noise_half_width
                        )
                    else:
                        raw_noise = random.randint(-self.noise_half_width, self.noise_half_width)
                    noise = int(raw_noise / machine.reliability)
                    actual_dur = max(1, est_dur + noise)

                    # Cache op_key BEFORE job.start_processing() increments current_processing_operation
                    self.machine_active_op[m_idx] = op_key
                    self.ledger.mark_running(op_key, m_idx, time=self.current_time_before_step)

                    job.start_processing(start_time=self.current_time_before_step, estimated_duration=est_dur)
                    machine.start_processing(
                        start_time=self.current_time_before_step,
                        estimated_processing_duration=est_dur,
                        actual_processing_duration=actual_dur,
                    )
                    job.update_processing()
                    if self.exogenous_rng is not None:
                        with self.exogenous_rng.scoped_rng("m_deg", int(self.current_time_after_step), m_idx):
                            machine.update_degradation_process()
                    else:
                        machine.update_degradation_process()

                    if self.current_time_after_step >= machine.start_time_of_the_task + machine.actual_processing_duration:
                        self._on_op_finish(m_idx, machine, job)
                else:
                    machine.update_waiting_process()
            else:
                machine.update_waiting_process()

        elif machine.machine_status == 1:
            job = self.scheduling_instance.jobs[machine.current_processing_task]
            job.update_processing()
            if self.exogenous_rng is not None:
                with self.exogenous_rng.scoped_rng("m_deg", int(self.current_time_after_step), m_idx):
                    machine.update_degradation_process()
            else:
                machine.update_degradation_process()
            if self.current_time_after_step >= machine.start_time_of_the_task + machine.actual_processing_duration:
                self._on_op_finish(m_idx, machine, job)

        elif machine.machine_status == 2:
            machine.update_maintenance_process()
            if self.current_time_after_step >= machine.start_time_of_the_task + machine.actual_processing_duration:
                machine.finish_maintenance(finish_time=self.current_time_after_step)

        elif machine.machine_status == 3:
            if machine.current_maintenance_method is not None:
                machine.start_maintenance(start_time=self.current_time_before_step)
                self.maintenance_cost_for_machines[m_idx] += self.maintenance_costs[
                    machine.current_maintenance_method
                ]
                self.maintenance_counts_for_machines[m_idx] += 1
                machine.update_maintenance_process()
            else:
                machine.update_waiting_process()

    def _nearest_charging_station_loc(self, tb):
        graph = self.factory_instance.factory_graph
        if self.exogenous_rng is not None:
            with self.exogenous_rng.scoped_rng("cs_tie", int(self.current_time_after_step), tb.agv_id):
                cs_name = graph.nearest_charging_station(tb.current_location)
        else:
            cs_name = graph.nearest_charging_station(tb.current_location)
        return graph.pickup_dropoff_points[cs_name]

    def _step_a_transbot_for_one_step(self, t_idx: int) -> None:
        from local_realtime_scheduling.Environment.path_planning import a_star_search

        tb = self.factory_instance.agv[t_idx]
        graph = self.factory_instance.factory_graph

        if tb.agv_status == 0:
            if tb.current_task is not None:
                if tb.current_task == -1:
                    cs_loc = self._nearest_charging_station_loc(tb)
                    dist = abs(tb.current_location[0] - cs_loc[0]) + abs(tb.current_location[1] - cs_loc[1])
                    if dist > 0:
                        path = a_star_search(graph=graph, start=tb.current_location, goal=cs_loc)
                        tb.start_unload_transporting(
                            target_location=cs_loc, unload_path=path, start_time=self.current_time_before_step
                        )
                        self._handle_transbot_unload_move(tb)
                    else:
                        tb.start_charging(start_time=self.current_time_before_step)
                        tb.update_charging_process()
                        if tb.charging_time <= 0:
                            tb.finish_charging(finish_time=self.current_time_after_step)
                else:
                    job = self.scheduling_instance.jobs[tb.current_task]
                    j_loc = graph.pickup_dropoff_points[job.current_location]
                    m_loc = graph.pickup_dropoff_points[self.factory_instance.machines[job.assigned_machine].location]
                    dist = abs(tb.current_location[0] - j_loc[0]) + abs(tb.current_location[1] - j_loc[1])
                    if dist == 0:
                        if job.job_status == 0:
                            if job.scheduled_results and self.current_time_before_step < job.scheduled_results[-1][3]:
                                tb.idling_process()
                            else:
                                loaded_path = a_star_search(graph=graph, start=j_loc, goal=m_loc)
                                op_key = (job.job_id, job.current_processing_operation)
                                self.ledger.mark_in_transit(op_key, tb.agv_id, time=self.current_time_before_step)
                                tb.start_loaded_transporting(
                                    target_location=m_loc, loaded_path=loaded_path, start_time=self.current_time_before_step
                                )
                                job.start_transporting(
                                    start_time=self.current_time_before_step, estimated_duration=len(loaded_path)
                                )
                                self._handle_transbot_loaded_move(tb)
                        else:
                            tb.idling_process()
                    else:
                        unload_path = a_star_search(graph=graph, start=tb.current_location, goal=j_loc)
                        tb.start_unload_transporting(
                            target_location=j_loc, unload_path=unload_path, start_time=self.current_time_before_step
                        )
                        self._handle_transbot_unload_move(tb)
            else:
                tb.idling_process()

        elif tb.agv_status == 1:
            if tb.congestion_time >= 4.0 and len(tb.current_path) > 0:
                if tb.is_for_charging:
                    goal = self._nearest_charging_station_loc(tb)
                else:
                    goal = graph.pickup_dropoff_points[self.scheduling_instance.jobs[tb.current_task].current_location]
                tb.current_path = a_star_search(graph=graph, start=tb.current_location, goal=goal)
            self._handle_transbot_unload_move(tb)

        elif tb.agv_status == 2:
            if tb.congestion_time >= 4.0 and len(tb.current_path) > 0:
                m_loc = self.factory_instance.machines[
                    self.scheduling_instance.jobs[tb.current_task].assigned_machine
                ].location
                goal = graph.pickup_dropoff_points[m_loc]
                tb.current_path = a_star_search(graph=graph, start=tb.current_location, goal=goal)
            self._handle_transbot_loaded_move(tb)

        elif tb.agv_status == 3:
            tb.update_charging_process()
            if tb.charging_time <= 0:
                tb.finish_charging(finish_time=self.current_time_after_step)

        elif tb.agv_status == 4:
            if tb.current_task is not None and tb.current_task >= 0:
                self.scheduling_instance.jobs[tb.current_task].assigned_transbot = None
            tb.current_task = -1
            cs_loc = self._nearest_charging_station_loc(tb)
            unload_path = a_star_search(graph=graph, start=tb.current_location, goal=cs_loc)
            tb.start_unload_transporting(
                target_location=cs_loc, unload_path=unload_path, start_time=self.current_time_before_step
            )
            self._handle_transbot_unload_move(tb)

    def _transbot_move_to_next(self, tb, next_loc, load: int) -> None:
        tb.congestion_time = 0.0
        direction = (next_loc[0] - tb.current_location[0], next_loc[1] - tb.current_location[1])
        self.factory_instance.factory_graph.set_walkable(location=tb.current_location)
        tb.moving_one_step(direction=direction, load=load)
        if load > 0:
            self.scheduling_instance.jobs[tb.current_task].update_transporting(current_location=tb.current_location)

    def _move_to_another_walkable(self, tb, occupied_loc, load: int) -> None:
        graph = self.factory_instance.factory_graph
        alt_dir = graph.check_adjacent_positions_walkable(
            current_location=tb.current_location, occupied_location=occupied_loc
        )
        if alt_dir is None:
            tb.congestion_time += 1.0
            tb.moving_one_step(direction=(0, 0), load=load)
            if load > 0:
                self.scheduling_instance.jobs[tb.current_task].update_transporting(current_location=tb.current_location)
        else:
            tb.congestion_time = 0.0
            tb.current_path.insert(0, tb.current_location)
            graph.set_walkable(location=tb.current_location)
            tb.moving_one_step(direction=alt_dir, load=load)
            if load > 0:
                self.scheduling_instance.jobs[tb.current_task].update_transporting(current_location=tb.current_location)
            graph.set_obstacle(location=tb.current_location)

    def _ensure_walkable_path(self, tb) -> bool:
        from local_realtime_scheduling.Environment.path_planning import a_star_search

        if len(tb.current_path) > 0:
            return True
        graph = self.factory_instance.factory_graph
        if tb.agv_status == 1:
            if tb.is_for_charging:
                goal = graph.pickup_dropoff_points[graph.nearest_charging_station(tb.current_location)]
            else:
                goal = graph.pickup_dropoff_points[self.scheduling_instance.jobs[tb.current_task].current_location]
        elif tb.agv_status == 2:
            m_loc = self.factory_instance.machines[
                self.scheduling_instance.jobs[tb.current_task].assigned_machine
            ].location
            goal = graph.pickup_dropoff_points[m_loc]
        else:
            return False
        replan = a_star_search(graph=graph, start=tb.current_location, goal=goal)
        if replan:
            tb.current_path = replan
            return True
        return False

    def _handle_transbot_unload_move(self, tb) -> None:
        from local_realtime_scheduling.Environment.path_planning import a_star_search

        graph = self.factory_instance.factory_graph
        if self._ensure_walkable_path(tb):
            next_loc = tb.current_path[0]
            if graph.is_walkable(x=next_loc[0], y=next_loc[1]):
                del tb.current_path[0]
                self._transbot_move_to_next(tb, next_loc, load=0)
                if tb.current_location == tb.target_location:
                    if tb.current_task >= 0:
                        job = self.scheduling_instance.jobs[tb.current_task]
                        j_loc = graph.pickup_dropoff_points[job.current_location]
                        m_loc = graph.pickup_dropoff_points[self.factory_instance.machines[job.assigned_machine].location]
                        tb.finish_unload_transporting(finish_time=self.current_time_after_step)
                        if job.job_status == 0:
                            loaded_path = a_star_search(graph=graph, start=j_loc, goal=m_loc)
                            op_key = (job.job_id, job.current_processing_operation)
                            self.ledger.mark_in_transit(op_key, tb.agv_id, time=self.current_time_after_step)
                            tb.start_loaded_transporting(
                                target_location=m_loc, loaded_path=loaded_path, start_time=self.current_time_after_step
                            )
                            job.start_transporting(
                                start_time=self.current_time_after_step, estimated_duration=len(loaded_path)
                            )
                    elif tb.current_task == -1:
                        tb.finish_unload_transporting(finish_time=self.current_time_after_step)
                        tb.start_charging(start_time=self.current_time_after_step)
                else:
                    graph.set_obstacle(location=tb.current_location)
            else:
                if tb.congestion_time > 1:
                    self._move_to_another_walkable(tb, next_loc, load=0)
                else:
                    tb.congestion_time += 1.0
                    tb.moving_one_step(direction=(0, 0), load=0)
        else:
            tb.congestion_time += 1.0
            tb.moving_one_step(direction=(0, 0), load=0)

    def _handle_transbot_loaded_move(self, tb) -> None:
        graph = self.factory_instance.factory_graph
        if self._ensure_walkable_path(tb):
            next_loc = tb.current_path[0]
            if graph.is_walkable(x=next_loc[0], y=next_loc[1]):
                del tb.current_path[0]
                self._transbot_move_to_next(tb, next_loc, load=1)
                if tb.current_location == tb.target_location:
                    job = self.scheduling_instance.jobs[tb.current_task]
                    op_key = (job.job_id, job.current_processing_operation)
                    job.finish_transporting(
                        finish_time=self.current_time_after_step,
                        current_location=f"machine_{job.assigned_machine}",
                    )
                    self.ledger.mark_arrived(op_key, tb.agv_id, time=self.current_time_after_step)
                    tb.finish_loaded_transporting(finish_time=self.current_time_after_step)
                    tb.t_since_prev_r = 0.0
                else:
                    graph.set_obstacle(location=tb.current_location)
            else:
                if tb.congestion_time > 1:
                    self._move_to_another_walkable(tb, next_loc, load=1)
                else:
                    tb.congestion_time += 1.0
                    tb.moving_one_step(direction=(0, 0), load=1)
                    self.scheduling_instance.jobs[tb.current_task].update_transporting(
                        current_location=tb.current_location
                    )
        else:
            tb.congestion_time += 1.0
            tb.moving_one_step(direction=(0, 0), load=1)
            self.scheduling_instance.jobs[tb.current_task].update_transporting(current_location=tb.current_location)
