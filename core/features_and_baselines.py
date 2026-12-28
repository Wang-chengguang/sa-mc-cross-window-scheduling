"""Candidate feature extractor (Section 5.1) and B1-B5 baseline controllers (Section 8.1)."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from core.boundary_controller import BoundaryController, ReleaseCandidate

FEATURE_NAMES = [
    # Current window summary (4)
    "w_in_process_ratio",
    "w_rem_time_max_norm",
    "w_rem_time_mean_norm",
    "w_machine_idle_ratio",
    # Job & machine (6)
    "cand_est_proc_norm",
    "cand_alt_machines_norm",
    "cand_rem_chain_norm",
    "cand_machine_reliability",
    "cand_machine_util",
    "cand_op_progress",
    # Transport (4)
    "cand_est_unload_norm",
    "cand_est_loaded_norm",
    "shop_avail_agv_ratio",
    "cand_soc_margin",
    # Opportunity cost / next-window contention (4)
    "opp_next_w_fastest_load_norm",
    "opp_competing_ops_norm",
    "opp_max_competing_chain_norm",
    "opp_spillover_norm",
]


def _current_window_running_rem_times(env) -> List[float]:
    """Estimated remaining times of currently running operations in the active window.
    Strictly uses machine.estimated_remaining_time_to_finish (never true sampled duration).
    """
    w = env.ledger.current_window
    rem_times = []
    for m_id, op_key in env.machine_active_op.items():
        if env.window_plan.owner.get(op_key) == w:
            rem_times.append(max(0.0, float(env.factory_instance.machines[m_id].estimated_remaining_time_to_finish)))
    return rem_times


def _compute_opportunity_cost_stats(env, cand: ReleaseCandidate, max_tail_rem: float) -> Tuple[float, int, float, float]:
    """Compute opportunity-cost indicators strictly from next-window open ops & known routing."""
    tau = float(env.time_window_size)
    m_id = cand.machine_id
    next_w = env.ledger.plan.next_window(env.ledger.current_window)
    if next_w is None:
        return 0.0, 0, 0.0, 0.0

    est_total_dur = cand.est_unload_time + cand.est_transport_time + cand.est_proc_time
    occupy_end_rel = est_total_dur  # relative to current time t
    spillover = (est_total_dur - max_tail_rem) / tau

    fastest_load = 0.0
    competing_count = 0
    max_competing_chain = 0.0
    jobs = env.scheduling_instance.jobs

    for op_key in env.ledger.plan.members[next_w]:
        if op_key == cand.op_key or env.ledger.state[op_key] != "open":
            continue
        j_id, k_id = op_key
        job = jobs[j_id]
        row = job.operations_matrix[k_id]
        if row[m_id] <= 0:
            continue
        valid_times = np.sort(row[row > 0])
        if len(valid_times) == 0:
            continue
        best_t = float(valid_times[0])
        second_t = float(valid_times[1]) if len(valid_times) > 1 else best_t + 100.0
        if float(row[m_id]) <= best_t + 1e-6:
            fastest_load += best_t
            # Estimate when this competing op becomes ready (relative to t)
            if k_id == 0:
                ready_rel = max(0.0, float(job.arrival_time) - env.current_time_after_step)
            else:
                prev_state = env.ledger.state[(j_id, k_id - 1)]
                if prev_state == "done":
                    ready_rel = 0.0
                elif prev_state == "running":
                    prev_m = env.ledger.op_machine.get((j_id, k_id - 1))
                    ready_rel = (
                        max(0.0, float(env.factory_instance.machines[prev_m].estimated_remaining_time_to_finish))
                        if prev_m is not None
                        else max_tail_rem
                    )
                else:
                    ready_rel = max_tail_rem

            # Bottleneck competition: second-best machine is slower by >= 5 steps and op ready before occupy_end
            if (second_t - best_t) >= 5.0 and ready_rel < occupy_end_rel:
                # Compute remaining chain of competing op
                comp_chain = 0.0
                for idx in range(k_id, job.num_total_processing_operations):
                    r = job.operations_matrix[idx]
                    v = r[r > 0]
                    if len(v) > 0:
                        comp_chain += float(v.min())
                if comp_chain > cand.remaining_chain_time:
                    competing_count += 1
                    if comp_chain > max_competing_chain:
                        max_competing_chain = comp_chain

    return fastest_load / tau, competing_count, max_competing_chain / tau, spillover


def extract_candidate_features(env, cand: ReleaseCandidate) -> np.ndarray:
    """Return 18-dim normalized feature vector for (state, candidate)."""
    tau = float(env.time_window_size)
    rem_times = _current_window_running_rem_times(env)
    n_running = len(rem_times)
    max_rem = max(rem_times) if rem_times else 0.0
    mean_rem = float(np.mean(rem_times)) if rem_times else 0.0
    n_idle_m = sum(1 for m in env.factory_instance.machines if m.machine_status == 0 and m.current_processing_task is None)
    n_avail_agv = sum(
        1 for a in env.factory_instance.agv if a.agv_status in (0, 1) and not a.is_for_charging and a.current_task != -1
    )

    j_id, k_id = cand.op_key
    job = env.scheduling_instance.jobs[j_id]
    machine = env.factory_instance.machines[cand.machine_id]
    n_compat = int(np.sum(job.operations_matrix[k_id] > 0))

    fastest_load_norm, comp_cnt, max_comp_chain_norm, spillover_norm = _compute_opportunity_cost_stats(
        env, cand, max_rem
    )

    return np.array(
        [
            n_running / max(1.0, float(env.num_machines)),
            max_rem / tau,
            mean_rem / tau,
            n_idle_m / max(1.0, float(env.num_machines)),
            cand.est_proc_time / max(1.0, float(env.max_prcs_time)),
            n_compat / max(1.0, float(env.num_machines)),
            cand.remaining_chain_time / tau,
            float(machine.reliability),
            float(machine.dummy_work_time) / max(float(machine.dummy_total_time), 1.0),
            float(k_id) / max(1.0, float(job.num_total_processing_operations)),
            cand.est_unload_time / max(1.0, float(env.max_tspt_time)),
            cand.est_transport_time / max(1.0, float(env.max_tspt_time)),
            n_avail_agv / max(1.0, float(env.num_transbots)),
            float(cand.min_feasible_soc_margin),
            fastest_load_norm,
            comp_cnt / 10.0,
            max_comp_chain_norm,
            spillover_norm,
        ],
        dtype=np.float32,
    )


def make_baseline_controller(name: str, max_candidates: int = 8) -> Tuple[BoundaryController, dict]:
    """Factory returning (BoundaryController, extra_env_config) for B1-B5 baselines."""
    if name == "B1_strict":
        return BoundaryController(mode="strict", max_candidates=max_candidates), {"block_early_processing": False}

    if name in ("B2_overlap_30", "B2_overlap_60"):
        thresh = 30.0 if name == "B2_overlap_30" else 60.0

        def _b2_scorer(pool: List[ReleaseCandidate], ctx: dict) -> Optional[ReleaseCandidate]:
            env = ctx["env"]
            rem_times = _current_window_running_rem_times(env)
            max_rem = max(rem_times) if rem_times else 0.0
            if max_rem >= thresh:
                return None
            return min(
                pool,
                key=lambda c: (c.est_proc_time + c.est_transport_time + c.est_unload_time, c.op_key, c.machine_id),
            )

        return BoundaryController(mode="custom", max_candidates=max_candidates, scorer=_b2_scorer), {
            "block_early_processing": False
        }

    if name == "B3_all_open":
        return BoundaryController(mode="spt", max_candidates=999), {
            "block_early_processing": False,
            "allow_multi_commit_per_step": True,
        }

    if name == "B7_no_window":
        return BoundaryController(mode="strict", max_candidates=max_candidates), {
            "block_early_processing": False,
            "time_window_size": 10**9,
        }

    if name == "B4_transport_only":
        return BoundaryController(mode="spt", max_candidates=max_candidates), {"block_early_processing": True}

    if name == "B5_spt":
        return BoundaryController(mode="spt", max_candidates=max_candidates), {"block_early_processing": False}

    if name == "B5_lrc":
        return BoundaryController(mode="lrc", max_candidates=max_candidates), {"block_early_processing": False}

    if name == "B5_bottleneck":
        def _b5_bottleneck_scorer(pool: List[ReleaseCandidate], ctx: dict) -> Optional[ReleaseCandidate]:
            env = ctx["env"]
            rem_times = _current_window_running_rem_times(env)
            max_rem = max(rem_times) if rem_times else 0.0
            safe: List[ReleaseCandidate] = []
            for c in pool:
                _, comp_cnt, _, _ = _compute_opportunity_cost_stats(env, c, max_rem)
                if comp_cnt == 0:
                    safe.append(c)
            if not safe:
                return None
            return min(
                safe,
                key=lambda c: (c.est_proc_time + c.est_transport_time + c.est_unload_time, c.op_key, c.machine_id),
            )

        return BoundaryController(mode="custom", max_candidates=max_candidates, scorer=_b5_bottleneck_scorer), {
            "block_early_processing": False
        }

    raise ValueError(f"Unknown baseline name: {name}")
