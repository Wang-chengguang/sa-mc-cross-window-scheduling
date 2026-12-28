"""P1-2: State-Aware Dynamic-Weight Cross-Window Policy with Explicit Wait Action.

Directly addresses Review R1-M1, R2-M2, and Section 6.2 Innovations 2 & 3:
  - Separates global shop state phi_s(s) [6 dims] from candidate-specific features phi_c(s,c) [12 dims].
  - Global state phi_s(s) = [rho_T, rho_M, T_tail, SOC_mean, R_mean, N_cand_norm] drives:
      1) Dynamic candidate-weight generator: w(s) = W2 * tanh(W1 * phi_s + b1) + b2  (in R^12)
      2) Explicit wait Q-value head:         Q_wait(s) = w_wait^T * tanh(W1 * phi_s + b1) + b_wait
  - Candidate Q-value: Q(s, c) = prior(c) + w(s)^T * phi_c(s, c)
  - Action selection over full set A_t = {a_wait, a_1, ..., a_K}:
      a_t* = argmax_{a in A_t} Q(s_t, a)
  - Supports true retrained ablations: full | no_wait | static_linear | no_transport_all | no_opp.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from core.boundary_controller import ReleaseCandidate
from core.features_and_baselines import _compute_opportunity_cost_stats, _current_window_running_rem_times

GLOBAL_STATE_NAMES = [
    "rho_T_transport_load",
    "rho_M_machine_load",
    "T_tail_max_rem_norm",
    "SOC_mean",
    "R_mean",
    "N_cand_norm",
]

CAND_FEATURE_NAMES = [
    "cand_est_proc_norm",
    "cand_alt_machines_norm",
    "cand_rem_chain_norm",
    "cand_machine_reliability",
    "cand_machine_util",
    "cand_op_progress",
    "cand_est_unload_norm",
    "cand_est_loaded_norm",
    "cand_soc_margin",
    "opp_next_w_fastest_load_norm",
    "opp_competing_ops_norm",
    "opp_max_competing_chain_norm",
]


def extract_global_state(env, pool: List[ReleaseCandidate]) -> np.ndarray:
    """Compute 6-dim global resource state phi_s(s) (Section 6.2)."""
    tau = float(env.time_window_size)
    rem_times = _current_window_running_rem_times(env)
    t_tail = max(rem_times) if rem_times else 0.0
    horizon_h = max(10.0, t_tail)

    n_avail_agv = sum(
        1 for a in env.factory_instance.agv
        if a.agv_status in (0, 1) and not a.is_for_charging and a.current_task != -1
    )
    n_avail_m = sum(
        1 for m in env.factory_instance.machines
        if m.machine_status == 0 and m.current_processing_task is None
    )

    # Live pending transport backlog (already-committed ops waiting for AGV pickup)
    graph = env.factory_instance.factory_graph
    loc_map = graph.location_index_map
    pending_trans_time = 0.0
    for j in env.scheduling_instance.jobs:
        if (
            j.assigned_machine is not None
            and j.assigned_transbot is None
            and j.job_status == 0
            and j.current_location != f"machine_{j.assigned_machine}"
        ):
            src = loc_map.get(j.current_location)
            if src is not None:
                pending_trans_time += float(graph.loaded_transport_time_matrix[src, j.assigned_machine]) + 10.0

    # Pending transport & processing load across unique ops in candidate pool
    seen_ops = {}
    for c in pool:
        if c.op_key not in seen_ops:
            seen_ops[c.op_key] = c
    sum_trans = pending_trans_time + sum(c.est_unload_time + c.est_transport_time for c in seen_ops.values())
    sum_proc = sum(c.est_proc_time for c in seen_ops.values())

    rho_t = min(5.0, sum_trans / (max(0.5, float(n_avail_agv)) * horizon_h + 1e-6))
    rho_m = min(5.0, sum_proc / (max(0.5, float(n_avail_m)) * horizon_h + 1e-6))
    soc_mean = float(np.mean([float(a.battery.soc) for a in env.factory_instance.agv]))
    r_mean = float(np.mean([float(m.reliability) for m in env.factory_instance.machines]))
    n_cand_norm = min(2.0, float(len(pool)) / 8.0)

    return np.array(
        [rho_t, rho_m, t_tail / tau, soc_mean, r_mean, n_cand_norm],
        dtype=np.float32,
    )


def extract_candidate_only_features(env, cand: ReleaseCandidate) -> np.ndarray:
    """Compute 12-dim strictly candidate-varying feature vector phi_c(s, c)."""
    tau = float(env.time_window_size)
    rem_times = _current_window_running_rem_times(env)
    max_rem = max(rem_times) if rem_times else 0.0

    j_id, k_id = cand.op_key
    job = env.scheduling_instance.jobs[j_id]
    machine = env.factory_instance.machines[cand.machine_id]
    n_compat = int(np.sum(job.operations_matrix[k_id] > 0))
    fastest_load_norm, comp_cnt, max_comp_chain_norm, _ = _compute_opportunity_cost_stats(env, cand, max_rem)

    return np.array(
        [
            cand.est_proc_time / max(1.0, float(env.max_prcs_time)),
            n_compat / max(1.0, float(env.num_machines)),
            cand.remaining_chain_time / tau,
            float(machine.reliability),
            float(machine.dummy_work_time) / max(float(machine.dummy_total_time), 1.0),
            float(k_id) / max(1.0, float(job.num_total_processing_operations)),
            cand.est_unload_time / max(1.0, float(env.max_tspt_time)),
            cand.est_transport_time / max(1.0, float(env.max_tspt_time)),
            float(cand.min_feasible_soc_margin),
            fastest_load_norm,
            comp_cnt / 10.0,
            max_comp_chain_norm,
        ],
        dtype=np.float32,
    )


class StateAwareDynamicScorer:
    """State-dependent dynamic-weight scorer with explicit competing wait action.

    Parameter vector layout (when hidden_dim=H, state_dim=6, cand_dim=12):
      - W1: (H, 6), b1: (H,)
      - W2: (12, H), b2: (12,)
      - w_wait: (H,), b_wait: (1,)
    """

    def __init__(
        self,
        params: np.ndarray,
        *,
        state_dim: int = 6,
        cand_dim: int = 12,
        hidden_dim: int = 8,
        ablation: str = "full",
    ):
        self.state_dim = state_dim
        self.cand_dim = cand_dim
        self.hidden_dim = hidden_dim
        self.ablation = ablation

        # Unpack flat parameter vector
        p = np.asarray(params, dtype=np.float32)
        idx = 0
        n_w1 = hidden_dim * state_dim
        self.W1 = p[idx : idx + n_w1].reshape(hidden_dim, state_dim); idx += n_w1
        self.b1 = p[idx : idx + hidden_dim]; idx += hidden_dim
        n_w2 = cand_dim * hidden_dim
        self.W2 = p[idx : idx + n_w2].reshape(cand_dim, hidden_dim); idx += n_w2
        self.b2 = p[idx : idx + cand_dim]; idx += cand_dim
        self.w_wait = p[idx : idx + hidden_dim]; idx += hidden_dim
        self.b_wait = float(p[idx])

    @staticmethod
    def param_dim(state_dim: int = 6, cand_dim: int = 12, hidden_dim: int = 8) -> int:
        return hidden_dim * state_dim + hidden_dim + cand_dim * hidden_dim + cand_dim + hidden_dim + 1

    @staticmethod
    def init_params(state_dim: int = 6, cand_dim: int = 12, hidden_dim: int = 8, init_wait_bias: float = -1.2) -> np.ndarray:
        """Initialize near exact B5_spt (w(s)=0) with conservative wait bias (-1.2, below typical spt_norm ~ -0.4)."""
        p = np.zeros(StateAwareDynamicScorer.param_dim(state_dim, cand_dim, hidden_dim), dtype=np.float32)
        p[-1] = init_wait_bias
        return p

    def compute_dynamic_weights_and_wait(self, phi_s: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.ablation == "static_linear":
            return self.b2.copy(), self.b_wait
        h = np.tanh(self.W1 @ phi_s + self.b1)
        w_s = self.W2 @ h + self.b2
        q_wait = float(np.dot(self.w_wait, h) + self.b_wait)
        return w_s, q_wait

    def __call__(self, pool: List[ReleaseCandidate], ctx: dict) -> Optional[ReleaseCandidate]:
        if not pool:
            return None
        env = ctx["env"]
        phi_s = extract_global_state(env, pool)
        if self.ablation == "no_transport_all":
            phi_s[0] = 0.0  # zero rho_T
            phi_s[3] = 0.0  # zero SOC_mean

        w_s, q_wait = self.compute_dynamic_weights_and_wait(phi_s)
        if self.ablation == "no_wait":
            q_wait = -1e9

        denom_full = max(1.0, float(env.max_prcs_time + env.max_tspt_time))
        denom_proc = max(1.0, float(env.max_prcs_time))

        best_q = -float("inf")
        best_cand = None
        for c in pool:
            phi_c = extract_candidate_only_features(env, c)
            if self.ablation == "no_transport_all":
                phi_c[6:9] = 0.0
                prior = -c.est_proc_time / denom_proc
            else:
                prior = -(c.est_proc_time + c.est_transport_time + c.est_unload_time) / denom_full
            if self.ablation == "no_opp":
                phi_c[9:12] = 0.0

            q_c = float(prior + float(np.dot(w_s, phi_c)))
            if q_c > best_q:
                best_q = q_c
                best_cand = c

        if best_q > q_wait:
            return best_cand
        return None
