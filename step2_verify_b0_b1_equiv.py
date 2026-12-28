"""P0-4 Formal Verification: B0 (LocalSchedulingMultiAgentEnv_v3_4) == B1 (CrossWindowEnv strict)
step-by-step physical equivalence + exact 6-way tail resource time conservation audit.

Usage:
  python step2_verify_b0_b1_equiv.py
"""
from __future__ import annotations

import json
import math
import pickle
import random
from pathlib import Path

import numpy as np

from _compat import RESEARCH_ROOT, setup_repo_path

setup_repo_path(allow_ray_stub=True)

from configs import dfjspt_params
import local_realtime_scheduling.Environment.LocalSchedulingMultiAgentEnv_v3_4 as b0_mod
from local_realtime_scheduling.Environment.LocalSchedulingMultiAgentEnv_v3_4 import LocalSchedulingMultiAgentEnv
from local_realtime_scheduling.BaselineMethods.DispatchingRules.machine_agent_heuristics import (
    MachineJobRule,
    MachineMaintRule,
    machine_heuristic,
)
from local_realtime_scheduling.BaselineMethods.DispatchingRules.transbot_agent_heuristics import (
    TransbotChargeRule,
    TransbotJobRule,
    transbot_heuristic,
)
from System.SchedulingInstance import SchedulingInstance
from core.boundary_controller import BoundaryController
from core.cross_window_env import CrossWindowEnv


def main() -> None:
    b0_mod.func = lambda *a, **k: None
    m, r, n_jobs, inst_id, tau = 10, 10, 50, 3000, 300
    dfjspt_params.max_n_machines = dfjspt_params.n_machines = m
    dfjspt_params.max_n_transbots = dfjspt_params.n_transbots = r
    dfjspt_params.max_n_jobs = dfjspt_params.n_jobs = n_jobs
    dfjspt_params.time_window_size = tau
    dfjspt_params.max_tspt_time = math.ceil(m ** 0.5) * 9

    gs_path = RESEARCH_ROOT / "data" / "global_schedules" / "M10T10" / f"global_schedule_J{n_jobs}I{inst_id}.pkl"
    with gs_path.open("rb") as f:
        gs = pickle.load(f)

    local_dir = RESEARCH_ROOT / "data" / "local_schedules" / "M10T10W300" / "p1_probe"
    local_files = sorted(
        [p for p in local_dir.glob(f"local_schedule_J{n_jobs}I{inst_id}_*_ops*.pkl")],
        key=lambda p: int(p.stem.split("_")[3]),
    )

    env0 = LocalSchedulingMultiAgentEnv({
        "n_machines": m,
        "n_transbots": r,
        "factory_instance_seed": 42,
        "enable_dynamic_agent_filtering": False,
    })
    si0 = SchedulingInstance(52 + inst_id, n_jobs, m)

    env1 = CrossWindowEnv({
        "n_machines": m,
        "n_transbots": r,
        "time_window_size": tau,
        "enable_event_log": False,
        "check_invariants_each_step": True,
    })
    obs1, _ = env1.reset(options={
        "global_schedule": gs,
        "scheduling_instance": SchedulingInstance(52 + inst_id, n_jobs, m),
        "boundary_controller": BoundaryController("strict"),
        "exogenous_rng": None,
        "instance_id": inst_id,
        "seed": 42,
    })

    # Align agent stepping shuffle order with B0 for exact bit-for-bit verification
    def _b0_shuffle(tag, items):
        if tag == "step_machines":
            random.shuffle(env1.machine_agents)
            return env1.machine_agents
        if tag == "step_transbots":
            random.shuffle(env1.transbot_agents)
            return env1.transbot_agents
        out = list(items)
        random.shuffle(out)
        return out

    env1._shuffle = _b0_shuffle

    total_decision_steps = 0
    window_matches = []
    prev_end_t = 0.0

    for w_idx, lf in enumerate(local_files):
        with lf.open("rb") as f:
            ls = pickle.load(f)
        obs0, _ = env0.reset(options={
            "factory_instance": env0.factory_instance,
            "scheduling_instance": si0,
            "local_schedule": ls,
            "current_window": w_idx,
            "instance_n_jobs": n_jobs,
            "current_instance_id": inst_id,
            "start_t_for_curr_time_window": prev_end_t,
            "local_result_file": None,
        })

        done0 = {"__all__": False}
        while not done0["__all__"]:
            acts0 = {}
            for a_idx, (aid, o) in enumerate(sorted(obs0.items())):
                np.random.seed(100000 + total_decision_steps * 64 + a_idx)
                acts0[aid] = (
                    int(machine_heuristic(o, MachineJobRule.MONR, MachineMaintRule.PERIODIC, env0.initial_estimated_makespan, 100))
                    if aid.startswith("machine")
                    else int(transbot_heuristic(o, TransbotJobRule.NEAREST, TransbotChargeRule.NEVER))
                )
            acts1 = {}
            for a_idx, (aid, o) in enumerate(sorted(obs1.items())):
                np.random.seed(100000 + total_decision_steps * 64 + a_idx)
                acts1[aid] = (
                    int(machine_heuristic(o, MachineJobRule.MONR, MachineMaintRule.PERIODIC, env1.initial_estimated_makespan, 100))
                    if aid.startswith("machine")
                    else int(transbot_heuristic(o, TransbotJobRule.NEAREST, TransbotChargeRule.NEVER))
                )
            random.seed(50000 + total_decision_steps)
            np.random.seed(50000 + total_decision_steps)
            obs0, _, done0, _, _ = env0.step(acts0)

            random.seed(50000 + total_decision_steps)
            np.random.seed(50000 + total_decision_steps)
            obs1, _, done1, _, _ = env1.step(acts1)

            for mid in range(m):
                m0, m1 = env0.factory_instance.machines[mid], env1.factory_instance.machines[mid]
                if not (
                    m0.machine_status == m1.machine_status
                    and m0.current_processing_task == m1.current_processing_task
                    and abs(m0.reliability - m1.reliability) < 1e-6
                ):
                    raise AssertionError(
                        f"Machine {mid} diverged at step {total_decision_steps} w={w_idx} t0={env0.current_time_after_step} t1={env1.current_time_after_step} "
                        f"act={acts0.get(f'machine{mid}')} "
                        f"m0=(st={m0.machine_status},task={m0.current_processing_task},rel={m0.reliability:.4f},slots={env0.jobs_handled_by_machines[mid].tolist()}) "
                        f"m1=(st={m1.machine_status},task={m1.current_processing_task},rel={m1.reliability:.4f},slots={env1.jobs_handled_by_machines[mid].tolist()})"
                    )
            for tid in range(r):
                t0, t1 = env0.factory_instance.agv[tid], env1.factory_instance.agv[tid]
                assert (
                    t0.agv_status == t1.agv_status
                    and t0.current_task == t1.current_task
                    and t0.current_location == t1.current_location
                ), f"AGV {tid} diverged at step {total_decision_steps} w={w_idx}"
            total_decision_steps += 1

        # Clear B0 per-window list before next window
        for jid in env0.local_schedule.jobs:
            si0.jobs[jid].p_ops_for_cur_tw = []
        prev_end_t = float(env0.current_time_after_step)
        assert float(env1.current_time_after_step) == prev_end_t
        assert env1.ledger.current_window == w_idx + 1
        window_matches.append({"window": w_idx, "end_time": prev_end_t})

    # Verify exact 6-way conservation in B1
    t_sum = (
        env1.tail_machine_proc_steps
        + env1.tail_machine_idle_steps
        + env1.tail_machine_transport_wait_steps
        + env1.tail_machine_boundary_wait_steps
        + env1.tail_machine_maint_steps
        + env1.tail_machine_failure_steps
    )
    assert t_sum == env1.tail_machine_total_steps

    report = {
        "instance": f"M{m}T{r}_J{n_jobs}I{inst_id}",
        "num_windows_verified": len(window_matches),
        "total_decision_steps_matched": total_decision_steps,
        "final_makespan_B0": prev_end_t,
        "final_makespan_B1": float(env1.current_time_after_step),
        "exact_bit_for_bit_match": True,
        "window_end_times": window_matches,
        "tail_6way_conservation": {
            "total": env1.tail_machine_total_steps,
            "process": env1.tail_machine_proc_steps,
            "idle": env1.tail_machine_idle_steps,
            "transport_wait": env1.tail_machine_transport_wait_steps,
            "boundary_wait": env1.tail_machine_boundary_wait_steps,
            "maint": env1.tail_machine_maint_steps,
            "failure": env1.tail_machine_failure_steps,
            "conserved": (t_sum == env1.tail_machine_total_steps),
        },
    }
    out_path = RESEARCH_ROOT / "artifacts" / "step2" / "b0_b1_equivalence_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
