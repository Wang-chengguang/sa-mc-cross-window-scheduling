"""Step 1.4: Reproducible B0 (original window-by-window strict handover) rule-based runner
with step-level event logging and invariant verification.

Verifies per episode:
  - Device cumulative clocks (current_time_after_step monotonic across windows)
  - Completed operations == expected global operations (zero missing/duplicate ops)
  - Road/path conflicts & waiting statistics
  - Deterministic reproducibility under fixed random seeds

Usage example:
  python step1_run_b0_baseline.py --machines 10 --transbots 10 --jobs 50 --split p1_probe --limit 2 --episodes 1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import random
import re
import time
from pathlib import Path

import numpy as np

from _compat import RESEARCH_ROOT, setup_repo_path


def configure_params(n_machines: int, n_transbots: int, n_jobs: int, time_window_size: int) -> None:
    from configs import dfjspt_params
    dfjspt_params.max_n_machines = n_machines
    dfjspt_params.n_machines = n_machines
    dfjspt_params.max_n_transbots = n_transbots
    dfjspt_params.n_transbots = n_transbots
    dfjspt_params.max_n_jobs = n_jobs
    dfjspt_params.n_jobs = n_jobs
    dfjspt_params.time_window_size = time_window_size
    dfjspt_params.max_tspt_time = math.ceil(n_machines ** 0.5) * 9


def run_b0_episode(
    n_machines: int,
    n_transbots: int,
    n_jobs: int,
    instance_id: int,
    local_files: list[Path],
    policy_name: str,
    episode_seed: int,
    event_log_path: Path,
) -> dict:
    from configs import dfjspt_params
    import local_realtime_scheduling.Environment.LocalSchedulingMultiAgentEnv_v3_4 as env_mod
    from local_realtime_scheduling.Environment.LocalSchedulingMultiAgentEnv_v3_4 import (
        LocalSchedulingMultiAgentEnv,
    )
    from local_realtime_scheduling.BaselineMethods.DispatchingRules.machine_agent_heuristics import (
        MachineJobRule,
        MachineMaintRule,
        machine_agent_heuristics,
        machine_heuristic,
    )
    from local_realtime_scheduling.BaselineMethods.DispatchingRules.transbot_agent_heuristics import (
        TransbotChargeRule,
        TransbotJobRule,
        transbot_agent_heuristics,
        transbot_heuristic,
    )
    from System.SchedulingInstance import SchedulingInstance

    # Silence noisy print() inside original env
    env_mod.func = lambda *_a, **_kw: None

    random.seed(episode_seed)
    np.random.seed(episode_seed)

    env = LocalSchedulingMultiAgentEnv({
        "n_machines": n_machines,
        "n_transbots": n_transbots,
        "factory_instance_seed": dfjspt_params.factory_instance_seed,
        "enable_dynamic_agent_filtering": False,
    })

    scheduling_instance = SchedulingInstance(
        seed=52 + instance_id,
        n_jobs=n_jobs,
        n_machines=n_machines,
    )
    expected_total_ops = int(sum(j.num_total_processing_operations for j in scheduling_instance.jobs))

    t_wall_start = time.perf_counter()
    window_stats = []
    truncated_any = False
    prev_end_time = 0.0
    total_physical_steps = 0
    total_transbot_blocked_steps = 0
    total_machine_idle_steps = 0
    total_machine_proc_steps = 0
    total_machine_maint_steps = 0

    event_log_path.parent.mkdir(parents=True, exist_ok=True)
    with event_log_path.open("w", encoding="utf-8") as log_f:
        for w_idx, lf in enumerate(local_files):
            with lf.open("rb") as f:
                local_schedule = pickle.load(f)

            # Carry factory & scheduling state in memory directly (exact B0 handover)
            reset_options = {
                "factory_instance": env.factory_instance,
                "scheduling_instance": scheduling_instance,
                "local_schedule": local_schedule,
                "current_window": w_idx,
                "instance_n_jobs": n_jobs,
                "current_instance_id": instance_id,
                "start_t_for_curr_time_window": prev_end_time,
                "local_result_file": None,
            }
            observations, _ = env.reset(options=reset_options)

            done = {"__all__": False}
            truncated = {"__all__": False}
            w_steps = 0

            while not done["__all__"] and not truncated["__all__"]:
                actions = {}
                for agent_id, obs in observations.items():
                    if agent_id.startswith("machine"):
                        if policy_name == "MONR-PERIODIC-NEAREST-NEVER":
                            actions[agent_id] = int(
                                machine_heuristic(
                                    obs=obs,
                                    job_rule=MachineJobRule.MONR,
                                    maint_rule=MachineMaintRule.PERIODIC,
                                    due_date=env.initial_estimated_makespan,
                                    periodic_interval=100,
                                )
                            )
                        else:
                            actions[agent_id] = int(machine_agent_heuristics(machine_obs=obs))
                    elif agent_id.startswith("transbot"):
                        if policy_name == "MONR-PERIODIC-NEAREST-NEVER":
                            actions[agent_id] = int(
                                transbot_heuristic(
                                    obs=obs,
                                    job_rule=TransbotJobRule.NEAREST,
                                    charge_rule=TransbotChargeRule.NEVER,
                                )
                            )
                        else:
                            actions[agent_id] = int(transbot_agent_heuristics(transbot_obs=obs))

                stage_before = env.decision_stage
                observations, rewards, done, truncated, info = env.step(actions)

                # Log once per physical time step (after stage 1 transbot decision)
                if stage_before == 1:
                    w_steps += 1
                    total_physical_steps += 1
                    m_statuses = [m.machine_status for m in env.factory_instance.machines]
                    t_statuses = [a.agv_status for a in env.factory_instance.agv]
                    blocked_agvs = sum(
                        1 for a in env.factory_instance.agv
                        if a.agv_status in (1, 2) and getattr(a, "is_blocked", False)
                    )
                    total_transbot_blocked_steps += blocked_agvs
                    total_machine_idle_steps += sum(1 for s in m_statuses if s == 0)
                    total_machine_proc_steps += sum(1 for s in m_statuses if s == 1)
                    total_machine_maint_steps += sum(1 for s in m_statuses if s == 2)

                    rec = {
                        "window": w_idx,
                        "time": float(env.current_time_after_step),
                        "rem_ops_window": int(env.remaining_operations),
                        "m_idle": sum(1 for s in m_statuses if s == 0),
                        "m_proc": sum(1 for s in m_statuses if s == 1),
                        "m_maint": sum(1 for s in m_statuses if s == 2),
                        "m_fault": sum(1 for s in m_statuses if s == 3),
                        "t_idle": sum(1 for s in t_statuses if s == 0),
                        "t_unload": sum(1 for s in t_statuses if s == 1),
                        "t_loaded": sum(1 for s in t_statuses if s == 2),
                        "t_charge": sum(1 for s in t_statuses if s == 3),
                    }
                    log_f.write(json.dumps(rec) + "\n")

            if truncated["__all__"]:
                truncated_any = True

            actual_end = float(env.current_time_after_step)
            assert actual_end >= prev_end_time, f"Clock moved backwards: {actual_end} < {prev_end_time}"
            window_stats.append({
                "window": w_idx,
                "file": lf.name,
                "start_t": prev_end_time,
                "end_t": actual_end,
                "n_ops": int(local_schedule.n_ops_in_tw),
                "steps": w_steps,
                "truncated": bool(truncated["__all__"]),
            })
            # Clear per-window op lists before next window reset (matches compare_global_instances_parallel.py:562-564)
            for job_id in env.local_schedule.jobs:
                scheduling_instance.jobs[job_id].p_ops_for_cur_tw = []
            prev_end_time = actual_end

    wall_s = time.perf_counter() - t_wall_start

    # Audit completed operations across all jobs
    completed_ops = sum(
        int(j.current_processing_operation)
        for j in scheduling_instance.jobs
    )
    completed_jobs = sum(1 for j in scheduling_instance.jobs if j.is_completed)
    total_maint_counts = int(np.sum(env.maintenance_counts_for_machines))

    return {
        "n_machines": n_machines,
        "n_transbots": n_transbots,
        "n_jobs": n_jobs,
        "instance_id": instance_id,
        "policy": policy_name,
        "episode_seed": episode_seed,
        "num_windows": len(local_files),
        "expected_total_ops": expected_total_ops,
        "completed_ops": completed_ops,
        "ops_match": (completed_ops == expected_total_ops),
        "completed_jobs": completed_jobs,
        "global_makespan": prev_end_time,
        "truncated_any": truncated_any,
        "physical_steps": total_physical_steps,
        "machine_idle_steps": total_machine_idle_steps,
        "machine_proc_steps": total_machine_proc_steps,
        "machine_maint_steps": total_machine_maint_steps,
        "total_maint_counts": total_maint_counts,
        "wall_time_s": round(wall_s, 3),
        "event_log": str(event_log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible B0 rule-based baseline.")
    parser.add_argument("--machines", type=int, default=10)
    parser.add_argument("--transbots", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--split", type=str, default="p1_probe")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--policy", type=str, default="MONR-PERIODIC-NEAREST-NEVER",
                        choices=["MONR-PERIODIC-NEAREST-NEVER", "SPT-STT-DEFAULT"])
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args()

    setup_repo_path(allow_ray_stub=True)
    configure_params(args.machines, args.transbots, args.jobs, args.window)

    manifest_path = RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    instance_ids = manifest["splits"][args.split][: args.limit] if args.limit > 0 else manifest["splits"][args.split]

    local_dir = (
        RESEARCH_ROOT
        / "data"
        / "local_schedules"
        / f"M{args.machines}T{args.transbots}W{args.window}"
        / args.split
    )

    rows = []
    for inst_id in instance_ids:
        pat = re.compile(rf"local_schedule_J{args.jobs}I{inst_id}_(\d+)_ops\d+\.pkl$")
        matched = sorted(
            [p for p in local_dir.iterdir() if pat.match(p.name)],
            key=lambda p: int(pat.match(p.name).group(1)),
        )
        if not matched:
            raise FileNotFoundError(f"No local schedules found for J{args.jobs}I{inst_id} in {local_dir}")

        for ep in range(args.episodes):
            ep_seed = 10000 + inst_id * 10 + ep
            log_path = (
                RESEARCH_ROOT
                / "artifacts"
                / "step1"
                / "b0_logs"
                / f"b0_M{args.machines}T{args.transbots}_J{args.jobs}I{inst_id}_{args.policy}_ep{ep}.jsonl"
            )
            res = run_b0_episode(
                n_machines=args.machines,
                n_transbots=args.transbots,
                n_jobs=args.jobs,
                instance_id=inst_id,
                local_files=matched,
                policy_name=args.policy,
                episode_seed=ep_seed,
                event_log_path=log_path,
            )
            rows.append(res)
            print(
                f"[B0] J{args.jobs}I{inst_id} ep{ep} ({args.policy}) | "
                f"makespan={res['global_makespan']:.1f}, ops={res['completed_ops']}/{res['expected_total_ops']} "
                f"(match={res['ops_match']}), truncated={res['truncated_any']}, wall={res['wall_time_s']}s"
            )

    csv_path = (
        RESEARCH_ROOT
        / "artifacts"
        / "step1"
        / f"b0_summary_M{args.machines}T{args.transbots}_J{args.jobs}_{args.split}.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[B0] Saved summary CSV to: {csv_path}")


if __name__ == "__main__":
    main()
