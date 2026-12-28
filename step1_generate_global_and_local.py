"""Step 1.3: Batch global schedule generator + local window slicer + seed consistency verifier.

Does NOT modify any file inside emadrl_scheduling.
Saves generated GlobalSchedule and LocalSchedule pickles under:
  cross_window_scheduling/data/global_schedules/M{M}T{T}/
  cross_window_scheduling/data/local_schedules/M{M}T{T}W{W}/{split}/

Usage example (smoke test):
  python step1_generate_global_and_local.py --machines 10 --transbots 10 --jobs 50 --split p1_probe --limit 2
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np

from _compat import RESEARCH_ROOT, setup_repo_path


def configure_dfjspt_params(n_machines: int, n_transbots: int, n_jobs: int, time_window_size: int) -> None:
    from configs import dfjspt_params
    import global_scheduling.dfjspt_env as dfjspt_env_mod

    dfjspt_params.max_n_machines = n_machines
    dfjspt_params.n_machines = n_machines
    dfjspt_params.max_n_transbots = n_transbots
    dfjspt_params.n_transbots = n_transbots
    dfjspt_params.max_n_jobs = n_jobs
    dfjspt_params.n_jobs = n_jobs
    dfjspt_params.time_window_size = time_window_size
    dfjspt_params.max_tspt_time = math.ceil(n_machines ** 0.5) * 9

    # Keep module-level constants synchronized with dfjspt_params
    dfjspt_env_mod.MAX_JOBS = n_jobs
    dfjspt_env_mod.MAX_MACHINES = n_machines
    dfjspt_env_mod.MAX_TRANSBOTS = n_transbots


def generate_one_global_schedule(
    n_machines: int,
    n_transbots: int,
    n_jobs: int,
    instance_id: int,
    out_file: Path,
) -> tuple[object, dict]:
    """Run EST-EET-EET global rule in DfjsptMaEnv and verify SchedulingInstance consistency."""
    from global_scheduling.dfjspt_env import DfjsptMaEnv
    from global_scheduling.dfjspt_rule.job_selection_rules import job_EST_action
    from global_scheduling.dfjspt_rule.machine_selection_rules import (
        machine_EET_action,
        transbot_EET_action,
    )
    from global_scheduling.InterfaceWithLocal.convert_schedule_to_class import (
        convert_schedule_to_class,
    )
    from System.FactoryGraph import FactoryGraph
    from System.SchedulingInstance import SchedulingInstance

    env = DfjsptMaEnv({"train_or_eval_or_test": None})
    # Suppress verbose debug prints inside dfjspt_env
    import global_scheduling.dfjspt_env as dfjspt_env_mod
    dfjspt_env_mod.func = lambda *_a, **_kw: None

    t0 = time.perf_counter()
    obs, info = env.reset(options={"instance_id": instance_id, "n_jobs": n_jobs})

    # Verify global-side vs execution-side SchedulingInstance & FactoryGraph consistency
    exec_instance = SchedulingInstance(
        seed=52 + instance_id,
        n_jobs=n_jobs,
        n_machines=n_machines,
    )
    assert len(env.instance.jobs) == len(exec_instance.jobs) == n_jobs
    for j_idx in range(n_jobs):
        g_mat = env.instance.jobs[j_idx].operations_matrix
        e_mat = exec_instance.jobs[j_idx].operations_matrix
        assert np.array_equal(g_mat, e_mat), f"Mismatch in job {j_idx} operations_matrix!"
        assert env.instance.jobs[j_idx].arrival_time == exec_instance.jobs[j_idx].arrival_time

    exec_graph = FactoryGraph(n_machines)
    assert np.allclose(env.empty_moving_time_matrix, exec_graph.unload_transport_time_matrix)

    done = False
    stage = next(iter(info["agent0"].values()), None)
    while not done:
        if stage == 0:
            action = job_EST_action(
                legal_job_actions=copy.deepcopy(obs["agent0"]["action_mask"]),
                real_job_attrs=copy.deepcopy(obs["agent0"]["observation"]),
            )
            obs, reward, terminated, truncated, info = env.step(action)
            stage = next(iter(info["agent1"].values()), None)
        elif stage == 1:
            action = machine_EET_action(
                legal_machine_actions=copy.deepcopy(obs["agent1"]["action_mask"]),
                real_machine_attrs=copy.deepcopy(obs["agent1"]["observation"]),
            )
            obs, reward, terminated, truncated, info = env.step(action)
            stage = next(iter(info["agent2"].values()), None)
        else:
            action = transbot_EET_action(
                legal_transbot_actions=copy.deepcopy(obs["agent2"]["action_mask"]),
                real_transbot_attrs=copy.deepcopy(obs["agent2"]["observation"]),
            )
            obs, reward, terminated, truncated, info = env.step(action)
            stage = next(iter(info["agent0"].values()), None)
            done = terminated["__all__"]

    out_file.parent.mkdir(parents=True, exist_ok=True)
    global_schedule = convert_schedule_to_class(
        file_name=str(out_file),
        makespan=env.final_makespan,
        job_arrival_time=env.job_arrival_time,
        job_due_date=env.job_due_date,
        result_start_time_for_jobs=env.result_start_time_for_jobs,
        result_finish_time_for_jobs=env.result_finish_time_for_jobs,
        machine_routes=env.machine_routes,
        transbot_routes=env.transbot_routes,
    )
    elapsed = time.perf_counter() - t0
    total_ops = sum(len(j.operations) for j in global_schedule.jobs)
    meta = {
        "instance_id": instance_id,
        "seed": 52 + instance_id,
        "n_machines": n_machines,
        "n_transbots": n_transbots,
        "n_jobs": n_jobs,
        "total_ops": int(total_ops),
        "global_makespan": float(global_schedule.makespan),
        "generation_time_s": round(elapsed, 4),
        "consistency_verified": True,
        "global_schedule_file": str(out_file),
    }
    return global_schedule, meta


def slice_to_local_windows_safe(
    global_schedule,
    time_window_size: int,
    output_prefix: Path,
    lookahead_windows: int = 0,
) -> list[dict]:
    """Slice global schedule into local windows WITHOUT mutating shared Operation objects
    across windows (fixing the shared-object mutation hazard noted in Section 9.2).
    """
    from local_realtime_scheduling.InterfaceWithGlobal.divide_global_schedule_to_local_from_pkl import (
        Local_Job_schedule,
        LocalSchedule,
        save_local_schedule,
    )

    max_completion_time = global_schedule.makespan
    global_n_jobs = len(global_schedule.jobs)
    window_summaries = []

    idx = 0
    for start_time in range(0, int(max_completion_time) + 1, time_window_size):
        end_time = min(start_time + time_window_size, max_completion_time)
        lookahead_end_time = min(end_time + lookahead_windows * time_window_size, max_completion_time)

        local_schedule = LocalSchedule()
        local_schedule.time_window_start = start_time
        local_schedule.time_window_end = end_time
        local_schedule.local_makespan = end_time
        local_schedule.global_n_jobs = global_n_jobs
        local_schedule.n_ops_in_tw = 0

        for job in global_schedule.jobs:
            relevant_job = None
            for operation in job.operations:
                is_current_window = (
                    operation.scheduled_start_processing_time < end_time
                    and operation.scheduled_finish_processing_time >= start_time
                )
                is_lookahead = (
                    lookahead_windows > 0
                    and operation.scheduled_start_processing_time >= end_time
                    and operation.scheduled_start_processing_time < lookahead_end_time
                )

                if is_current_window or is_lookahead:
                    op_copy = copy.deepcopy(operation)
                    if relevant_job is None:
                        relevant_job = Local_Job_schedule(job_id=job.job_id)
                        if is_current_window and op_copy.scheduled_start_processing_time >= start_time:
                            relevant_job.available_time = start_time
                        elif not is_current_window:
                            relevant_job.available_time = op_copy.scheduled_start_processing_time
                        else:
                            relevant_job.available_time = op_copy.scheduled_finish_processing_time

                    relevant_job.add_operation(op_copy)

                    if is_current_window and op_copy.scheduled_start_processing_time >= start_time:
                        op_copy.is_current_window = True
                        op_copy.is_lookahead = False
                        local_schedule.n_ops_in_tw += 1
                        # Only current-window operations define the window's makespan baseline
                        if op_copy.scheduled_finish_processing_time > local_schedule.local_makespan:
                            local_schedule.local_makespan = op_copy.scheduled_finish_processing_time
                    elif is_lookahead:
                        op_copy.is_current_window = False
                        op_copy.is_lookahead = True
                    else:
                        op_copy.is_current_window = False
                        op_copy.is_lookahead = False

            if relevant_job is not None and len(relevant_job.operations) > 0:
                cw_finishes = [
                    op.scheduled_finish_processing_time
                    for op in relevant_job.operations.values()
                    if getattr(op, "is_current_window", False)
                ]
                relevant_job.estimated_finish_time = (
                    max(cw_finishes) if cw_finishes else relevant_job.available_time
                )
                local_schedule.add_job(relevant_job)

        if local_schedule.n_ops_in_tw > 0:
            save_local_schedule(local_schedule, str(output_prefix), idx)
            window_summaries.append({
                "window_idx": idx,
                "start": float(start_time),
                "end": float(end_time),
                "local_makespan": float(local_schedule.local_makespan),
                "n_ops_in_tw": int(local_schedule.n_ops_in_tw),
                "file": f"{output_prefix}_{idx}_ops{local_schedule.n_ops_in_tw}.pkl",
            })
        idx += 1

    return window_summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch generate global & local schedules.")
    parser.add_argument("--machines", type=int, default=10)
    parser.add_argument("--transbots", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--split", type=str, default="p1_probe")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--lookahead", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0, help="Start offset within split")
    parser.add_argument("--limit", type=int, default=2, help="Max instances to generate (0=all)")
    args = parser.parse_args()

    setup_repo_path(allow_ray_stub=True)
    configure_dfjspt_params(args.machines, args.transbots, args.jobs, args.window)

    manifest_path = RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    instance_ids = manifest["splits"][args.split][args.offset :]
    if args.limit > 0:
        instance_ids = instance_ids[: args.limit]

    global_dir = RESEARCH_ROOT / "data" / "global_schedules" / f"M{args.machines}T{args.transbots}"
    local_dir = (
        RESEARCH_ROOT
        / "data"
        / "local_schedules"
        / f"M{args.machines}T{args.transbots}W{args.window}"
        / args.split
    )
    local_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for inst_id in instance_ids:
        g_file = global_dir / f"global_schedule_J{args.jobs}I{inst_id}.pkl"
        gs, meta = generate_one_global_schedule(
            n_machines=args.machines,
            n_transbots=args.transbots,
            n_jobs=args.jobs,
            instance_id=inst_id,
            out_file=g_file,
        )
        prefix = local_dir / f"local_schedule_J{args.jobs}I{inst_id}"
        windows = slice_to_local_windows_safe(
            global_schedule=gs,
            time_window_size=args.window,
            output_prefix=prefix,
            lookahead_windows=args.lookahead,
        )
        ops_sum = sum(w["n_ops_in_tw"] for w in windows)
        assert ops_sum == meta["total_ops"], (
            f"Operation count mismatch after slicing: {ops_sum} != {meta['total_ops']}"
        )
        meta["num_nonempty_windows"] = len(windows)
        meta["windows"] = windows
        records.append(meta)
        print(
            f"[gen] M{args.machines}T{args.transbots} J{args.jobs} I{inst_id} | "
            f"makespan={meta['global_makespan']:.1f}, ops={meta['total_ops']}, "
            f"windows={len(windows)}, time={meta['generation_time_s']}s"
        )

    summary_path = (
        RESEARCH_ROOT
        / "artifacts"
        / "step1"
        / f"generated_M{args.machines}T{args.transbots}_J{args.jobs}_{args.split}.json"
    )
    summary_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[gen] Wrote summary to: {summary_path}")


if __name__ == "__main__":
    main()
