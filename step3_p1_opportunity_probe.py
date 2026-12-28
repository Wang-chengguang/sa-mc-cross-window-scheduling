"""Step 3.1 (P1): Parallel Opportunity Funnel & B1-B5 Baseline Probe on p1_probe split.

Measures:
  - Tail-existence rate, feasible-candidate rate, positive-gain rate (paired vs B1_strict)
  - Makespan improvement G_i, tail true-idle rate, tail waiting-material rate, early commits
  - Wall-clock runtime per trajectory

Usage:
  python step3_p1_opportunity_probe.py --jobs 50 --limit 10 --scenarios 3 --workers 8
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from _compat import RESEARCH_ROOT, setup_repo_path


def _worker_run_task(task: dict) -> dict:
    setup_repo_path(allow_ray_stub=True)
    from configs import dfjspt_params
    from core.cross_window_env import CrossWindowEnv
    from core.exogenous_rng import ExogenousRNG
    from core.features_and_baselines import make_baseline_controller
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

    m = task["n_machines"]
    r = task["n_transbots"]
    n_jobs = task["n_jobs"]
    inst_id = task["instance_id"]
    scen_id = task["scenario_id"]
    baseline = task["baseline"]
    tau = task["window"]

    dfjspt_params.max_n_machines = m
    dfjspt_params.n_machines = m
    dfjspt_params.max_n_transbots = r
    dfjspt_params.n_transbots = r
    dfjspt_params.max_n_jobs = n_jobs
    dfjspt_params.n_jobs = n_jobs
    dfjspt_params.time_window_size = tau
    dfjspt_params.max_tspt_time = math.ceil(m ** 0.5) * 9

    gs_path = RESEARCH_ROOT / "data" / "global_schedules" / f"M{m}T{r}" / f"global_schedule_J{n_jobs}I{inst_id}.pkl"
    with gs_path.open("rb") as f:
        global_schedule = pickle.load(f)

    controller, extra_cfg = make_baseline_controller(baseline, max_candidates=8)
    env = CrossWindowEnv({
        "n_machines": m,
        "n_transbots": r,
        "time_window_size": tau,
        "enable_event_log": False,
        "check_invariants_each_step": False,  # verified at end for speed
        **extra_cfg,
    })

    np.random.seed(10000 + inst_id * 10 + scen_id)
    random.seed(10000 + inst_id * 10 + scen_id)

    t0 = time.perf_counter()
    obs, _ = env.reset(options={
        "global_schedule": global_schedule,
        "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=m),
        "boundary_controller": controller,
        "exogenous_rng": ExogenousRNG(instance_id=inst_id, scenario_id=scen_id),
        "instance_id": inst_id,
        "seed": scen_id,
    })

    done = {"__all__": False}
    truncated = {"__all__": False}
    while not done["__all__"] and not truncated["__all__"]:
        actions = {}
        for agent_id, o in obs.items():
            if agent_id.startswith("machine"):
                actions[agent_id] = int(
                    machine_heuristic(
                        obs=o,
                        job_rule=MachineJobRule.MONR,
                        maint_rule=MachineMaintRule.PERIODIC,
                        due_date=env.initial_estimated_makespan,
                        periodic_interval=100,
                    )
                )
            else:
                actions[agent_id] = int(
                    transbot_heuristic(
                        obs=o,
                        job_rule=TransbotJobRule.NEAREST,
                        charge_rule=TransbotChargeRule.NEVER,
                    )
                )
        obs, _, done, truncated, _ = env.step(actions)

    env.ledger.check_invariants()
    wall_s = time.perf_counter() - t0
    return {
        "n_machines": m,
        "n_transbots": r,
        "n_jobs": n_jobs,
        "instance_id": inst_id,
        "scenario_id": scen_id,
        "baseline": baseline,
        "makespan": float(env.current_time_after_step),
        "done": bool(done["__all__"]),
        "truncated": bool(truncated["__all__"]),
        "total_ops": env.window_plan.total_ops,
        "done_ops": sum(1 for st in env.ledger.state.values() if st == "done"),
        "tail_steps": env.tail_steps_total,
        "tail_steps_with_cands": env.tail_steps_with_candidates,
        "early_commits": env.early_commit_count,
        "tail_idle_rate": (
            env.tail_machine_idle_steps / env.tail_machine_avail_steps
            if env.tail_machine_avail_steps > 0
            else 0.0
        ),
        "tail_wait_mat_rate": (
            env.tail_machine_waiting_material_steps / env.tail_machine_avail_steps
            if env.tail_machine_avail_steps > 0
            else 0.0
        ),
        "wall_s": round(wall_s, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 parallel opportunity funnel probe.")
    parser.add_argument("--machines", type=int, default=10)
    parser.add_argument("--transbots", type=int, default=10)
    parser.add_argument("--jobs", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--split", type=str, default="p1_probe")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--scenarios", type=int, default=3)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument(
        "--baselines",
        type=str,
        nargs="+",
        default=["B1_strict", "B2_overlap_60", "B4_transport_only", "B5_spt", "B5_lrc", "B5_bottleneck"],
    )
    args = parser.parse_args()

    manifest = json.loads((RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json").read_text(encoding="utf-8"))
    inst_ids = manifest["splits"][args.split][: args.limit]

    tasks = []
    for n_jobs in args.jobs:
        for inst_id in inst_ids:
            for scen_id in range(args.scenarios):
                for b in args.baselines:
                    tasks.append({
                        "n_machines": args.machines,
                        "n_transbots": args.transbots,
                        "n_jobs": n_jobs,
                        "instance_id": inst_id,
                        "scenario_id": scen_id,
                        "baseline": b,
                        "window": args.window,
                    })

    print(f"[P1] Launching {len(tasks)} trajectories across {args.workers} workers...")
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_run_task, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if idx % 20 == 0 or idx == len(tasks):
                print(f"[P1] Progress {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)")

    out_dir = RESEARCH_ROOT / "artifacts" / "step3"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"p1_probe_M{args.machines}T{args.transbots}_detailed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Aggregate summary & opportunity funnel per job size
    summary = {}
    for n_jobs in args.jobs:
        sub = [r for r in results if r["n_jobs"] == n_jobs]
        b1_map = {(r["instance_id"], r["scenario_id"]): r for r in sub if r["baseline"] == "B1_strict"}
        n_b1 = len(b1_map)
        has_tail_rate = sum(1 for r in b1_map.values() if r["tail_steps"] > 0) / max(1, n_b1)
        has_cand_rate = sum(1 for r in b1_map.values() if r["tail_steps_with_cands"] > 0) / max(1, n_b1)

        by_baseline = {}
        for b in args.baselines:
            b_rows = [r for r in sub if r["baseline"] == b]
            gains = []
            pos_count = 0
            deg5_count = 0
            for r in b_rows:
                ref = b1_map.get((r["instance_id"], r["scenario_id"]))
                if ref:
                    g_pct = 100.0 * (ref["makespan"] - r["makespan"]) / ref["makespan"]
                    gains.append(g_pct)
                    if r["makespan"] < ref["makespan"]:
                        pos_count += 1
                    if g_pct < -5.0:
                        deg5_count += 1
            by_baseline[b] = {
                "n_runs": len(b_rows),
                "mean_makespan": round(float(np.mean([r["makespan"] for r in b_rows])), 2),
                "mean_gain_pct_vs_B1": round(float(np.mean(gains)), 3) if gains else 0.0,
                "median_gain_pct_vs_B1": round(float(np.median(gains)), 3) if gains else 0.0,
                "positive_gain_rate": round(pos_count / max(1, len(gains)), 3),
                "degrade_gt5pct_rate": round(deg5_count / max(1, len(gains)), 3),
                "mean_early_commits": round(float(np.mean([r["early_commits"] for r in b_rows])), 1),
                "mean_tail_idle_rate": round(float(np.mean([r["tail_idle_rate"] for r in b_rows])), 3),
                "mean_tail_wait_mat_rate": round(float(np.mean([r["tail_wait_mat_rate"] for r in b_rows])), 3),
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in b_rows])), 2),
                "truncation_rate": round(sum(1 for r in b_rows if r["truncated"]) / max(1, len(b_rows)), 4),
            }

        summary[f"J{n_jobs}"] = {
            "opportunity_funnel_B1": {
                "n_episodes": n_b1,
                "has_tail_rate": round(has_tail_rate, 3),
                "has_feasible_candidate_rate": round(has_cand_rate, 3),
                "mean_tail_steps": round(float(np.mean([r["tail_steps"] for r in b1_map.values()])), 1),
                "mean_tail_steps_with_cands": round(
                    float(np.mean([r["tail_steps_with_cands"] for r in b1_map.values()])), 1
                ),
            },
            "baselines": by_baseline,
        }

    report_path = out_dir / f"p1_opportunity_report_M{args.machines}T{args.transbots}.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P1] Done in {time.perf_counter() - t0:.1f}s. Report saved to {report_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
