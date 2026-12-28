"""Step 4.2: Closed-loop whole-order evaluator for B1-B5 baselines and Learned Model A(beta, delta).

Runs parallel whole-order evaluations on val/test/gen_test splits under paired ExogenousRNG,
computes relative makespan improvement G_i, paired bootstrap 95% CI, tail idle / waiting-material
rates, severe degradation (>5%) rate, and decision latency.

Usage:
  python evaluate_chain.py --machines 10 --transbots 10 --jobs 50 --split val --limit 10 \
      --checkpoint artifacts/step4/models/release_net_full_seed0.pt --workers 12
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


def _eval_worker(task: dict) -> dict:
    setup_repo_path(allow_ray_stub=True)
    from configs import dfjspt_params
    from core.boundary_controller import BoundaryController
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
    from train_release import LearnedReleaseScorer

    m, r, n_jobs = task["n_machines"], task["n_transbots"], task["n_jobs"]
    inst_id, scen_id, tau = task["instance_id"], task["scenario_id"], task["window"]
    method_name = task["method_name"]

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

    extra_cfg = {"block_early_processing": False}
    if task["method_type"] == "learned":
        scorer = LearnedReleaseScorer(
            checkpoint_path=Path(task["checkpoint"]),
            beta=task["beta"],
            delta=task["delta"],
            risk_cap=task.get("risk_cap", 1.0),
            spt_weight=task.get("spt_weight", 0.0),
            device="cpu",
        )
        controller = BoundaryController(mode="custom", max_candidates=8, scorer=scorer)
    elif task["method_type"] == "direct_policy":
        from train_direct_policy import DirectLinearResidualScorer
        dp = json.loads(Path(task["direct_policy_path"]).read_text(encoding="utf-8"))
        key = task.get("weight_key", "theta_final")
        scorer = DirectLinearResidualScorer(weights=np.array(dp[key], dtype=np.float32))
        controller = BoundaryController(mode="custom", max_candidates=8, scorer=scorer)
    else:
        controller, extra_cfg = make_baseline_controller(method_name, max_candidates=8)

    env = CrossWindowEnv({
        "n_machines": m,
        "n_transbots": r,
        "time_window_size": tau,
        "enable_event_log": False,
        "check_invariants_each_step": False,
        **extra_cfg,
    })

    np.random.seed(50000 + inst_id * 10 + scen_id)
    random.seed(50000 + inst_id * 10 + scen_id)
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
        "method": method_name,
        "makespan": float(env.current_time_after_step),
        "done": bool(done["__all__"]),
        "truncated": bool(truncated["__all__"]),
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


def paired_bootstrap_ci(gains_by_inst: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    n = len(gains_by_inst)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        means.append(float(np.mean(gains_by_inst[idx])))
    return (
        float(np.mean(gains_by_inst)),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop evaluation of baselines and learned release model.")
    parser.add_argument("--machines", type=int, default=10)
    parser.add_argument("--transbots", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--scenarios", type=int, default=2)
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--direct-policy", type=str, default="")
    parser.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.25, 0.5])
    parser.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.01])
    parser.add_argument("--risk-cap", type=float, default=0.35)
    parser.add_argument("--spt-weights", type=float, nargs="+", default=[0.0])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--tag", type=str, default="val_grid")
    args = parser.parse_args()

    manifest = json.loads((RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json").read_text(encoding="utf-8"))
    inst_ids = manifest["splits"][args.split][: args.limit]

    methods = [
        {"method_name": "B1_strict", "method_type": "baseline"},
        {"method_name": "B5_spt", "method_type": "baseline"},
        {"method_name": "B5_bottleneck", "method_type": "baseline"},
    ]
    if args.checkpoint:
        for sw in args.spt_weights:
            for b in args.betas:
                for d in args.deltas:
                    methods.append({
                        "method_name": f"A_sw{sw}_b{b}_d{d}_rc{args.risk_cap}",
                        "method_type": "learned",
                        "checkpoint": args.checkpoint,
                        "beta": b,
                        "delta": d,
                        "risk_cap": args.risk_cap,
                        "spt_weight": sw,
                    })
    if args.direct_policy:
        methods.append({
            "method_name": "A_direct_NES_final",
            "method_type": "direct_policy",
            "direct_policy_path": args.direct_policy,
            "weight_key": "theta_final",
        })
        methods.append({
            "method_name": "A_direct_NES_best",
            "method_type": "direct_policy",
            "direct_policy_path": args.direct_policy,
            "weight_key": "theta_best_member",
        })

    tasks = []
    for inst_id in inst_ids:
        for scen_id in range(args.scenarios):
            for m_spec in methods:
                tasks.append({
                    "n_machines": args.machines,
                    "n_transbots": args.transbots,
                    "n_jobs": args.jobs,
                    "instance_id": inst_id,
                    "scenario_id": scen_id,
                    "window": args.window,
                    **m_spec,
                })

    print(f"[eval] Running {len(tasks)} episodes across {args.workers} workers...")
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_worker, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 20 == 0 or idx == len(tasks):
                print(f"[eval] Progress {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)")

    out_dir = RESEARCH_ROOT / "artifacts" / "step4"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"eval_{args.tag}_M{args.machines}T{args.transbots}_J{args.jobs}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Instance-level aggregation & paired bootstrap vs B1_strict and vs B5_spt
    by_method_inst = {}
    for r in results:
        by_method_inst.setdefault(r["method"], {}).setdefault(r["instance_id"], []).append(r["makespan"])

    b1_inst = {i: float(np.mean(v)) for i, v in by_method_inst["B1_strict"].items()}
    spt_inst = {i: float(np.mean(v)) for i, v in by_method_inst["B5_spt"].items()}

    summary = {}
    for m_spec in methods:
        m_name = m_spec["method_name"]
        m_rows = [r for r in results if r["method"] == m_name]
        g_vs_b1 = np.array(
            [100.0 * (b1_inst[i] - float(np.mean(by_method_inst[m_name][i]))) / b1_inst[i] for i in inst_ids]
        )
        g_vs_spt = np.array(
            [100.0 * (spt_inst[i] - float(np.mean(by_method_inst[m_name][i]))) / spt_inst[i] for i in inst_ids]
        )
        m_b1, lo_b1, hi_b1 = paired_bootstrap_ci(g_vs_b1)
        m_spt, lo_spt, hi_spt = paired_bootstrap_ci(g_vs_spt)
        summary[m_name] = {
            "mean_makespan": round(float(np.mean([r["makespan"] for r in m_rows])), 2),
            "gain_vs_B1_pct": round(m_b1, 3),
            "gain_vs_B1_CI95": [round(lo_b1, 3), round(hi_b1, 3)],
            "gain_vs_B5_spt_pct": round(m_spt, 3),
            "gain_vs_B5_spt_CI95": [round(lo_spt, 3), round(hi_spt, 3)],
            "win_vs_B5_spt": int(np.sum(g_vs_spt > 0)),
            "loss_vs_B5_spt": int(np.sum(g_vs_spt < 0)),
            "mean_early_commits": round(float(np.mean([r["early_commits"] for r in m_rows])), 1),
            "mean_tail_idle_rate": round(float(np.mean([r["tail_idle_rate"] for r in m_rows])), 3),
        }

    report_path = out_dir / f"eval_{args.tag}_summary.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval] Done in {time.perf_counter() - t0:.1f}s. Summary saved to {report_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
