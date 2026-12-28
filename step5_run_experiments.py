"""Step 5: Unified Main Experiment (P3), Ablation, Sensitivity, and Generalization (P4) Runner
with Paired Bootstrap 95% CI (10,000 resamples), Paired Permutation Tests, and Holm Correction.

Methods supported:
  - B1_strict, B2_overlap_30, B2_overlap_60, B4_transport_only, B5_lrc, B5_bottleneck, B5_spt
  - A_r3_rank (paired-branch mean+quantile scorer without hard wait block)
  - A_direct_NES (direct closed-loop NES residual policy, full / no_opp / no_transport ablations)

Usage:
  python step5_run_experiments.py --machines 10 --transbots 10 --jobs 50 --split test --limit 15 \
      --scenarios 2 --direct-policy artifacts/step4/direct_policy/direct_policy_M10T10_J50_seed42.json \
      --checkpoint artifacts/step4/models_r3/release_net_full_seed2.pt --tag P3_M10T10_J50 --workers 12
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


def _worker_eval(task: dict) -> dict:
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
    from core.state_aware_policy import StateAwareDynamicScorer
    from train_direct_policy import DirectLinearResidualScorer
    from train_release import LearnedReleaseScorer

    m, r, n_jobs = task["n_machines"], task["n_transbots"], task["n_jobs"]
    inst_id, scen_id, tau = task["instance_id"], task["scenario_id"], task["window"]
    noise_hw = task.get("noise_hw", 5)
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
    mtype = task["method_type"]
    if mtype == "learned":
        scorer = LearnedReleaseScorer(
            checkpoint_path=Path(task["checkpoint"]),
            beta=task["beta"],
            delta=task["delta"],
            risk_cap=task["risk_cap"],
            spt_weight=task["spt_weight"],
            device="cpu",
        )
        controller = BoundaryController(mode="custom", max_candidates=8, scorer=scorer)
    elif mtype == "direct_policy":
        dp = json.loads(Path(task["direct_policy_path"]).read_text(encoding="utf-8"))
        w = np.array(dp["theta_final"], dtype=np.float32)
        ablation = task.get("ablation", "full")
        if ablation == "no_opp":
            w[14:18] = 0.0
        elif ablation == "no_transport":
            w[10:14] = 0.0
        scorer = DirectLinearResidualScorer(weights=w)
        controller = BoundaryController(mode="custom", max_candidates=8, scorer=scorer)
    elif mtype == "state_aware":
        sa = json.loads(Path(task["state_aware_path"]).read_text(encoding="utf-8"))
        scorer = StateAwareDynamicScorer(
            params=np.array(sa.get("params_final", sa.get("params")), dtype=np.float32),
            hidden_dim=int(sa.get("hidden_dim", 8)),
            ablation=sa.get("ablation", task.get("ablation", "full")),
        )
        is_mc = bool(sa.get("multi_commit", False))
        extra_cfg = {"block_early_processing": False, "allow_multi_commit_per_step": is_mc}
        controller = BoundaryController(mode="custom", max_candidates=(20 if is_mc else 8), scorer=scorer)
    else:
        controller, extra_cfg = make_baseline_controller(method_name, max_candidates=8)

    env = CrossWindowEnv({
        "n_machines": m,
        "n_transbots": r,
        "time_window_size": tau,
        "noise_half_width": noise_hw,
        "enable_event_log": False,
        "check_invariants_each_step": False,
        **extra_cfg,
    })

    rng = ExogenousRNG(instance_id=inst_id, scenario_id=scen_id)
    np.random.seed(60000 + inst_id * 10 + scen_id)
    random.seed(60000 + inst_id * 10 + scen_id)

    t0 = time.perf_counter()
    obs, _ = env.reset(options={
        "global_schedule": global_schedule,
        "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=m),
        "boundary_controller": controller,
        "exogenous_rng": rng,
        "instance_id": inst_id,
        "seed": scen_id,
    })

    done = {"__all__": False}
    truncated = {"__all__": False}
    decision_steps = 0
    decision_wall_s = 0.0

    emadrl_pol = None
    if task.get("lower_policy", "heuristic") == "emadrl":
        from core.emadrl_lower_policy import FrozenEMADRLPolicy
        emadrl_pol = FrozenEMADRLPolicy(Path(task["emadrl_ckpt"]), env, device="cpu")

    while not done["__all__"] and not truncated["__all__"]:
        t_dec0 = time.perf_counter()
        if emadrl_pol is not None:
            actions = emadrl_pol.act_all(obs)
        else:
            actions = {}
            t_key = int(env.current_time_after_step)
            st_key = int(env.decision_stage)
            for agent_id, o in obs.items():
                with rng.scoped_rng("heur_tie", t_key, st_key, agent_id):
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
        decision_wall_s += time.perf_counter() - t_dec0
        decision_steps += 1
        obs, _, done, truncated, _ = env.step(actions)

    env.ledger.check_invariants()
    wall_s = time.perf_counter() - t0
    tot_m = max(1, env.tail_machine_total_steps)
    cons_sum = (
        env.tail_machine_proc_steps
        + env.tail_machine_idle_steps
        + env.tail_machine_transport_wait_steps
        + env.tail_machine_boundary_wait_steps
        + env.tail_machine_maint_steps
        + env.tail_machine_failure_steps
    )
    tot_decisions = env.early_commit_count + env.explicit_wait_count
    return {
        "n_machines": m,
        "n_transbots": r,
        "n_jobs": n_jobs,
        "window": tau,
        "noise_hw": noise_hw,
        "instance_id": inst_id,
        "scenario_id": scen_id,
        "method": method_name,
        "makespan": float(env.current_time_after_step),
        "done": bool(done["__all__"]),
        "truncated": bool(truncated["__all__"]),
        "early_commits": env.early_commit_count,
        "explicit_waits": env.explicit_wait_count,
        "wait_refusal_rate": env.explicit_wait_count / tot_decisions if tot_decisions > 0 else 0.0,
        "tail_steps": env.tail_steps_total,
        "tail_proc_rate": env.tail_machine_proc_steps / tot_m if env.tail_machine_total_steps > 0 else 0.0,
        "tail_idle_rate": env.tail_machine_idle_steps / tot_m if env.tail_machine_total_steps > 0 else 0.0,
        "tail_transport_wait_rate": env.tail_machine_transport_wait_steps / tot_m if env.tail_machine_total_steps > 0 else 0.0,
        "tail_boundary_wait_rate": env.tail_machine_boundary_wait_steps / tot_m if env.tail_machine_total_steps > 0 else 0.0,
        "tail_maint_rate": env.tail_machine_maint_steps / tot_m if env.tail_machine_total_steps > 0 else 0.0,
        "tail_failure_rate": env.tail_machine_failure_steps / tot_m if env.tail_machine_total_steps > 0 else 0.0,
        "tail_conservation_ok": bool(cons_sum == env.tail_machine_total_steps),
        "mean_tail_rho_t": round(env.tail_rho_t_sum / max(1, env.tail_rho_t_samples), 4) if env.tail_rho_t_samples > 0 else 0.0,
        "mean_lower_decision_ms": round(1000.0 * decision_wall_s / max(1, decision_steps), 4),
        "mean_boundary_decision_ms": round(1000.0 * env.boundary_decision_wall_s / max(1, env.boundary_decision_calls), 4) if env.boundary_decision_calls > 0 else 0.0,
        "mean_decision_ms": round(1000.0 * (decision_wall_s + env.boundary_decision_wall_s) / max(1, decision_steps), 4),
        "wall_s": round(wall_s, 3),
    }


def paired_bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = np.mean(vals[rng.randint(0, n, size=n)])
    return float(np.mean(vals)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_permutation_pvalue(diffs: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided paired sign-flip permutation test p-value."""
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(diffs)))
    rng = np.random.RandomState(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


def holm_correction(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 5)
    return adj


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5 experiment matrix runner.")
    parser.add_argument("--machines", type=int, default=10)
    parser.add_argument("--transbots", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--noise-hw", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--scenarios", type=int, default=2)
    parser.add_argument("--direct-policy", type=str, default="")
    parser.add_argument("--state-aware-policy", type=str, nargs="*", default=None, help="name=path pairs for StateAware models")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--include-b3-b7", action="store_true", help="Include B3_all_open and B7_no_window baselines")
    parser.add_argument("--lower-policy", type=str, default="heuristic", choices=["heuristic", "emadrl"])
    parser.add_argument("--emadrl-ckpt", type=str, default="", help="Path to frozen_emadrl_*.pt when --lower-policy emadrl")
    parser.add_argument("--methods", type=str, nargs="*", default=None, help="Optional subset of method names to run")
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    manifest = json.loads((RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json").read_text(encoding="utf-8"))
    inst_ids = manifest["splits"][args.split][args.offset : args.offset + args.limit]

    methods = [
        {"method_name": "B1_strict", "method_type": "baseline"},
        {"method_name": "B2_overlap_60", "method_type": "baseline"},
        {"method_name": "B4_transport_only", "method_type": "baseline"},
        {"method_name": "B5_lrc", "method_type": "baseline"},
        {"method_name": "B5_bottleneck", "method_type": "baseline"},
        {"method_name": "B5_spt", "method_type": "baseline"},
    ]
    if args.include_b3_b7:
        methods.insert(2, {"method_name": "B3_all_open", "method_type": "baseline"})
        methods.append({"method_name": "B7_no_window", "method_type": "baseline"})
    if args.direct_policy:
        methods.append({
            "method_name": "A_direct_NES",
            "method_type": "direct_policy",
            "direct_policy_path": args.direct_policy,
            "ablation": "full",
        })
    if args.state_aware_policy:
        for spec in args.state_aware_policy:
            mname, mpath = spec.split("=", 1)
            methods.append({
                "method_name": mname,
                "method_type": "state_aware",
                "state_aware_path": mpath,
            })
    if args.checkpoint:
        methods.append({
            "method_name": "A_r3_rank",
            "method_type": "learned",
            "checkpoint": args.checkpoint,
            "beta": 0.25,
            "delta": -0.5,
            "risk_cap": 10.0,
            "spt_weight": 1.0,
        })
    if args.include_ablations:
        methods.append({
            "method_name": "A_NES_no_opp",
            "method_type": "direct_policy",
            "direct_policy_path": args.direct_policy,
            "ablation": "no_opp",
        })
        methods.append({
            "method_name": "A_NES_no_transport",
            "method_type": "direct_policy",
            "direct_policy_path": args.direct_policy,
            "ablation": "no_transport",
        })

    if args.methods:
        wanted = set(args.methods)
        methods = [m for m in methods if m["method_name"] in wanted]
        assert any(m["method_name"] == "B1_strict" for m in methods), "B1_strict must be included in --methods"
        assert any(m["method_name"] == "B5_spt" for m in methods), "B5_spt must be included in --methods"

    tasks = []
    for inst_id in inst_ids:
        for scen_id in range(args.scenarios):
            for m_spec in methods:
                tasks.append({
                    "n_machines": args.machines,
                    "n_transbots": args.transbots,
                    "n_jobs": args.jobs,
                    "window": args.window,
                    "noise_hw": args.noise_hw,
                    "instance_id": inst_id,
                    "scenario_id": scen_id,
                    "lower_policy": args.lower_policy,
                    "emadrl_ckpt": args.emadrl_ckpt,
                    **m_spec,
                })

    print(f"[Step5:{args.tag}] Running {len(tasks)} episodes across {args.workers} workers...")
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_eval, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if idx % 20 == 0 or idx == len(tasks):
                print(f"[Step5:{args.tag}] Progress {idx}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)")

    out_dir = RESEARCH_ROOT / "artifacts" / "step5"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.tag}_detailed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Instance-level aggregation & statistical tests
    by_m_inst = {}
    for r in results:
        by_m_inst.setdefault(r["method"], {}).setdefault(r["instance_id"], []).append(r["makespan"])

    b1_inst = {i: float(np.mean(v)) for i, v in by_m_inst["B1_strict"].items()}
    spt_inst = {i: float(np.mean(v)) for i, v in by_m_inst["B5_spt"].items()}

    raw_pvals_vs_b1 = {}
    raw_pvals_vs_spt = {}
    summary = {}
    for m_spec in methods:
        mn = m_spec["method_name"]
        rows = [r for r in results if r["method"] == mn]
        g_b1 = np.array([100.0 * (b1_inst[i] - float(np.mean(by_m_inst[mn][i]))) / b1_inst[i] for i in inst_ids])
        g_spt = np.array([100.0 * (spt_inst[i] - float(np.mean(by_m_inst[mn][i]))) / spt_inst[i] for i in inst_ids])

        mb1, lb1, hb1 = paired_bootstrap_ci(g_b1)
        mspt, lspt, hspt = paired_bootstrap_ci(g_spt)
        p_b1 = paired_permutation_pvalue(g_b1) if mn != "B1_strict" else 1.0
        p_spt = paired_permutation_pvalue(g_spt) if mn != "B5_spt" else 1.0
        raw_pvals_vs_b1[mn] = p_b1
        raw_pvals_vs_spt[mn] = p_spt

        summary[mn] = {
            "n_instances": len(inst_ids),
            "n_episodes": len(rows),
            "mean_makespan": round(float(np.mean([r["makespan"] for r in rows])), 2),
            "std_makespan": round(float(np.std([r["makespan"] for r in rows])), 2),
            "gain_vs_B1_pct": round(mb1, 3),
            "gain_vs_B1_CI95": [round(lb1, 3), round(hb1, 3)],
            "p_raw_vs_B1": round(p_b1, 5),
            "gain_vs_B5_spt_pct": round(mspt, 3),
            "gain_vs_B5_spt_CI95": [round(lspt, 3), round(hspt, 3)],
            "p_raw_vs_B5_spt": round(p_spt, 5),
            "win_tie_loss_vs_B5_spt": [
                int(np.sum(g_spt > 1e-9)),
                int(np.sum(np.abs(g_spt) <= 1e-9)),
                int(np.sum(g_spt < -1e-9)),
            ],
            "degrade_gt5pct_vs_B1_rate": round(float(np.mean(g_b1 < -5.0)), 4),
            "mean_early_commits": round(float(np.mean([r["early_commits"] for r in rows])), 1),
            "mean_explicit_waits": round(float(np.mean([r["explicit_waits"] for r in rows])), 1),
            "mean_wait_refusal_rate": round(float(np.mean([r["wait_refusal_rate"] for r in rows])), 4),
            "mean_tail_proc_rate": round(float(np.mean([r["tail_proc_rate"] for r in rows])), 4),
            "mean_tail_idle_rate": round(float(np.mean([r["tail_idle_rate"] for r in rows])), 4),
            "mean_tail_transport_wait_rate": round(float(np.mean([r["tail_transport_wait_rate"] for r in rows])), 4),
            "mean_tail_boundary_wait_rate": round(float(np.mean([r["tail_boundary_wait_rate"] for r in rows])), 4),
            "mean_tail_maint_rate": round(float(np.mean([r["tail_maint_rate"] for r in rows])), 4),
            "mean_tail_failure_rate": round(float(np.mean([r["tail_failure_rate"] for r in rows])), 4),
            "all_tail_conservation_ok": all(bool(r["tail_conservation_ok"]) for r in rows),
            "mean_tail_rho_t": round(float(np.mean([r["mean_tail_rho_t"] for r in rows])), 4),
            "mean_lower_decision_ms": round(float(np.mean([r["mean_lower_decision_ms"] for r in rows])), 4),
            "mean_boundary_decision_ms": round(float(np.mean([r["mean_boundary_decision_ms"] for r in rows])), 4),
            "mean_decision_ms": round(float(np.mean([r["mean_decision_ms"] for r in rows])), 4),
            "truncation_rate": round(float(np.mean([r["truncated"] for r in rows])), 4),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 2),
        }

    holm_b1 = holm_correction(raw_pvals_vs_b1)
    holm_spt = holm_correction(raw_pvals_vs_spt)
    for mn in summary:
        summary[mn]["p_holm_vs_B1"] = holm_b1[mn]
        summary[mn]["p_holm_vs_B5_spt"] = holm_spt[mn]

    report_path = out_dir / f"{args.tag}_summary.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Step5:{args.tag}] Done in {time.perf_counter()-t0:.1f}s. Saved to {report_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
