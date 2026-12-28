"""P1-2 Trainer: Antithetic NES for State-Aware Dynamic-Weight Policy with Explicit Wait Action.

Trains across mixed transport-load regimes (e.g. M10T10 + M20T6) or a single target config,
strictly on the train split, supporting true retrained ablations (full | no_wait | static_linear | no_transport_all).

Usage:
  python train_state_aware_policy.py --machines 20 --transbots 6 --jobs 50 --generations 6 \
      --pop-size 12 --ablation full --seed 42 --workers 12
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from _compat import RESEARCH_ROOT, setup_repo_path


def _eval_member(task: dict) -> dict:
    setup_repo_path(allow_ray_stub=True)
    from configs import dfjspt_params
    from core.boundary_controller import BoundaryController
    from core.cross_window_env import CrossWindowEnv
    from core.exogenous_rng import ExogenousRNG
    from core.state_aware_policy import StateAwareDynamicScorer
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

    m, r, n_jobs, tau = task["n_machines"], task["n_transbots"], task["n_jobs"], task["window"]
    params = np.array(task["params"], dtype=np.float32)
    inst_ids = task["instance_ids"]
    scen_id = task["scenario_id"]
    ablation = task["ablation"]
    hidden_dim = task["hidden_dim"]

    dfjspt_params.max_n_machines = dfjspt_params.n_machines = m
    dfjspt_params.max_n_transbots = dfjspt_params.n_transbots = r
    dfjspt_params.max_n_jobs = dfjspt_params.n_jobs = n_jobs
    dfjspt_params.time_window_size = tau
    dfjspt_params.max_tspt_time = math.ceil(m ** 0.5) * 9

    makespans = []
    refusal_rates = []
    for inst_id in inst_ids:
        gs_path = RESEARCH_ROOT / "data" / "global_schedules" / f"M{m}T{r}" / f"global_schedule_J{n_jobs}I{inst_id}.pkl"
        with gs_path.open("rb") as f:
            gs = pickle.load(f)

        scorer = StateAwareDynamicScorer(params=params, hidden_dim=hidden_dim, ablation=ablation)
        env = CrossWindowEnv({
            "n_machines": m,
            "n_transbots": r,
            "time_window_size": tau,
            "enable_event_log": False,
            "check_invariants_each_step": False,
            "allow_multi_commit_per_step": bool(task.get("multi_commit", False)),
        })
        rng = ExogenousRNG(instance_id=inst_id, scenario_id=scen_id)
        np.random.seed(80000 + inst_id * 10 + scen_id)
        random.seed(80000 + inst_id * 10 + scen_id)
        max_cands = 20 if task.get("multi_commit", False) else 8
        obs, _ = env.reset(options={
            "global_schedule": gs,
            "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=m),
            "boundary_controller": BoundaryController(mode="custom", max_candidates=max_cands, scorer=scorer),
            "exogenous_rng": rng,
            "instance_id": inst_id,
            "seed": scen_id,
        })
        done = {"__all__": False}
        truncated = {"__all__": False}
        while not done["__all__"] and not truncated["__all__"]:
            actions = {}
            t_key, st_key = int(env.current_time_after_step), int(env.decision_stage)
            for agent_id, o in obs.items():
                with rng.scoped_rng("heur_tie", t_key, st_key, agent_id):
                    if agent_id.startswith("machine"):
                        actions[agent_id] = int(
                            machine_heuristic(o, MachineJobRule.MONR, MachineMaintRule.PERIODIC, env.initial_estimated_makespan, 100)
                        )
                    else:
                        actions[agent_id] = int(
                            transbot_heuristic(o, TransbotJobRule.NEAREST, TransbotChargeRule.NEVER)
                        )
            obs, _, done, truncated, _ = env.step(actions)
        makespans.append(float(env.current_time_after_step))
        ref_rate = env.explicit_wait_count / max(1, env.tail_steps_with_candidates)
        refusal_rates.append(ref_rate)

    return {
        "member_idx": task["member_idx"],
        "mean_makespan": float(np.mean(makespans)),
        "mean_refusal_rate": float(np.mean(refusal_rates)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train State-Aware Dynamic-Weight Policy via Antithetic NES.")
    parser.add_argument("--machines", type=int, default=20)
    parser.add_argument("--transbots", type=int, default=6)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--pop-size", type=int, default=12)
    parser.add_argument("--batch-instances", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--lr", type=float, default=0.06)
    parser.add_argument("--ablation", type=str, default="full",
                        choices=["full", "no_wait", "static_linear", "no_transport_all", "no_opp"])
    parser.add_argument("--multi-commit", action="store_true", help="Enable multi-commit selective admission per step")
    parser.add_argument("--init-wait-bias", type=float, default=-0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    setup_repo_path(allow_ray_stub=True)
    from core.state_aware_policy import CAND_FEATURE_NAMES, GLOBAL_STATE_NAMES, StateAwareDynamicScorer

    manifest = json.loads((RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json").read_text(encoding="utf-8"))
    gs_dir = RESEARCH_ROOT / "data" / "global_schedules" / f"M{args.machines}T{args.transbots}"
    train_ids = [
        i for i in manifest["splits"]["train"][:16]
        if (gs_dir / f"global_schedule_J{args.jobs}I{i}.pkl").exists()
    ]
    assert len(train_ids) >= args.batch_instances, f"Not enough train schedules in {gs_dir}: {len(train_ids)}"

    dim = StateAwareDynamicScorer.param_dim(hidden_dim=args.hidden_dim)
    theta = StateAwareDynamicScorer.init_params(hidden_dim=args.hidden_dim, init_wait_bias=args.init_wait_bias)
    rng = np.random.RandomState(args.seed)

    history = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for gen in range(args.generations):
            batch_ids = [
                train_ids[(gen * args.batch_instances + k) % len(train_ids)]
                for k in range(args.batch_instances)
            ]
            half = args.pop_size // 2
            eps_half = rng.randn(half, dim).astype(np.float32)
            eps = np.concatenate([eps_half, -eps_half], axis=0)
            pop_params = [theta + args.sigma * eps[i] for i in range(args.pop_size)]

            tasks = [
                {
                    "member_idx": i,
                    "n_machines": args.machines,
                    "n_transbots": args.transbots,
                    "n_jobs": args.jobs,
                    "window": args.window,
                    "instance_ids": batch_ids,
                    "scenario_id": gen,
                    "params": pop_params[i].tolist(),
                    "ablation": args.ablation,
                    "hidden_dim": args.hidden_dim,
                    "multi_commit": args.multi_commit,
                }
                for i in range(args.pop_size)
            ]
            res_map = {}
            ref_map = {}
            for fut in as_completed([ex.submit(_eval_member, t) for t in tasks]):
                r = fut.result()
                res_map[r["member_idx"]] = r["mean_makespan"]
                ref_map[r["member_idx"]] = r["mean_refusal_rate"]

            scores = np.array([-res_map[i] for i in range(args.pop_size)], dtype=np.float32)
            std_s = float(np.std(scores))
            adv = (scores - float(np.mean(scores))) / (std_s if std_s > 1e-6 else 1.0)
            grad = (adv[:, None] * eps).mean(axis=0) / args.sigma
            theta = (theta + args.lr * grad) * 0.96

            rec = {
                "gen": gen,
                "batch_ids": batch_ids,
                "pop_mean_makespan": round(float(np.mean(list(res_map.values()))), 2),
                "pop_best_makespan": round(min(res_map.values()), 2),
                "pop_mean_refusal_rate": round(float(np.mean(list(ref_map.values()))), 4),
                "wait_bias": round(float(theta[-1]), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(rec)
            print(
                f"[StateAware-{args.ablation} gen {gen}] batch={batch_ids} | mean={rec['pop_mean_makespan']} | "
                f"best={rec['pop_best_makespan']} | refusal={rec['pop_mean_refusal_rate']:.3f} | "
                f"b_wait={rec['wait_bias']} ({rec['elapsed_s']}s)",
                flush=True,
            )

    out_dir = RESEARCH_ROOT / "artifacts" / "step5_v2" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    mc_tag = "_mc" if args.multi_commit else ""
    out_path = out_dir / f"state_aware{mc_tag}_{args.ablation}_M{args.machines}T{args.transbots}_J{args.jobs}_seed{args.seed}.json"
    out_path.write_text(
        json.dumps(
            {
                "global_state_names": GLOBAL_STATE_NAMES,
                "cand_feature_names": CAND_FEATURE_NAMES,
                "hidden_dim": args.hidden_dim,
                "ablation": args.ablation,
                "multi_commit": args.multi_commit,
                "params": theta.tolist(),
                "history": history,
                "config": vars(args),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[StateAware] Saved model to {out_path}")


if __name__ == "__main__":
    main()
