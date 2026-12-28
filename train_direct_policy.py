"""Step 4-Opt: Direct Closed-Loop Policy Optimization (Antithetic NES with CRN) over the 18
leak-free cross-window candidate features.

Directly optimizes the exact whole-order objective J(theta) = E[C_max] on the train split:
    score(c; theta) = spt_norm(c) + theta[:18] @ phi(s, c)
starting from exact B5_spt (theta = 0).

Because all perturbations in a generation share identical ExogenousRNG (Common Random Numbers)
and run in parallel across 12 CPU workers, variance is minimal and the learned weights directly
provide interpretable feature importance for mechanism analysis.

Usage:
  python train_direct_policy.py --machines 10 --transbots 10 --jobs 50 --generations 5 --pop-size 12 --workers 12
"""
from __future__ import annotations

import argparse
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


class DirectLinearResidualScorer:
    """Interpretable SPT-residual linear scorer over 18 leak-free features."""

    def __init__(self, weights: np.ndarray, wait_threshold: float = -1e9):
        self.weights = np.asarray(weights, dtype=np.float32)
        self.wait_threshold = float(wait_threshold)

    def __call__(self, pool: list, ctx: dict):
        if not pool:
            return None
        from core.features_and_baselines import extract_candidate_features

        env = ctx["env"]
        denom = max(1.0, float(env.max_prcs_time + env.max_tspt_time))
        best_score = -float("inf")
        best_cand = None
        for c in pool:
            phi = extract_candidate_features(env, c)
            spt_norm = -(c.est_proc_time + c.est_transport_time + c.est_unload_time) / denom
            sc = float(spt_norm + float(np.dot(self.weights, phi)))
            if sc > best_score:
                best_score = sc
                best_cand = c
        if best_score > self.wait_threshold:
            return best_cand
        return None


def _eval_candidate_weights(task: dict) -> dict:
    setup_repo_path(allow_ray_stub=True)
    from configs import dfjspt_params
    from core.boundary_controller import BoundaryController
    from core.cross_window_env import CrossWindowEnv
    from core.exogenous_rng import ExogenousRNG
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
    weights = np.array(task["weights"], dtype=np.float32)
    inst_ids = task["instance_ids"]
    scen_id = task["scenario_id"]

    dfjspt_params.max_n_machines = m
    dfjspt_params.n_machines = m
    dfjspt_params.max_n_transbots = r
    dfjspt_params.n_transbots = r
    dfjspt_params.max_n_jobs = n_jobs
    dfjspt_params.n_jobs = n_jobs
    dfjspt_params.time_window_size = tau
    dfjspt_params.max_tspt_time = math.ceil(m ** 0.5) * 9

    makespans = []
    for inst_id in inst_ids:
        gs_path = RESEARCH_ROOT / "data" / "global_schedules" / f"M{m}T{r}" / f"global_schedule_J{n_jobs}I{inst_id}.pkl"
        with gs_path.open("rb") as f:
            global_schedule = pickle.load(f)

        scorer = DirectLinearResidualScorer(weights=weights)
        env = CrossWindowEnv({
            "n_machines": m,
            "n_transbots": r,
            "time_window_size": tau,
            "enable_event_log": False,
            "check_invariants_each_step": False,
        })
        rng = ExogenousRNG(instance_id=inst_id, scenario_id=scen_id)
        np.random.seed(70000 + inst_id * 10 + scen_id)
        random.seed(70000 + inst_id * 10 + scen_id)
        obs, _ = env.reset(options={
            "global_schedule": global_schedule,
            "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=m),
            "boundary_controller": BoundaryController(mode="custom", max_candidates=8, scorer=scorer),
            "exogenous_rng": rng,
            "instance_id": inst_id,
            "seed": scen_id,
        })
        done = {"__all__": False}
        truncated = {"__all__": False}
        while not done["__all__"] and not truncated["__all__"]:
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
            obs, _, done, truncated, _ = env.step(actions)
        makespans.append(float(env.current_time_after_step))

    return {
        "member_idx": task["member_idx"],
        "mean_makespan": float(np.mean(makespans)),
        "makespans": makespans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct closed-loop policy optimization via Antithetic NES.")
    parser.add_argument("--machines", type=int, default=10)
    parser.add_argument("--transbots", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--pop-size", type=int, default=12, help="Must be even (antithetic pairs)")
    parser.add_argument("--batch-instances", type=int, default=2)
    parser.add_argument("--sigma", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    setup_repo_path(allow_ray_stub=True)
    from core.features_and_baselines import FEATURE_NAMES

    assert args.pop_size % 2 == 0, "pop-size must be even for antithetic sampling"
    manifest = json.loads((RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json").read_text(encoding="utf-8"))
    train_ids = manifest["splits"]["train"][:16]

    dim = len(FEATURE_NAMES)
    theta = np.zeros(dim, dtype=np.float32)  # exact B5_spt initialization
    best_theta = theta.copy()
    best_ms = float("inf")
    rng = np.random.RandomState(args.seed)

    history = []
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for gen in range(args.generations):
            # Sample a mini-batch of train instances for this generation
            batch_ids = [
                train_ids[(gen * args.batch_instances + k) % len(train_ids)]
                for k in range(args.batch_instances)
            ]
            scen_id = gen

            # Antithetic perturbations around theta (+ include exact theta & B5_spt reference)
            half = args.pop_size // 2
            eps_half = rng.randn(half, dim).astype(np.float32)
            eps = np.concatenate([eps_half, -eps_half], axis=0)
            pop_weights = [theta + args.sigma * eps[i] for i in range(args.pop_size)]

            tasks = [
                {
                    "member_idx": i,
                    "n_machines": args.machines,
                    "n_transbots": args.transbots,
                    "n_jobs": args.jobs,
                    "window": args.window,
                    "instance_ids": batch_ids,
                    "scenario_id": scen_id,
                    "weights": pop_weights[i].tolist(),
                }
                for i in range(args.pop_size)
            ]
            # Evaluate B5_spt baseline on the same batch in parallel if workers allow (index -1)
            res_map = {}
            futs = [ex.submit(_eval_candidate_weights, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                res_map[r["member_idx"]] = r["mean_makespan"]

            scores = np.array([-res_map[i] for i in range(args.pop_size)], dtype=np.float32)  # higher is better
            # Centered rank / z-score shaping for robust gradient
            std_s = float(np.std(scores))
            adv = (scores - float(np.mean(scores))) / (std_s if std_s > 1e-6 else 1.0)
            grad = (adv[:, None] * eps).mean(axis=0) / args.sigma
            theta = theta + args.lr * grad
            # Mild L2 weight decay to keep weights interpretable and prevent overfitting
            theta = theta * 0.95

            gen_best_idx = int(np.argmax(scores))
            gen_best_ms = res_map[gen_best_idx]
            gen_mean_ms = float(np.mean([res_map[i] for i in range(args.pop_size)]))
            if gen_best_ms < best_ms:
                best_ms = gen_best_ms
                best_theta = pop_weights[gen_best_idx].copy()

            rec = {
                "gen": gen,
                "batch_ids": batch_ids,
                "pop_mean_makespan": round(gen_mean_ms, 2),
                "pop_best_makespan": round(gen_best_ms, 2),
                "pop_worst_makespan": round(max(res_map.values()), 2),
                "theta_norm": round(float(np.linalg.norm(theta)), 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(rec)
            print(
                f"[NES gen {gen}] batch={batch_ids} | mean={rec['pop_mean_makespan']} | "
                f"best={rec['pop_best_makespan']} | worst={rec['pop_worst_makespan']} | "
                f"|theta|={rec['theta_norm']} ({rec['elapsed_s']}s)"
            )

    out_dir = RESEARCH_ROOT / "artifacts" / "step4" / "direct_policy"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "feature_names": FEATURE_NAMES,
        "theta_final": theta.tolist(),
        "theta_best_member": best_theta.tolist(),
        "feature_weights_named": {name: round(float(w), 5) for name, w in zip(FEATURE_NAMES, theta)},
        "history": history,
        "config": vars(args),
    }
    out_path = out_dir / f"direct_policy_M{args.machines}T{args.transbots}_J{args.jobs}_seed{args.seed}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[NES] Saved direct policy to {out_path}")
    top_feats = sorted(payload["feature_weights_named"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
    print("[NES] Top-6 learned residual feature weights:", top_feats)


if __name__ == "__main__":
    main()
