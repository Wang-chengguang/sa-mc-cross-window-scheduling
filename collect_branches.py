"""Step 3.2 (P2): Fine-Grained Parallel Paired Branch Dataset Collector on train split (Section 5.2 & 6.3).

Two-phase parallel design (maximizes multi-core CPU utilization):
  Phase 1: Capture tail snapshots across train instances in parallel (fast: 1 pass per instance).
  Phase 2: Fan out (instance, snapshot, scenario) paired branch tasks across all workers,
           writing progress after every completed batch.

For each (snapshot s, scenario omega_l):
  - Branch B (wait): disable early commits from s onward, run to completion -> C_max^wait
  - Branch A (commit a): force single early commit a at s, disable further early commits -> C_max^a
  - Label: Y_{s,a,l} = C_max^wait(s, omega_l) - C_max^a(s, omega_l), normalized y = Y / tau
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


def _finish_rollout(env, obs) -> tuple[float, bool]:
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
    return float(env.current_time_after_step), bool(truncated["__all__"])


def _capture_snapshots_for_instance(task: dict) -> list[dict]:
    """Phase 1: run one strict trajectory to capture up to snapshots_per_inst tail snapshots."""
    setup_repo_path(allow_ray_stub=True)
    from configs import dfjspt_params
    from core.boundary_controller import BoundaryController
    from core.cross_window_env import CrossWindowEnv
    from core.exogenous_rng import ExogenousRNG
    from core.features_and_baselines import extract_candidate_features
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

    m, r, n_jobs = task["n_machines"], task["n_transbots"], task["n_jobs"]
    inst_id, tau = task["instance_id"], task["window"]
    max_snaps, max_cands = task["snapshots_per_inst"], task["max_cands"]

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

    env = CrossWindowEnv({
        "n_machines": m,
        "n_transbots": r,
        "time_window_size": tau,
        "enable_event_log": False,
        "check_invariants_each_step": False,
    })
    np.random.seed(20000 + inst_id)
    random.seed(20000 + inst_id)
    obs, _ = env.reset(options={
        "global_schedule": global_schedule,
        "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=m),
        "boundary_controller": BoundaryController(mode="strict", max_candidates=8),
        "exogenous_rng": ExogenousRNG(instance_id=inst_id, scenario_id=0),
        "instance_id": inst_id,
        "seed": 0,
    })

    snap_dir = RESEARCH_ROOT / "artifacts" / "step3" / "snapshots_tmp"
    snap_dir.mkdir(parents=True, exist_ok=True)

    captured_meta = []
    seen_windows = set()
    done = {"__all__": False}
    truncated = {"__all__": False}
    while not done["__all__"] and not truncated["__all__"]:
        if (
            env.decision_stage == 0
            and env.last_tail_candidates
            and env.ledger.current_window not in seen_windows
        ):
            pool = env.boundary_controller.truncate_candidates(env.last_tail_candidates)[:max_cands]
            if pool:
                snap_idx = len(captured_meta)
                w_idx = env.ledger.current_window
                snap_id = f"I{inst_id}_w{w_idx}_s{snap_idx}"
                cand_feats = [extract_candidate_features(env, c).tolist() for c in pool]
                pool_mean = np.mean(np.array(cand_feats, dtype=np.float32), axis=0).tolist()
                snap_file = snap_dir / f"{snap_id}.pkl"
                with snap_file.open("wb") as sf:
                    pickle.dump(
                        {
                            "env": env.snapshot(),
                            "obs": obs,
                            "pool": [(c.op_key, c.machine_id) for c in pool],
                            "cand_feats": cand_feats,
                            "pool_mean": pool_mean,
                        },
                        sf,
                    )
                captured_meta.append({
                    "instance_id": inst_id,
                    "snapshot_id": snap_id,
                    "window": int(w_idx),
                    "snapshot_time": float(env.current_time_after_step),
                    "snap_file": str(snap_file),
                    "n_machines": m,
                    "n_transbots": r,
                    "n_jobs": n_jobs,
                    "window_size": tau,
                })
                seen_windows.add(w_idx)
                if len(captured_meta) >= max_snaps:
                    break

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

    return captured_meta


def _run_paired_branch_unit(unit: dict) -> list[dict]:
    """Phase 2: run 1 wait branch + C commit branches for a single (snapshot, scenario)."""
    setup_repo_path(allow_ray_stub=True)
    from configs import dfjspt_params
    from core.boundary_controller import BoundaryController
    from core.exogenous_rng import ExogenousRNG

    m, r, n_jobs, tau = unit["n_machines"], unit["n_transbots"], unit["n_jobs"], unit["window_size"]
    inst_id, scen_id = unit["instance_id"], unit["scenario_id"]
    dfjspt_params.max_n_machines = m
    dfjspt_params.n_machines = m
    dfjspt_params.max_n_transbots = r
    dfjspt_params.n_transbots = r
    dfjspt_params.max_n_jobs = n_jobs
    dfjspt_params.n_jobs = n_jobs
    dfjspt_params.time_window_size = tau
    dfjspt_params.max_tspt_time = math.ceil(m ** 0.5) * 9

    with Path(unit["snap_file"]).open("rb") as sf:
        payload = pickle.load(sf)

    snap_env = payload["env"]
    snap_obs = payload["obs"]
    pool = payload["pool"]
    cand_feats = payload["cand_feats"]
    pool_mean = payload["pool_mean"]

    t0 = time.perf_counter()
    # Shared wait branch B
    env_w = snap_env.snapshot()
    env_w.exogenous_rng = ExogenousRNG(instance_id=inst_id, scenario_id=100 + scen_id)
    env_w.boundary_controller = BoundaryController(mode="strict")
    np.random.seed(30000 + inst_id * 100 + scen_id)
    c_wait, trunc_w = _finish_rollout(env_w, snap_obs)

    records = []
    for c_idx, (op_key, m_id) in enumerate(pool):
        env_c = snap_env.snapshot()
        env_c.exogenous_rng = ExogenousRNG(instance_id=inst_id, scenario_id=100 + scen_id)
        env_c.boundary_controller = BoundaryController(mode="strict")
        ok = env_c.force_early_commit_at_snapshot(op_key, m_id)
        if not ok:
            continue
        obs_c = {mid: env_c._get_machine_obs(mid) for mid in env_c.machine_agents}
        np.random.seed(30000 + inst_id * 100 + scen_id)
        c_commit, trunc_c = _finish_rollout(env_c, obs_c)

        y_raw = c_wait - c_commit
        records.append({
            "instance_id": inst_id,
            "snapshot_id": unit["snapshot_id"],
            "window": unit["window"],
            "snapshot_time": unit["snapshot_time"],
            "scenario_id": int(scen_id),
            "op_key": list(op_key),
            "machine_id": int(m_id),
            "c_wait": c_wait,
            "c_commit": c_commit,
            "Y_raw": y_raw,
            "y_norm": y_raw / float(tau),
            "truncated_any": bool(trunc_w or trunc_c),
            "features": cand_feats[c_idx],
            "pool_mean": pool_mean,
            "unit_wall_s": round(time.perf_counter() - t0, 2),
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="P2 fine-grained parallel paired branch collector.")
    parser.add_argument("--machines", type=int, default=10)
    parser.add_argument("--transbots", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--instances", type=int, default=6)
    parser.add_argument("--snapshots-per-inst", type=int, default=2)
    parser.add_argument("--max-cands", type=int, default=4)
    parser.add_argument("--scenarios", type=int, default=2)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    manifest = json.loads((RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json").read_text(encoding="utf-8"))
    inst_ids = manifest["splits"][args.split][: args.instances]

    t0 = time.perf_counter()
    cap_tasks = [
        {
            "n_machines": args.machines,
            "n_transbots": args.transbots,
            "n_jobs": args.jobs,
            "instance_id": inst_id,
            "window": args.window,
            "snapshots_per_inst": args.snapshots_per_inst,
            "max_cands": args.max_cands,
        }
        for inst_id in inst_ids
    ]
    print(f"[P2 Phase 1] Capturing snapshots across {len(cap_tasks)} train instances...")
    snap_metas = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(cap_tasks))) as ex:
        for fut in as_completed([ex.submit(_capture_snapshots_for_instance, t) for t in cap_tasks]):
            snap_metas.extend(fut.result())
    print(f"[P2 Phase 1] Captured {len(snap_metas)} snapshots in {time.perf_counter() - t0:.1f}s.")

    branch_units = [
        {**meta, "scenario_id": scen_id}
        for meta in snap_metas
        for scen_id in range(args.scenarios)
    ]
    print(f"[P2 Phase 2] Running {len(branch_units)} (snapshot, scenario) paired units across {args.workers} workers...")
    all_records = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_paired_branch_unit, u) for u in branch_units]
        for idx, fut in enumerate(as_completed(futs), 1):
            recs = fut.result()
            all_records.extend(recs)
            print(f"[P2 Phase 2] Unit {idx}/{len(branch_units)} done (+{len(recs)} samples, elapsed={time.perf_counter()-t0:.1f}s)")

    out_dir = RESEARCH_ROOT / "artifacts" / "step3"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"p2_paired_branches_M{args.machines}T{args.transbots}_J{args.jobs}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    ys = np.array([r["Y_raw"] for r in all_records], dtype=float)
    summary = {
        "n_instances": len(inst_ids),
        "n_snapshots": len({r["snapshot_id"] for r in all_records}),
        "n_samples": len(all_records),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "Y_mean": round(float(np.mean(ys)), 3) if len(ys) else 0.0,
        "Y_std": round(float(np.std(ys)), 3) if len(ys) else 0.0,
        "Y_p10": round(float(np.percentile(ys, 10)), 3) if len(ys) else 0.0,
        "Y_p50": round(float(np.percentile(ys, 50)), 3) if len(ys) else 0.0,
        "Y_p90": round(float(np.percentile(ys, 90)), 3) if len(ys) else 0.0,
        "frac_positive": round(float(np.mean(ys > 0)), 3) if len(ys) else 0.0,
        "frac_zero": round(float(np.mean(ys == 0)), 3) if len(ys) else 0.0,
        "frac_negative": round(float(np.mean(ys < 0)), 3) if len(ys) else 0.0,
        "dataset_path": str(jsonl_path),
    }
    report_path = out_dir / f"p2_summary_M{args.machines}T{args.transbots}_J{args.jobs}.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[P2] Done. Summary saved to {report_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
