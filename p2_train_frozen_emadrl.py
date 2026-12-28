"""P2-2: Train and freeze the original EMADRL PPO lower-level policy (ActionMaskingTorchRLModule)
on LocalSchedulingMultiAgentEnv using Ray RLlib 2.40.0 + Agents/note.md patches.

Trains strictly on our disjoint `train` split local schedules (zero test leakage) and exports:
  1. Official RLlib checkpoint under artifacts/p2_emadrl/rllib_ckpt_M{M}T{T}/
  2. Standalone frozen PyTorch weights under artifacts/p2_emadrl/frozen_emadrl_M{M}T{T}.pt
     for fast, deterministic multi-worker evaluation inside CrossWindowEnv.

Must be run with the isolated `emadrl-rllib` Python environment (ray==2.40.0).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import time
from pathlib import Path

import numpy as np
import torch

from _compat import RESEARCH_ROOT, setup_repo_path
EMADRL_ROOT = RESEARCH_ROOT.parent / "emadrl_scheduling"


def _build_emadrl_callback(local_files: list[str], n_machines: int, n_transbots: int, n_jobs: int):
    from ray.rllib.algorithms.callbacks import DefaultCallbacks
    from System.FactoryInstance import FactoryInstance
    from System.SchedulingInstance import SchedulingInstance

    class FrozenTrainCallback(DefaultCallbacks):
        def on_episode_created(self, *, episode, env_runner, metrics_logger, env, rl_module, env_index, **kwargs):
            fpath = local_files[int(np.random.randint(0, len(local_files)))]
            m_id = re.search(r"J(\d+)I(\d+)_(\d+)_ops", Path(fpath).name)
            inst_id = int(m_id.group(2)) if m_id else 1000
            win_id = int(m_id.group(3)) if m_id else 0
            with open(fpath, "rb") as f:
                ls = pickle.load(f)
            fi = FactoryInstance(seed=42, n_machines=n_machines, n_transbots=n_transbots)
            si = SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=n_machines)
            # Align each job's starting op & location with the sampled local window (supports win_id >= 0)
            for jid, ljob in ls.jobs.items():
                cur_ops = sorted(op_id for op_id, op in ljob.operations.items() if op.is_current_window)
                if cur_ops:
                    k0 = int(cur_ops[0])
                    job_obj = si.jobs[jid]
                    job_obj.current_processing_operation = k0
                    job_obj.job_progress = float(k0) / max(1, job_obj.num_total_processing_operations)
                    if k0 > 0:
                        prev_row = job_obj.operations_matrix[k0 - 1]
                        compat = np.where(prev_row > 0)[0]
                        if len(compat) > 0:
                            job_obj.current_location = f"machine_{int(compat[0])}"
            return {
                "factory_instance": fi,
                "scheduling_instance": si,
                "local_schedule": ls,
                "current_window": win_id,
                "instance_n_jobs": n_jobs,
                "current_instance_id": inst_id,
                "start_t_for_curr_time_window": 0.0,
                "local_result_file": None,
            }

    return FrozenTrainCallback


def main() -> None:
    parser = argparse.ArgumentParser(description="Train frozen original EMADRL PPO lower-level policy.")
    parser.add_argument("--machines", type=int, default=20)
    parser.add_argument("--transbots", type=int, default=6)
    parser.add_argument("--jobs", type=int, default=50)
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--bc-episodes", type=int, default=8, help="BC warm-start episodes on train windows before PPO")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    setup_repo_path(allow_ray_stub=False)
    import ray
    from configs import dfjspt_params
    from local_realtime_scheduling.Agents.action_mask_module import ActionMaskingTorchRLModule
    from local_realtime_scheduling.Environment.LocalSchedulingMultiAgentEnv_v3_4 import (
        LocalSchedulingMultiAgentEnv,
    )
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec
    from ray.rllib.utils.metrics import ENV_RUNNER_RESULTS, EPISODE_RETURN_MEAN

    dfjspt_params.max_n_machines = dfjspt_params.n_machines = args.machines
    dfjspt_params.max_n_transbots = dfjspt_params.n_transbots = args.transbots
    dfjspt_params.max_n_jobs = dfjspt_params.n_jobs = args.jobs
    dfjspt_params.time_window_size = args.window
    dfjspt_params.max_tspt_time = math.ceil(args.machines ** 0.5) * 9
    dfjspt_params.use_lstm = False

    ls_dir = RESEARCH_ROOT / "data" / "local_schedules" / f"M{args.machines}T{args.transbots}W{args.window}" / "train"
    all_local_files = sorted(str(p) for p in ls_dir.glob("*.pkl"))
    # Use clean w0 train windows (100% time-sync & zero-truncation) for stable PPO fine-tuning
    local_files = [f for f in all_local_files if "_0_ops" in Path(f).name] or all_local_files
    assert len(local_files) > 0, f"No training local schedules found in {ls_dir}"
    print(f"[P2-EMADRL] Found {len(local_files)} clean train local-window schedules in {ls_dir}", flush=True)

    env_config = {
        "n_machines": args.machines,
        "n_transbots": args.transbots,
        "factory_instance_seed": 42,
        "enable_dynamic_agent_filtering": False,
        "no_obs_solution_type": "dummy_agent",
    }
    example_env = LocalSchedulingMultiAgentEnv(env_config)
    cb_cls = _build_emadrl_callback(local_files, args.machines, args.transbots, args.jobs)

    ray.init(
        num_cpus=max(2, args.workers + 2),
        num_gpus=1 if torch.cuda.is_available() else 0,
        ignore_reinit_error=True,
        include_dashboard=False,
        runtime_env={"env_vars": {"PYTHONPATH": f"{EMADRL_ROOT};{RESEARCH_ROOT}"}},
    )

    from ray.tune.registry import register_env

    def _make_env(ecfg):
        from configs import dfjspt_params as _p
        _p.max_n_machines = _p.n_machines = ecfg["n_machines"]
        _p.max_n_transbots = _p.n_transbots = ecfg["n_transbots"]
        _p.max_n_jobs = _p.n_jobs = args.jobs
        _p.time_window_size = args.window
        _p.max_tspt_time = math.ceil(ecfg["n_machines"] ** 0.5) * 9
        return LocalSchedulingMultiAgentEnv(ecfg)

    register_env("emadrl_local_env", _make_env)

    cfg = (
        PPOConfig()
        .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
        .framework("torch")
        .environment(env="emadrl_local_env", env_config=env_config, disable_env_checking=True)
        .env_runners(
            num_env_runners=args.workers,
            num_envs_per_env_runner=1,
            batch_mode="complete_episodes",
            rollout_fragment_length="auto",
            sample_timeout_s=1200,
        )
        .training(
            train_batch_size_per_learner=args.batch_size,
            minibatch_size=512,
            entropy_coeff=0.001,
            num_epochs=5,
            lr=5e-5,
        )
        .learners(
            num_learners=0,
            num_cpus_per_learner=1,
            num_gpus_per_learner=1 if torch.cuda.is_available() else 0,
        )
        .rl_module(
            rl_module_spec=MultiRLModuleSpec(
                rl_module_specs={
                    "p_machine": RLModuleSpec(
                        module_class=ActionMaskingTorchRLModule,
                        observation_space=example_env.observation_spaces[example_env.machine_agents[0]],
                        action_space=example_env.action_spaces[example_env.machine_agents[0]],
                        model_config={},
                    ),
                    "p_transbot": RLModuleSpec(
                        module_class=ActionMaskingTorchRLModule,
                        observation_space=example_env.observation_spaces[example_env.transbot_agents[0]],
                        action_space=example_env.action_spaces[example_env.transbot_agents[0]],
                        model_config={},
                    ),
                }
            )
        )
        .multi_agent(
            policies={"p_machine", "p_transbot"},
            policy_mapping_fn=lambda agent_id, *a, **kw: "p_machine" if agent_id.startswith("machine") else "p_transbot",
        )
        .callbacks(cb_cls)
        .debugging(seed=args.seed)
    )

    algo = cfg.build()

    # Optional Behavioral Cloning warm-start on train windows (strictly disjoint train split)
    if args.bc_episodes > 0:
        from local_realtime_scheduling.BaselineMethods.DispatchingRules.machine_agent_heuristics import (
            MachineJobRule, MachineMaintRule, machine_heuristic,
        )
        from local_realtime_scheduling.BaselineMethods.DispatchingRules.transbot_agent_heuristics import (
            TransbotChargeRule, TransbotJobRule, transbot_heuristic,
        )
        from ray.rllib.core.columns import Columns
        from System.FactoryInstance import FactoryInstance
        from System.SchedulingInstance import SchedulingInstance

        bc_files = [f for f in local_files if "_0_ops" in Path(f).name] or local_files
        print(f"[P2-EMADRL] Collecting {args.bc_episodes} BC warm-start episodes on train split ({len(bc_files)} w0 files)...", flush=True)
        bc_m_obs, bc_m_act, bc_t_obs, bc_t_act = [], [], [], []
        bc_env = _make_env(env_config)
        for ep_i in range(args.bc_episodes):
            fpath = bc_files[ep_i % len(bc_files)]
            m_id = re.search(r"J(\d+)I(\d+)_(\d+)_ops", Path(fpath).name)
            inst_id = int(m_id.group(2)) if m_id else 1000
            win_id = int(m_id.group(3)) if m_id else 0
            with open(fpath, "rb") as f:
                ls = pickle.load(f)
            fi = FactoryInstance(seed=42, n_machines=args.machines, n_transbots=args.transbots)
            si = SchedulingInstance(seed=52 + inst_id, n_jobs=args.jobs, n_machines=args.machines)
            for jid, ljob in ls.jobs.items():
                cur_ops = sorted(op_id for op_id, op in ljob.operations.items() if op.is_current_window)
                if cur_ops:
                    k0 = int(cur_ops[0])
                    job_obj = si.jobs[jid]
                    job_obj.current_processing_operation = k0
                    job_obj.job_progress = float(k0) / max(1, job_obj.num_total_processing_operations)
                    if k0 > 0:
                        compat = np.where(job_obj.operations_matrix[k0 - 1] > 0)[0]
                        if len(compat) > 0:
                            job_obj.current_location = f"machine_{int(compat[0])}"
            obs, _ = bc_env.reset(options={
                "factory_instance": fi, "scheduling_instance": si, "local_schedule": ls,
                "current_window": win_id, "instance_n_jobs": args.jobs,
                "current_instance_id": inst_id, "start_t_for_curr_time_window": 0.0, "local_result_file": None,
            })
            done_flag = False
            while not done_flag:
                acts = {}
                for aid, o in obs.items():
                    if aid.startswith("machine"):
                        a = int(machine_heuristic(o, MachineJobRule.MONR, MachineMaintRule.PERIODIC, bc_env.initial_estimated_makespan, 100))
                        if np.sum(o["action_mask"]) > 1:
                            bc_m_obs.append(o)
                            bc_m_act.append(a)
                    else:
                        a = int(transbot_heuristic(o, TransbotJobRule.NEAREST, TransbotChargeRule.NEVER))
                        if np.sum(o["action_mask"]) > 1:
                            bc_t_obs.append(o)
                            bc_t_act.append(a)
                    acts[aid] = a
                obs, _, term, trunc, _ = bc_env.step(acts)
                done_flag = bool(term["__all__"] or trunc["__all__"])

        def _train_bc(mod, obs_list, act_list, name: str, epochs: int = 18, bs: int = 256):
            if not obs_list:
                return
            mod.train()
            for p in mod.parameters():
                p.requires_grad_(True)
            dev = next(mod.parameters()).device
            opt = torch.optim.Adam(mod.parameters(), lr=1e-3)
            ce = torch.nn.CrossEntropyLoss()
            n = len(obs_list)
            for ep in range(epochs):
                perm = np.random.permutation(n)
                losses = []
                for start in range(0, n, bs):
                    idx = perm[start : start + bs]
                    batch_mask = torch.as_tensor(np.stack([obs_list[i]["action_mask"] for i in idx]), dtype=torch.float32, device=dev)
                    obs_keys = list(obs_list[0]["observation"].keys())
                    batch_sub = {
                        k: torch.as_tensor(np.stack([obs_list[i]["observation"][k] for i in idx]), dtype=torch.float32, device=dev)
                        for k in obs_keys
                    }
                    y = torch.as_tensor([act_list[i] for i in idx], dtype=torch.long, device=dev)
                    with torch.enable_grad():
                        am, prepped = mod._preprocess_batch({Columns.OBS: {"action_mask": batch_mask, "observation": batch_sub}})
                        out = mod.forward_train(prepped)
                        out = mod._mask_action_logits(out, am)
                        loss = ce(out[Columns.ACTION_DIST_INPUTS], y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.item()))
                if ep in (0, epochs - 1):
                    print(f"[P2-EMADRL BC-{name}] ep={ep+1}/{epochs} n={n} loss={np.mean(losses):.4f}", flush=True)

        m_mod = algo.get_module("p_machine")
        t_mod = algo.get_module("p_transbot")
        _train_bc(m_mod, bc_m_obs, bc_m_act, "machine")
        _train_bc(t_mod, bc_t_obs, bc_t_act, "transbot")
        # Push BC-warm-started weights from local env_runner module into learner_group, then sync to all workers
        algo.learner_group.set_weights({
            "p_machine": m_mod.get_state(),
            "p_transbot": t_mod.get_state(),
        })
        algo.env_runner_group.sync_weights(from_worker_or_learner_group=algo.learner_group)
        print("[P2-EMADRL] BC warm-start synced to all RLlib env runners; starting PPO fine-tuning...", flush=True)

    history = []
    t0 = time.perf_counter()
    for it in range(args.iters):
        res = algo.train()
        er = res.get(ENV_RUNNER_RESULTS, {})
        ret = er.get(EPISODE_RETURN_MEAN, float("nan"))
        ep_len = er.get("episode_len_mean", float("nan"))
        rec = {
            "iter": it,
            "episode_return_mean": None if np.isnan(ret) else round(float(ret), 3),
            "episode_len_mean": None if np.isnan(ep_len) else round(float(ep_len), 2),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        print(f"[P2-EMADRL iter {it:02d}/{args.iters}] return={rec['episode_return_mean']} | len={rec['episode_len_mean']} ({rec['elapsed_s']}s)", flush=True)

    out_dir = RESEARCH_ROOT / "artifacts" / "p2_emadrl"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / f"rllib_ckpt_M{args.machines}T{args.transbots}_seed{args.seed}"
    algo.save(str(ckpt_dir))

    # Export standalone frozen PyTorch weights for fast deterministic inference in CrossWindowEnv
    m_mod = algo.get_module("p_machine")
    t_mod = algo.get_module("p_transbot")
    pt_path = out_dir / f"frozen_emadrl_M{args.machines}T{args.transbots}_seed{args.seed}.pt"
    torch.save(
        {
            "n_machines": args.machines,
            "n_transbots": args.transbots,
            "n_jobs": args.jobs,
            "window": args.window,
            "seed": args.seed,
            "p_machine_state_dict": {k: v.cpu() for k, v in m_mod.state_dict().items()},
            "p_transbot_state_dict": {k: v.cpu() for k, v in t_mod.state_dict().items()},
            "history": history,
        },
        pt_path,
    )
    (out_dir / f"train_log_M{args.machines}T{args.transbots}_seed{args.seed}.json").write_text(
        json.dumps({"config": vars(args), "history": history, "pt_path": str(pt_path), "ckpt_dir": str(ckpt_dir)}, indent=2),
        encoding="utf-8",
    )
    print(f"[P2-EMADRL] Saved frozen EMADRL PPO weights to {pt_path}", flush=True)
    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
