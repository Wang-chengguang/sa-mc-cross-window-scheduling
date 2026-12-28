"""Step 2 (P0): Comprehensive Semantic Verification & Gate 1 Acceptance Suite.

Tests:
  1. WindowPlan & OperationLedger contracts (uniqueness, precedence, exclusion, empty windows,
     in-transit handover, running across boundary, full-window early completion).
  2. Hand-calculated positive example (+10 gain) and counterexample (-6 degradation) from Section 2.
  3. Real CrossWindowEnv tests:
     a) Same-location processing (skip transport) & in-transit cross-window handover.
     b) Real instance J50I3000: B1 strict handover vs Early-SPT, checking 497/497 ops,
        0 invariant violations, tail metrics, and paired snapshot branching independence.

Usage:
  python step2_verify_p0.py
"""
from __future__ import annotations

import json
import math
import pickle
import random
import time
import unittest
from pathlib import Path

import numpy as np

from _compat import RESEARCH_ROOT, setup_repo_path

setup_repo_path(allow_ray_stub=True)

from core.boundary_controller import BoundaryController
from core.cross_window_env import CrossWindowEnv
from core.exogenous_rng import ExogenousRNG
from core.ledger import EventLog, OperationLedger, WindowPlan


def _make_dummy_global_schedule(ops_spec, makespan=900.0):
    """Build a minimal GlobalSchedule-compatible object for unit tests.
    ops_spec: list of (job_id, op_id, start, finish, machine_id)
    """
    from global_scheduling.InterfaceWithLocal.convert_schedule_to_class import (
        GlobalSchedule,
        Job_schedule,
        Operation_schedule,
    )

    gs = GlobalSchedule()
    gs.makespan = makespan
    jobs_map = {}
    for j_id, op_id, st, fn, m_id in ops_spec:
        if j_id not in jobs_map:
            js = Job_schedule(j_id)
            js.arrival_time = 0.0
            js.due_date = 1e8
            jobs_map[j_id] = js
        op = Operation_schedule(
            job_id=j_id,
            operation_id=op_id,
            scheduled_start_processing_time=st,
            scheduled_finish_processing_time=fn,
            assigned_machine=m_id,
            assigned_transbot=0,
        )
        jobs_map[j_id].add_operation(op)
    for j_id in sorted(jobs_map):
        gs.add_job(jobs_map[j_id])
    return gs


class TestP0LedgerAndPlan(unittest.TestCase):
    def test_window_plan_skips_empty_and_ignores_lookahead_pollution(self):
        # Window 0: [0,300), Window 1: [300,600) EMPTY, Window 2: [600,900)
        gs = _make_dummy_global_schedule(
            [
                (0, 0, 10, 290, 0),
                (0, 1, 610, 700, 1),
            ],
            makespan=700.0,
        )
        plan = WindowPlan(gs, time_window_size=300)
        self.assertEqual(plan.num_windows, 2)
        self.assertEqual(plan.owner[(0, 0)], 0)
        self.assertEqual(plan.owner[(0, 1)], 1)
        # planned_end[0] MUST be 300 (strictly from window 0), NOT 700
        self.assertEqual(plan.planned_end[0], 300.0)
        self.assertEqual(plan.planned_end[1], 700.0)

    def test_ledger_precedence_exclusion_in_transit_and_skip_completed(self):
        # A=(0,0) in w0, B=(1,0) in w1, C=(0,1) in w1, D=(2,0) in w2
        gs = _make_dummy_global_schedule(
            [
                (0, 0, 0, 20, 0),
                (1, 0, 310, 330, 1),
                (0, 1, 320, 340, 1),
                (2, 0, 610, 630, 0),
            ],
            makespan=630.0,
        )
        plan = WindowPlan(gs, time_window_size=300)
        ledger = OperationLedger(plan)

        # Commit & start A in w0 -> enters tail
        self.assertTrue(ledger.commit((0, 0), 0, time=0, is_early=False))
        self.assertFalse(ledger.is_tail())  # reserved != running
        ledger.mark_running((0, 0), 0, time=0)
        self.assertTrue(ledger.is_tail())

        # C=(0,1) predecessor not done -> rejected; D=(2,0) in w2 -> rejected; m0 busy -> rejected
        self.assertFalse(ledger.commit((0, 1), 1, time=5, is_early=True))
        self.assertFalse(ledger.commit((2, 0), 1, time=5, is_early=True))
        self.assertFalse(ledger.commit((1, 0), 0, time=5, is_early=True))

        # B=(1,0) early commit on m1 -> accepted, then in-transit across window boundary
        self.assertTrue(ledger.commit((1, 0), 1, time=5, is_early=True))
        ledger.mark_in_transit((1, 0), 0, time=6)
        ledger.mark_done((0, 0), 0, time=20)
        advanced = ledger.advance_windows(time=20)
        self.assertEqual(advanced, [0])
        self.assertEqual(ledger.current_window, 1)
        # B remains in_transit on m1 after handover; cannot be double-committed
        self.assertEqual(ledger.state[(1, 0)], "in_transit")
        self.assertEqual(ledger.machine_op[1], (1, 0))
        self.assertFalse(ledger.commit((1, 0), 2, time=20, is_early=False))

        # B arrives and runs, finishes; C commits & finishes -> w1 completes
        ledger.mark_arrived((1, 0), 0, time=22)
        ledger.mark_running((1, 0), 1, time=22)
        ledger.mark_done((1, 0), 1, time=38)
        self.assertTrue(ledger.commit((0, 1), 0, time=21, is_early=False))
        ledger.mark_running((0, 1), 0, time=21)
        ledger.mark_done((0, 1), 0, time=25)
        self.assertEqual(ledger.advance_windows(time=38), [1])
        self.assertEqual(ledger.current_window, 2)
        ledger.check_invariants()

    def test_full_next_window_completed_early_skips_cleanly(self):
        # w0: (0,0), w1: (1,0), w2: (2,0)
        gs = _make_dummy_global_schedule(
            [(0, 0, 0, 50, 0), (1, 0, 310, 320, 1), (2, 0, 610, 630, 0)],
            makespan=630.0,
        )
        ledger = OperationLedger(WindowPlan(gs, 300))
        ledger.commit((0, 0), 0, 0, is_early=False)
        ledger.mark_running((0, 0), 0, 0)
        # Early commit and finish ALL of w1 before w0 ends
        self.assertTrue(ledger.commit((1, 0), 1, 5, is_early=True))
        ledger.mark_running((1, 0), 1, 5)
        ledger.mark_done((1, 0), 1, 15)
        # Still in w0, so w2 cannot be committed early (only w+1 allowed)
        self.assertFalse(ledger.commit((2, 0), 1, 16, is_early=True))
        # Now w0 finishes -> advances directly across w0 AND w1 to w2!
        ledger.mark_done((0, 0), 0, 50)
        advanced = ledger.advance_windows(50)
        self.assertEqual(advanced, [0, 1])
        self.assertEqual(ledger.current_window, 2)
        ledger.check_invariants()

    def test_section2_hand_calculated_positive_and_counterexample(self):
        """Exact verification of the Section 2 hand-calculated positive (+10) & counterexample (-6)."""
        def simulate_counterexample(include_job_c: bool, early_commit_b: bool) -> int:
            # t=10: M0 busy with A=(0,0) until 20. M1 idle. M2 idle.
            # B=(1,0) on M1 dur=16 (in w1).
            # If include_job_c: C_1=(0,1) on M1 dur=1 (predecessor A=(0,0)), C_2=(0,2) on M2 dur=30.
            ops = [(0, 0, 0, 20, 0), (1, 0, 300, 316, 1)]
            if include_job_c:
                ops.extend([(0, 1, 300, 301, 1), (0, 2, 301, 331, 2)])
            ledger = OperationLedger(WindowPlan(_make_dummy_global_schedule(ops, 400.0), 300))

            # Advance to t=10 with A running on M0 until 20
            ledger.commit((0, 0), 0, 0, is_early=False)
            ledger.mark_running((0, 0), 0, 0)
            running_end = {0: ((0, 0), 20)}

            if early_commit_b:
                self.assertTrue(ledger.commit((1, 0), 1, 10, is_early=True))
                ledger.mark_running((1, 0), 1, 10)
                running_end[1] = ((1, 0), 26)

            for t in range(11, 100):
                for m_id in list(running_end.keys()):
                    op_k, end_t = running_end[m_id]
                    if t == end_t:
                        ledger.mark_done(op_k, m_id, t)
                        del running_end[m_id]
                ledger.advance_windows(t)
                if ledger.is_all_done():
                    ledger.check_invariants()
                    return t
                # Prioritize C_1=(0,1) over B=(1,0) on M1 when both are open in w1
                if ledger.current_window == 1:
                    if include_job_c and ledger.state[(0, 1)] == "open" and 1 not in ledger.machine_op:
                        ledger.commit((0, 1), 1, t, is_early=False)
                        ledger.mark_running((0, 1), 1, t)
                        running_end[1] = ((0, 1), t + 1)
                    if ledger.state[(1, 0)] == "open" and 1 not in ledger.machine_op:
                        ledger.commit((1, 0), 1, t, is_early=False)
                        ledger.mark_running((1, 0), 1, t)
                        running_end[1] = ((1, 0), t + 16)
                    if (
                        include_job_c
                        and ledger.state[(0, 2)] == "open"
                        and ledger.predecessor_done((0, 2))
                        and 2 not in ledger.machine_op
                    ):
                        ledger.commit((0, 2), 2, t, is_early=False)
                        ledger.mark_running((0, 2), 2, t)
                        running_end[2] = ((0, 2), t + 30)
            raise AssertionError("Did not finish within 100 steps")

        # Without C: wait=36, early=26 (+10 gain)
        self.assertEqual(simulate_counterexample(include_job_c=False, early_commit_b=False), 36)
        self.assertEqual(simulate_counterexample(include_job_c=False, early_commit_b=True), 26)
        # With C: wait=51, early=57 (-6 degradation!)
        self.assertEqual(simulate_counterexample(include_job_c=True, early_commit_b=False), 51)
        self.assertEqual(simulate_counterexample(include_job_c=True, early_commit_b=True), 57)


def _run_cross_window_rollout(
    env: CrossWindowEnv,
    obs: dict,
    policy_name: str = "MONR-PERIODIC-NEAREST-NEVER",
) -> dict:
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
            elif agent_id.startswith("transbot"):
                actions[agent_id] = int(
                    transbot_heuristic(
                        obs=o,
                        job_rule=TransbotJobRule.NEAREST,
                        charge_rule=TransbotChargeRule.NEVER,
                    )
                )
        obs, _, done, truncated, _ = env.step(actions)

    return {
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
    }


class TestP0RealCrossWindowEnv(unittest.TestCase):
    def test_real_j50_i3000_b1_strict_early_spt_and_paired_branching(self):
        from configs import dfjspt_params
        from System.SchedulingInstance import SchedulingInstance

        n_machines, n_transbots, n_jobs, inst_id = 10, 10, 50, 3000
        dfjspt_params.max_n_machines = n_machines
        dfjspt_params.n_machines = n_machines
        dfjspt_params.max_n_transbots = n_transbots
        dfjspt_params.n_transbots = n_transbots
        dfjspt_params.max_n_jobs = n_jobs
        dfjspt_params.n_jobs = n_jobs
        dfjspt_params.time_window_size = 300
        dfjspt_params.max_tspt_time = math.ceil(n_machines ** 0.5) * 9

        gs_path = RESEARCH_ROOT / "data" / "global_schedules" / "M10T10" / f"global_schedule_J{n_jobs}I{inst_id}.pkl"
        self.assertTrue(gs_path.exists(), f"Missing global schedule {gs_path}; run Step 1 first.")
        with gs_path.open("rb") as f:
            global_schedule = pickle.load(f)

        # 1) Run B1 strict handover with ExogenousRNG
        t0 = time.perf_counter()
        env_b1 = CrossWindowEnv({
            "n_machines": n_machines,
            "n_transbots": n_transbots,
            "time_window_size": 300,
            "enable_event_log": True,
            "check_invariants_each_step": True,
        })
        np.random.seed(12345)
        random.seed(12345)
        obs_b1, _ = env_b1.reset(options={
            "global_schedule": global_schedule,
            "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=n_machines),
            "boundary_controller": BoundaryController(mode="strict"),
            "exogenous_rng": ExogenousRNG(instance_id=inst_id, scenario_id=0),
            "instance_id": inst_id,
            "seed": 12345,
        })
        res_b1 = _run_cross_window_rollout(env_b1, obs_b1)
        wall_b1 = time.perf_counter() - t0
        self.assertTrue(res_b1["done"])
        self.assertFalse(res_b1["truncated"])
        self.assertEqual(res_b1["done_ops"], res_b1["total_ops"])
        self.assertEqual(res_b1["early_commits"], 0)

        # 2) Run Early-SPT with identical ExogenousRNG
        t1 = time.perf_counter()
        env_spt = CrossWindowEnv({
            "n_machines": n_machines,
            "n_transbots": n_transbots,
            "time_window_size": 300,
            "enable_event_log": True,
            "check_invariants_each_step": True,
        })
        np.random.seed(12345)
        random.seed(12345)
        obs_spt, _ = env_spt.reset(options={
            "global_schedule": global_schedule,
            "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=n_machines),
            "boundary_controller": BoundaryController(mode="spt", max_candidates=8),
            "exogenous_rng": ExogenousRNG(instance_id=inst_id, scenario_id=0),
            "instance_id": inst_id,
            "seed": 12345,
        })
        res_spt = _run_cross_window_rollout(env_spt, obs_spt)
        wall_spt = time.perf_counter() - t1
        self.assertTrue(res_spt["done"])
        self.assertFalse(res_spt["truncated"])
        self.assertEqual(res_spt["done_ops"], res_spt["total_ops"])

        # 3) Test paired snapshot branching from the FIRST tail step with feasible candidates
        env_probe = CrossWindowEnv({
            "n_machines": n_machines,
            "n_transbots": n_transbots,
            "time_window_size": 300,
            "enable_event_log": False,
            "check_invariants_each_step": True,
        })
        np.random.seed(12345)
        random.seed(12345)
        obs_p, _ = env_probe.reset(options={
            "global_schedule": global_schedule,
            "scheduling_instance": SchedulingInstance(seed=52 + inst_id, n_jobs=n_jobs, n_machines=n_machines),
            "boundary_controller": BoundaryController(mode="strict"),
            "exogenous_rng": ExogenousRNG(instance_id=inst_id, scenario_id=0),
            "instance_id": inst_id,
            "seed": 12345,
        })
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

        captured_snap = None
        captured_obs = None
        captured_cand = None
        done = {"__all__": False}
        truncated = {"__all__": False}
        while not done["__all__"] and not truncated["__all__"]:
            if env_probe.decision_stage == 0 and env_probe.last_tail_candidates:
                captured_snap = env_probe.snapshot()
                captured_obs = {k: v for k, v in obs_p.items()}
                captured_cand = env_probe.last_tail_candidates[0]
                break
            actions = {}
            for agent_id, o in obs_p.items():
                if agent_id.startswith("machine"):
                    actions[agent_id] = int(
                        machine_heuristic(
                            obs=o,
                            job_rule=MachineJobRule.MONR,
                            maint_rule=MachineMaintRule.PERIODIC,
                            due_date=env_probe.initial_estimated_makespan,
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
            obs_p, _, done, truncated, _ = env_probe.step(actions)

        self.assertIsNotNone(captured_snap, "Expected at least one tail step with feasible candidates on J50I3000!")
        branch_wait = captured_snap.snapshot()
        branch_commit = captured_snap.snapshot()
        ok = branch_commit.force_early_commit_at_snapshot(captured_cand.op_key, captured_cand.machine_id)
        self.assertTrue(ok)
        # Original snapshot MUST remain untouched
        self.assertEqual(captured_snap.ledger.state[captured_cand.op_key], "open")
        self.assertEqual(branch_wait.ledger.state[captured_cand.op_key], "open")
        self.assertEqual(branch_commit.ledger.state[captured_cand.op_key], "reserved")

        # Refresh machine obs for branch_commit after forced reservation
        obs_commit = {m_id: branch_commit._get_machine_obs(m_id) for m_id in branch_commit.machine_agents}
        np.random.seed(999)
        res_wait = _run_cross_window_rollout(branch_wait, captured_obs)
        np.random.seed(999)
        res_commit = _run_cross_window_rollout(branch_commit, obs_commit)
        self.assertTrue(res_wait["done"] and res_commit["done"])
        self.assertEqual(res_wait["done_ops"], res_commit["done_ops"])

        # Save P0 verification report
        report = {
            "instance": f"M{n_machines}T{n_transbots}_J{n_jobs}I{inst_id}",
            "B1_strict": {**res_b1, "wall_s": round(wall_b1, 2)},
            "Early_SPT": {**res_spt, "wall_s": round(wall_spt, 2)},
            "paired_branch_smoke": {
                "snapshot_time": float(captured_snap.current_time_after_step),
                "candidate_op": list(captured_cand.op_key),
                "candidate_machine": int(captured_cand.machine_id),
                "makespan_wait": res_wait["makespan"],
                "makespan_commit": res_commit["makespan"],
                "net_gain_Y": res_wait["makespan"] - res_commit["makespan"],
            },
        }
        out_path = RESEARCH_ROOT / "artifacts" / "step2" / "p0_verification_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        env_b1.event_log.save_jsonl(RESEARCH_ROOT / "artifacts" / "step2" / "b1_strict_events.jsonl")
        env_spt.event_log.save_jsonl(RESEARCH_ROOT / "artifacts" / "step2" / "early_spt_events.jsonl")

        print("\n=== P0 REAL-INSTANCE VERIFICATION SUMMARY ===")
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
