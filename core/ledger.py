"""Immutable WindowPlan, unique OperationLedger, and structured EventLog (Section 9.2)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

OpKey = Tuple[int, int]  # (job_id, operation_id)

VALID_STATES = ("open", "reserved", "in_transit", "arrived", "running", "done")


@dataclass(frozen=True)
class PlannedOpInfo:
    op_key: OpKey
    owner_window: int
    nominal_start: float
    nominal_finish: float
    planned_machine: Optional[int]
    planned_transbot: Optional[int]


class WindowPlan:
    """Immutable mapping from GlobalSchedule operations to ordinal non-empty windows.

    Guarantees:
      - Every operation belongs to exactly one ordinal non-empty window w in {0, ..., W-1}.
      - Empty nominal windows are skipped in order.
      - planned_end[w] is computed strictly from members[w] (never polluted by lookahead ops).
    """

    def __init__(self, global_schedule, time_window_size: int = 300):
        self.time_window_size = int(time_window_size)
        self.global_makespan = float(global_schedule.makespan)
        self.n_jobs = len(global_schedule.jobs)

        # Bucket operations by nominal window index floor(S_bar / tau)
        raw_buckets: Dict[int, List[tuple[OpKey, object]]] = {}
        for job in global_schedule.jobs:
            for op in job.operations:
                s_bar = float(op.scheduled_start_processing_time)
                nom_w = max(0, int(math.floor(s_bar / self.time_window_size)))
                raw_buckets.setdefault(nom_w, []).append(((int(job.job_id), int(op.operation_id)), op))

        # Compress to ordinal non-empty windows
        self.nominal_window_ids: List[int] = sorted(raw_buckets.keys())
        self.num_windows: int = len(self.nominal_window_ids)
        self.members: List[Set[OpKey]] = []
        self.owner: Dict[OpKey, int] = {}
        self.op_info: Dict[OpKey, PlannedOpInfo] = {}
        self.planned_start: List[float] = []
        self.planned_end: List[float] = []
        self.job_ops_in_window: List[Dict[int, List[int]]] = []

        for ord_w, nom_w in enumerate(self.nominal_window_ids):
            bucket = raw_buckets[nom_w]
            w_set: Set[OpKey] = set()
            w_job_ops: Dict[int, List[int]] = {}
            nom_start = float(nom_w * self.time_window_size)
            nom_end = min(float((nom_w + 1) * self.time_window_size), self.global_makespan)
            max_finish = nom_end

            for op_key, op in bucket:
                if op_key in self.owner:
                    raise ValueError(f"Duplicate operation in GlobalSchedule: {op_key}")
                w_set.add(op_key)
                self.owner[op_key] = ord_w
                w_job_ops.setdefault(op_key[0], []).append(op_key[1])
                fin = float(op.scheduled_finish_processing_time)
                if fin > max_finish:
                    max_finish = fin
                self.op_info[op_key] = PlannedOpInfo(
                    op_key=op_key,
                    owner_window=ord_w,
                    nominal_start=float(op.scheduled_start_processing_time),
                    nominal_finish=fin,
                    planned_machine=op.assigned_machine,
                    planned_transbot=op.assigned_transbot,
                )

            for j_id in w_job_ops:
                w_job_ops[j_id].sort()

            self.members.append(w_set)
            self.job_ops_in_window.append(w_job_ops)
            self.planned_start.append(nom_start)
            self.planned_end.append(max_finish)

        # Precedence monotonicity check across ordinal windows
        for j, k in self.owner:
            if k < 0:
                raise ValueError(f"Negative operation id: {(j, k)}")
            if k > 0:
                prev_key = (j, k - 1)
                if prev_key not in self.owner:
                    raise ValueError(f"Missing predecessor {prev_key} for {(j, k)}")
                if self.owner[prev_key] > self.owner[(j, k)]:
                    raise ValueError(
                        f"Out-of-order window ownership: {prev_key} in w={self.owner[prev_key]} "
                        f"> {(j, k)} in w={self.owner[(j, k)]}"
                    )

    @property
    def total_ops(self) -> int:
        return len(self.owner)

    def next_window(self, w: int) -> Optional[int]:
        if w + 1 < self.num_windows:
            return w + 1
        return None


@dataclass
class EventRecord:
    time: float
    stage: int
    event_type: str
    op: Optional[OpKey] = None
    resource: Optional[str] = None
    prev_state: Optional[str] = None
    next_state: Optional[str] = None
    reason: Optional[str] = None
    window: Optional[int] = None


class EventLog:
    """Structured event log supporting exact reconstruction and JSONL export."""

    def __init__(self, instance_id: int = 0, seed: int = 0, enabled: bool = True):
        self.instance_id = instance_id
        self.seed = seed
        self.enabled = enabled
        self.events: List[EventRecord] = []

    def record(
        self,
        time: float,
        stage: int,
        event_type: str,
        op: Optional[OpKey] = None,
        resource: Optional[str] = None,
        prev_state: Optional[str] = None,
        next_state: Optional[str] = None,
        reason: Optional[str] = None,
        window: Optional[int] = None,
    ) -> None:
        if not self.enabled:
            return
        self.events.append(
            EventRecord(
                time=float(time),
                stage=int(stage),
                event_type=event_type,
                op=op,
                resource=resource,
                prev_state=prev_state,
                next_state=next_state,
                reason=reason,
                window=window,
            )
        )

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for e in self.events:
                f.write(
                    json.dumps(
                        {
                            "instance": self.instance_id,
                            "seed": self.seed,
                            "time": e.time,
                            "stage": e.stage,
                            "window": e.window,
                            "event_type": e.event_type,
                            "op": list(e.op) if e.op is not None else None,
                            "resource": e.resource,
                            "prev_state": e.prev_state,
                            "next_state": e.next_state,
                            "reason": e.reason,
                        }
                    )
                    + "\n"
                )


class OperationLedger:
    """Single source of truth for operation lifecycle across windows.

    States: open -> reserved -> [in_transit -> arrived] -> running -> done
    """

    def __init__(self, window_plan: WindowPlan, event_log: Optional[EventLog] = None):
        self.plan = window_plan
        self.event_log = event_log

        self.state: Dict[OpKey, str] = {op: "open" for op in window_plan.owner}
        self.op_machine: Dict[OpKey, int] = {}
        self.op_transbot: Dict[OpKey, int] = {}
        self.machine_op: Dict[int, OpKey] = {}  # active reservation or running op on machine
        self.transbot_op: Dict[int, OpKey] = {}  # active transport op on transbot

        self.commit_time: Dict[OpKey, float] = {}
        self.start_time: Dict[OpKey, float] = {}
        self.finish_time: Dict[OpKey, float] = {}
        self.early_committed: Set[OpKey] = set()

        self.current_window: int = 0
        self.window_actual_start: Dict[int, float] = {0: 0.0}
        self.window_actual_end: Dict[int, float] = {}

    def is_all_done(self) -> bool:
        return self.current_window >= self.plan.num_windows

    def n_not_started_in_window(self, w: Optional[int] = None) -> int:
        w = self.current_window if w is None else w
        if w >= self.plan.num_windows:
            return 0
        return sum(1 for o in self.plan.members[w] if self.state[o] not in ("running", "done"))

    def n_not_finished_in_window(self, w: Optional[int] = None) -> int:
        w = self.current_window if w is None else w
        if w >= self.plan.num_windows:
            return 0
        return sum(1 for o in self.plan.members[w] if self.state[o] != "done")

    def is_tail(self) -> bool:
        """h_t = 1{N_w^start(t) == 0, N_w^finish(t) > 0, n(w) exists} (Section 4.1)."""
        if self.current_window >= self.plan.num_windows:
            return False
        if self.plan.next_window(self.current_window) is None:
            return False
        return (
            self.n_not_started_in_window(self.current_window) == 0
            and self.n_not_finished_in_window(self.current_window) > 0
        )

    def predecessor_done(self, op_key: OpKey) -> bool:
        j, k = op_key
        if k == 0:
            return True
        return self.state[(j, k - 1)] == "done"

    def commit(
        self,
        op_key: OpKey,
        machine_id: int,
        time: float,
        *,
        is_early: bool = False,
        stage: int = 0,
    ) -> bool:
        if self.state.get(op_key) != "open":
            return False
        if machine_id in self.machine_op:
            return False
        owner_w = self.plan.owner[op_key]
        if is_early:
            if owner_w != self.current_window + 1 or not self.is_tail():
                return False
            if not self.predecessor_done(op_key):
                return False
        else:
            if owner_w != self.current_window:
                return False

        prev = self.state[op_key]
        self.state[op_key] = "reserved"
        self.op_machine[op_key] = machine_id
        self.machine_op[machine_id] = op_key
        self.commit_time[op_key] = float(time)
        if is_early:
            self.early_committed.add(op_key)
        if self.event_log:
            self.event_log.record(
                time=time,
                stage=stage,
                event_type="early_commit" if is_early else "commit",
                op=op_key,
                resource=f"machine{machine_id}",
                prev_state=prev,
                next_state="reserved",
                window=self.current_window,
            )
        return True

    def mark_in_transit(self, op_key: OpKey, transbot_id: int, time: float) -> None:
        prev = self.state[op_key]
        if prev != "reserved":
            raise ValueError(f"Cannot mark {op_key} in_transit from state {prev}")
        self.state[op_key] = "in_transit"
        self.op_transbot[op_key] = transbot_id
        self.transbot_op[transbot_id] = op_key
        if self.event_log:
            self.event_log.record(
                time=time,
                stage=1,
                event_type="start_transport",
                op=op_key,
                resource=f"transbot{transbot_id}",
                prev_state=prev,
                next_state="in_transit",
                window=self.current_window,
            )

    def mark_arrived(self, op_key: OpKey, transbot_id: int, time: float) -> None:
        prev = self.state[op_key]
        if prev != "in_transit":
            raise ValueError(f"Cannot mark {op_key} arrived from state {prev}")
        self.state[op_key] = "arrived"
        if self.transbot_op.get(transbot_id) == op_key:
            del self.transbot_op[transbot_id]
        if self.event_log:
            self.event_log.record(
                time=time,
                stage=1,
                event_type="finish_transport",
                op=op_key,
                resource=f"transbot{transbot_id}",
                prev_state=prev,
                next_state="arrived",
                window=self.current_window,
            )

    def mark_running(self, op_key: OpKey, machine_id: int, time: float) -> None:
        prev = self.state[op_key]
        if prev not in ("reserved", "arrived"):
            raise ValueError(f"Cannot start {op_key} on machine{machine_id} from state {prev}")
        if self.machine_op.get(machine_id) != op_key:
            raise ValueError(
                f"Machine{machine_id} reservation mismatch: has {self.machine_op.get(machine_id)}, starting {op_key}"
            )
        if not self.predecessor_done(op_key):
            raise ValueError(f"Predecessor not done before starting {op_key}")
        self.state[op_key] = "running"
        self.start_time[op_key] = float(time)
        if self.event_log:
            self.event_log.record(
                time=time,
                stage=1,
                event_type="start_processing",
                op=op_key,
                resource=f"machine{machine_id}",
                prev_state=prev,
                next_state="running",
                window=self.current_window,
            )

    def mark_done(self, op_key: OpKey, machine_id: int, time: float) -> None:
        prev = self.state[op_key]
        if prev != "running":
            raise ValueError(f"Cannot finish {op_key} on machine{machine_id} from state {prev}")
        if self.machine_op.get(machine_id) != op_key:
            raise ValueError(f"Machine{machine_id} running mismatch on finish {op_key}")
        self.state[op_key] = "done"
        self.finish_time[op_key] = float(time)
        del self.machine_op[machine_id]
        if self.event_log:
            self.event_log.record(
                time=time,
                stage=1,
                event_type="finish_processing",
                op=op_key,
                resource=f"machine{machine_id}",
                prev_state=prev,
                next_state="done",
                window=self.current_window,
            )

    def advance_windows(self, time: float) -> List[int]:
        """Advance current_window past all windows whose members are completely done.
        Called ONLY after all same-timestamp events in a physical step have been written.
        """
        advanced: List[int] = []
        while (
            self.current_window < self.plan.num_windows
            and all(self.state[o] == "done" for o in self.plan.members[self.current_window])
        ):
            finished_w = self.current_window
            self.window_actual_end[finished_w] = float(time)
            advanced.append(finished_w)
            self.current_window += 1
            if self.current_window < self.plan.num_windows:
                self.window_actual_start[self.current_window] = float(time)
            if self.event_log:
                self.event_log.record(
                    time=time,
                    stage=1,
                    event_type="window_advance",
                    prev_state=f"w={finished_w}",
                    next_state=f"w={self.current_window}",
                    window=finished_w,
                )
        return advanced

    def check_invariants(self) -> None:
        """Assert the three core invariants (Section 2):
        1. Operation uniqueness (all states valid, no duplicates)
        2. Predecessor completion (for all running/done and early-committed ops)
        3. Resource mutual exclusion (distinct ops per machine and per transbot)
        """
        assert len(self.state) == self.plan.total_ops
        for op_key, st in self.state.items():
            assert st in VALID_STATES, f"Invalid state {st} for {op_key}"
            if st in ("running", "done") or op_key in self.early_committed:
                assert self.predecessor_done(op_key), (
                    f"Predecessor violated for {op_key} (state={st})"
                )
        # Mutual exclusion: each op appears at most once in machine_op and transbot_op
        assert len(set(self.machine_op.values())) == len(self.machine_op), "Duplicate op across machines"
        assert len(set(self.transbot_op.values())) == len(self.transbot_op), "Duplicate op across transbots"
