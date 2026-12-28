"""Step 1.2: Generate strictly disjoint Train / Val / P1 / Test / Generalization instance manifest.

Design guarantee (Section 7.1 & 9.1):
  - Every (split, config) uses a disjoint instance_id range so that seed = 52 + instance_id
    NEVER overlaps between train, val, p1_probe, and test splits.
  - Explicit factory_instance_seed = 42 and time_window_size = 300 are recorded per entry.

Outputs:
  cross_window_scheduling/artifacts/step1/instance_manifest.json
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from _compat import RESEARCH_ROOT


def build_manifest() -> dict:
    # Disjoint global instance_id blocks (seed = 52 + instance_id):
    #   train:      [1000, 1099]  (100 instances)
    #   val:        [2000, 2019]  (20 instances)
    #   p1_probe:   [3000, 3019]  (20 instances, separated from main test)
    #   test:       [4000, 4029]  (30 instances)
    #   gen_test:   [5000, 5029]  (30 instances for P4 generalization)
    splits = {
        "train": list(range(1000, 1100)),
        "val": list(range(2000, 2020)),
        "p1_probe": list(range(3000, 3020)),
        "test": list(range(4000, 4030)),
        "gen_test": list(range(5000, 5030)),
    }

    # Verify strict disjointness across all splits
    seen = set()
    for split_name, ids in splits.items():
        overlap = seen.intersection(ids)
        assert not overlap, f"Overlap detected in split {split_name}: {overlap}"
        seen.update(ids)

    configs = {
        "P1_probe": [
            {"n_machines": 10, "n_transbots": 10, "n_jobs_list": [50, 100], "split": "p1_probe"},
        ],
        "P3_main": [
            {"n_machines": 10, "n_transbots": 10, "n_jobs_list": [50, 100], "splits": ["train", "val", "test"]},
            {"n_machines": 20, "n_transbots": 10, "n_jobs_list": [50, 100], "splits": ["train", "val", "test"]},
            {"n_machines": 36, "n_transbots": 20, "n_jobs_list": [50, 100], "splits": ["train", "val", "test"]},
        ],
        "P4_generalization": [
            {"n_machines": 50, "n_transbots": 20, "n_jobs_list": [150, 200], "split": "gen_test"},
            {"n_machines": 20, "n_transbots": 6, "n_jobs_list": [50, 100], "split": "gen_test"},
            {"n_machines": 20, "n_transbots": 15, "n_jobs_list": [50, 100], "split": "gen_test"},
        ],
    }

    manifest = {
        "schema_version": "1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed_formula": "scheduling_seed = 52 + instance_id",
        "factory_instance_seed": 42,
        "default_time_window_size": 300,
        "splits": splits,
        "experiment_matrix": configs,
    }
    return manifest


def main() -> None:
    manifest = build_manifest()
    out_path = RESEARCH_ROOT / "artifacts" / "step1" / "instance_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] Saved instance manifest to: {out_path}")
    for k, v in manifest["splits"].items():
        print(f"  split={k:<10s} count={len(v):<4d} id_range=[{v[0]}, {v[-1]}] seed_range=[{52+v[0]}, {52+v[-1]}]")


if __name__ == "__main__":
    main()
