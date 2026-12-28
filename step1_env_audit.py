"""Step 1.1: Audit Python environment, requirements.txt compliance, RLlib patch status,
and default dfjspt_params vs paper settings.

Outputs:
  cross_window_scheduling/artifacts/step1/env_manifest.json
"""
from __future__ import annotations

import importlib.metadata as metadata
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

from _compat import EMADRL_REPO, RESEARCH_ROOT, setup_repo_path


def parse_requirements(req_path: Path) -> dict[str, str]:
    reqs: dict[str, str] = {}
    for line in req_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" in line:
            pkg, ver = line.split("==", 1)
            reqs[pkg.strip().lower()] = ver.strip()
        else:
            reqs[line.lower()] = "*"
    return reqs


def check_rllib_patches() -> dict:
    """Check whether the 3 Ray 2.40.0 patches documented in Agents/note.md are applied."""
    try:
        import ray
        ray_file = getattr(ray, "__file__", None)
        if not ray_file:
            return {"ray_installed": False, "patches": {}}
        ray_root = Path(ray_file).resolve().parent
    except ImportError:
        return {"ray_installed": False, "patches": {}}

    checks = {
        "catalog_nested_model_config": (
            ray_root / "rllib/core/models/catalog.py",
            "class NestedModelConfig",
        ),
        "multi_agent_env_runner_options": (
            ray_root / "rllib/env/multi_agent_env_runner.py",
            "self._try_env_reset(options=env_options)",
        ),
        "env_runner_try_env_reset_options": (
            ray_root / "rllib/env/env_runner.py",
            "self.env.reset(seed=seed, options=options)",
        ),
        "default_worker_local_schedule": (
            ray_root / "_private/workers/default_worker.py",
            "class LocalSchedule",
        ),
    }

    patch_status = {}
    for name, (fpath, needle) in checks.items():
        if not fpath.exists():
            patch_status[name] = {"file": str(fpath), "exists": False, "patched": False}
        else:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
            patch_status[name] = {
                "file": str(fpath),
                "exists": True,
                "patched": needle in text,
            }
    return {"ray_installed": True, "ray_root": str(ray_root), "patches": patch_status}


def main() -> None:
    setup_repo_path(allow_ray_stub=True)
    from configs import dfjspt_params

    reqs = parse_requirements(EMADRL_REPO / "requirements.txt")
    installed_map = {
        d.metadata["Name"].lower(): d.version
        for d in metadata.distributions()
        if d.metadata.get("Name")
    }

    package_audit = {}
    missing = []
    mismatched = []
    for pkg, expected in reqs.items():
        actual = installed_map.get(pkg)
        status = "ok"
        if actual is None:
            status = "missing"
            missing.append(pkg)
        elif expected != "*" and not actual.startswith(expected):
            status = "mismatch"
            mismatched.append({"package": pkg, "expected": expected, "actual": actual})
        package_audit[pkg] = {
            "expected": expected,
            "actual": actual,
            "status": status,
        }

    # Record default dfjspt_params vs paper Table 5 / Section 6.1 values
    default_params = {
        "time_window_size": dfjspt_params.time_window_size,
        "lookahead_windows": dfjspt_params.lookahead_windows,
        "lookahead_threshold_ratio": dfjspt_params.lookahead_threshold_ratio,
        "enable_lookahead": dfjspt_params.enable_lookahead,
        "episode_time_upper_bound": dfjspt_params.episode_time_upper_bound,
        "n_machines": dfjspt_params.n_machines,
        "n_transbots": dfjspt_params.n_transbots,
        "n_jobs": dfjspt_params.n_jobs,
        "min_n_operations": dfjspt_params.min_n_operations,
        "max_n_operations": dfjspt_params.max_n_operations,
        "min_prcs_time": dfjspt_params.min_prcs_time,
        "max_prcs_time": dfjspt_params.max_prcs_time,
        "time_viration_range": dfjspt_params.time_viration_range,
        "factory_instance_seed": dfjspt_params.factory_instance_seed,
        "instance_generator_seed": dfjspt_params.instance_generator_seed,
        "num_env_runners": dfjspt_params.num_env_runners,
        "stop_iters": dfjspt_params.stop_iters,
        "use_lstm": dfjspt_params.use_lstm,
        "enable_curriculum": dfjspt_params.enable_curriculum,
    }

    paper_reference_params = {
        "time_window_size": 300,
        "num_env_runners": 7,
        "stop_iters": 600,
        "lr_initial": 5e-5,
        "lr_final": 1e-5,
        "clip_param": 0.2,
        "entropy_coeff": 0.001,
        "minibatch_size": 3000,
        "num_epochs": 5,
        "fcnet_hiddens": [256, 256],
        "reward_alpha": 10,
        "reward_beta": 1,
        "reward_gamma": 5,
    }

    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "emadrl_repo": str(EMADRL_REPO),
        "packages": package_audit,
        "missing_packages": missing,
        "mismatched_packages": mismatched,
        "rllib_patch_status": check_rllib_patches(),
        "repo_default_params": default_params,
        "paper_reference_params": paper_reference_params,
        "notes": [
            "Rule-based B0 and continuous-env semantic validation (P0/P1/P2) can run without Ray using _compat.py.",
            "Full PPO lower-level policy reproduction requires Python 3.10-3.12 with ray==2.40.0 + Agents/note.md patches.",
        ],
    }

    out_path = RESEARCH_ROOT / "artifacts" / "step1" / "env_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[env_audit] Saved manifest to: {out_path}")
    print(f"[env_audit] Python: {manifest['python_version']} ({manifest['python_executable']})")
    print(f"[env_audit] Missing packages ({len(missing)}): {missing}")
    print(f"[env_audit] Mismatched packages ({len(mismatched)}): {[m['package'] for m in mismatched]}")
    print(f"[env_audit] Ray installed: {manifest['rllib_patch_status']['ray_installed']}")


if __name__ == "__main__":
    main()
