"""Compatibility utilities for importing emadrl_scheduling without mutating it."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
EMADRL_REPO = Path(os.environ.get("EMADRL_REPO", str(WORKSPACE_ROOT / "emadrl_scheduling"))).resolve()
RESEARCH_ROOT = Path(__file__).resolve().parent


def setup_repo_path(allow_ray_stub: bool = True) -> dict:
    """Add emadrl_scheduling to sys.path and optionally install a minimal MultiAgentEnv stub
    when running rule-based (non-RLlib) Step 1 scripts without Ray installed.
    """
    repo_str = str(EMADRL_REPO)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    ray_available = False
    used_stub = False
    try:
        import ray  # noqa: F401
        from ray.rllib.env.multi_agent_env import MultiAgentEnv  # noqa: F401
        ray_available = True
    except ImportError:
        if allow_ray_stub:
            import gymnasium as gym

            class _MultiAgentEnvStub(gym.Env):
                """Minimal drop-in base class for rule-based env rollouts when Ray is absent."""
                def __init__(self):
                    super().__init__()

            ray_mod = types.ModuleType("ray")
            rllib_mod = types.ModuleType("ray.rllib")
            env_mod = types.ModuleType("ray.rllib.env")
            ma_mod = types.ModuleType("ray.rllib.env.multi_agent_env")
            ma_mod.MultiAgentEnv = _MultiAgentEnvStub

            ray_mod.rllib = rllib_mod
            rllib_mod.env = env_mod
            env_mod.multi_agent_env = ma_mod

            sys.modules.setdefault("ray", ray_mod)
            sys.modules.setdefault("ray.rllib", rllib_mod)
            sys.modules.setdefault("ray.rllib.env", env_mod)
            sys.modules.setdefault("ray.rllib.env.multi_agent_env", ma_mod)
            used_stub = True
        else:
            raise

    # Compatibility shim for matplotlib >= 3.11 where plt.cm.get_cmap was removed
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        if not hasattr(plt.cm, "get_cmap"):
            plt.cm.get_cmap = matplotlib.colormaps.get_cmap
    except ImportError:
        pass

    return {
        "emadrl_repo": str(EMADRL_REPO),
        "ray_available": ray_available,
        "used_ray_stub": used_stub,
    }
