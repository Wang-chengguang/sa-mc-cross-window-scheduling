"""P2-1: Idempotent RLlib 2.40.0 patcher implementing emadrl_scheduling/local_realtime_scheduling/Agents/note.md.

Applies the 3 official patches inside the active Python environment's site-packages/ray:
  1. ray/rllib/core/models/catalog.py       -> NestedModelConfig for Dict observation spaces
  2. ray/rllib/env/multi_agent_env_runner.py & env_runner.py -> pass options from on_episode_created to env.reset()
  3. ray/_private/workers/default_worker.py -> Local_Job_schedule / LocalSchedule cloudpickle shims

Never modifies any file inside emadrl_scheduling/.
"""
from __future__ import annotations

import pathlib
import sys

import ray


NESTED_MODEL_CONFIG_CODE = '''
from gymnasium import spaces as _gym_spaces


class NestedModelConfig(ModelConfig):
    """Custom ModelConfig for handling nested observation spaces (Dict) [EMADRL note.md]."""

    def __init__(self, observation_space: _gym_spaces.Space, model_config_dict: dict):
        if not isinstance(observation_space, _gym_spaces.Dict):
            raise ValueError(f"Expected a Dict observation space, but got {type(observation_space)}")
        self.input_dims = self.flatten_and_concat(observation_space)
        self.mlp_config = MLPEncoderConfig(
            input_dims=(self.input_dims,),
            hidden_layer_dims=model_config_dict.get("fcnet_hiddens", [256, 256]),
            hidden_layer_use_bias=model_config_dict.get("fcnet_use_bias", True),
            hidden_layer_activation=model_config_dict.get("fcnet_activation", "relu"),
        )

    def flatten_and_concat(self, observation_space: _gym_spaces.Dict) -> int:
        total_dims = 0
        for key, space in observation_space.spaces.items():
            if isinstance(space, _gym_spaces.Box):
                total_dims += int(np.prod(space.shape))
            else:
                raise ValueError(f"Unsupported space type {type(space)} for key {key}")
        return total_dims

    def build(self, framework: str = "torch"):
        return self.mlp_config.build(framework=framework)

    @property
    def output_dims(self):
        return self.mlp_config.output_dims
'''

DEFAULT_WORKER_SHIM = '''
# [EMADRL note.md] Cloudpickle shims for LocalSchedule / Local_Job_schedule
class Local_Job_schedule:
    def __init__(self, job_id):
        self.job_id = job_id
        self.operations = {}
        self.available_time = None
        self.estimated_finish_time = None

    def add_operation(self, operation):
        self.operations[operation.operation_id] = operation


class LocalSchedule:
    def __init__(self):
        self.jobs = {}
        self.local_makespan = None
        self.time_window_start = None
        self.time_window_end = None

    def add_job(self, job):
        self.jobs[job.job_id] = job
'''


def patch_catalog(ray_dir: pathlib.Path) -> str:
    p = ray_dir / "rllib" / "core" / "models" / "catalog.py"
    txt = p.read_text(encoding="utf-8")
    if "class NestedModelConfig" in txt:
        return "already_patched"

    anchor1 = "class Catalog:"
    assert anchor1 in txt, f"Could not find {anchor1} in {p}"
    txt = txt.replace(anchor1, NESTED_MODEL_CONFIG_CODE + "\n\n" + anchor1, 1)

    anchor2 = (
        '                raise ValueError(\n'
        '                    f"No default encoder config for obs space={observation_space},"\n'
        '                    f" lstm={use_lstm} found."\n'
        '                )'
    )
    repl2 = (
        '                encoder_config = NestedModelConfig(\n'
        '                    observation_space=observation_space,\n'
        '                    model_config_dict=model_config_dict,\n'
        '                )'
    )
    assert anchor2 in txt, f"Could not find encoder_config raise block in {p}"
    txt = txt.replace(anchor2, repl2, 1)
    p.write_text(txt, encoding="utf-8")
    return "patched"


def patch_env_runner(ray_dir: pathlib.Path) -> str:
    p = ray_dir / "rllib" / "env" / "env_runner.py"
    txt = p.read_text(encoding="utf-8")
    if "def _try_env_reset(self, seed=None, options=None):" in txt:
        return "already_patched"

    old_sig = "def _try_env_reset(self):"
    assert old_sig in txt, f"Could not find {old_sig} in {p}"
    txt = txt.replace(old_sig, "def _try_env_reset(self, seed=None, options=None):", 1)
    txt = txt.replace(
        "obs, infos = self.env.reset()",
        "obs, infos = self.env.reset(seed=seed, options=options)",
        1,
    )
    txt = txt.replace(
        "return self._try_env_reset()",
        "return self._try_env_reset(seed=seed, options=options)",
        1,
    )
    p.write_text(txt, encoding="utf-8")
    return "patched"


def patch_multi_agent_env_runner(ray_dir: pathlib.Path) -> str:
    p = ray_dir / "rllib" / "env" / "multi_agent_env_runner.py"
    txt = p.read_text(encoding="utf-8")
    if "self._try_env_reset(options=env_options)" in txt:
        return "already_patched"

    # Replace both occurrences of on_episode_created -> _try_env_reset()
    old0 = (
        '            self._ongoing_episodes_for_metrics.clear()\n\n'
        '            # Try resetting the environment.\n'
        '            # TODO (simon): Check, if we need here the seed from the config.\n'
        '            obs, infos = self._try_env_reset()'
    )
    new0 = (
        '            self._ongoing_episodes_for_metrics.clear()\n'
        '            env_options = self._callbacks.on_episode_created(\n'
        '                episode=self._episode,\n'
        '                env_runner=self,\n'
        '                metrics_logger=self.metrics,\n'
        '                env=self.env.unwrapped,\n'
        '                rl_module=self.module,\n'
        '                env_index=0,\n'
        '            )\n'
        '            obs, infos = self._try_env_reset(options=env_options)'
    )
    old0b = (
        '                self._episode = self._new_episode()\n'
        '                self._make_on_episode_callback("on_episode_created")\n\n'
        '                # Reset the environment.\n'
        '                obs, infos = self._try_env_reset()'
    )
    new0b = (
        '                self._episode = self._new_episode()\n'
        '                env_options = self._callbacks.on_episode_created(\n'
        '                    episode=self._episode,\n'
        '                    env_runner=self,\n'
        '                    metrics_logger=self.metrics,\n'
        '                    env=self.env.unwrapped,\n'
        '                    rl_module=self.module,\n'
        '                    env_index=0,\n'
        '                )\n'
        '                obs, infos = self._try_env_reset(options=env_options)'
    )
    old1 = (
        '        self._make_on_episode_callback("on_episode_created", _episode)\n'
        '        _shared_data = {\n'
        '            "agent_to_module_mapping_fn": self.config.policy_mapping_fn,\n'
        '        }\n\n'
        '        # Try resetting the environment.\n'
        '        # TODO (simon): Check, if we need here the seed from the config.\n'
        '        obs, infos = self._try_env_reset()'
    )
    new1 = (
        '        env_options = self._callbacks.on_episode_created(\n'
        '            episode=_episode,\n'
        '            env_runner=self,\n'
        '            metrics_logger=self.metrics,\n'
        '            env=self.env.unwrapped,\n'
        '            rl_module=self.module,\n'
        '            env_index=0,\n'
        '        )\n'
        '        _shared_data = {\n'
        '            "agent_to_module_mapping_fn": self.config.policy_mapping_fn,\n'
        '        }\n\n'
        '        # Try resetting the environment.\n'
        '        obs, infos = self._try_env_reset(options=env_options)'
    )
    old2 = (
        '                self._make_on_episode_callback("on_episode_created", _episode)\n\n'
        '                # Try resetting the environment.\n'
        '                obs, infos = self._try_env_reset()'
    )
    new2 = (
        '                env_options = self._callbacks.on_episode_created(\n'
        '                    episode=_episode,\n'
        '                    env_runner=self,\n'
        '                    metrics_logger=self.metrics,\n'
        '                    env=self.env.unwrapped,\n'
        '                    rl_module=self.module,\n'
        '                    env_index=0,\n'
        '                )\n'
        '                obs, infos = self._try_env_reset(options=env_options)'
    )
    replaced = 0
    for o, n in [(old0, new0), (old0b, new0b), (old1, new1), (old2, new2)]:
        if o in txt:
            txt = txt.replace(o, n, 1)
            replaced += 1
    if replaced == 0:
        raise RuntimeError(f"Pattern mismatch in {p}; inspect lines around _try_env_reset")
    p.write_text(txt, encoding="utf-8")
    return f"patched({replaced}_sites)"


def patch_default_worker(ray_dir: pathlib.Path) -> str:
    p = ray_dir / "_private" / "workers" / "default_worker.py"
    txt = p.read_text(encoding="utf-8")
    if "class Local_Job_schedule" in txt:
        return "already_patched"
    txt = txt + "\n" + DEFAULT_WORKER_SHIM
    p.write_text(txt, encoding="utf-8")
    return "patched"


def main() -> None:
    ray_dir = pathlib.Path(ray.__file__).resolve().parent
    print(f"[p2_patch_rllib] ray={ray.__version__} at {ray_dir}")
    print("  1. catalog.py               :", patch_catalog(ray_dir))
    print("  2a. env_runner.py           :", patch_env_runner(ray_dir))
    print("  2b. multi_agent_env_runner  :", patch_multi_agent_env_runner(ray_dir))
    print("  3. default_worker.py        :", patch_default_worker(ray_dir))


if __name__ == "__main__":
    main()
