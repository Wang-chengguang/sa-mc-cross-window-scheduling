"""P2-3: Frozen EMADRL PPO lower-level policy wrapper for CrossWindowEnv.

Loads standalone frozen ActionMaskingTorchRLModule weights exported by p2_train_frozen_emadrl.py
and executes deterministic masked-logit argmax inference for machine & transbot agents without
spinning up a Ray cluster per evaluation worker.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch


class FrozenEMADRLPolicy:
    """Deterministic inference wrapper around frozen p_machine & p_transbot ActionMaskingTorchRLModules."""

    def __init__(self, pt_path: Path, example_env, device: str = "cpu"):
        import numpy as np
        from local_realtime_scheduling.Agents.action_mask_module import ActionMaskingTorchRLModule
        from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
        from ray.rllib.core.columns import Columns

        if device == "cpu":
            torch.set_num_threads(1)

        self._np = np
        self._cols_obs = Columns.OBS
        self._cols_logits = Columns.ACTION_DIST_INPUTS
        self.device = torch.device(device)

        ckpt = torch.load(str(pt_path), map_location=self.device, weights_only=False)

        m_agent = example_env.machine_agents[0]
        t_agent = example_env.transbot_agents[0]

        self.p_machine = ActionMaskingTorchRLModule(
            observation_space=example_env.observation_spaces[m_agent],
            action_space=example_env.action_spaces[m_agent],
            inference_only=True,
            model_config={},
            catalog_class=PPOCatalog,
        )
        self.p_machine.load_state_dict(ckpt["p_machine_state_dict"], strict=False)
        self.p_machine.to(self.device).eval()

        self.p_transbot = ActionMaskingTorchRLModule(
            observation_space=example_env.observation_spaces[t_agent],
            action_space=example_env.action_spaces[t_agent],
            inference_only=True,
            model_config={},
            catalog_class=PPOCatalog,
        )
        self.p_transbot.load_state_dict(ckpt["p_transbot_state_dict"], strict=False)
        self.p_transbot.to(self.device).eval()

    @torch.no_grad()
    def act_all(self, obs_dict: Dict[str, dict]) -> Dict[str, int]:
        if not obs_dict:
            return {}
        actions: Dict[str, int] = {}
        m_items = [(aid, o) for aid, o in obs_dict.items() if aid.startswith("machine")]
        t_items = [(aid, o) for aid, o in obs_dict.items() if not aid.startswith("machine")]

        for is_m, (mod, items) in ((True, (self.p_machine, m_items)), (False, (self.p_transbot, t_items))):
            if not items:
                continue
            masks = self._np.stack([o["action_mask"] for _, o in items], axis=0).astype(self._np.float32, copy=True)
            # Liveness guard: if valid job actions exist, suppress do-nothing to prevent infinite deadlock on OOD windows
            n_job_slots = masks.shape[1] - (5 if is_m else 2)
            for row_i in range(masks.shape[0]):
                if masks[row_i, :n_job_slots].sum() > 0:
                    masks[row_i, -1] = 0.0
            obs_keys = list(items[0][1]["observation"].keys())
            sub_obs = {
                k: torch.as_tensor(self._np.stack([o["observation"][k] for _, o in items], axis=0), dtype=torch.float32, device=self.device)
                for k in obs_keys
            }
            batch = {
                self._cols_obs: {
                    "action_mask": torch.as_tensor(masks, dtype=torch.float32, device=self.device),
                    "observation": sub_obs,
                }
            }
            out = mod.forward_inference(batch)
            preds = torch.argmax(out[self._cols_logits], dim=-1).tolist()
            for (aid, _), a in zip(items, preds):
                actions[aid] = int(a)
        return actions
