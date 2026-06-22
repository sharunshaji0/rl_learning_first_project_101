# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Template-Simple-Rl-v0", # keep Template in the name to avoid collisions with other environments
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.simple_rl_env_cfg:SimpleReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ReachPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)








# import gymnasium as gym
# from .simple_rl.simple_rl_env_cfg import SoArmReachEnvCfg
# from .simple_rl.agents.rsl_rl_ppo_cfg import SoArmReachPPORunnerCfg

# gym.register(
#     id="Template-Reach-SO-Arm101-v0",
#     entry_point="isaaclab.envs:ManagerBasedRLEnv",
#     disable_env_checker=True,
#     kwargs={
#         "cfg": SoArmReachEnvCfg(),
#         "rsl_rl_cfg_entry_point": SoArmReachPPORunnerCfg,
#     },
# )