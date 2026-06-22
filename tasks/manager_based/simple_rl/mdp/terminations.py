# mdp/terminations.py
import torch
from isaaclab.envs import ManagerBasedRLEnv

def time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate the episode if max episode length threshold is breached."""
    return env.episode_length_buf >= env.max_episode_length

def joint_limit_breached(env: ManagerBasedRLEnv, asset_name: str = "robot") -> torch.Tensor:
    """Terminate if joints structural limits are completely breached."""
    robot = env.scene[asset_name]
    out_of_bounds = (robot.data.joint_pos < robot.data.soft_joint_pos_limits[..., 0]) | \
                    (robot.data.joint_pos > robot.data.soft_joint_pos_limits[..., 1])
    return torch.any(out_of_bounds, dim=-1)