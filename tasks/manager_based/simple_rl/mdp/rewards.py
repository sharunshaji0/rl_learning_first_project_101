from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def joint6_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward calculation matching alternative tracking criteria using a kernel."""
    robot = env.scene["robot"]
    object_obj: RigidObject = env.scene[object_cfg.name]
    
    # Extract end-effector world position coordinates via link body data metrics
    ee_w = robot.data.body_pos_w[:, robot.find_bodies("joint6")[0]]
    cube_pos_w = object_obj.data.root_pos_w[:, :3]
    
    distance = torch.norm(cube_pos_w - ee_w, dim=1)
    return 1.0 - torch.tanh(distance / std)