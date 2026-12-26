"""hkwm-mujoco: Helen Keller World Model — MuJoCo 4.1.0 Benchmark Suite."""

from hkwm_mujoco.funnel_2d import PhysicsFunnel, TactileSymbolEmbedding
from hkwm_mujoco.funnel_3d import OperationalSpaceFunnel3D, Q_HOME_7DOF
from hkwm_mujoco.envs_2d import AutonomousPhysicalAIEnv
from hkwm_mujoco.autonomous_graph import AutonomousHKWMAgent, extract_salience_proposals
from hkwm_mujoco.envs_3d import Tabletop7DOF3DEnv, HKWM7DOF3DAgent, RewardFreeLanguageGoalGrounder

__version__ = "1.0.0"
__all__ = [
    "PhysicsFunnel",
    "TactileSymbolEmbedding",
    "OperationalSpaceFunnel3D",
    "Q_HOME_7DOF",
    "AutonomousPhysicalAIEnv",
    "AutonomousHKWMAgent",
    "extract_salience_proposals",
    "Tabletop7DOF3DEnv",
    "HKWM7DOF3DAgent",
    "RewardFreeLanguageGoalGrounder",
]
