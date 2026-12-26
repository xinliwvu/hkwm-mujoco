"""Fast (<10s) standalone smoke test for hkwm-mujoco on MuJoCo 4.1.0."""

import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hkwm_mujoco import (
    AutonomousPhysicalAIEnv,
    AutonomousHKWMAgent,
    Tabletop7DOF3DEnv,
    HKWM7DOF3DAgent,
    extract_salience_proposals,
)


def test_mujoco_version() -> None:
    major, minor = (int(x) for x in mujoco.__version__.split(".")[:2])
    assert (major, minor) >= (4, 1), f"Expected MuJoCo >= 4.1.0, got {mujoco.__version__}"
    print(f"[PASS] MuJoCo version: {mujoco.__version__}")


def test_2d_raw_grid_discovery() -> None:
    env = AutonomousPhysicalAIEnv(opening_side="right", seed=0)
    obs = env.reset(puck_xy=(0.0, 0.56))
    props = extract_salience_proposals(obs["occupancy_grid"])
    assert len(props["blobs"]) >= 2 and len(props["passages"]) >= 1
    ag = AutonomousHKWMAgent(seed=0)
    disc = ag.epistemic_babble_all(env)
    assert disc["found_tool"] == 1.0 and disc["found_passage"] == 1.0
    print(f"[PASS] 2D raw-grid autonomous discovery: probes={disc['total_probes']:.0f}")


def test_3d_7dof_tool_and_rehearsal() -> None:
    env = Tabletop7DOF3DEnv(tool_lx=0.31, tool_dy=0.13, block_friction=0.65, seed=0)
    ag = HKWM7DOF3DAgent(use_rehearsal=True, seed=0)
    disc = ag.discover_3d_tool_edge(env)
    assert disc["discovered"] == 1.0
    out = ag.run_episode(env, (0.76, 0.0), command="retrieve far block")
    assert np.isfinite(out["plan_ms"])
    print(f"[PASS] 7-DOF 3D OOD bent-tool discovery & rehearsal: SR={out['success']:.0f}, plan={out['plan_ms']:.2f}ms")


if __name__ == "__main__":
    test_mujoco_version()
    test_2d_raw_grid_discovery()
    test_3d_7dof_tool_and_rehearsal()
    print("ALL STANDALONE SMOKE TESTS PASSED!")
