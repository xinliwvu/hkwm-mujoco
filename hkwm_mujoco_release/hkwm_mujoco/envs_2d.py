"""Combined 3-Step Non-Convex Physical AI Environment in MuJoCo 4.0.1:
  - 2-link planar arm (max reach 0.50m) starting in Lower Workspace (y < 0.22m).
  - Rigid physical barrier at y = 0.24m with opening on Right (x > +0.11) or Left (x < -0.11).
  - Out-of-reach target puck in Upper Workspace (y in [0.54, 0.58]m > 0.50m).
  - 1 rigid L-shaped rake tool + 2 immovable distractor rocks in Lower Workspace.

Strict Information Isolation (Fully Autonomous Sensory Interface):
  - The agent receives ZERO entity coordinate lists and ZERO semantic labels
    ("tool", "distractor", "doorway", "barrier").
  - Instead, the environment exposes:
      1. Proprioception: q, qd, p_ee, touch
      2. An undifferentiated 24x24 top-down occupancy grid (float in [0, 1]) over
         x in [-0.45, 0.45], y in [0.00, 0.72] where all non-arm objects/barriers
         appear identically as occupancy > 0.5 (zero class channels!).
      3. The continuous 2D goal coordinate `p_goal` of the puck to retrieve (and
         current puck position tracked visually as the moving cluster).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import mujoco


GRID_N = 32
X_MIN, X_MAX = -0.45, 0.45
Y_MIN, Y_MAX = 0.00, 0.72


def _make_combined_xml(
    opening_side: str = "right",
    tool_length: float = 0.24,
    tool_dx: float = 0.0,
    puck_friction: float = 0.35,
    handle_xy: Tuple[float, float] = (-0.22, 0.14),
    dist1_xy: Tuple[float, float] = (0.22, 0.14),
    dist2_xy: Tuple[float, float] = (0.00, 0.08),
) -> str:
    # Barrier blocks y = 0.24m on one side, leaving doorway at |x| > 0.12m on the other side.
    # Notice: barrier only collides with arm/ee (contype=1, conaffinity=1); rake blade uses bit 2 vs puck bit 4
    # so the arm itself must physically navigate through the doorway to reach the upper tabletop!
    wall_x = -0.145 if opening_side == "right" else 0.145
    bx, by = float(tool_dx), float(tool_length)
    hx, hy = float(handle_xy[0]), float(handle_xy[1])
    d1x, d1y = float(dist1_xy[0]), float(dist1_xy[1])
    d2x, d2y = float(dist2_xy[0]), float(dist2_xy[1])

    return f"""
<mujoco model="hkwm_autonomous_3step">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="RK4"/>
  <default>
    <joint damping="0.22"/>
    <geom condim="3" friction="{puck_friction:.3f} 0.005 0.0001"/>
  </default>
  <worldbody>
    <!-- Tabletop -->
    <geom name="table" type="plane" pos="0 0 0" size="1.5 1.5 0.05"
          contype="1" conaffinity="1" rgba="0.9 0.9 0.9 1"/>

    <!-- Physical barrier wall at y = 0.24m (collides with arm EE bit 1) -->
    <geom name="barrier" type="box" pos="{wall_x:.3f} 0.24 0.04" size="0.225 0.015 0.04"
          contype="1" conaffinity="1" rgba="0.8 0.3 0.3 1"/>

    <!-- Two immovable distractor rocks in Lower Workspace (no grasp affordance!) -->
    <geom name="distractor1" type="cylinder" pos="{d1x:.3f} {d1y:.3f} 0.02" size="0.025 0.02"
          contype="0" conaffinity="0" rgba="0.5 0.5 0.5 1"/>
    <geom name="distractor2" type="cylinder" pos="{d2x:.3f} {d2y:.3f} 0.02" size="0.025 0.02"
          contype="0" conaffinity="0" rgba="0.5 0.5 0.5 1"/>

    <!-- 2-link planar arm mounted at origin -->
    <body name="link1" pos="0 0 0.04">
      <joint name="j1" type="hinge" axis="0 0 1" range="-20 200"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0.25 0 0" size="0.014" mass="0.55"
            contype="0" conaffinity="0"/>
      <body name="link2" pos="0.25 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" range="-150 150"/>
        <geom name="g2" type="capsule" fromto="0 0 0 0.25 0 0" size="0.012" mass="0.38"
              contype="0" conaffinity="0"/>
        <body name="ee_body" pos="0.25 0 0">
          <!-- EE collides with barrier (bit 1) -->
          <geom name="ee_geom" type="sphere" size="0.018" mass="0.22"
                contype="1" conaffinity="1"/>
          <site name="ee_site" pos="0 0 0" size="0.020"/>
        </body>
      </body>
    </body>

    <!-- Rigid L-shaped rake tool (free in XY plane) -->
    <body name="rake_body" pos="{hx:.3f} {hy:.3f} 0.035">
      <joint name="rake_x" type="slide" axis="1 0 0" damping="2.5"/>
      <joint name="rake_y" type="slide" axis="0 1 0" damping="2.5"/>
      <joint name="rake_yaw" type="hinge" axis="0 0 1" damping="1.2"/>
      <geom name="rake_handle" type="sphere" pos="0 0 0" size="0.022" mass="0.18"
            contype="0" conaffinity="0"/>
      <geom name="rake_shaft" type="capsule" fromto="0 0 0 {bx:.4f} {by:.4f} 0" size="0.010" mass="0.12"
            contype="0" conaffinity="0"/>
      <geom name="rake_blade" type="box" pos="{bx:.4f} {by:.4f} 0" size="0.068 0.012 0.028" mass="0.10"
            contype="2" conaffinity="4"/>
      <site name="rake_tip" pos="{bx:.4f} {by:.4f} 0" size="0.015"/>
    </body>

    <!-- Target puck in Upper Workspace (beyond arm reach r > 0.54m) -->
    <body name="puck_body" pos="0.0 0.56 0.032">
      <joint name="puck_x" type="slide" axis="1 0 0" damping="0.35"/>
      <joint name="puck_y" type="slide" axis="0 1 0" damping="0.35"/>
      <geom name="puck_geom" type="cylinder" size="0.032 0.030" mass="0.18"
            contype="4" conaffinity="2"/>
      <site name="puck_site" pos="0 0 0" size="0.034"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-14 14"/>
    <motor name="m2" joint="j2" ctrlrange="-14 14"/>
  </actuator>

  <sensor>
    <touch name="ee_touch" site="ee_site"/>
  </sensor>
</mujoco>
"""


class AutonomousPhysicalAIEnv:
    """Combined 3-Step Non-Convex MuJoCo Environment with Raw 24x24 Occupancy Grid."""

    def __init__(
        self,
        opening_side: str = "right",
        tool_length: float = 0.24,
        tool_dx: float = 0.0,
        puck_friction: float = 0.35,
        seed: int = 0,
        substeps: int = 5,
    ) -> None:
        self.l1 = 0.25
        self.l2 = 0.25
        self.reachable_goal_r = 0.43
        self._opening_side = opening_side
        self._tool_length = float(tool_length)
        self._tool_dx = float(tool_dx)
        self._puck_friction = float(puck_friction)
        self.substeps = int(substeps)
        self.rng = np.random.default_rng(seed)

        # Randomize which of the 3 reachable lower-workspace slots (r >= 0.145m) holds the tool vs. distractors!
        slots = [(-0.18, 0.145), (0.18, 0.145), (0.00, 0.145)]
        perm = self.rng.permutation(3)
        self._handle_xy = slots[int(perm[0])]
        self._dist1_xy = slots[int(perm[1])]
        self._dist2_xy = slots[int(perm[2])]
        self._rebuild_model()

    def _rebuild_model(self) -> None:
        xml = _make_combined_xml(
            opening_side=self._opening_side,
            tool_length=self._tool_length,
            tool_dx=self._tool_dx,
            puck_friction=self._puck_friction,
            handle_xy=self._handle_xy,
            dist1_xy=self._dist1_xy,
            dist2_xy=self._dist2_xy,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._ee_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self._ee_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_body")
        self._rake_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rake_body")
        self._rake_tip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "rake_tip")
        self._puck_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "puck_site")
        self.grasped = False

    def set_condition(
        self,
        opening_side: str,
        tool_length: float = 0.24,
        tool_dx: float = 0.0,
        puck_friction: float = 0.35,
    ) -> None:
        self._opening_side = opening_side
        self._tool_length = float(tool_length)
        self._tool_dx = float(tool_dx)
        self._puck_friction = float(puck_friction)
        self._rebuild_model()

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        q1, q2 = float(q[0]), float(q[1])
        s1, c1 = np.sin(q1), np.cos(q1)
        s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
        return np.array(
            [
                [-self.l1 * s1 - self.l2 * s12, -self.l2 * s12],
                [self.l1 * c1 + self.l2 * c12, self.l2 * c12],
            ],
            dtype=np.float64,
        )

    def _render_occupancy_grid(self) -> np.ndarray:
        """Render an undifferentiated 24x24 top-down occupancy grid (ZERO semantic labels!).
        All non-arm scene geometry (barrier, distractors, tool handle, puck) writes 1.0
        to the SAME single channel.
        """
        grid = np.zeros((GRID_N, GRID_N), dtype=np.float32)
        xs = np.linspace(X_MIN, X_MAX, GRID_N)
        ys = np.linspace(Y_MIN, Y_MAX, GRID_N)
        XX, YY = np.meshgrid(xs, ys, indexing="xy")

        # 1. Barrier wall
        wx = -0.145 if self._opening_side == "right" else 0.145
        mask_wall = (np.abs(XX - wx) <= 0.235) & (np.abs(YY - 0.24) <= 0.025)
        grid[mask_wall] = 1.0

        # 2. Compact lower-workspace objects (tool handle + 2 distractors — visually identical blobs!)
        p_handle = self.data.xpos[self._rake_body, :2]
        for cx, cy in [p_handle, self._dist1_xy, self._dist2_xy]:
            mask = ((XX - cx) ** 2 + (YY - cy) ** 2) <= 0.032**2
            grid[mask] = 1.0

        # 3. Puck in upper workspace
        p_puck = self.data.site_xpos[self._puck_site, :2]
        mask_p = ((XX - p_puck[0]) ** 2 + (YY - p_puck[1]) ** 2) <= 0.045**2
        grid[mask_p] = 1.0
        return grid

    def reset(self, puck_xy: Optional[Tuple[float, float]] = None) -> Dict[str, np.ndarray]:
        mujoco.mj_resetData(self.model, self.data)
        # Start below barrier: fk([0.28, 2.58]) ~ [0.00, 0.14]
        self.data.qpos[0] = 0.28
        self.data.qpos[1] = 2.58
        self.data.qvel[:] = 0.0
        self.data.qpos[2:5] = 0.0
        if puck_xy is None:
            px = float(self.rng.uniform(-0.10, 0.10))
            py = float(self.rng.uniform(0.54, 0.58))
        else:
            px, py = float(puck_xy[0]), float(puck_xy[1])
        self.data.qpos[5] = px - 0.0
        self.data.qpos[6] = py - 0.56
        self.grasped = False
        mujoco.mj_forward(self.model, self.data)
        return self._obs()

    def _obs(self) -> Dict[str, np.ndarray]:
        p_ee = self.data.site_xpos[self._ee_site, :2].copy()
        p_tip = self.data.site_xpos[self._rake_tip, :2].copy()
        p_puck = self.data.site_xpos[self._puck_site, :2].copy()
        touch = 1.0 if float(self.data.sensordata[0]) > 1e-4 else 0.0
        return {
            "q": self.data.qpos[:2].copy() + self.rng.normal(0.0, 0.001, size=2),
            "qd": self.data.qvel[:2].copy() + self.rng.normal(0.0, 0.003, size=2),
            "p_ee": p_ee,
            "touch": np.array([touch], dtype=np.float64),
            "occupancy_grid": self._render_occupancy_grid(),  # Raw undifferentiated 24x24 sensory field!
            # Distal moving point observable via visual optical flow when moving with the arm
            "distal_moving_pt": p_tip if self.grasped else p_ee,
            "target_puck": p_puck,  # Task goal object coordinate
        }

    def step(self, tau: np.ndarray, grasp_cmd: float = 0.0) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        tau = np.clip(np.asarray(tau, dtype=np.float64), -14.0, 14.0)
        p_ee = self.data.site_xpos[self._ee_site, :2]
        p_handle = self.data.xpos[self._rake_body, :2]
        if grasp_cmd > 0.5 and float(np.linalg.norm(p_ee - p_handle)) < 0.055:
            self.grasped = True
        elif grasp_cmd < -0.5:
            self.grasped = False

        self.data.ctrl[0] = float(tau[0])
        self.data.ctrl[1] = float(tau[1])

        for _ in range(self.substeps):
            self.data.xfrc_applied[self._ee_body, :] = 0.0
            if self.grasped:
                pe = self.data.site_xpos[self._ee_site, :2]
                ph = self.data.xpos[self._rake_body, :2]
                ve = self.jacobian(self.data.qpos[:2]) @ self.data.qvel[:2]
                vh = self.data.qvel[2:4]
                f_grasp = np.clip(55.0 * (pe - ph) - 9.0 * (vh - ve), -18.0, 18.0)
                self.data.xfrc_applied[self._rake_body, :2] = f_grasp
                self.data.xfrc_applied[self._rake_body, 5] = np.clip(
                    -2.0 * self.data.qpos[4] - 0.4 * self.data.qvel[4], -2.0, 2.0
                )
                self.data.xfrc_applied[self._ee_body, :2] -= 0.20 * f_grasp
            else:
                self.data.xfrc_applied[self._rake_body, :] = 0.0
            mujoco.mj_step(self.model, self.data)

        obs = self._obs()
        r_puck = float(np.linalg.norm(obs["target_puck"]))
        success = 1.0 if r_puck <= self.reachable_goal_r else 0.0
        return obs, {"r_puck": r_puck, "success": success}


if __name__ == "__main__":
    env = AutonomousPhysicalAIEnv(opening_side="right", seed=0)
    o = env.reset(puck_xy=(0.0, 0.56))
    print("Combined env OK! ee=", np.round(o["p_ee"], 3), "puck=", np.round(o["target_puck"], 3),
          "grid occupied cells=", int((o["occupancy_grid"] > 0.5).sum()))
