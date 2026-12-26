"""Frontier #3: High-DOF 3D Articulated MuJoCo Manipulation (7-DOF Arm + 3D Gravity).

Scales Slingshot-SER from 2-DOF planar arms to a redundant 7-DOF 3D articulated
manipulator (KUKA/Franka-style kinematic chain with 3D gravity, full 3D inertia,
and nullspace redundancy):
  - OperationalSpaceFunnel3D (frozen G^0): 3D operational-space impedance +
    nullspace posture stabilization + exact gravity/Coriolis bias compensation
    using MuJoCo's analytical 3x7 Jacobian `mj_jacSite`.
  - Arm7DOF3DMuJoCoEnv: 24 3D symbolic targets across a 3D workspace under
    6 aliased continual regimes spanned by 3 unknown 3D physical factors
    (3D payload/gravity load, 3D high-rank spatial force pockets, 3D spatial shear),
    with 2 UNSEEN novel 3D compositions (R4_novel, R5_novel) and return (R1_ret).
  - SubspaceSER3DAgent: Unsupervised SVD subspace discovery in R^{(3C) x r}
    with exact exponentially weighted ridge RLS adaptation in O(r) steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import mujoco


ARM_7DOF_3D_MJCF_XML = """
<mujoco model="helen_keller_7dof_3d_arm">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <joint damping="0.12" armature="0.02" limited="true"/>
    <geom contype="0" conaffinity="0" density="1000"/>
  </default>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.06 0.05" rgba="0.3 0.3 0.35 1"/>
      <!-- J1: shoulder yaw (z) -->
      <body name="link1" pos="0 0 0.08">
        <joint name="j1" type="hinge" axis="0 0 1" range="-170 170"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.035" mass="1.2"/>
        <!-- J2: shoulder pitch (y) -->
        <body name="link2" pos="0 0 0.12">
          <joint name="j2" type="hinge" axis="0 1 0" range="-120 120"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.24" size="0.030" mass="1.0"/>
          <!-- J3: shoulder roll (z) -->
          <body name="link3" pos="0 0 0.24">
            <joint name="j3" type="hinge" axis="0 0 1" range="-170 170"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.028" mass="0.6"/>
            <!-- J4: elbow pitch (y) -->
            <body name="link4" pos="0 0 0.08">
              <joint name="j4" type="hinge" axis="0 1 0" range="-135 135"/>
              <geom type="capsule" fromto="0 0 0 0 0 0.24" size="0.024" mass="0.8"/>
              <!-- J5: forearm roll (z) -->
              <body name="link5" pos="0 0 0.24">
                <joint name="j5" type="hinge" axis="0 0 1" range="-170 170"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.07" size="0.022" mass="0.4"/>
                <!-- J6: wrist pitch (y) -->
                <body name="link6" pos="0 0 0.07">
                  <joint name="j6" type="hinge" axis="0 1 0" range="-120 120"/>
                  <geom type="capsule" fromto="0 0 0 0 0 0.10" size="0.018" mass="0.3"/>
                  <!-- J7: wrist roll (z) -->
                  <body name="ee_body" pos="0 0 0.10">
                    <joint name="j7" type="hinge" axis="0 0 1" range="-170 170"/>
                    <geom type="sphere" size="0.024" mass="0.25" rgba="0.85 0.35 0.2 1"/>
                    <site name="ee_site" pos="0 0 0" size="0.025"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-60 60"/>
    <motor name="m2" joint="j2" ctrlrange="-60 60"/>
    <motor name="m3" joint="j3" ctrlrange="-40 40"/>
    <motor name="m4" joint="j4" ctrlrange="-40 40"/>
    <motor name="m5" joint="j5" ctrlrange="-25 25"/>
    <motor name="m6" joint="j6" ctrlrange="-25 25"/>
    <motor name="m7" joint="j7" ctrlrange="-15 15"/>
  </actuator>
</mujoco>
"""


Q_HOME_7DOF = np.array([0.0, 0.55, 0.0, 1.35, 0.0, -0.35, 0.0], dtype=np.float64)


class OperationalSpaceFunnel3D:
    """Frozen 7-DOF 3D operational-space contraction scaffold (G^0).

    Uses an internal kinematic MuJoCo copy (pure nominal robot geometry, zero
    knowledge of external force fields or payloads) to compute:
      - 3D forward kinematics p_ee(q) in R^3
      - 3x7 translational Jacobian J(q)
      - Nominal gravity/Coriolis bias tau_bias(q, qd)
      - Contracting 3D impedance + nullspace posture stabilization torque tau in R^7.
    """

    def __init__(self, kp: float = 280.0, kd: float = 26.0, kn: float = 2.0, dn: float = 0.6) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.kn = float(kn)
        self.dn = float(dn)
        self.model = mujoco.MjModel.from_xml_string(ARM_7DOF_3D_MJCF_XML)
        self.data = mujoco.MjData(self.model)
        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self._jacp = np.zeros((3, 7), dtype=np.float64)
        self._jacr = np.zeros((3, 7), dtype=np.float64)

    def fk(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[:7] = q
        self.data.qvel[:7] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self._ee_site_id].copy()

    def contract_torque(self, q: np.ndarray, qd: np.ndarray, z_ref: np.ndarray) -> np.ndarray:
        self.data.qpos[:7] = q
        self.data.qvel[:7] = qd
        mujoco.mj_forward(self.model, self.data)
        p_ee = self.data.site_xpos[self._ee_site_id]
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self._ee_site_id)
        J = self._jacp  # (3, 7)
        v_ee = J @ qd
        f_task = self.kp * (z_ref - p_ee) - self.kd * v_ee
        tau_task = J.T @ f_task

        # Nullspace posture damping so redundant 7-DOF elbow stays well-conditioned
        JJt = J @ J.T + 1e-4 * np.eye(3)
        J_pinv = J.T @ np.linalg.inv(JJt)
        N = np.eye(7) - J_pinv @ J
        tau_null = N @ (-self.kn * (q - Q_HOME_7DOF) - self.dn * qd)

        # Nominal robot gravity/Coriolis compensation (known body geometry, zero external load)
        tau_bias = self.data.qfrc_bias[:7]
        return tau_task + tau_null + tau_bias


class Arm7DOF3DMuJoCoEnv:
    """7-DOF 3D MuJoCo manipulator with 6 aliased regimes spanned by 3 unknown 3D factors."""

    def __init__(self, num_symbols: int = 24, seed: int = 0, substeps: int = 8) -> None:
        self.num_symbols = int(num_symbols)
        self.rng = np.random.default_rng(seed)
        self.substeps = int(substeps)
        self.model = mujoco.MjModel.from_xml_string(ARM_7DOF_3D_MJCF_XML)
        self.data = mujoco.MjData(self.model)
        self._ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_body")
        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")

        # 24 well-conditioned 3D workspace targets around home pose (~[0.56, 0.0, 0.37])
        self.symbol_codes = np.eye(self.num_symbols, dtype=np.float64)
        xs = 0.50 + self.rng.uniform(-0.10, 0.10, size=self.num_symbols)
        ys = self.rng.uniform(-0.14, 0.14, size=self.num_symbols)
        zs = 0.38 + self.rng.uniform(-0.10, 0.10, size=self.num_symbols)
        self.symbol_targets = np.stack([xs, ys, zs], axis=1)

        # 3 unknown 3D physical basis force fields (C, 3) in Newtons
        f1_pocket = self.rng.uniform(-16.0, 16.0, size=(self.num_symbols, 3))
        f2_payload = np.tile(np.array([-10.0, 8.0, -18.0]), (self.num_symbols, 1))
        rel = self.symbol_targets - np.array([0.50, 0.0, 0.38])
        f3_shear = np.stack([110.0 * rel[:, 1], -110.0 * rel[:, 0], 110.0 * rel[:, 2]], axis=1)

        self.regime_forces: Dict[str, np.ndarray] = {
            "R1": 1.0 * f1_pocket + 0.3 * f2_payload,
            "R2": 0.2 * f1_pocket + 1.0 * f2_payload - 0.3 * f3_shear,
            "R3": -0.3 * f1_pocket + 0.2 * f2_payload + 1.0 * f3_shear,
            # Unseen novel 3D compositions inside span(R1, R2, R3):
            "R4_novel": 0.8 * f1_pocket - 0.9 * f2_payload + 0.7 * f3_shear,
            "R5_novel": -0.9 * f1_pocket + 0.8 * f2_payload - 0.8 * f3_shear,
            "R1_ret": 1.0 * f1_pocket + 0.3 * f2_payload,
        }
        self.schedule = [
            ("R1", 240),
            ("R2", 240),
            ("R3", 240),
            ("R4_novel", 240),
            ("R5_novel", 240),
            ("R1_ret", 240),
        ]
        self.total_steps = sum(l for _, l in self.schedule)
        self.t = 0
        self.current_symbol = 0

    def regime_name(self, step: int) -> str:
        cursor = 0
        for name, length in self.schedule:
            if step < cursor + length:
                return name
            cursor += length
        return self.schedule[-1][0]

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = Q_HOME_7DOF
        self.data.qvel[:7] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.t = 0
        self.current_symbol = int(self.rng.integers(0, self.num_symbols))
        return self._obs()

    def _obs(self) -> Dict[str, np.ndarray]:
        return {
            "q": self.data.qpos[:7].copy() + self.rng.normal(0.0, 0.0015, size=7),
            "qd": self.data.qvel[:7].copy() + self.rng.normal(0.0, 0.004, size=7),
            "symbol": self.symbol_codes[self.current_symbol].copy(),
        }

    def step(self, tau: np.ndarray, hold_symbol: bool = False):
        rname = self.regime_name(self.t)
        fvec = self.regime_forces[rname][self.current_symbol]
        limits = np.array([60.0, 60.0, 40.0, 40.0, 25.0, 25.0, 15.0])
        self.data.ctrl[:7] = np.clip(tau, -limits, limits)
        for _ in range(self.substeps):
            self.data.xfrc_applied[self._ee_body_id, :] = 0.0
            self.data.xfrc_applied[self._ee_body_id, :3] = fvec
            mujoco.mj_step(self.model, self.data)

        p_ee = self.data.site_xpos[self._ee_site_id].copy()
        p_goal = self.symbol_targets[self.current_symbol]
        dist = float(np.linalg.norm(p_ee - p_goal))
        raw_r = float(np.exp(-(dist**2) / (2.0 * 0.075**2)))
        regret = max(0.0, 0.96 - raw_r)
        if not hold_symbol:
            self.t += 1
            self.current_symbol = int(self.rng.integers(0, self.num_symbols))
        return self._obs(), raw_r, self.t >= self.total_steps, {
            "eval_only": {"regime": rname, "dist_m": dist, "oracle_regret": regret}
        }


# ---------------------------------------------------------------------------
# 3D Agents (generalized to 3D residual W in R^{3 x C})
# ---------------------------------------------------------------------------

MAX_RES_3D = 0.25


@dataclass
class SubspaceContext3D:
    ctx_id: int
    alpha: np.ndarray
    W_full: np.ndarray
    uses: int = 1


class SubspaceSER3DAgent:
    """Unsupervised SVD Subspace-SER in 3D (W in R^{3 x C}) + exact ridge RLS."""

    def __init__(
        self,
        funnel: OperationalSpaceFunnel3D,
        targets: np.ndarray,
        num_symbols: int,
        max_rank: int = 6,
        split_norm_thresh: float = 0.12,
        merge_tol: float = 0.04,
        rls_forgetting: float = 0.88,
        seed: int = 0,
    ) -> None:
        self.funnel = funnel
        self.targets = targets
        self.d = int(num_symbols)
        self.dim_vec = 3 * self.d
        self.max_rank = int(max_rank)
        self.split_norm_thresh = float(split_norm_thresh)
        self.merge_tol = float(merge_tol)
        self.rls_forgetting = float(rls_forgetting)

        self.B = np.zeros((self.dim_vec, 0), dtype=np.float64)
        self.alpha = np.zeros(0, dtype=np.float64)
        self.A_rls = np.zeros((0, 0), dtype=np.float64)
        self.b_rls = np.zeros(0, dtype=np.float64)
        self.Delta_W = np.zeros((3, self.d), dtype=np.float64)
        self.W_stable = np.zeros((3, self.d), dtype=np.float64)
        self.contexts: List[SubspaceContext3D] = []

        self.ema_fast = 0.05
        self.ema_slow = 0.05
        self.t = 0
        self.cooldown = 0
        self.num_splits = 0
        self.num_merges = 0

    @property
    def rank(self) -> int:
        return int(self.B.shape[1])

    def _current_W(self) -> np.ndarray:
        if self.rank == 0:
            return self.Delta_W
        w_sub = (self.B @ self.alpha).reshape(3, self.d)
        return np.clip(w_sub + self.Delta_W, -MAX_RES_3D, MAX_RES_3D)

    def _basis_at_symbol(self, symbol: np.ndarray) -> np.ndarray:
        if self.rank == 0:
            return np.zeros((3, 0), dtype=np.float64)
        return np.tensordot(self.B.reshape(3, self.d, self.rank), symbol, axes=([1], [0]))

    def select_target(self, symbol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z_base = self.targets[int(np.argmax(symbol))]
        W = self._current_W()
        dz = np.clip(W @ symbol, -MAX_RES_3D, MAX_RES_3D)
        return dz, z_base + dz

    def _reset_rls(self) -> None:
        r = self.rank
        self.alpha = np.zeros(r, dtype=np.float64)
        self.A_rls = np.zeros((r, r), dtype=np.float64)
        self.b_rls = np.zeros(r, dtype=np.float64)

    def _consolidate_split_and_merge(self) -> None:
        W_now = (
            self.W_stable.copy()
            if float(np.linalg.norm(self.W_stable)) > 0.05
            else self._current_W().copy()
        )
        w_vec = W_now.reshape(-1)
        if float(np.linalg.norm(w_vec)) < 0.05:
            return

        for ctx in self.contexts:
            if float(np.linalg.norm(W_now - ctx.W_full)) / np.sqrt(self.d) < self.merge_tol:
                ctx.W_full = 0.5 * (ctx.W_full + W_now)
                ctx.uses += 1
                self.num_merges += 1
                break
        else:
            resid = w_vec - (self.B @ (self.B.T @ w_vec)) if self.rank > 0 else w_vec
            self.contexts.append(SubspaceContext3D(len(self.contexts), np.zeros(0), W_now))
            if float(np.linalg.norm(resid)) >= self.split_norm_thresh and self.rank < self.max_rank:
                self.num_splits += 1

        M = np.stack([c.W_full.reshape(-1) for c in self.contexts], axis=1)
        U, S, _ = np.linalg.svd(M, full_matrices=False)
        if S.size > 0 and S[0] > 1e-8:
            keep = np.flatnonzero((S / S[0]) > 0.14)[: self.max_rank]
            self.B = U[:, keep].copy()
            for ctx in self.contexts:
                ctx.alpha = self.B.T @ ctx.W_full.reshape(-1)

        self._reset_rls()
        self.Delta_W.fill(0.0)

    def observe_and_update(
        self, symbol: np.ndarray, dz: np.ndarray, p_ee_final: np.ndarray
    ) -> None:
        z_base = self.targets[int(np.argmax(symbol))]
        target_res = np.clip(dz + (z_base - p_ee_final), -MAX_RES_3D, MAX_RES_3D)

        W_cur = self._current_W()
        err_pre = float(np.linalg.norm((W_cur @ symbol) - target_res))
        self.ema_fast = 0.86 * self.ema_fast + 0.14 * err_pre
        self.ema_slow = 0.99 * self.ema_slow + 0.01 * err_pre
        if self.ema_fast <= self.ema_slow + 0.015:
            self.W_stable = W_cur.copy()

        if self.t >= 80 and self.cooldown == 0 and (self.ema_fast - self.ema_slow) > 0.025:
            self._consolidate_split_and_merge()
            self.cooldown = 60
            self.ema_fast = 0.025
            self.ema_slow = 0.025
        if self.cooldown > 0:
            self.cooldown -= 1

        if self.rank > 0:
            Phi_s = self._basis_at_symbol(symbol)  # (3, r)
            y_sub = target_res - (self.Delta_W @ symbol)
            lam = self.rls_forgetting
            self.A_rls = lam * self.A_rls + (Phi_s.T @ Phi_s)
            self.b_rls = lam * self.b_rls + (Phi_s.T @ y_sub)
            ridge = 1e-3 * np.eye(self.rank, dtype=np.float64)
            self.alpha = np.clip(np.linalg.solve(self.A_rls + ridge, self.b_rls), -3.0, 3.0)

        pred_sub = (self._basis_at_symbol(symbol) @ self.alpha) if self.rank > 0 else np.zeros(3)
        err_out = (pred_sub + (self.Delta_W @ symbol)) - target_res
        lr_out = 0.65 if self.rank == 0 else 0.35
        self.Delta_W = np.clip(
            self.Delta_W - lr_out * np.outer(err_out, symbol), -MAX_RES_3D, MAX_RES_3D
        )
        self.t += 1


class NoDecayHead3DAgent:
    def __init__(self, targets: np.ndarray, num_symbols: int, lr: float = 0.65) -> None:
        self.targets = targets
        self.W = np.zeros((3, num_symbols), dtype=np.float64)
        self.lr = float(lr)

    def select_target(self, symbol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z_base = self.targets[int(np.argmax(symbol))]
        dz = np.clip(self.W @ symbol, -MAX_RES_3D, MAX_RES_3D)
        return dz, z_base + dz

    def observe_and_update(self, symbol: np.ndarray, dz: np.ndarray, p_ee: np.ndarray) -> None:
        z_base = self.targets[int(np.argmax(symbol))]
        target_res = np.clip(dz + (z_base - p_ee), -MAX_RES_3D, MAX_RES_3D)
        err = (self.W @ symbol) - target_res
        self.W = np.clip(self.W - self.lr * np.outer(err, symbol), -MAX_RES_3D, MAX_RES_3D)


class OracleRegime3DAgent:
    def __init__(self, targets: np.ndarray, num_symbols: int, lr: float = 0.65) -> None:
        self.targets = targets
        self.d = int(num_symbols)
        self.lr = float(lr)
        self.heads: Dict[str, np.ndarray] = {}

    def _head(self, key: str) -> np.ndarray:
        if key not in self.heads:
            self.heads[key] = np.zeros((3, self.d), dtype=np.float64)
        return self.heads[key]

    def select_target(self, symbol: np.ndarray, key: str) -> Tuple[np.ndarray, np.ndarray]:
        z_base = self.targets[int(np.argmax(symbol))]
        W = self._head(key)
        dz = np.clip(W @ symbol, -MAX_RES_3D, MAX_RES_3D)
        return dz, z_base + dz

    def observe_and_update(
        self, symbol: np.ndarray, dz: np.ndarray, p_ee: np.ndarray, key: str
    ) -> None:
        z_base = self.targets[int(np.argmax(symbol))]
        target_res = np.clip(dz + (z_base - p_ee), -MAX_RES_3D, MAX_RES_3D)
        W = self._head(key)
        err = (W @ symbol) - target_res
        W[:] = np.clip(W - self.lr * np.outer(err, symbol), -MAX_RES_3D, MAX_RES_3D)


class GRU3DAgent:
    """Online 64-unit GRU baseline operating on top of the 3D funnel G^0."""

    def __init__(self, targets: np.ndarray, num_symbols: int, hidden_dim: int = 64, seed: int = 0) -> None:
        self.targets = targets
        self.h_dim = int(hidden_dim)
        self.in_dim = int(num_symbols) + 6  # symbol + last_dz(3) + last_err(3)
        rng = np.random.default_rng(seed)
        sc = 1.0 / np.sqrt(self.in_dim + self.h_dim)
        self.Wz = rng.normal(0.0, sc, size=(self.h_dim, self.in_dim + self.h_dim))
        self.Wr = rng.normal(0.0, sc, size=(self.h_dim, self.in_dim + self.h_dim))
        self.Wh = rng.normal(0.0, sc, size=(self.h_dim, self.in_dim + self.h_dim))
        self.Wout = np.zeros((3, self.h_dim), dtype=np.float64)
        self.h = np.zeros(self.h_dim, dtype=np.float64)
        self.last_dz = np.zeros(3, dtype=np.float64)
        self.last_err = np.zeros(3, dtype=np.float64)
        self.lr = 0.08

    @staticmethod
    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))

    def select_target(self, symbol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z_base = self.targets[int(np.argmax(symbol))]
        x = np.concatenate([symbol, self.last_dz, self.last_err])
        cat = np.concatenate([x, self.h])
        z = self._sig(self.Wz @ cat)
        r = self._sig(self.Wr @ cat)
        cat_r = np.concatenate([x, r * self.h])
        h_tilde = np.tanh(self.Wh @ cat_r)
        self.h = (1.0 - z) * self.h + z * h_tilde
        dz = np.clip(self.Wout @ self.h, -MAX_RES_3D, MAX_RES_3D)
        return dz, z_base + dz

    def observe_and_update(self, symbol: np.ndarray, dz: np.ndarray, p_ee: np.ndarray) -> None:
        z_base = self.targets[int(np.argmax(symbol))]
        target_res = np.clip(dz + (z_base - p_ee), -MAX_RES_3D, MAX_RES_3D)
        err = (self.Wout @ self.h) - target_res
        self.Wout = np.clip(self.Wout - self.lr * np.outer(err, self.h), -1.0, 1.0)
        self.last_dz = dz.copy()
        self.last_err = (z_base - p_ee).copy()


class TabulaRasa7DOFTorqueAgent:
    """Ablates G^0 in 7-DOF 3D: direct online linear-in-features torque policy without funnel."""

    def __init__(self, targets: np.ndarray, num_symbols: int, seed: int = 0) -> None:
        self.targets = targets
        self.in_dim = 14 + 3  # q(7) + qd(7) + z_goal(3)
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 0.05, size=(7, self.in_dim))
        self.b = np.zeros(7, dtype=np.float64)
        self.rng = rng

    def act(self, q: np.ndarray, qd: np.ndarray, symbol: np.ndarray, explore: bool = True) -> np.ndarray:
        z_goal = self.targets[int(np.argmax(symbol))]
        x = np.concatenate([q - Q_HOME_7DOF, 0.2 * qd, z_goal])
        tau = self.W @ x + self.b
        if explore:
            tau = tau + self.rng.normal(0.0, 2.5, size=7)
        return tau

    def update(self, q: np.ndarray, qd: np.ndarray, symbol: np.ndarray, tau: np.ndarray, rew: float) -> None:
        z_goal = self.targets[int(np.argmax(symbol))]
        x = np.concatenate([q - Q_HOME_7DOF, 0.2 * qd, z_goal])
        # Simple reward-weighted policy gradient step
        adv = rew - 0.2
        self.W = np.clip(self.W + 0.002 * adv * np.outer(tau, x), -25.0, 25.0)
        self.b = np.clip(self.b + 0.002 * adv * tau, -25.0, 25.0)
