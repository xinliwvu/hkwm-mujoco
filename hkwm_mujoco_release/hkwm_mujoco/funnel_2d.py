"""Prebuilt Physics Funnel (G^0_c) and Decoupled Tactile-Symbol Embedding (phi).

Implements the Metric Slingshot components:
1. G^0_c: Pre-calibrated, frozen contraction maps on workspace Z (free-space and
   tactile-contact operational-space impedance controllers) calibrated once
   during developmental motor babbling.
2. phi: Spectral-normalized (lambda-Lipschitz) embedding mapping abstract
   symbolic cues + tactile/proprioceptive state into Z, trained purely by
   self-supervised spatial/tactile consistency (stop-gradient from task/trap).
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np


class PhysicsFunnel:
    """Frozen contraction scaffold G^0_c in workspace Z = R^2 (pos) x R^2 (vel)."""

    def __init__(
        self,
        l1: float = 0.25,
        l2: float = 0.25,
        kp_free: float = 70.0,
        kd_free: float = 11.0,
        kp_contact: float = 60.0,
        kd_contact: float = 12.0,
    ) -> None:
        self.l1 = l1
        self.l2 = l2
        self.kp_free = kp_free
        self.kd_free = kd_free
        self.kp_contact = kp_contact
        self.kd_contact = kd_contact
        self.calibrated = False
        self.workspace_bounds = np.array([[-0.35, 0.35], [0.05, 0.45]], dtype=np.float64)

    def fk(self, q: np.ndarray) -> np.ndarray:
        q1, q2 = float(q[0]), float(q[1])
        return np.array(
            [
                self.l1 * np.cos(q1) + self.l2 * np.cos(q1 + q2),
                self.l1 * np.sin(q1) + self.l2 * np.sin(q1 + q2),
            ],
            dtype=np.float64,
        )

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

    def babble_calibrate(self, env, steps: int = 800, seed: int = 123) -> Dict[str, float]:
        """Stage 1 motor babbling: estimate link lengths/workspace bounds once."""
        rng = np.random.default_rng(seed)
        obs = env.reset(seed=seed)
        positions = []
        for t in range(steps):
            tau = 2.5 * np.sin(0.08 * t + np.array([0.0, 1.1])) + rng.normal(0.0, 0.8, size=2)
            obs, _, _, _ = env.step(tau)
            positions.append(self.fk(obs["q"]))
        pts = np.asarray(positions)
        self.workspace_bounds = np.array(
            [[pts[:, 0].min(), pts[:, 0].max()], [pts[:, 1].min(), pts[:, 1].max()]],
            dtype=np.float64,
        )
        self.calibrated = True
        return {
            "babble_steps": float(steps),
            "x_span": float(self.workspace_bounds[0, 1] - self.workspace_bounds[0, 0]),
            "y_span": float(self.workspace_bounds[1, 1] - self.workspace_bounds[1, 0]),
        }

    def contract_torque(
        self, q: np.ndarray, qd: np.ndarray, touch: float, z_target: np.ndarray
    ) -> np.ndarray:
        """Apply mode-specific contraction map G^0_m(z, z_target) -> joint torque."""
        p_ee = self.fk(q)
        J = self.jacobian(q)
        v_ee = J @ qd
        kp = self.kp_contact if touch > 0.5 else self.kp_free
        kd = self.kd_contact if touch > 0.5 else self.kd_free
        f_cmd = kp * (z_target[:2] - p_ee) - kd * v_ee
        return np.clip(J.T @ f_cmd, -12.0, 12.0)

    def predict_next_z(
        self, q: np.ndarray, qd: np.ndarray, touch: float, z_target: np.ndarray, dt_step: float = 0.05
    ) -> np.ndarray:
        """Expected contractive step in Z under the frozen funnel."""
        p_ee = self.fk(q)
        J = self.jacobian(q)
        v_ee = J @ qd
        gamma = 0.72 if touch > 0.5 else 0.65
        p_next = z_target[:2] + gamma * (p_ee - z_target[:2]) + 0.25 * dt_step * v_ee
        return p_next


class TactileSymbolEmbedding:
    """What-to-where / symbol-to-physics embedding phi(symbol) -> Z_pos.

    Enforces spectral-norm Lipschitz bound ||W||_2 <= lip_bound (Proposition 2)
    and updates ONLY via self-supervised spatial/tactile consistency (Proposition 3b),
    unless `allow_task_grad=True` (used for the Coupled-Slingshot ablation).
    """

    def __init__(
        self,
        symbol_dim: int,
        out_dim: int = 2,
        lip_bound: float = 0.90,
        lr: float = 0.25,
        seed: int = 0,
        allow_task_grad: bool = False,
    ) -> None:
        self.symbol_dim = symbol_dim
        self.out_dim = out_dim
        self.lip_bound = float(lip_bound)
        self.lr = float(lr)
        self.allow_task_grad = bool(allow_task_grad)
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 0.08, size=(out_dim, symbol_dim))
        self.b = np.array([0.0, 0.26], dtype=np.float64)
        self._project_lipschitz()

    def clone(self, allow_task_grad: bool | None = None) -> "TactileSymbolEmbedding":
        copy = TactileSymbolEmbedding(
            symbol_dim=self.symbol_dim,
            out_dim=self.out_dim,
            lip_bound=self.lip_bound,
            lr=self.lr,
            seed=0,
            allow_task_grad=self.allow_task_grad if allow_task_grad is None else allow_task_grad,
        )
        copy.W = self.W.copy()
        copy.b = self.b.copy()
        return copy

    def _project_lipschitz(self) -> None:
        """Spectral-norm projection guaranteeing ||W||_2 <= lip_bound."""
        u, s, vt = np.linalg.svd(self.W, full_matrices=False)
        s_clipped = np.minimum(s, self.lip_bound)
        self.W = (u * s_clipped) @ vt

    def forward(self, symbol: np.ndarray) -> np.ndarray:
        return self.W @ symbol + self.b

    def update_self_supervised(
        self, symbol: np.ndarray, observed_p_ee: np.ndarray, reward: float
    ) -> float:
        """Align symbol embedding with tactile-kinematic outcome (per-symbol, fixed b)."""
        pred = self.forward(symbol)
        err = pred - observed_p_ee
        weight = 0.15 + 0.85 * (reward**2)
        grad_W = weight * np.outer(err, symbol)
        self.W -= self.lr * grad_W
        self._project_lipschitz()
        return float(np.sum(err**2))

    def apply_coupled_task_gradient(
        self, symbol: np.ndarray, d_loss_d_z: np.ndarray, lr_scale: float = 0.25
    ) -> None:
        """Ablation only: backprop gradient of a learned reward model into phi."""
        if not self.allow_task_grad:
            return
        g = np.clip(np.asarray(d_loss_d_z, dtype=np.float64), -0.20, 0.20)
        self.W -= self.lr * lr_scale * np.outer(g, symbol)
        self._project_lipschitz()
