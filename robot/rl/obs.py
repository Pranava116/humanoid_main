"""Policy observation and action mapping, shared by the training env and the robot runner.

Observation (all available on the real robot, no encoders):
  history x [gravity in body frame (3), gyro * gyro_scale (3), last safe command - ready pose (n)]
  + command * cmd_scale (3) + gait clock (sin, cos)
Action: one value per joint in [-1, 1]; raw target = ready pose + scale * action, then a
low-pass filter and a speed limit (rl.action.lowpass_hz / max_speed_dps) so real servos get
smooth targets instead of 10-20 direction reversals a second. Same code in training and on the robot.

Residual mode (config section with ``residual: true``, e.g. rl_residual.yaml): a base gait (the
ZMP walker) gives targets every tick; the observation also holds base - ready pose, and the action is
a small correction around the base instead of around the ready pose.

Mirroring (training only): ``mirror_obs`` / ``mirror_action`` swap left and right (joint pairs
with their mirror signs, lateral axes negated, gait clock shifted half a period). Training half
the episodes mirrored makes the policy left/right symmetric, so it cannot settle on a one-legged gait.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np

from robot.config import Config


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def rl_section(cfg: Config, section: str = "rl") -> Dict[str, Any]:
    """RL settings: config section ``section`` merged over ``rl`` (rl_residual.yaml only lists differences)."""
    rl = cfg.section("rl")
    return rl if section == "rl" else _merge(rl, cfg.section(section))


class PolicyIO:
    """Builds observations and turns actions into joint targets (stateful: history + clock + filter)."""

    def __init__(self, cfg: Config, ready_pose: Dict[str, float], section: str = "rl") -> None:
        rl = rl_section(cfg, section)
        self.residual = bool(rl.get("residual", False))
        o = rl.get("obs", {}) or {}
        a = rl.get("action", {}) or {}
        self.names: List[str] = list(cfg.joints.names)
        self.n = len(self.names)
        self.history = int(o.get("history", 3))
        self.period = float(o.get("gait_period_s", 0.6))
        self.gyro_scale = float(o.get("gyro_scale", 0.25))
        self.cmd_scale = np.array(o.get("cmd_scale", [5.0, 5.0, 1.0]), dtype=float)
        self.ready = np.array([ready_pose.get(n, 0.0) for n in self.names], dtype=float)
        arms = ("shoulder", "arm", "elbow")
        self.scale = np.array([float(a.get("scale_arms", 0.25)) if any(k in n for k in arms)
                               else float(a.get("scale_legs", 0.5)) for n in self.names])
        dt = 1.0 / float(cfg.get("control.loop.rate_hz", 50))
        lp = float(a.get("lowpass_hz", 0.0) or 0.0)
        self.alpha = 1.0 - math.exp(-2.0 * math.pi * lp * dt) if lp > 0 else 1.0
        vmax = float(a.get("max_speed_dps", 0.0) or 0.0)
        self.max_step = math.radians(vmax) * dt if vmax > 0 else math.inf
        self.filt = self.ready.copy()        # last filtered target (the filter state)
        self.frames: Deque[np.ndarray] = deque(maxlen=self.history)
        self.phase = 0.0
        self.cfg = cfg
        self._mirror: Optional[Any] = None
        self.reset()

    @property
    def obs_dim(self) -> int:
        return self.history * (6 + self.n) + (self.n if self.residual else 0) + 3 + 2

    @property
    def frame_dim(self) -> int:
        return 6 + self.n

    def reset(self, last_cmd: Optional[Sequence[float]] = None) -> None:
        """Clear the history (filled with an upright, still robot at ``last_cmd``) and the filter."""
        q = self.ready if last_cmd is None else np.asarray(last_cmd, dtype=float)
        self.filt = np.array(q, dtype=float)
        frame = np.concatenate([[0.0, 0.0, -1.0], np.zeros(3), q - self.ready])
        self.frames.clear()
        for _ in range(self.history):
            self.frames.append(frame.copy())
        self.phase = 0.0

    def advance_clock(self, dt: float) -> None:
        self.phase = (self.phase + dt / self.period) % 1.0

    def observe(self, gravity: Sequence[float], gyro: Sequence[float], last_cmd: Sequence[float],
                command: Sequence[float], base: Optional[Sequence[float]] = None) -> np.ndarray:
        """Push one frame and return the full observation (float32). ``base``: base gait targets (residual)."""
        frame = np.concatenate([np.asarray(gravity, dtype=float),
                                np.asarray(gyro, dtype=float) * self.gyro_scale,
                                np.asarray(last_cmd, dtype=float) - self.ready])
        self.frames.append(frame)
        clock = [math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)]
        cmd = np.asarray(command, dtype=float) * self.cmd_scale
        extra = [np.asarray(self.ready if base is None else base, dtype=float) - self.ready] if self.residual else []
        return np.concatenate(list(self.frames) + extra + [cmd, clock]).astype(np.float32)

    def targets(self, action: Sequence[float], base: Optional[Sequence[float]] = None) -> np.ndarray:
        """Action in [-1, 1] -> joint targets (rad), before Safety. Call once per control tick.

        Around the ready pose, or around ``base`` (the base gait's targets) in residual mode."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        center = self.ready if base is None else np.asarray(base, dtype=float)
        raw = center + self.scale * a
        step = self.alpha * (raw - self.filt)
        self.filt = self.filt + np.clip(step, -self.max_step, self.max_step)
        return self.filt.copy()

    # ---------------------------------------------------------------- mirroring
    def _mirror_maps(self) -> Any:
        """(perm, sign) so that mirrored[i] = sign[i] * v[perm[i]] for a joint vector."""
        if self._mirror is None:
            from robot.motion.mirror import default_mirror_signs

            signs = default_mirror_signs(self.cfg)
            perm = np.arange(self.n)
            sign = np.ones(self.n)
            for i, name in enumerate(self.names):
                other = self.cfg.joints.mirror(name)
                if other is not None:
                    perm[i] = self.names.index(other)
                    key = name if name.startswith("R_") else other
                    sign[i] = signs.get(key, 1)
            self._mirror = (perm, sign)
        return self._mirror

    def mirror_joints(self, v: Any) -> np.ndarray:
        perm, sign = self._mirror_maps()
        return sign * np.asarray(v, dtype=float)[perm]

    def mirror_action(self, a: Any) -> np.ndarray:
        """Action from the mirrored policy -> action for the real robot (deltas around a symmetric pose)."""
        return self.mirror_joints(a)

    def mirror_obs(self, obs: Any) -> np.ndarray:
        """Observation as the left/right mirrored robot would see it (clock half a period later)."""
        o = np.asarray(obs, dtype=float).copy()
        f = self.frame_dim
        lat = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])     # gravity (x, -y, z), gyro (-x, y, -z)
        for k in range(self.history):
            s = k * f
            o[s:s + 6] = o[s:s + 6] * lat
            o[s + 6:s + f] = self.mirror_joints(o[s + 6:s + f])
        c = self.history * f
        if self.residual:
            o[c:c + self.n] = self.mirror_joints(o[c:c + self.n])
            c += self.n
        o[c + 1] = -o[c + 1]                                  # vy
        o[c + 2] = -o[c + 2]                                  # yaw rate
        o[c + 3:c + 5] = -o[c + 3:c + 5]                      # sin, cos of phase + 1/2
        return o.astype(np.float32)

    def to_dict(self, q: Sequence[float]) -> Dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, q)}

    def from_dict(self, d: Dict[str, float]) -> np.ndarray:
        return np.array([d.get(n, r) for n, r in zip(self.names, self.ready)], dtype=float)


def ready_pose(cfg: Config, library: Any = None) -> Dict[str, float]:
    """The 'ready' pose (rad) the policy acts around: the FSM's stand pose."""
    if library is None:
        from robot.motion.library import MotionLibrary
        library = MotionLibrary(cfg)
    stand = str(cfg.get("behavior.stand_motion", "ready"))
    angles = library.get(stand).frames[-1].angles
    pose = cfg.joints.default_pose()
    pose.update({n: math.radians(v) for n, v in angles.items()})
    return pose
