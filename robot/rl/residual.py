"""ZMP + RL residual walking: the ZMP preview-control walker plans the gait, a policy adds small corrections.

``ZmpBase`` wraps ``robot.motion.zmp.ZmpWalker`` as a base-gait generator (used by the training env and
by the robot). ``ResidualWalker`` is the Walker for ``behavior.walking.controller: zmp_rl``:
every tick base = ZMP targets, obs = IMU + last safe command + base + command + ZMP stride phase,
target = base + scale * action (then the same low-pass / speed limit and Safety as every policy).
Settings: config/stack/rl_residual.yaml (only the differences from rl.yaml).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from robot.behavior.walking import Walker
from robot.config import Config
from robot.motion.player import MotionPlayer
from robot.motion.zmp import ZmpParams, ZmpWalker
from robot.rl.obs import PolicyIO, ready_pose, rl_section

log = logging.getLogger(__name__)

SECTION = "rl_residual"


class ZmpBase:
    """The ZMP walker as a base gait: ``command``, ``tick(dt) -> {joint: rad}``, ``phase``, ``walking``."""

    def __init__(self, cfg: Config, library: Any, section: str = SECTION,
                 player: Optional[MotionPlayer] = None) -> None:
        over = dict(cfg.get("motion.zmp", {}) or {})
        over.update(rl_section(cfg, section).get("base", {}) or {})
        self.cfg, self.library = cfg, library
        self.player = player or self._new_player()
        self.walker = ZmpWalker(cfg, library, self.player, ZmpParams.from_config(over))

    def _new_player(self) -> MotionPlayer:
        return MotionPlayer(self.cfg.joints, self.library.interp, float(self.cfg.get("motion.blend_s", 0.8)))

    def reset(self, pose: Dict[str, float]) -> None:
        """Standing at ``pose``, no gait running."""
        self.player = self._new_player()
        self.player.pose = dict(pose)
        self.walker.player = self.player
        self.walker._last = dict(pose)
        self.walker.abort()

    def command(self, vx: float, vy: float) -> None:
        if abs(vx) > 1e-6 or abs(vy) > 1e-6:
            self.walker.command(vx, vy, 0.0)
        else:
            self.walker.stop()

    def tick(self, dt: float) -> Dict[str, float]:
        return self.walker.tick(dt) if not self.walker.done else self.player.tick(dt)

    @property
    def phase(self) -> float:
        return self.walker.phase

    @property
    def walking(self) -> bool:
        return not self.walker.done


class ResidualWalker(Walker):
    """ZMP base gait + RL corrections (runs on the Pi)."""

    def __init__(self, cfg: Config, library: Any, player: MotionPlayer, policy: Any = None,
                 section: str = SECTION) -> None:
        from robot.rl.policy import OnnxPolicy
        rl = rl_section(cfg, section)
        self.cfg = cfg
        self.player = player
        self.ready = ready_pose(cfg, library)
        self.io = PolicyIO(cfg, self.ready, section)
        self.policy = policy or OnnxPolicy(cfg.path(str(rl.get("policy_file"))))
        if getattr(self.policy, "obs_dim", self.io.obs_dim) != self.io.obs_dim:
            raise ValueError(f"policy has {self.policy.obs_dim} inputs, config {section} gives {self.io.obs_dim}")
        self.base = ZmpBase(cfg, library, section, player=player)
        self.cmd = np.zeros(3)
        self._active = False
        self._fresh = False
        self._last: Dict[str, float] = dict(self.ready)

    @property
    def done(self) -> bool:
        return not self._active

    @property
    def mode(self) -> str:
        return self.base.walker.mode.replace("zmp:", "zmp_rl:") if self._active else "none"

    def command(self, vx: float, vy: float, yaw: float) -> None:
        self.cmd = np.array([vx, vy, 0.0], dtype=float)
        if not self._active:
            self._active, self._fresh = True, True
        self.base.command(vx, vy)
        self.walking = True

    def stop(self) -> None:
        self.cmd = np.zeros(3)
        self.base.command(0.0, 0.0)

    def abort(self) -> None:
        self._active = False
        self.walking = False
        self.base.walker.abort()
        self.player.pose = dict(self._last)

    def tick(self, dt: float, ctx: Any = None) -> Dict[str, float]:
        if not self._active:
            return self.player.tick(dt)
        if ctx is None:
            raise ValueError("ResidualWalker needs the tick context (IMU and Safety)")
        last = self.io.from_dict(ctx.safety.last)
        if self._fresh:
            self.io.reset(last)
            self._fresh = False
        base = self.io.from_dict(self.base.tick(dt))
        self.io.phase = self.base.phase
        obs = self.io.observe(ctx.imu.gravity_body(), ctx.imu.gyro, last, self.cmd, base=base)
        targets = self.io.to_dict(self.io.targets(self.policy.act(obs), base=base))
        self._last = targets
        if not self.base.walking and not np.any(self.cmd):      # base gait finished and standing
            self._active = False
            self.walking = False
            self.player.pose = dict(targets)
            self.player.goto(dict(self.ready), 0.5, name="ready")
            log.info("zmp_rl walk: stopped")
        return targets
