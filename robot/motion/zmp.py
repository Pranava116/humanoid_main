"""Predictive walking: LIPM + ZMP preview control (Kajita et al. 2003), numpy only (runs on the Pi).

The robot is modelled as a linear inverted pendulum (cart-table model): CoM at constant height
``zc``, ZMP p = x - zc/g * x''. Footsteps give a ZMP reference that sits in the stance foot during
single support and moves to the next foot during double support. The preview controller looks
``preview_s`` ahead in that reference and picks the CoM jerk that keeps the ZMP on it, so the CoM
starts shifting before each step (the "predictive" part). CoM + feet -> torso position -> leg IK
(``robot.motion.walkgen.GaitBuilder.pose_deg``), so the output is smooth by construction.

``ZmpWalker`` is a Walker (``behavior.walking.controller: zmp``). Open loop: no IMU needed, but it
cannot recover from pushes. Turning is not supported (no hip yaw joint).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from robot.behavior.walking import Walker, gait_mode
from robot.config import Config
from robot.motion.ik import torso_for_com
from robot.motion.walkgen import GaitBuilder

log = logging.getLogger(__name__)

G = 9.81
XY = Tuple[float, float]


# ---------------------------------------------------------------------------------- preview control
def solve_dare(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: float, iters: int = 20000,
               tol: float = 1e-12) -> np.ndarray:
    """Discrete algebraic Riccati equation by fixed-point iteration (no scipy on the Pi)."""
    P = Q.copy()
    for _ in range(iters):
        BtP = B.T @ P
        Pn = A.T @ P @ A - A.T @ P @ B @ np.linalg.inv(R + BtP @ B) @ BtP @ A + Q
        if np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(P))):
            return Pn
        P = Pn
    return P


class PreviewController:
    """ZMP preview control for one axis (x or y) of the cart-table model.

    State x = [c, c', c''], input u = jerk, output p = c - zc/g c''. Integral action on the ZMP error
    (Katayama's augmented form). ``step(ref)`` takes the ZMP reference for the next ``n`` samples.
    """

    def __init__(self, zc: float, dt: float, preview_s: float = 1.2, qe: float = 1.0, r: float = 1e-6) -> None:
        self.dt, self.zc = dt, zc
        self.n = max(1, int(round(preview_s / dt)))
        self.A = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        self.B = np.array([[dt ** 3 / 6], [dt * dt / 2], [dt]])
        self.C = np.array([[1.0, 0.0, -zc / G]])
        At = np.block([[np.eye(1), self.C @ self.A], [np.zeros((3, 1)), self.A]])
        Bt = np.vstack([self.C @ self.B, self.B])
        It = np.array([[1.0], [0.0], [0.0], [0.0]])
        Q = np.zeros((4, 4))
        Q[0, 0] = qe
        P = solve_dare(At, Bt, Q, r)
        S = np.linalg.inv(r + Bt.T @ P @ Bt)
        K = S @ Bt.T @ P @ At
        self.gi = float(K[0, 0])
        self.gx = K[0, 1:].copy()
        Ac = At - Bt @ K
        X = -Ac.T @ P @ It
        gd = [-self.gi]
        for _ in range(1, self.n):
            gd.append(float((S @ Bt.T @ X)[0, 0]))
            X = Ac.T @ X
        self.gd = np.array(gd)
        self.x = np.zeros(3)
        self.err = 0.0

    def reset(self, c: float) -> None:
        self.x = np.array([c, 0.0, 0.0])
        self.err = 0.0

    @property
    def zmp(self) -> float:
        return float(self.C[0] @ self.x)

    def step(self, ref: np.ndarray) -> float:
        """Advance one sample. ``ref[i]`` = ZMP reference at now + i*dt, i = 0..n-1. Returns the CoM."""
        self.err += self.zmp - float(ref[0])
        u = -self.gi * self.err - float(self.gx @ self.x) - float(self.gd @ ref[: self.n])
        self.x = self.A @ self.x + self.B[:, 0] * u
        return float(self.x[0])


# ---------------------------------------------------------------------------------- parameters
@dataclass
class ZmpParams:
    t_ss: float = 0.45           # single support (one foot in the air)
    t_ds: float = 0.2            # double support between steps
    t_start: float = 0.8         # first weight shift from standing
    t_end: float = 0.8           # last weight shift back to the middle
    settle_s: float = 0.5        # stand still this long before handing back to the motion player
    max_step: float = 0.04       # m, foot advance per step (forward/back)
    max_side: float = 0.03       # m, lateral foot travel per side step
    step_height: float = 0.02    # m
    swing_roll_deg: float = 2.0  # extra outward hip roll at mid swing (clearance)
    zmp_inset: float = 0.01      # m, ZMP this far from the sole centre towards the middle (less sway)
    preview_s: float = 1.2
    com_height: float = 0.0      # m above the soles; 0 = from the URDF at the ready pose
    qe: float = 1.0
    r: float = 1e-6

    @classmethod
    def from_config(cls, d: Optional[Dict[str, Any]]) -> "ZmpParams":
        d = d or {}
        return cls(**{k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Step:
    """One step: ``side`` swings from ``start`` to ``target`` while standing on ``stance``."""

    k: int
    side: str
    t0: float                    # single support starts
    start: XY
    target: XY
    stance: XY
    zmp: XY                      # ZMP during single support
    final: bool = False
    height: float = 0.0


def com_height(cfg: Config, library: Any) -> float:
    """Whole-robot CoM height above the soles at the ready pose (URDF masses)."""
    from robot.kinematics import Kinematics
    from robot.rl.obs import ready_pose
    from robot.sim.scene import parse_urdf
    u = parse_urdf(cfg.path(str(cfg.require("robot.sim.urdf"))))
    k = Kinematics(u)
    q = ready_pose(cfg, library)
    links, _ = k.frames(q)
    foot = u.links["R_foot"]
    R, p = links["R_foot"]
    sole = min((p + R @ (np.array(g.pos) - np.array([0, 0, g.size[2] / 2])))[2]
               for g in foot.geoms if getattr(g, "size", None) is not None and len(g.size) == 3)
    return float(k.subtree_com(u.root, q)[2] - sole)


# ---------------------------------------------------------------------------------- walker
class ZmpWalker(Walker):
    """LIPM/ZMP preview-control walking behind the FSM's Walker interface."""

    def __init__(self, cfg: Config, library: Any, player: Any, params: Optional[ZmpParams] = None) -> None:
        from robot.rl.obs import ready_pose
        self.cfg = cfg
        self.player = player
        self.p = params or ZmpParams.from_config(cfg.get("motion.zmp"))
        self.dt = 1.0 / float(cfg.get("control.loop.rate_hz", 50))
        self.geo = library.geo
        self.ready = ready_pose(cfg, library)
        self.zc = self.p.com_height or com_height(cfg, library)
        self.ctl = (PreviewController(self.zc, self.dt, self.p.preview_s, self.p.qe, self.p.r),
                    PreviewController(self.zc, self.dt, self.p.preview_s, self.p.qe, self.p.r))
        self.builder = GaitBuilder(self.geo, library.stance, 0.0)
        w = cfg.get("behavior.walking", {}) or {}
        self.turn_threshold = float(w.get("turn_threshold", 0.15))
        self.side_threshold = float(w.get("side_threshold", 0.01))
        self.cmd = np.zeros(3)
        self._active = False
        self._last: Dict[str, float] = dict(self.ready)
        self._pending: Optional[np.ndarray] = None
        self._phase = 0.0
        log.info("zmp walker: CoM height %.3f m, preview %.1f s, step %.2f s", self.zc,
                 self.p.preview_s, self.p.t_ss + self.p.t_ds)

    # ------------------------------------------------------------------ Walker interface
    @property
    def done(self) -> bool:
        return not self._active

    @property
    def mode(self) -> str:
        if not self._active:
            return "none"
        m = gait_mode(*self.cmd, self.turn_threshold, self.side_threshold)
        return "zmp:" + ("stand" if m == "none" else m)

    @property
    def phase(self) -> float:
        """Stride phase in [0, 1): the R foot swings around 0.25, the L foot around 0.75 (the RL clock's
        convention). Frozen while standing."""
        if not self._active:
            return self._phase
        T = self.p.t_ss + self.p.t_ds
        mid_r = self._t0(0 if self.first == "R" else 1) + 0.5 * self.p.t_ss
        return (0.25 + (self.t - mid_r) / (2 * T)) % 1.0

    def command(self, vx: float, vy: float, yaw: float) -> None:
        cmd = np.array([vx, vy, yaw], dtype=float)
        if abs(yaw) > 1e-6:
            log.info("zmp walker: turning is not supported (no hip yaw), yaw ignored")
        if not np.any(np.abs(cmd[:2]) > 1e-6):
            self.stop()
            return
        if self._active and self.final_k is not None:
            if self.cur is None or not self.cur.final:
                self.final_k = None              # final step not started yet: keep walking
            else:
                self._pending = cmd              # restart after the final step
                return
        self.cmd = cmd
        if not self._active:
            self._begin()
        self.walking = True

    def stop(self) -> None:
        self._pending = None
        if self._active and self.final_k is None:
            self.final_k = self.cur.k + 1 if self.cur is not None else self.k_next

    def abort(self) -> None:
        self._active = False
        self.walking = False
        self._pending = None
        self.player.pose = dict(self._last)

    # ------------------------------------------------------------------ state
    def _begin(self) -> None:
        g = self.geo
        self.t = 0.0
        self.feet: Dict[str, XY] = {"R": (0.0, -g.hip_y), "L": (0.0, g.hip_y)}
        self.cur: Optional[Step] = None
        self.k_next = 0
        self.final_k: Optional[int] = None
        self.first = "L" if self.cmd[1] > 0 else "R"
        self.anchor_t = 0.0
        self.anchor = self._mid(self.feet)
        self.end_t: Optional[float] = None
        for c, v in zip(self.ctl, self.anchor):
            c.reset(v)
        self._active = True
        self.walking = True
        log.info("zmp walk: %s", self.cmd[:2].round(3).tolist())

    def _mid(self, feet: Dict[str, XY]) -> XY:
        return (0.5 * (feet["R"][0] + feet["L"][0]) + self.geo.foot_center_x,
                0.5 * (feet["R"][1] + feet["L"][1]))

    def _t0(self, k: int) -> float:
        return self.p.t_start + k * (self.p.t_ss + self.p.t_ds)

    def _make_step(self, k: int, feet: Dict[str, XY]) -> Step:
        p, g = self.p, self.geo
        side = self.first if k % 2 == 0 else ("L" if self.first == "R" else "R")
        st = "L" if side == "R" else "R"
        sx, sy = feet[st]
        out = 1.0 if side == "L" else -1.0                      # swing side direction in y
        width = 2.0 * g.hip_y
        final = self.final_k is not None and k >= self.final_k
        if final:
            target = (sx, sy + out * width)
        else:
            T = p.t_ss + p.t_ds
            d = float(np.clip(self.cmd[0] * T, -p.max_step, p.max_step))
            lat = float(np.clip(self.cmd[1] * 2 * T, -p.max_side, p.max_side))
            ty = sy + out * width + (lat if lat * out > 0 else 0.0)  # the leading foot steps out
            target = (sx + d, ty)
        start = feet[side]
        moved = math.hypot(target[0] - start[0], target[1] - start[1]) > 0.003
        zmp = (sx + g.foot_center_x, sy + (p.zmp_inset if st == "R" else -p.zmp_inset))
        return Step(k, side, self._t0(k), start, target, (sx, sy), zmp, final,
                    p.step_height if moved else 0.0)

    def _plan(self, horizon: float) -> List[Step]:
        """Current step + the steps that start before ``horizon`` (with the current command)."""
        steps: List[Step] = []
        feet = dict(self.feet)
        if self.cur is not None:
            steps.append(self.cur)
            feet[self.cur.side] = self.cur.target
            k = self.cur.k + 1
        else:
            k = self.k_next
        if self.cur is not None and self.cur.final:
            return steps
        while self._t0(k) <= horizon:
            s = self._make_step(k, feet)
            steps.append(s)
            feet[s.side] = s.target
            k += 1
            if s.final:
                break
        return steps

    def _reference(self) -> np.ndarray:
        """ZMP reference (n x 2) for now .. now + preview."""
        p = self.p
        n = self.ctl[0].n
        ts = self.t + self.dt * np.arange(n)
        steps = self._plan(ts[-1])
        knots_t, knots = [self.anchor_t], [self.anchor]
        feet = dict(self.feet)
        for s in steps:
            knots_t += [s.t0, s.t0 + p.t_ss]
            knots += [s.zmp, s.zmp]
            feet[s.side] = s.target
            if s.final:
                knots_t.append(s.t0 + p.t_ss + p.t_end)
                knots.append(self._mid(feet))
                break
        if self.end_t is not None:                           # last weight shift back to the middle
            knots_t, knots = [self.anchor_t, self.end_t], [self.anchor, self.end_mid]
        kx = np.array([k[0] for k in knots])
        ky = np.array([k[1] for k in knots])
        kt = np.array(knots_t)
        return np.stack([np.interp(ts, kt, kx), np.interp(ts, kt, ky)], axis=1)

    # ------------------------------------------------------------------ tick
    def tick(self, dt: float, ctx: Any = None) -> Dict[str, float]:
        if not self._active:
            return self.player.tick(dt)
        p = self.p
        self.t += dt
        if self.cur is not None and self.t >= self.cur.t0 + p.t_ss:       # landed
            s = self.cur
            self.feet[s.side] = s.target
            self.anchor_t, self.anchor = s.t0 + p.t_ss, s.zmp
            self.cur = None
            if s.final:
                self.end_t = s.t0 + p.t_ss + p.t_end
                self.end_mid = self._mid(self.feet)
        if self.cur is None and self.end_t is None and self.t >= self._t0(self.k_next):
            self.cur = self._make_step(self.k_next, self.feet)
            self.k_next += 1
        ref = self._reference()
        com = (self.ctl[0].step(ref[:, 0]), self.ctl[1].step(ref[:, 1]))
        pose = self._pose(com)
        self._last = pose
        self._phase = self.phase
        if self.end_t is not None and self.t >= self.end_t + p.settle_s:
            self._finish(pose)
        return pose

    def _finish(self, pose: Dict[str, float]) -> None:
        self._active = False
        self.walking = False
        self.player.pose = dict(pose)
        self.player.goto(dict(self.ready), 0.5, name="ready")
        log.info("zmp walk: stopped")
        if self._pending is not None:
            cmd, self._pending = self._pending, None
            self.command(*cmd)

    def _pose(self, com: XY) -> Dict[str, float]:
        """CoM + feet -> torso position -> leg joints (rad); arms stay in the ready pose."""
        b, g, p = self.builder, self.geo, self.p
        feet = dict(self.feet)
        b.lift = {"R": 0.0, "L": 0.0}
        b.extra_roll = {"R": 0.0, "L": 0.0}
        s = self.cur
        if s is not None:
            u = min(1.0, max(0.0, (self.t - s.t0) / p.t_ss))
            e = u * u * (3 - 2 * u)                                   # smoothstep
            feet[s.side] = (s.start[0] + e * (s.target[0] - s.start[0]),
                            s.start[1] + e * (s.target[1] - s.start[1]))
            arc = math.sin(math.pi * u)
            b.lift[s.side] = s.height * arc
            b.extra_roll[s.side] = math.radians(p.swing_roll_deg) * arc if s.height > 0 else 0.0
        b.fx = {k: v[0] for k, v in feet.items()}
        b.fy = {k: v[1] for k, v in feet.items()}
        b.tx = torso_for_com(g, com[0], b.fx["R"], b.fx["L"])
        b.ty = torso_for_com(g, com[1], b.fy["R"], b.fy["L"])
        out = dict(self.ready)
        out.update({n: math.radians(v) for n, v in b.pose_deg().items()})
        return out
