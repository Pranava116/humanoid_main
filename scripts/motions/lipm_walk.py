#!/usr/bin/env python3
"""
3D-LIPM walking pattern generator  (IMU-only, position-controlled servos)
=========================================================================
Pipeline (see spec "v2 - IMU-Only Hardware Variant"):

    commands (vx, vy, yaw rate)
        -> WalkGenerator   3D-LIPM CoM + optimal foothold (closed form) + swing foot
        -> Stabilizer      IMU PD posture offsets (no ZMP feedback, no force sensors)
        -> leg_ik          analytic 5-DOF leg IK (hip roll, hip pitch, knee, ankle pitch, foot roll)
        -> TcpLink         JSON joint angles (degrees) -> humanoid/controller/receiver.py -> servos

Usage
-----
  # MuJoCo window: footprints, pelvis, legs (needs: pip install mujoco)
  python3 scripts/motions/lipm_walk.py mujoco --vx 0.08 --seconds 30

  # kinematic sim: no robot needed. Checks IK round trip, joint limits, writes PNG
  python3 scripts/motions/lipm_walk.py sim --vx 0.08 --seconds 8 --png /tmp/lipm.png

  # receiver in mock mode + walker, no hardware
  python3 humanoid/controller/receiver.py --mock &
  python3 scripts/motions/lipm_walk.py run --host 127.0.0.1 --vx 0.05 --seconds 6 --yes

  # real robot (run on the laptop, or on the Pi with --host 127.0.0.1 --imu)
  python3 scripts/motions/lipm_walk.py run --host <pi-ip> --vx 0.05 --seconds 6

Frames
------
  Support-foot frame: origin at support foot sole, x forward, y LEFT, z up.
  Lateral law runs in a mirrored coordinate (positive = toward swing foot).

Angle convention (degrees, logical, same as squat.py)
-----------------------------------------------------
  thigh + : swings FORWARD   knee + : bends   ankle + : toes UP
  roll    : + moves the foot toward +y (robot left), then SIGNS applied per joint.
  Per-joint direction is NOT verified for the walk. Fix with --signs file.json,
  e.g. {"L_hip_roll": -1, "R_foot_roll": -1}. Check in `sim` first, then with the
  robot held in the air.

Hardware limits
---------------
  Legs have NO hip yaw joint. --yaw rotates the planned footholds only; the feet
  cannot actually turn. Leave it 0 on the real robot.
"""

import argparse
import json
import math
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path

G = 9.81
ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass
class Params:
    # Geometry [m], all from Assembly001.urdf joint heights at zero pose:
    #   hip roll axis -0.027, hip pitch -0.117, knee -0.204, ankle pitch -0.292,
    #   foot roll -0.382, sole -0.412 (URDF y is up); hips at +-0.0655 laterally.
    L1: float = 0.087            # hip pitch -> knee
    L2: float = 0.088            # knee -> ankle pitch
    hip_half: float = 0.0655
    hip_off: float = 0.090       # hip roll axis above hip pitch axis
    foot_off: float = 0.090      # ankle pitch axis above foot roll axis
    sole_off: float = 0.030      # foot roll axis above sole
    leg_frac: float = 0.88       # stance pitch-axis-to-ankle distance as fraction of L1+L2
    com_above_hip: float = 0.08  # CoM height above hip roll axis (ESTIMATE: tune)

    # Gait
    Ts: float = 0.35             # single support [s]
    Tdbl: float = 0.10           # double support [s]
    a: float = 1.0               # foothold weight, position error
    b: float = 1.0               # foothold weight, velocity error
    z_lift: float = 0.02         # swing foot clearance [m]
    max_step_x: float = 0.06     # |foothold x| clamp [m]
    min_lateral: float = 0.08    # min feet lateral distance [m] (collision guard)
    max_lateral_extra: float = 0.05
    rate: float = 50.0           # control loop [Hz]; servo PWM is 50 Hz

    # IMU stabilizer (spec section 3.2, units: deg per deg, deg per deg/s)
    kp_p: float = 0.10
    kd_p: float = 0.010
    kp_r: float = 0.10
    kd_r: float = 0.010
    kshift_x: float = 0.0        # m per deg of delta-pitch (optional CoM shift)
    kshift_y: float = 0.0
    max_corr_deg: float = 8.0

    @property
    def hip_h(self):
        """Height of hip roll axis above the sole."""
        return self.sole_off + self.foot_off + self.leg_frac * (self.L1 + self.L2) + self.hip_off

    @property
    def zc(self):
        return self.hip_h + self.com_above_hip

    @property
    def foot_sep(self):
        return 2.0 * self.hip_half


# --------------------------------------------------------------------------
# 3D-LIPM walk generator (spec sections 2.1 - 2.4)
# --------------------------------------------------------------------------
def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class WalkGenerator:
    """cmd_fn(step_index) -> (vx, vy, yaw_rate) in m/s, m/s, rad/s."""

    def __init__(self, p: Params, cmd_fn):
        self.p, self.cmd_fn = p, cmd_fn
        self.Tc = math.sqrt(p.zc / G)
        self.C = math.cosh(p.Ts / self.Tc)
        self.S = math.sinh(p.Ts / self.Tc)
        self.DT = p.a * self.C ** 2 + p.b * (self.S / self.Tc) ** 2
        self.T = p.Ts + p.Tdbl

        # sigma = +1: right foot supports, swing foot toward +y (left)
        self.sigma = 1
        w = p.foot_sep
        vyd = self.S * w / (2 * self.Tc * (1 + self.C))
        # periodic lateral state: CoM midway between feet, moving toward support foot
        self.x, self.vx = 0.0, 0.0
        self.y, self.vy = self.sigma * w / 2, -self.sigma * vyd
        self.sw0 = (0.0, self.sigma * w)     # swing start, support frame
        self.step_idx = 0
        self.steps_done = 0
        self.t = 0.0
        self.world = [0.0, 0.0, 0.0]         # support foot x, y, yaw (log only)
        self.footholds = [(0.0, 0.0, 0.0)]
        self._begin_step()

    # -- closed-form foothold law (spec 2.2) --
    def _law(self, xd, vd, vf1):
        p, C, S, Tc = self.p, self.C, self.S, self.Tc
        return (p.a * C * (xd - Tc * S * vd) + p.b * (S / Tc) * (vd - C * vf1)) / self.DT

    def _end_state(self):
        """CoM state at end of this step (single support + double support)."""
        C, S, Tc, p = self.C, self.S, self.Tc, self.p
        xf = C * self.x + Tc * S * self.vx
        vxf = S / Tc * self.x + C * self.vx
        yf = C * self.y + Tc * S * self.vy
        vyf = S / Tc * self.y + C * self.vy
        return xf, vxf, yf, vyf

    def _begin_step(self):
        p, C, S, Tc, T = self.p, self.C, self.S, self.Tc, self.T
        vx, vy_cmd, yaw_rate = self.cmd_fn(self.step_idx)
        ramp = min(1.0, (self.step_idx + 1) / 3.0)       # soft start
        vx, vy_cmd = vx * ramp, vy_cmd * ramp

        xf, vxf, yf, vyf = self._end_state()
        pex, pey = xf + vxf * p.Tdbl, yf + vyf * p.Tdbl   # CoM at end of double support

        th = yaw_rate * T
        c, s = math.cos(th), math.sin(th)
        vxn, vyn = c * vxf + s * vyf, -s * vxf + c * vyf  # velocity in rotated frame (2.4)
        sig_n = -self.sigma

        s_len = vx * T
        ell = _clamp(p.foot_sep + sig_n * vy_cmd * T,
                     p.min_lateral, p.foot_sep + p.max_lateral_extra)
        xd = s_len / 2
        vd = (1 + C) * s_len / (2 * Tc * S)
        yd = ell / 2
        vyd = S * ell / (2 * Tc * (1 + C))

        xi2 = self._law(xd, vd, vxn)
        yi2 = sig_n * self._law(yd, vyd, sig_n * vyn)     # mirrored lateral

        ex = pex - (c * xi2 - s * yi2)
        ey = pey - (s * xi2 + c * yi2)
        ex = _clamp(ex, -p.max_step_x, p.max_step_x)
        sy = self.sigma * ey                              # + = toward swing side
        sy = _clamp(sy, p.min_lateral, p.foot_sep + p.max_lateral_extra)
        ey = self.sigma * sy

        self.E, self.th = (ex, ey), th

    # -- sample the current step --
    def _com(self, t):
        Ts, Tc, p = self.p.Ts, self.Tc, self.p
        if t <= Ts:
            ch, sh = math.cosh(t / Tc), math.sinh(t / Tc)
            return (self.x * ch + Tc * self.vx * sh, self.y * ch + Tc * self.vy * sh)
        xf, vxf, yf, vyf = self._end_state()
        return (xf + vxf * (t - Ts), yf + vyf * (t - Ts))

    def sample(self):
        tau = _clamp(self.t / self.T, 0.0, 1.0)
        b = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        sx = self.sw0[0] + (self.E[0] - self.sw0[0]) * b
        sy = self.sw0[1] + (self.E[1] - self.sw0[1]) * b
        sz = self.p.z_lift * math.sin(math.pi * tau) ** 2
        cx, cy = self._com(self.t)
        return dict(sup="R" if self.sigma > 0 else "L", com=(cx, cy), sw=(sx, sy, sz),
                    step=self.step_idx, t=self.t)

    def _swap(self):
        xf, vxf, yf, vyf = self._end_state()
        pex, pey = xf + vxf * self.p.Tdbl, yf + vyf * self.p.Tdbl
        ex, ey = self.E
        c, s = math.cos(self.th), math.sin(self.th)
        dx, dy = pex - ex, pey - ey
        self.x, self.y = c * dx + s * dy, -s * dx + c * dy
        self.vx, self.vy = c * vxf + s * vyf, -s * vxf + c * vyf
        self.sw0 = (-(c * ex + s * ey), -(-s * ex + c * ey))
        wx, wy, wyaw = self.world
        cw, sw_ = math.cos(wyaw), math.sin(wyaw)
        self.world = [wx + cw * ex - sw_ * ey, wy + sw_ * ex + cw * ey, wyaw + self.th]
        self.footholds.append(tuple(self.world))
        self.sigma = -self.sigma
        self.step_idx += 1
        self.steps_done += 1
        self._begin_step()

    def step(self, dt):
        """Advance dt seconds. Returns (sample, swapped)."""
        self.t += dt
        swapped = False
        if self.t >= self.T:
            self.t -= self.T
            self._swap()
            swapped = True
        return self.sample(), swapped


# --------------------------------------------------------------------------
# IMU stabilizer (spec section 3.2)
# --------------------------------------------------------------------------
class Stabilizer:
    """delta = Kp*(ref - imu) - Kd*omega. Angles deg, rates deg/s."""

    def __init__(self, p: Params, sign_pitch=1.0, sign_roll=1.0):
        self.p, self.sp, self.sr = p, sign_pitch, sign_roll
        self.ref = (0.0, 0.0)

    def update(self, pitch, roll, wp, wr):
        p = self.p
        dp = p.kp_p * (self.ref[0] - pitch) - p.kd_p * wp
        dr = p.kp_r * (self.ref[1] - roll) - p.kd_r * wr
        dp = _clamp(dp, -p.max_corr_deg, p.max_corr_deg) * self.sp
        dr = _clamp(dr, -p.max_corr_deg, p.max_corr_deg) * self.sr
        return dp, dr, p.kshift_x * dp, p.kshift_y * dr


# --------------------------------------------------------------------------
# Leg IK
# --------------------------------------------------------------------------
def leg_ik(H, F, p):
    """H = hip roll-axis point, F = sole target (same frame: x fwd, y left, z up).
    Foot stays flat. Roll axes sit above (hip) / below (ankle) the pitch axes, so the
    ankle point depends on the roll angle: solved by fixed-point iteration.
    Returns (roll, thigh, knee, ankle, foot_roll) radians and saturation flag."""
    L1, L2, e1, e2, e3 = p.L1, p.L2, p.hip_off, p.foot_off, p.sole_off
    phi = 0.0
    for _ in range(12):
        A = (F[0], F[1] - e2 * math.sin(phi), F[2] + e2 * math.cos(phi) + e3)
        dx, dy, dz = A[0] - H[0], A[1] - H[1], A[2] - H[2]
        phi = math.atan2(dy, -dz)
    lp = math.hypot(dy, dz) - e1
    r = math.hypot(dx, lp)
    rmax, rmin = 0.999 * (L1 + L2), abs(L1 - L2) + 0.02
    sat = r > rmax or r < rmin
    r = _clamp(r, rmin, rmax)
    ck = _clamp((L1 * L1 + L2 * L2 - r * r) / (2 * L1 * L2), -1.0, 1.0)
    knee = math.pi - math.acos(ck)
    beta = math.acos(_clamp((L1 * L1 + r * r - L2 * L2) / (2 * L1 * r), -1.0, 1.0))
    thigh = math.atan2(dx, lp) + beta
    return phi, thigh, knee, knee - thigh, -phi, sat


def leg_fk(H, phi, thigh, knee, p):
    """Sole position for given angles (flat foot). Used by sim self-check."""
    sp, cp = math.sin(phi), math.cos(phi)
    px = p.L1 * math.sin(thigh) + p.L2 * math.sin(thigh - knee)
    pz = p.L1 * math.cos(thigh) + p.L2 * math.cos(thigh - knee)   # downward
    tot = p.hip_off + pz + p.foot_off
    return (H[0] + px, H[1] + tot * sp, H[2] - tot * cp - p.sole_off)


JOINTS = ("hip_roll", "hip_pitch", "knee", "ankle_pitch", "foot_roll")


def pose_to_joints(p: Params, smp, corr=(0.0, 0.0, 0.0, 0.0), signs=None):
    """Sample + IMU correction -> ({joint_name: logical deg}, saturated, sole FK error)."""
    dp, dr, dxc, dyc = corr
    px, py = smp["com"][0] + dxc, smp["com"][1] + dyc
    feet = {smp["sup"]: (0.0, 0.0, 0.0)}
    feet["L" if smp["sup"] == "R" else "R"] = smp["sw"]
    out, sat_any, err = {}, False, 0.0
    for side, hy in (("L", p.hip_half), ("R", -p.hip_half)):
        F = feet[side]
        H = (px, py + hy, p.hip_h)
        phi, th, kn, an, fr, sat = leg_ik(H, F, p)
        sat_any |= sat
        if not sat:
            e = leg_fk(H, phi, th, kn, p)
            err = max(err, max(abs(e[i] - F[i]) for i in range(3)))
        ang = dict(zip(JOINTS, (math.degrees(phi), math.degrees(th), math.degrees(kn),
                                math.degrees(an), math.degrees(fr))))
        if side == smp["sup"]:                       # IMU offsets go to support foot
            ang["ankle_pitch"] += dp
            ang["foot_roll"] += dr
        for j, v in ang.items():
            name = f"{side}_{j}"
            out[name] = v * (signs or {}).get(name, 1.0)
    return out, sat_any, err


# --------------------------------------------------------------------------
# Config helpers
# --------------------------------------------------------------------------
def load_limits():
    try:
        import yaml
        cfg = yaml.safe_load(open(ROOT / "config" / "servos.yaml"))
        return {k: (v["min_angle"], v["max_angle"]) for k, v in cfg.items()
                if isinstance(v, dict) and "min_angle" in v}
    except Exception as e:
        print(f"[warn] servo limits not loaded: {e}")
        return {}


def load_signs(path):
    if not path:
        return {}
    return {k: (1.0 if float(v) >= 0 else -1.0) for k, v in json.load(open(path)).items()}


def make_cmd(args):
    return lambda i: (args.vx, args.vy, args.yaw)


def make_params(args):
    p = Params()
    for k in ("Ts", "Tdbl", "z_lift", "rate", "leg_frac"):
        v = getattr(args, k.lower(), None)
        if v is not None:
            setattr(p, k, v)
    p.kp_p, p.kd_p = args.kp, args.kd
    p.kp_r, p.kd_r = args.kp, args.kd
    return p


# --------------------------------------------------------------------------
# Sim (kinematic, no hardware)
# --------------------------------------------------------------------------
def cmd_sim(args):
    p = make_params(args)
    gen = WalkGenerator(p, make_cmd(args))
    signs, limits = load_signs(args.signs), load_limits()
    dt = 1.0 / p.rate
    n = int(args.seconds * p.rate)
    ts, com, sw, sup, joints = [], [], [], [], []
    sat_n, max_err, viol = 0, 0.0, {}
    prev, max_vel = None, 0.0
    for i in range(n):
        smp, _ = gen.step(dt)
        j, sat, err = pose_to_joints(p, smp, signs=signs)
        sat_n += sat
        max_err = max(max_err, err)
        for k, v in j.items():
            lo, hi = limits.get(k, (-1e9, 1e9))
            if not lo <= v <= hi:
                viol[k] = max(viol.get(k, 0.0), max(lo - v, v - hi))
        if prev:
            max_vel = max(max_vel, max(abs(j[k] - prev[k]) for k in j) / dt)
        prev = j
        ts.append(i * dt); com.append(smp["com"]); sw.append(smp["sw"])
        sup.append(smp["sup"]); joints.append(j)

    print(f"Tc={gen.Tc:.3f}s  zc={p.zc:.3f}m  hip_h={p.hip_h:.3f}m  step T={gen.T:.2f}s")
    print(f"steps={gen.steps_done}  footholds(world x,y,yaw)={[tuple(round(v, 3) for v in f) for f in gen.footholds[:6]]}")
    print(f"IK round-trip max error: {max_err:.2e} m   IK saturated ticks: {sat_n}")
    print(f"max joint speed: {max_vel:.0f} deg/s")
    print("limit violations (deg beyond servos.yaml):",
          {k: round(v, 1) for k, v in viol.items()} or "none")
    lo = {k: round(min(j[k] for j in joints), 1) for k in joints[0]}
    hi = {k: round(max(j[k] for j in joints), 1) for k in joints[0]}
    print("joint range min:", lo)
    print("joint range max:", hi)

    if args.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        ax[0, 0].set_title("top view (support frame sequence, world)")
        fx = [f[0] for f in gen.footholds]; fy = [f[1] for f in gen.footholds]
        ax[0, 0].plot(fx, fy, "ks"); ax[0, 0].set_aspect("equal"); ax[0, 0].set_xlabel("x"); ax[0, 0].set_ylabel("y")
        ax[0, 1].set_title("CoM rel. support foot"); ax[0, 1].plot(ts, [c[0] for c in com], label="x")
        ax[0, 1].plot(ts, [c[1] for c in com], label="y"); ax[0, 1].legend()
        ax[1, 0].set_title("swing foot rel. support");
        for k, lab in enumerate("xyz"):
            ax[1, 0].plot(ts, [s[k] for s in sw], label=lab)
        ax[1, 0].legend()
        ax[1, 1].set_title("joint angles (deg)")
        for k in joints[0]:
            ax[1, 1].plot(ts, [j[k] for j in joints], label=k)
        ax[1, 1].legend(fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(args.png, dpi=110)
        print("wrote", args.png)
    return 0 if not viol and not sat_n and max_err < 1e-6 else 1


# --------------------------------------------------------------------------
# MuJoCo viewer (kinematic playback: joint angles from IK, no dynamics)
# --------------------------------------------------------------------------
NFP = 24   # footprint markers kept in the scene


# URDF (y up, z forward, x left) -> model frame (x fwd, y left, z up), origin on the
# pitch-axis plane at hip roll axis height.
_URDF_ZP, _URDF_YR = 0.0275, -0.027
GROUPS = ("roll", "thigh", "shank", "ankle", "foot")


def _group_of(c, flip=False):
    """Mesh group from its centre (urdf frame) at zero pose, or None = pelvis."""
    x, y = c[0], c[1]
    if abs(x) > 0.13 or abs(x) < 0.04 or y >= -0.02:
        return None
    side = "L" if (x > 0) != flip else "R"
    for lo, name in ((-0.075, "roll"), (-0.19, "thigh"), (-0.30, "shank"), (-0.375, "ankle")):
        if y > lo:
            return f"{side}_{name}"
    return f"{side}_foot"


def export_meshes(p: Params, outdir: Path, flip=False):
    """Convert the URDF .dae visuals into one STL per rigid group, in body-local frames."""
    import numpy as np
    import trimesh
    import xml.etree.ElementTree as ET

    def tf(xyz, rpy):
        r, pp, y = rpy
        cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(pp), math.sin(pp),
                                  math.cos(y), math.sin(y))
        M = np.eye(4)
        M[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]]
        M[:3, 3] = xyz
        return M

    def origin(e):
        o = e.find("origin")
        if o is None:
            return np.eye(4)
        return tf([float(v) for v in o.get("xyz").split()], [float(v) for v in o.get("rpy").split()])

    root = ET.parse(ROOT / "Assembly001.urdf").getroot()
    parent = {j.find("child").get("link"): (j.find("parent").get("link"), origin(j))
              for j in root.findall("joint")}

    def world(link):
        M = np.eye(4)
        while link in parent:
            link, T = parent[link][0], parent[link][1]
            M = T @ M
        return M

    z_b = {"roll": 0.0, "thigh": -p.hip_off, "shank": -p.hip_off - p.L1,
           "ankle": -p.hip_off - p.L1 - p.L2, "foot": -p.hip_off - p.L1 - p.L2 - p.foot_off}
    groups = {}
    for l in root.findall("link"):
        v = l.find("visual")
        if v is None:
            continue
        fn = v.find("geometry/mesh").get("filename").split("/")[-1]
        m = trimesh.load(ROOT / "meshes" / fn, force="mesh")
        m.apply_transform(world(l.get("name")) @ origin(v))
        c = m.bounds.mean(axis=0)
        g = _group_of(c, flip) or "pelvis"
        V = m.vertices[:, [2, 0, 1]] - np.array([_URDF_ZP, 0.0, _URDF_YR])
        if flip:                                   # URDF -z is the robot front
            V = V * np.array([-1.0, -1.0, 1.0]) - np.array([0.0, 0.0, 0.0])
        if g != "pelvis":
            side, part = g.split("_")
            V = V - np.array([0.0, p.hip_half if side == "L" else -p.hip_half, z_b[part]])
        groups.setdefault(g, []).append(trimesh.Trimesh(V, m.faces, process=False))
    outdir.mkdir(parents=True, exist_ok=True)
    files = {}
    for g, ms in groups.items():
        path = outdir / f"{g}.stl"
        trimesh.util.concatenate(ms).export(path)
        files[g] = str(path)
    return files


def build_mjcf(p: Params, meshes=None):
    hh, L1, L2 = p.hip_half, p.L1, p.L2
    e1, e2, e3 = p.hip_off, p.foot_off, p.sole_off
    tiny = '<inertial pos="0 0 0" mass="0.001" diaginertia="1e-6 1e-6 1e-6"/>'
    rgba = {"L": "0.55 0.65 0.9 1", "R": "0.9 0.6 0.55 1"}

    def vis(group, stick, side=None):
        if meshes is not None:
            if group not in meshes:
                return ""
            col = rgba[side] if side else "0.75 0.75 0.78 1"
            return f'<geom type="mesh" mesh="{group}" rgba="{col}" contype="0" conaffinity="0"/>'
        return stick

    def leg(side, y):
        col = rgba[side]
        cap = lambda z0, z1: f'<geom type="capsule" fromto="0 0 {z0} 0 0 {z1}" size="0.012" rgba="{col}"/>'
        return f"""
      <body name="{side}_hip" pos="0 {y} 0">
        <joint name="{side}_hip_roll" axis="1 0 0" range="-90 90"/>
        {tiny}
        {vis(side + "_roll", cap(0, -e1), side)}
        <body name="{side}_thigh" pos="0 0 {-e1}">
          <joint name="{side}_hip_pitch" axis="0 -1 0" range="-120 120"/>
          {tiny}
          {vis(side + "_thigh", cap(0, -L1), side)}
          <body name="{side}_shank" pos="0 0 {-L1}">
            <joint name="{side}_knee" axis="0 1 0" range="-10 150"/>
            {tiny}
            {vis(side + "_shank", cap(0, -L2), side)}
            <body name="{side}_ankle" pos="0 0 {-L2}">
              <joint name="{side}_ankle_pitch" axis="0 -1 0" range="-90 90"/>
              {tiny}
              {vis(side + "_ankle", cap(0, -e2), side)}
              <body name="{side}_foot" pos="0 0 {-e2}">
                <joint name="{side}_foot_roll" axis="1 0 0" range="-90 90"/>
                {tiny}
                {vis(side + "_foot", f'<geom type="box" pos="0.01 0 {-e3}" size="0.05 0.03 0.003" rgba="{col}"/>', side)}
                <site name="{side}_sole_site" pos="0 0 {-e3}" size="0.004"/>
              </body>
            </body>
          </body>
        </body>
      </body>"""

    assets = ""
    if meshes is not None:
        assets = "<asset>" + "".join(f'<mesh name="{g}" file="{fp}"/>' for g, fp in meshes.items()) + "</asset>"
    fps = "".join(
        f'<body name="fp{i}" mocap="true" pos="0 0 -1"><geom type="box" size="0.06 0.035 0.001" '
        f'rgba="0.1 0.1 0.1 0.5" contype="0" conaffinity="0"/></body>' for i in range(NFP))
    pelvis_vis = vis("pelvis", f"""<geom type="box" size="0.02 {hh} 0.02" rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0 0 {p.com_above_hip}" size="0.03 {hh} 0.04" rgba="0.6 0.6 0.6 0.6" contype="0" conaffinity="0"/>""")
    return f"""<mujoco model="lipm_biped">
  <visual><global offwidth="1280" offheight="720"/></visual>
  {assets}
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="3 3 0.1" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>
    {fps}
    <body name="pelvis" pos="0 0 {p.hip_h}">
      <freejoint name="root"/>
      {tiny}
      {pelvis_vis}
      <site name="com" pos="0 0 {p.com_above_hip}" size="0.012" rgba="1 1 0 1"/>
      {leg("L", hh)}
      {leg("R", -hh)}
    </body>
  </worldbody>
</mujoco>"""


def cmd_mujoco(args):
    import mujoco
    p = make_params(args)
    gen = WalkGenerator(p, make_cmd(args))
    meshes = None
    if not args.stick:
        try:
            meshes = export_meshes(p, ROOT / "meshes" / ("_mj_flip" if args.flip else "_mj"), args.flip)
            print(f"meshes: {len(meshes)} groups")
        except Exception as e:
            print(f"[warn] meshes not used ({e}); falling back to stick model. pip install trimesh pycollada")
    m = mujoco.MjModel.from_xml_string(build_mjcf(p, meshes))
    d = mujoco.MjData(m)
    adr = {n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
           for n in (f"{s}_{j}" for s in "LR" for j in JOINTS)}
    sid = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_sole_site") for s in "LR"}
    mocap = [m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"fp{i}")] for i in range(NFP)]
    fp_i = [0]

    def drop_footprint(x, y, yaw):
        d.mocap_pos[mocap[fp_i[0] % NFP]] = (x, y, 0.001)
        d.mocap_quat[mocap[fp_i[0] % NFP]] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        fp_i[0] += 1

    drop_footprint(0.0, 0.0, 0.0)                    # initial right foot
    drop_footprint(0.0, p.foot_sep, 0.0)             # initial left foot

    def apply(smp):
        j, _, _ = pose_to_joints(p, smp)             # raw geometry, no hardware signs
        for k, v in j.items():
            d.qpos[adr[k]] = math.radians(v)
        wx, wy, wyaw = gen.world
        c, s = math.cos(wyaw), math.sin(wyaw)
        cx, cy = smp["com"]
        d.qpos[0:3] = (wx + c * cx - s * cy, wy + s * cx + c * cy, p.hip_h)
        d.qpos[3:7] = (math.cos(wyaw / 2), 0, 0, math.sin(wyaw / 2))
        mujoco.mj_forward(m, d)

    dt = 1.0 / p.rate
    smp = gen.sample(); apply(smp)

    if args.headless:
        sole_err, swing_z, n = 0.0, 0.0, int(args.seconds * p.rate)
        for _ in range(n):
            smp, swapped = gen.step(dt)
            if swapped:
                drop_footprint(*gen.world)
            apply(smp)
            sup = smp["sup"]; sw = "L" if sup == "R" else "R"
            sole_err = max(sole_err, abs(d.site_xpos[sid[sup]][2]))
            swing_z = max(swing_z, d.site_xpos[sid[sw]][2])
        print(f"mujoco ok: steps={gen.steps_done} pelvis={tuple(round(v, 3) for v in d.qpos[0:3])}")
        print(f"support sole height max |z|={sole_err:.2e} m (want ~0)  swing sole peak={swing_z:.3f} m (z_lift={p.z_lift})")
        return 0 if sole_err < 1e-6 else 1

    import mujoco.viewer
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 0.9, -15, 140
        t_end = time.perf_counter() + args.seconds
        nxt = time.perf_counter()
        while v.is_running() and time.perf_counter() < t_end:
            smp, swapped = gen.step(dt)
            if swapped:
                drop_footprint(*gen.world)
            apply(smp)
            v.cam.lookat[:] = d.qpos[0:3]
            v.sync()
            nxt += dt / args.speed
            slack = nxt - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
    return 0


# --------------------------------------------------------------------------
# Hardware: TCP link + optional IMU
# --------------------------------------------------------------------------
class TcpLink:
    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port), timeout=2.0)
        self.buf = b""

    def call(self, msg):
        self.sock.sendall((json.dumps(msg) + "\n").encode())
        while b"\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("receiver closed connection")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def joints(self, ang):
        return self.call({"cmd": "joints", "joints": {k: round(v, 2) for k, v in ang.items()}})


class Imu:
    """MPU9250 + Madgwick from scripts/sensors/mpu9250.py (Pi only). Degrees, deg/s."""

    def __init__(self, axis_pitch="pitch", swap=False):
        sys.path.insert(0, str(ROOT / "scripts" / "sensors"))
        import mpu9250 as m
        self.m = m
        m.setup_mpu9250()
        m.calibrate_gyro()
        self.t = time.perf_counter()

    def read(self):
        m = self.m
        ax, ay, az, gx, gy, gz = m.read_accel_gyro()
        now = time.perf_counter()
        dt = now - self.t
        self.t = now
        if dt <= 0 or dt > 0.5:
            dt = 0.02
        m.madgwick_update_imu(gx, gy, gz, ax, ay, az, dt)
        roll, pitch, _ = m.get_euler_angles()
        return pitch, roll, gy, gx       # pitch, roll, pitch rate, roll rate


def _ramp(link, a, b, secs, rate):
    n = max(1, int(secs * rate))
    for i in range(1, n + 1):
        u = i / n
        u = u * u * (3 - 2 * u)
        link.joints({k: a[k] + (b[k] - a[k]) * u for k in b})
        time.sleep(1.0 / rate)


def cmd_run(args):
    p = make_params(args)
    stop = [False]
    gen = WalkGenerator(p, lambda i: make_cmd(args)(i) if not stop[0] else (0.0, 0.0, 0.0))
    signs = load_signs(args.signs)
    stab = Stabilizer(p, args.imu_sign_pitch, args.imu_sign_roll)
    dt = 1.0 / p.rate

    first, sat, _ = pose_to_joints(p, gen.sample(), signs=signs)
    if sat:
        print("first pose unreachable (IK saturated). Check leg_frac."); return 1
    print("start pose (deg):", {k: round(v, 1) for k, v in first.items()})
    print(f"Tc={gen.Tc:.3f}s zc={p.zc:.3f}m. Robot will crouch to this pose, then walk {args.seconds}s.")
    if not args.yes and input("Robot supported / clear? Enter to go, Ctrl+C to abort: ") is None:
        return 1

    link = TcpLink(args.host, args.port)
    print("ping:", link.call({"cmd": "ping"}))
    imu = Imu() if args.imu else None
    zero = {k: 0.0 for k in first}
    last = dict(first)
    try:
        _ramp(link, zero, first, 2.0, p.rate)
        if imu:                                   # reference = standing attitude
            acc, n0 = [0.0, 0.0], 40
            for _ in range(n0):
                r = imu.read(); acc[0] += r[0] / n0; acc[1] += r[1] / n0
                time.sleep(dt)
            stab.ref = (acc[0], acc[1])
            print("IMU reference pitch/roll:", [round(v, 2) for v in acc])

        t_end = time.perf_counter() + args.seconds
        nxt = time.perf_counter()
        late, extra_swaps = 0, 0
        while True:
            now = time.perf_counter()
            if not stop[0] and now >= t_end:
                stop[0] = True
            smp, swapped = gen.step(dt)
            if stop[0] and swapped:
                extra_swaps += 1
                if extra_swaps >= 2:
                    break
            corr = (0.0,) * 4
            if imu:
                corr = stab.update(*imu.read())
            ang, sat, _ = pose_to_joints(p, smp, corr, signs)
            if sat:
                print("IK saturated, aborting"); break
            for k in ang:
                if abs(ang[k] - last[k]) > 400 * dt:
                    print(f"joint step too fast on {k}, aborting"); raise KeyboardInterrupt
            link.joints(ang)
            last = ang
            nxt += dt
            slack = nxt - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                late += 1
                nxt = time.perf_counter()
        print(f"done. steps={gen.steps_done} late_ticks={late}")
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        try:
            _ramp(link, last, first, 1.0, p.rate)
            _ramp(link, first, zero, 2.0, p.rate)
            link.call({"cmd": "stand"})
        except Exception as e:
            print("shutdown ramp failed:", e)
    return 0


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("sim", "run", "mujoco"):
        s = sub.add_parser(name)
        s.add_argument("--vx", type=float, default=0.0, help="forward m/s (0.05-0.1 for this robot)")
        s.add_argument("--vy", type=float, default=0.0, help="lateral m/s")
        s.add_argument("--yaw", type=float, default=0.0, help="rad/s, planning only: no hip yaw joint")
        s.add_argument("--seconds", type=float, default=8.0)
        s.add_argument("--ts", type=float, default=None)
        s.add_argument("--tdbl", type=float, default=None)
        s.add_argument("--z_lift", type=float, default=None)
        s.add_argument("--rate", type=float, default=None)
        s.add_argument("--leg_frac", type=float, default=None)
        s.add_argument("--kp", type=float, default=0.10)
        s.add_argument("--kd", type=float, default=0.010)
        s.add_argument("--signs", default=None, help='JSON {"L_knee": -1, ...}')
    sub.choices["sim"].add_argument("--png", default=None)
    mj = sub.choices["mujoco"]
    mj.add_argument("--flip", action="store_true", help="CAD front is URDF -z (rotate meshes 180 deg)")
    mj.add_argument("--stick", action="store_true", help="skip CAD meshes, draw stick model")
    mj.add_argument("--headless", action="store_true", help="no window, print checks only")
    mj.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    r = sub.choices["run"]
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=5000)
    r.add_argument("--imu", action="store_true", help="enable IMU stabilizer (Pi only)")
    r.add_argument("--imu-sign-pitch", type=float, default=1.0)
    r.add_argument("--imu-sign-roll", type=float, default=1.0)
    r.add_argument("--yes", action="store_true", help="skip confirmation prompt")
    args = ap.parse_args()
    sys.exit({"sim": cmd_sim, "run": cmd_run, "mujoco": cmd_mujoco}[args.mode](args))


if __name__ == "__main__":
    main()
