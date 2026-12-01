#!/usr/bin/env python3
"""Watch / measure the LIPM + ZMP preview-control walker in sim (same scores as robot.rl.play).

  .venv/bin/mjpython tools/zmp_walk.py --viewer --cmd 0.05,0 --seconds 20
  .venv/bin/python tools/zmp_walk.py --eval                 # forward/back/side, speed + jitter + falls
  .venv/bin/python tools/zmp_walk.py --eval --randomize --seed 1   # random mass, friction, servo model

The walker runs through Safety and the MG996R servo model exactly as on the robot (no IMU used).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVAL = [(0.01, 0.0), (0.02, 0.0), (0.03, 0.0), (-0.02, 0.0), (0.0, 0.02), (0.0, -0.02)]


def run(env, walker, cmd, seconds: float, realtime: bool = False, seed: int = 0) -> Dict[str, float]:
    """Stand 1 s, walk ``seconds``, stop. Returns measured velocity, fall, jitter (like rl.play.run)."""
    from robot.rl.play import smoothness

    env.reset(seed=seed)
    walker.player.pose = dict(env.ready)
    names = env.io.names
    legs = [n for n in names if not any(k in n for k in ("shoulder", "arm", "elbow"))]
    dt, t, wall = env.dt, 0.0, time.monotonic()
    fell, xs, xe, te, traj = False, None, None, 0.0, []
    z0 = float(env.d.qpos[2])
    max_tilt = math.radians(50.0)
    total = 1.0 + seconds + 4.0
    while t < total:
        if xs is None and t >= 1.0:
            walker.command(cmd[0], cmd[1], 0.0)
            xs = env.torso_pose()
        if t >= 1.0 + seconds and walker.walking:
            walker.stop()
            xe, te = env.torso_pose(), t
        targets = walker.tick(dt) if not walker.done else walker.player.tick(dt)
        safe = env.safety.filter(targets, dt)
        env.b.set_joint_targets(safe)
        env.b.step(dt)
        t += dt
        if 1.0 <= t <= 1.0 + seconds:
            traj.append([safe[n] for n in legs])
        if env.b.get_imu().tilt() > max_tilt or env.d.qpos[2] < 0.6 * z0:
            fell = True
            break
        if realtime:
            wall += dt
            time.sleep(max(0.0, wall - time.monotonic()))
    if fell or xe is None:
        xe, te = env.torso_pose(), t
    dur = max(0.5, te - 1.0)
    c, s = math.cos(xs[2]), math.sin(xs[2])
    dx, dy = xe[0] - xs[0], xe[1] - xs[1]
    return {"vx": (c * dx + s * dy) / dur, "vy": (-s * dx + c * dy) / dur, "fell": fell, "t": t,
            **smoothness(traj, dt)}


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cmd", default="0.05,0", help="vx,vy (m/s)")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--viewer", action="store_true", help="MuJoCo viewer (macOS: run with mjpython)")
    p.add_argument("--eval", action="store_true", help="score a fixed set of commands (no viewer)")
    p.add_argument("--randomize", action="store_true", help="random mass / friction / servo model (no pushes)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config-dir")
    args = p.parse_args(argv)

    from robot.config import load_config
    from robot.motion.library import MotionLibrary
    from robot.motion.player import MotionPlayer
    from robot.motion.zmp import ZmpWalker
    from robot.rl.env import WalkEnv

    cfg = load_config(args.config_dir)
    lib = MotionLibrary(cfg)
    env = WalkEnv(cfg, seed=args.seed, randomize=args.randomize, viewer=args.viewer and not args.eval)
    env.push_range, env.push_vel = [1e9, 1e9], 0.0
    player = MotionPlayer(cfg.joints, lib.interp, float(cfg.get("motion.blend_s", 0.8)))
    walker = ZmpWalker(cfg, lib, player)
    print(f"CoM height {walker.zc:.3f} m, step {walker.p.t_ss + walker.p.t_ds:.2f} s, "
          f"max speed {walker.p.max_step / (walker.p.t_ss + walker.p.t_ds):.3f} m/s")
    if args.eval:
        print(f"{'command (vx, vy)':>18} | {'measured':>16} | rev/s | deg/s | fell")
        falls, revs, errs = 0, [], []
        for cmd in EVAL:
            r = run(env, walker, cmd, 10.0, seed=args.seed)
            falls += r["fell"]
            revs.append(r["reversals"])
            errs.append(math.hypot(r["vx"] - cmd[0], r["vy"] - cmd[1]))
            print(f"{str(cmd):>18} | {r['vx']:+.3f} {r['vy']:+.3f}    | {r['reversals']:5.1f} | {r['speed']:5.0f} | "
                  f"{'FELL at %.1fs' % r['t'] if r['fell'] else 'no'}")
        print(f"falls: {falls}/{len(EVAL)}   mean speed error {sum(errs) / len(errs):.3f} m/s   "
              f"leg jitter: {sum(revs) / len(revs):.1f} reversals/s per joint (< 3 = smooth)")
    else:
        cmd = [float(v) for v in args.cmd.split(",")]
        r = run(env, walker, cmd, args.seconds, realtime=args.viewer, seed=args.seed)
        print(f"command {cmd} -> vx {r['vx']:+.3f} vy {r['vy']:+.3f} m/s  yaw {math.degrees(env.torso_pose()[2]):+.0f} deg  "
              f"jitter {r['reversals']:.1f} rev/s  {'FELL' if r['fell'] else 'stayed up'}")
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
