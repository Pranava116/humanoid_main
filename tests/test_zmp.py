"""LIPM + ZMP preview control walker (robot/motion/zmp.py) and tools/zmp_walk.py."""

from __future__ import annotations

import copy
import dataclasses
import math
import subprocess
import sys

import numpy as np
import pytest

from robot.motion.zmp import PreviewController, ZmpWalker


def test_preview_controller_tracks_and_anticipates():
    c = PreviewController(0.34, 0.02, 1.2)
    ref = np.r_[np.zeros(50), 0.05 * np.ones(100), np.zeros(150 + c.n)]
    com, zmp = [], []
    for k in range(300):
        com.append(c.step(ref[k:k + c.n]))
        zmp.append(c.zmp)
    com, zmp = np.array(com), np.array(zmp)
    assert com[45] > 0.005                                  # CoM starts moving BEFORE the ZMP step (preview)
    assert np.abs(zmp[70:145] - 0.05).max() < 0.006         # ZMP follows the reference in "single support"
    assert abs(com[-1]) < 1e-3                              # and comes back to rest


@pytest.fixture
def walker(cfg):
    from robot.motion.library import MotionLibrary
    from robot.motion.player import MotionPlayer
    lib = MotionLibrary(cfg)
    return ZmpWalker(cfg, lib, MotionPlayer(cfg.joints, lib.interp, 0.8))


def test_walker_starts_at_ready_walks_smoothly_and_stops(walker):
    assert 0.25 < walker.zc < 0.45
    walker.command(0.03, 0.0, 0.0)
    assert walker.walking and walker.mode == "zmp:forward"
    first = walker.tick(0.02)
    assert max(abs(first[n] - walker.ready[n]) for n in first) < math.radians(1.0)   # no jump at the start
    prev, worst = first, 0.0
    for k in range(700):
        if k == 300:
            walker.stop()
        q = walker.tick(0.02)
        worst = max(worst, max(abs(q[n] - prev[n]) for n in q))
        prev = q
        if walker.done:
            break
    assert walker.done and not walker.walking
    assert walker.feet["L"][0] > 0.1 and abs(walker.feet["L"][0] - walker.feet["R"][0]) < 1e-6   # feet together
    assert worst < math.radians(12.0)                       # bounded per-tick change (Safety caps 240 deg/s)


def test_walker_ignores_yaw_and_restarts_after_stop(walker):
    walker.command(0.0, 0.0, 0.5)                           # turn only: nothing to do
    assert walker.done
    walker.command(0.02, 0.0, 0.0)
    for _ in range(100):
        walker.tick(0.02)
    walker.stop()
    walker.command(0.02, 0.0, 0.0)                          # before the final step starts: keep walking
    assert walker.final_k is None and not walker.done


def test_fsm_uses_zmp_walker_when_configured(cfg):
    from robot.behavior.fsm import BehaviorFSM
    from robot.motion.library import MotionLibrary
    sections = copy.deepcopy(cfg.sections)
    sections["behavior"]["walking"]["controller"] = "zmp"
    c = dataclasses.replace(cfg, sections=sections)
    assert isinstance(BehaviorFSM(c, MotionLibrary(c)).walker, ZmpWalker)


def test_zmp_walk_tool_help():
    r = subprocess.run([sys.executable, "tools/zmp_walk.py", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--eval" in r.stdout


def test_zmp_walk_in_sim_stays_up(cfg):
    pytest.importorskip("mujoco")
    sys.path.insert(0, "tools")
    from zmp_walk import run
    from robot.motion.library import MotionLibrary
    from robot.motion.player import MotionPlayer
    from robot.rl.env import WalkEnv
    lib = MotionLibrary(cfg)
    env = WalkEnv(cfg, seed=0, randomize=False)
    w = ZmpWalker(cfg, lib, MotionPlayer(cfg.joints, lib.interp, 0.8))
    r = run(env, w, (0.03, 0.0), 6.0)
    env.close()
    assert not r["fell"] and r["vx"] > 0.0 and r["reversals"] < 3.0
