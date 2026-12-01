"""ZMP base gait + RL corrections (robot/rl/residual.py, config rl_residual.yaml)."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from robot.rl.obs import PolicyIO, ready_pose, rl_section
from tests.test_rl import ZeroPolicy


def test_rl_residual_section_inherits_rl(cfg):
    rl, res = rl_section(cfg), rl_section(cfg, "rl_residual")
    assert res["residual"] and not rl.get("residual")
    assert res["obs"] == rl["obs"]                                    # inherited
    assert res["policy_file"] != rl["policy_file"]                    # RL v4's walk.onnx is untouched
    assert res["rewards"]["residual"] < 0 and res["rewards"]["track_lin_vel"] == rl["rewards"]["track_lin_vel"]


def test_policy_io_residual_obs_targets_and_mirror(cfg):
    io = PolicyIO(cfg, ready_pose(cfg), "rl_residual")
    assert io.obs_dim == PolicyIO(cfg, ready_pose(cfg)).obs_dim + 16
    rng = np.random.default_rng(0)
    base = io.ready + rng.normal(0, 0.1, 16)
    obs = io.observe([0, 0, -1], [0, 0, 0], io.ready, [0.05, 0, 0], base=base)
    c = io.history * io.frame_dim
    assert np.allclose(obs[c:c + 16], base - io.ready, atol=1e-6)
    assert np.allclose(io.mirror_obs(io.mirror_obs(obs)), obs, atol=1e-6)
    io.alpha, io.max_step = 1.0, float("inf")
    assert np.allclose(io.targets(np.zeros(16), base=base), base)     # zero action = follow the base gait


def test_residual_env_follows_base_gait(cfg):
    pytest.importorskip("mujoco")
    from robot.rl.env import WalkEnv
    env = WalkEnv(cfg, seed=0, randomize=False, section="rl_residual")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,)
    env.set_command(0.05, 0.0, 0.0)
    phases = []
    for _ in range(150):
        obs, _, term, _, _ = env.step(np.zeros(env.act_dim))
        assert not term
        phases.append(env.io.phase)
    assert env.base.walking and np.ptp(phases) > 0.5                 # base gait running, clock from the ZMP phase
    env.close()


def test_residual_walker_in_fsm(cfg):
    pytest.importorskip("mujoco")
    from robot.behavior.commands import Command
    from robot.behavior.fsm import BehaviorFSM
    from robot.behavior.runtime import RobotRuntime
    from robot.hal.sim import SimBackend
    from robot.motion.library import MotionLibrary
    from robot.rl.residual import ResidualWalker

    lib = MotionLibrary(cfg)
    fsm = BehaviorFSM(cfg, lib)
    policy = ZeroPolicy(PolicyIO(cfg, ready_pose(cfg, lib), "rl_residual").obs_dim)
    fsm.walker = ResidualWalker(cfg, lib, fsm.player, policy=policy)
    b = SimBackend(cfg, seed=0)
    rt = RobotRuntime(cfg, b, realtime=False, fsm=fsm)
    rt.run_for(4.0)
    assert fsm.state == "IDLE"
    rt.send(Command("walk", {"vx": 0.04}))
    rt.run_for(3.0)
    assert fsm.state == "WALKING" and policy.calls > 0 and fsm.walker.mode.startswith("zmp_rl:")
    rt.send(Command("stop"))
    rt.run_for(4.0)
    assert fsm.state == "IDLE" and fsm.walker.done
    b.close()


def test_fsm_builds_residual_walker_from_config(cfg, monkeypatch):
    from robot.behavior.fsm import BehaviorFSM
    from robot.motion.library import MotionLibrary
    import robot.rl.policy as pol
    sections = copy.deepcopy(cfg.sections)
    sections["behavior"]["walking"]["controller"] = "zmp_rl"
    c = dataclasses.replace(cfg, sections=sections)
    dim = PolicyIO(c, ready_pose(c), "rl_residual").obs_dim
    monkeypatch.setattr(pol, "OnnxPolicy", lambda path: ZeroPolicy(dim))   # no trained file needed
    from robot.rl.residual import ResidualWalker
    assert isinstance(BehaviorFSM(c, MotionLibrary(c)).walker, ResidualWalker)
