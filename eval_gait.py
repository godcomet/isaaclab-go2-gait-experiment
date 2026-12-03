"""Measure the gait of a trained RSL-RL Unitree Go2 policy in Isaac Lab 3.0.

Reuses Isaac Lab's own rsl_rl play backend (argument parsing, checkpoint loading,
environment creation) and only replaces the playback loop with a measurement loop.
The environment uses the play configuration (no observation noise, no random pushes).

Run from the IsaacLab directory (checkpoint log paths are resolved relative to it):

  cd ~/isaac/IsaacLab
  export LD_PRELOAD="$LD_PRELOAD:/lib/aarch64-linux-gnu/libgomp.so.1"
  EVAL_TAG=baseline EVAL_VX=1.0 EVAL_OUT=../go2_experiments/results/gait.jsonl \
    ./isaaclab.sh -p ../go2_experiments/eval_gait.py --task Isaac-Velocity-Flat-UnitreeGo2 \
    --checkpoint logs/rsl_rl/unitree_go2_flat/<run>/model_299.pt --num_envs 256 \
    physics=isaacsim_physx --viz none

Environment variables:
  EVAL_TAG     label written to the result line (default "run")
  EVAL_VX      fixed forward velocity command in m/s, no lateral/yaw command (default 1.0)
  EVAL_NOCMD   if set, keep the task's random velocity commands instead of EVAL_VX
  EVAL_WARMUP  steps run before measuring (default 100)
  EVAL_STEPS   steps measured (default 1000 = 20 s at step_dt 0.02 s)
  EVAL_OUT     append the result as one JSON line to this file

Metrics (feet = the four ".*_foot" bodies of the contact sensor):
  mean_air_time_s        mean of last_air_time at each touchdown (first contact)
  mean_contact_time_s    mean of last_contact_time at each lift-off (first air)
  step_freq_hz_per_foot  touchdowns per foot per second
  mean_vx_mps            mean forward base velocity (body frame) of envs not resetting that step
  mean_abs_torque_nm     mean |applied joint torque| over joints and alive envs
  falls / timeouts       episode ends by termination other than time-out / by time-out
  fall_len_steps_median  median episode length (steps) of episodes that ended in a fall
  falls_within_25_steps  falls within 25 steps of a reset (checks for reset artifacts)
"""

import contextlib
import json
import os
import sys

import torch

from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config


def t(x):
    """Isaac Lab 3.0 sensor/asset data are ProxyArrays; return the torch view."""
    return x.torch if hasattr(x, "torch") else x


def main():
    args_cli = _parse_args(sys.argv[1:])
    tag = os.environ.get("EVAL_TAG", "run")
    vx = float(os.environ.get("EVAL_VX", "1.0"))
    warmup = int(os.environ.get("EVAL_WARMUP", "100"))
    steps = int(os.environ.get("EVAL_STEPS", "1000"))
    out_path = os.environ.get("EVAL_OUT")
    fixed_cmd = not os.environ.get("EVAL_NOCMD")

    installed_version = check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)

    # Fixed command for a fair comparison: walk straight forward at vx, no turning.
    if fixed_cmd:
        cmd = env_cfg.commands.base_velocity
        cmd.heading_command = False
        cmd.rel_standing_envs = 0.0
        cmd.debug_vis = False
        cmd.ranges.lin_vel_x = (vx, vx)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (0.0, 0.0)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        uenv = env.unwrapped
        dt = uenv.step_dt
        sensor = uenv.scene.sensors["contact_forces"]
        foot_ids, foot_names = sensor.find_bodies(".*_foot")
        robot = uenv.scene["robot"]
        n = uenv.num_envs

        s = dict(air_sum=0.0, touchdowns=0, contact_sum=0.0, liftoffs=0, vx_sum=0.0, vx_n=0,
                 torque_sum=0.0, torque_n=0, falls=0, timeouts=0)
        term_log = {}
        fall_lens = []

        obs = env.get_observations()
        with torch.inference_mode():
            for i in range(warmup + steps):
                ep_len = uenv.episode_length_buf.clone()
                obs, _, dones, extras = env.step(policy(obs))
                policy.reset(dones)
                if i < warmup:
                    continue

                # gait: air time at touchdown, contact time at lift-off
                td = t(sensor.compute_first_contact(dt))[:, foot_ids].bool()
                lo = t(sensor.compute_first_air(dt))[:, foot_ids].bool()
                air = t(sensor.data.last_air_time)[:, foot_ids]
                con = t(sensor.data.last_contact_time)[:, foot_ids]
                s["air_sum"] += air[td].sum().item()
                s["touchdowns"] += int(td.sum().item())
                s["contact_sum"] += con[lo].sum().item()
                s["liftoffs"] += int(lo.sum().item())

                # tracking and effort, only for envs that did not reset this step
                alive = ~dones.bool()
                s["vx_sum"] += t(robot.data.root_lin_vel_b)[alive, 0].sum().item()
                s["vx_n"] += int(alive.sum().item())
                s["torque_sum"] += t(robot.data.applied_torque).abs().mean(dim=1)[alive].sum().item()
                s["torque_n"] += int(alive.sum().item())

                # episode ends: falls vs time-outs
                for k, v in extras.get("log", {}).items():
                    if "Termination" in k:
                        term_log.setdefault(k, []).append(float(v))
                to = extras.get("time_outs", torch.zeros_like(dones)).bool()
                fall_mask = dones.bool() & ~to
                s["falls"] += int(fall_mask.sum().item())
                fall_lens.extend((ep_len[fall_mask] + 1).tolist())
                s["timeouts"] += int((dones.bool() & to).sum().item())

        sim_time = steps * dt * n  # total env-seconds measured
        res = {
            "tag": tag,
            "checkpoint": resume_path,
            "cmd_vx": vx if fixed_cmd else "random",
            "num_envs": n,
            "measured_s_per_env": round(steps * dt, 2),
            "feet": foot_names,
            "mean_air_time_s": round(s["air_sum"] / max(s["touchdowns"], 1), 4),
            "mean_contact_time_s": round(s["contact_sum"] / max(s["liftoffs"], 1), 4),
            "step_freq_hz_per_foot": round(s["touchdowns"] / (sim_time * len(foot_ids)), 3),
            "mean_vx_mps": round(s["vx_sum"] / max(s["vx_n"], 1), 4),
            "mean_abs_torque_nm": round(s["torque_sum"] / max(s["torque_n"], 1), 3),
            "falls_per_env_min": round(s["falls"] / (sim_time / 60), 4),
            "falls": s["falls"],
            "timeouts": s["timeouts"],
            "fall_len_steps_median": (sorted(fall_lens)[len(fall_lens) // 2] if fall_lens else None),
            "falls_within_25_steps": sum(1 for x in fall_lens if x <= 25),
            "termination_log_mean": {k: round(sum(v) / len(v), 4) for k, v in term_log.items()},
        }
        print("EVAL_RESULT " + json.dumps(res, ensure_ascii=False), flush=True)
        if out_path:
            with open(out_path, "a") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
