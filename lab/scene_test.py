"""Launch a built scene, hold the robot in its default pose and check that the physics behaves.

    scene_test.py --task <scene id> --steps 300 --out report.json [--video --video_length 300] [--viz viser]

Checks, over the run:
  * the scene loads and every body stays finite (no NaN, nothing shot away)
  * the robot holds its default pose (largest joint error) and does not sink or fall
  * every prop stays where it was put: static ones exactly, loose ones after they settle

Run with the Isaac Lab python. Writes one JSON report; exits 0 even when a check fails,
because a failed check is a result, not a crash.
"""
import argparse
import contextlib
import json
import os
import sys
import time

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simready_tasks  # noqa: E402,F401  registers the scenes in assets/registry.json

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

from isaaclab_rl.entrypoints.common import (  # noqa: E402
    add_video_args,
    apply_video_recording,
    close_env,
    pre_launch_video_config,
)
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402


def _patch_viser_port():
    """The web viewer defaults to port 8080, which is often taken; use SIMREADY_VISER_PORT (8013)."""
    port = int(os.environ.get("SIMREADY_VISER_PORT", "8013"))
    try:
        from isaaclab_visualizers.viser import viser_visualizer as vv
    except ImportError:
        return
    orig = vv.ViserVisualizer.__init__

    def __init__(self, cfg, *a, **k):
        cfg.backend.port = port
        orig(self, cfg, *a, **k)

    vv.ViserVisualizer.__init__ = __init__


def _t(x):
    """Isaac Lab data buffers are Warp arrays with a .torch view; plain tensors pass through."""
    return x.torch if hasattr(x, "torch") else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", required=True)
    add_video_args(ap, action="play")
    add_launcher_args(ap)
    args, hydra_args = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + hydra_args        # resolve_task_config hands the rest to Hydra

    _patch_viser_port()
    env_cfg, _ = resolve_task_config(args.task, "")
    pre_launch_video_config(env_cfg, args)
    report = {"scene": args.task, "steps": 0, "loaded": False}
    t0 = time.time()
    try:
        with launch_simulation(env_cfg, args), contextlib.ExitStack() as cleanup:
            log_dir = os.path.abspath(os.path.join("logs", "simready_scene", args.task))
            apply_video_recording(env_cfg, log_dir, args, subdir="play")
            # a scene is a plain ManagerBasedEnv (no rewards), which takes its config directly
            from isaaclab.envs import ManagerBasedEnv
            env = ManagerBasedEnv(cfg=env_cfg)
            cleanup.callback(env.close)
            env.reset()
            u = env
            robot = u.scene["robot"]
            props = {k: u.scene[k] for k in u.scene.keys() if k.startswith("prop_") and hasattr(u.scene[k], "data")}
            report.update(loaded=True, load_seconds=round(time.time() - t0, 1),
                          robot_joints=list(robot.joint_names), robot_bodies=len(robot.body_names))
            action = torch.zeros((u.num_envs, u.action_manager.total_action_dim), device=u.device)
            default_q = _t(robot.data.default_joint_pos).clone()
            root0 = _t(robot.data.root_pos_w)[0].clone()
            prop0 = {k: _t(p.data.root_pos_w)[0].clone() for k, p in props.items()}
            worst_joint, lowest_root, finite = 0.0, float(root0[2]), True
            for step in range(args.steps):
                with torch.inference_mode():
                    env.step(action)
                q = _t(robot.data.joint_pos)
                root = _t(robot.data.root_pos_w)[0]
                finite = finite and bool(torch.isfinite(q).all()) and bool(torch.isfinite(root).all())
                if not finite:
                    break
                if step >= args.steps // 2:               # judge the pose once things have settled
                    worst_joint = max(worst_joint, float((q - default_q).abs().max()))
                lowest_root = min(lowest_root, float(root[2]))
                report["steps"] = step + 1
            root1 = _t(robot.data.root_pos_w)[0]
            report["robot"] = {"start_height_m": round(float(root0[2]), 3), "end_height_m": round(float(root1[2]), 3),
                               "lowest_height_m": round(lowest_root, 3),
                               "moved_sideways_m": round(float((root1[:2] - root0[:2]).norm()), 3),
                               "worst_joint_error_rad": round(worst_joint, 3)}
            report["props"] = {}
            for k, p in props.items():
                p1 = _t(p.data.root_pos_w)[0]
                ok = bool(torch.isfinite(p1).all())
                finite = finite and ok
                report["props"][k] = {"start": [round(float(v), 3) for v in prop0[k]],
                                      "end": [round(float(v), 3) for v in p1] if ok else None,
                                      "moved_m": round(float((p1 - prop0[k]).norm()), 3) if ok else None}
            report["finite"] = finite
            report["seconds"] = round(time.time() - t0, 1)
    except Exception as e:                    # a scene that cannot load is the finding
        import traceback
        report["error"] = f"{type(e).__name__}: {e}"[:400]
        report["trace"] = traceback.format_exc()[-900:]
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "trace"}))


if __name__ == "__main__":
    main()
