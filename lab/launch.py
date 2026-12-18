"""Run the Isaac Lab 3 `isaaclab` CLI with the SimReady environments registered.

    launch.py train --rl_library rsl_rl --task=<env id> --num_envs=4096 --max_iterations=600

Run with the Isaac Lab python. Arguments pass straight through to `isaaclab`.
"""
import os
import sys

VISER_PORT = int(os.environ.get("SIMREADY_VISER_PORT", "8013"))


def _patch_viser_port():
    from isaaclab_visualizers.viser import viser_visualizer as vv

    orig_init = vv.ViserVisualizer.__init__

    def __init__(self, cfg, *args, **kwargs):
        cfg.backend.port = VISER_PORT
        orig_init(self, cfg, *args, **kwargs)

    vv.ViserVisualizer.__init__ = __init__


if __name__ == "__main__":
    try:
        _patch_viser_port()
    except ImportError:      # viser not installed: training still works, only the web viewer is missing
        pass
    import simready_tasks  # noqa: F401  registers one task per environment in assets/registry.json
    from isaaclab.cli import cli

    sys.argv[0] = "isaaclab"
    sys.exit(cli())
