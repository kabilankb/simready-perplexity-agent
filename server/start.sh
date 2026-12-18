#!/usr/bin/env bash
# Start the SimReady agent server (127.0.0.1:5571). Run it in a terminal and leave it running:
# it launches the training jobs as its own children.
#
# Isaac Lab 3 is looked for in ~/IsaacLab (a uv checkout with .venv). Override with
#   SIMREADY_LAB_DIR=/path/to/IsaacLab   SIMREADY_LAB_PYTHON=/path/to/python
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SIMREADY_AGENT_DIR="$(cd "$HERE/.." && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES
exec python3 "$HERE/simready_server.py"
