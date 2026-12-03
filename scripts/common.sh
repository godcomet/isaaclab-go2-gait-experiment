# Shared settings for the go2_experiments scripts. Sourced, not executed.
set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/isaac/IsaacLab}"
TASK="Isaac-Velocity-Flat-UnitreeGo2"
LOG_ROOT="logs/rsl_rl/unitree_go2_flat"   # relative to ISAACLAB_DIR

# aarch64 (DGX Spark): preload OpenMP so Isaac Sim finds it
export LD_PRELOAD="${LD_PRELOAD:-}:/lib/aarch64-linux-gnu/libgomp.so.1"

# Runs compared in the feet_air_time experiment: label=run directory under LOG_ROOT.
# Override by passing label=dir arguments to the eval/video scripts.
DEFAULT_RUNS=(
  "w0.0=2026-12-04_00-31-33_airtime_w0.0"
  "w0.25=2026-12-03_23-27-04"
  "w1.0=2026-12-04_00-22-49_airtime_w1.0"
)

cd "$ISAACLAB_DIR"
