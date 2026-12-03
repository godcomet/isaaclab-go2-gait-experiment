#!/usr/bin/env bash
# Train the Go2 flat velocity task with different feet_air_time reward weights.
# Only the weight changes (Hydra override); seed, iterations and physics stay fixed.
# Usage: scripts/train_airtime.sh [weight ...]   (default: 0.25 1.0 0.0)
source "$(dirname "$0")/common.sh"

SEED="${SEED:-42}"
WEIGHTS=("$@")
[ ${#WEIGHTS[@]} -eq 0 ] && WEIGHTS=(0.25 1.0 0.0)

for W in "${WEIGHTS[@]}"; do
  echo "== training feet_air_time weight=$W seed=$SEED"
  ./isaaclab.sh train --rl_library rsl_rl --task "$TASK" \
    --seed "$SEED" --run_name "airtime_w${W}_s${SEED}" \
    physics=isaacsim_physx --viz none \
    env.rewards.feet_air_time.weight="$W"
done
