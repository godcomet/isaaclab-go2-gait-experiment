#!/usr/bin/env bash
# Measure the gait of each run's final checkpoint under three command conditions:
# random (training distribution), 1.0 m/s straight, 0.5 m/s straight.
# Usage: scripts/eval_all.sh [label=run_dir ...]   (default: DEFAULT_RUNS in common.sh)
# Results are appended to results/gait.jsonl, one JSON object per line.
source "$(dirname "$0")/common.sh"

RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=("${DEFAULT_RUNS[@]}")
OUT="$EXP_DIR/results/gait.jsonl"
CKPT="${CKPT:-model_299.pt}"
mkdir -p "$EXP_DIR/results/logs"

for PAIR in "${RUNS[@]}"; do
  LABEL="${PAIR%%=*}"; RUN="${PAIR#*=}"
  for C in random 1.0 0.5; do
    if [ "$C" = random ]; then COND=(EVAL_NOCMD=1); else COND=(EVAL_VX="$C"); fi
    echo "== eval $LABEL cmd=$C"
    env "${COND[@]}" EVAL_TAG="$LABEL|cmd=$C" EVAL_OUT="$OUT" \
      ./isaaclab.sh -p "$EXP_DIR/eval_gait.py" --task "$TASK" \
      --checkpoint "$LOG_ROOT/$RUN/$CKPT" --num_envs 256 \
      physics=isaacsim_physx --viz none \
      > "$EXP_DIR/results/logs/eval_${LABEL}_${C}.log" 2>&1
  done
done

"$ISAACLAB_DIR/_isaac_sim/python.sh" "$EXP_DIR/scripts/summarize.py" "$OUT"
