#!/usr/bin/env bash
# Record a 5 s side-view clip of each policy walking straight at 1.0 m/s, then build a
# side-by-side comparison (normal and 0.5x speed) in media/.
# Usage: scripts/record_videos.sh [label=run_dir ...]   (default: DEFAULT_RUNS in common.sh)
# Needs MoviePy in Isaac Sim's Python: ./isaaclab.sh -p -m pip install "moviepy>=1.0.3,<2.0.0.dev0"
source "$(dirname "$0")/common.sh"

RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=("${DEFAULT_RUNS[@]}")
CKPT="${CKPT:-model_299.pt}"
MEDIA="$EXP_DIR/media"
mkdir -p "$MEDIA"

INPUTS=()
for PAIR in "${RUNS[@]}"; do
  LABEL="${PAIR%%=*}"; RUN="${PAIR#*=}"
  echo "== recording $LABEL"
  # --video needs a renderer, so do not pass --viz none (a headless one is created).
  ./isaaclab.sh play --rl_library rsl_rl --task "$TASK" \
    --checkpoint "$LOG_ROOT/$RUN/$CKPT" --num_envs 4 --video --video_length 250 \
    physics=isaacsim_physx \
    env.commands.base_velocity.heading_command=false \
    env.commands.base_velocity.rel_standing_envs=0.0 \
    'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
    'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
    'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]' \
    'env.events.reset_base.params.pose_range.yaw=[0.0,0.0]' \
    env.viewer.origin_type=asset_root env.viewer.asset_name=robot \
    'env.viewer.eye=[0.0,2.0,0.5]' 'env.viewer.lookat=[0.0,0.0,0.1]' \
    > "$MEDIA/record_${LABEL}.log" 2>&1
  cp "$LOG_ROOT/$RUN/videos/play/clip_${CKPT%.pt}_0000.mp4" "$MEDIA/go2_${LABEL}.mp4"
  INPUTS+=("$LABEL")
done

FF=$(./_isaac_sim/python.sh -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())" | tail -1)
FONT=$(fc-match -f '%{file}' 'DejaVu Sans:bold')
ARGS=(); FILTER=""; STACK=""
for i in "${!INPUTS[@]}"; do
  L="${INPUTS[$i]}"
  ARGS+=(-i "$MEDIA/go2_${L}.mp4")
  FILTER+="[$i:v]scale=640:360,drawtext=fontfile=$FONT:text='feet_air_time ${L}':x=12:y=12:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8[v$i];"
  STACK+="[v$i]"
done
FILTER+="${STACK}hstack=inputs=${#INPUTS[@]}"
"$FF" -v error -y "${ARGS[@]}" -filter_complex "$FILTER" -c:v libx264 -pix_fmt yuv420p -crf 20 \
  "$MEDIA/go2_feet_air_time_compare.mp4"
"$FF" -v error -y -i "$MEDIA/go2_feet_air_time_compare.mp4" -vf "setpts=2.0*PTS" \
  -c:v libx264 -pix_fmt yuv420p -crf 20 "$MEDIA/go2_feet_air_time_compare_slow.mp4"
echo "done: $MEDIA"
