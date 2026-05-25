#!/bin/bash
set -e

# OmniWeaving (HunyuanVideo-1.5 backbone) unified front-end
REMOTE_HOST="nishkal@10.171.18.104"
SSH_KEY="$HOME/.ssh/server_id"
SSH="ssh -o ConnectTimeout=15 -i $SSH_KEY $REMOTE_HOST"
SCP_CMD="scp -o ConnectTimeout=15 -i $SSH_KEY"
RSYNC_SSH="ssh -o ConnectTimeout=15 -i $SSH_KEY"
REMOTE_DIR="/var/tmp/nishkal/aryan/OmniWeaving"
REMOTE_OUTPUTS="$REMOTE_DIR/outputs"
REMOTE_INPUTS="$REMOTE_DIR/inputs"
LOCAL_OUTPUTS="$HOME/startup/Server/hunyuan_outputs"

mkdir -p "$LOCAL_OUTPUTS"

sync_outputs() {
  echo "[sync] pulling new videos..."
  rsync -a --info=name1 -e "$RSYNC_SSH" \
    "$REMOTE_HOST:$REMOTE_OUTPUTS/" "$LOCAL_OUTPUTS/" 2>/dev/null || \
    echo "[sync] server unreachable, skipping"
}

TASK="t2v"
PROMPT=""
ASPECT="16:9"
SECONDS_ARG=5
NEG="overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, bad eyes, bad limbs, distortion"
SEED=0
THINK=false
WAIT=true
CHAIN=1
IMAGES=()

usage() {
  cat <<EOF
usage: $0 [options] "prompt"

tasks:
  -T t2v            text-to-video (default)
  -T i2v            first-frame-to-video; pass --image FILE
  -T interpolation  bridge two key frames; pass --image FIRST --image LAST
  -T reference2v    subject reference video; pass --image FILE (1-4 times)

options:
  -t, --seconds N        clip length in seconds (default 5, max ~5)
  -a, --aspect W:H       aspect ratio (default 16:9)
  -n, --negative TEXT    negative prompt (sane default included)
  -s, --seed N           seed (default 0)
  --think                MLLM reasoning enhancement (t2v/i2v/interpolation only)
  --image PATH           reference image (i2v, interpolation, reference2v); repeatable
  --chain N              chain N clips with i2v continuation (each ~5s, only for t2v)
  --no-wait              fire-and-forget; rerun script later to sync
  --status               show running jobs with last log lines
  --logs [JOB_ID]        live-tail a running job
  --sync                 just pull finished videos and exit
  -h, --help             this help

Examples:
  $0 "cat walking in a garden"
  $0 -t 5 -a 9:16 "vertical shot of city neon"
  $0 -T i2v --image first.png "the boat sails into a storm"
  $0 -T interpolation --image start.png --image end.png "smooth transition"
  $0 --chain 4 "rocket launching from cape canaveral, slow zoom out"  # ~20s

Jobs run in detached tmux on the server — closing your laptop or
losing wifi will NOT kill them. The next run auto-syncs anything new.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -T|--task) TASK="$2"; shift 2;;
    -t|--seconds) SECONDS_ARG="$2"; shift 2;;
    -a|--aspect) ASPECT="$2"; shift 2;;
    -n|--negative) NEG="$2"; shift 2;;
    -s|--seed) SEED="$2"; shift 2;;
    --think) THINK=true; shift;;
    --image) IMAGES+=("$2"); shift 2;;
    --chain) CHAIN="$2"; shift 2;;
    --no-wait) WAIT=false; shift;;
    --status)
      sync_outputs
      JOBS=$($SSH "tmux ls 2>/dev/null | grep ^hyv_ | cut -d: -f1")
      if [ -z "$JOBS" ]; then echo "[status] no running jobs"
      else for j in $JOBS; do
        echo "=== $j ==="
        $SSH "tail -3 /tmp/${j}.log 2>/dev/null | tr '\r' '\n' | tail -3"
        echo
      done; fi
      exit 0;;
    --logs)
      JOB="${2:-}"
      [ -z "$JOB" ] && JOB=$($SSH "tmux ls 2>/dev/null | grep ^hyv_ | head -1 | cut -d: -f1")
      [ -z "$JOB" ] && { echo "no running job"; exit 1; }
      trap 'echo; echo "[detached] job keeps running"; exit 0' INT
      $SSH "tail -f /tmp/${JOB}.log" | tr '\r' '\n'
      exit 0;;
    --sync) sync_outputs; exit 0;;
    -h|--help) usage; exit 0;;
    *) PROMPT="$PROMPT $1"; shift;;
  esac
done
PROMPT="${PROMPT# }"

sync_outputs

if [ -z "$PROMPT" ]; then
  echo "[sync-only] outputs in $LOCAL_OUTPUTS/"
  exit 0
fi

FRAMES=$(python3 -c "
s=$SECONDS_ARG
# OmniWeaving native max: ~121 frames @ 16fps
f = round(s * 16)
# Must be 4n+1
f = ((f - 1) // 4) * 4 + 1
print(max(5, min(121, f)))
")
ACTUAL_SEC=$(python3 -c "print(round($FRAMES/16, 2))")

# Upload reference images to server if any
REMOTE_IMG_ARGS=""
if [ ${#IMAGES[@]} -gt 0 ]; then
  $SSH "mkdir -p $REMOTE_INPUTS"
  REMOTE_PATHS=()
  for img in "${IMAGES[@]}"; do
    if [ ! -f "$img" ]; then echo "image not found: $img"; exit 1; fi
    base=$(basename "$img")
    stamped="${REMOTE_INPUTS}/$(date +%s%N)_$base"
    $SCP_CMD "$img" "$REMOTE_HOST:$stamped"
    REMOTE_PATHS+=("$stamped")
  done
  case "$TASK" in
    i2v) REMOTE_IMG_ARGS="--image_path ${REMOTE_PATHS[0]}";;
    *) REMOTE_IMG_ARGS="--ref_image_paths ${REMOTE_PATHS[*]}";;
  esac
fi

THINK_FLAG=""
[ "$THINK" = "true" ] && THINK_FLAG="--think"

run_one() {
  local prompt="$1" task="$2" extra_args="$3" out_name="$4"
  local job_id="hyv_$(date +%Y%m%d_%H%M%S)_$$"
  local rscript="/tmp/${job_id}.sh"
  $SSH "cat > $rscript" <<EOF
#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate omni
cd $REMOTE_DIR
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
torchrun --nproc_per_node=1 generate.py \\
  --task $task \\
  --prompt $(printf '%q' "$prompt") \\
  --negative_prompt $(printf '%q' "$NEG") \\
  --aspect_ratio $ASPECT \\
  --seed $SEED \\
  --video_length $FRAMES \\
  --sparse_attn false --use_sageattn false \\
  --enable_cache false --cache_type deepcache \\
  --offloading true --group_offloading false --overlap_group_offloading false \\
  --output_path ./outputs/$out_name \\
  --model_path ./ckpts \\
  $THINK_FLAG $extra_args 2>&1 | tee /tmp/${job_id}.log
echo OMNI_DONE >> /tmp/${job_id}.log
EOF
  $SSH "chmod +x $rscript && tmux new-session -d -s $job_id 'bash $rscript'"
  echo "[job]    $job_id"
  echo "[prompt] $prompt"
  echo "[size]   $ASPECT, $FRAMES frames (~${ACTUAL_SEC}s @ 16fps)"
  echo "[task]   $task"

  if [ "$WAIT" != "true" ]; then
    echo "[bg]     rerun '$0' later to sync the result"
    return 0
  fi

  trap 'echo; echo "[wait] detached — job still running. Rerun later."; exit 0' INT
  while true; do
    if $SSH "grep -q OMNI_DONE /tmp/${job_id}.log" 2>/dev/null; then break; fi
    sleep 30
  done

  if $SSH "grep -qE 'OutOfMemory|Traceback' /tmp/${job_id}.log" 2>/dev/null; then
    echo "[fail] job errored. tail:"
    $SSH "tail -20 /tmp/${job_id}.log | tr '\r' '\n'"
    return 1
  fi
  return 0
}

if [ "$CHAIN" -gt 1 ] && [ "$TASK" = "t2v" ]; then
  echo "[chain] generating $CHAIN segments (~$(python3 -c "print($CHAIN * $ACTUAL_SEC)")s total)"
  stamp=$(date +%Y%m%d_%H%M%S)
  for i in $(seq 1 $CHAIN); do
    out="chain_${stamp}_seg${i}.mp4"
    if [ $i -eq 1 ]; then
      run_one "$PROMPT" t2v "" "$out"
    else
      # Extract last frame of previous segment
      prev_out="chain_${stamp}_seg$((i-1)).mp4"
      last_frame="$REMOTE_INPUTS/${stamp}_last_${i}.png"
      $SSH "mkdir -p $REMOTE_INPUTS && source ~/anaconda3/etc/profile.d/conda.sh && conda activate omni && python -c \"
import imageio.v3 as iio
v = iio.imread('$REMOTE_DIR/outputs/$prev_out', plugin='pyav')
iio.imwrite('$last_frame', v[-1])
print('saved last frame')\""
      run_one "$PROMPT" i2v "--image_path $last_frame" "$out"
    fi
  done
  sync_outputs
  # Concatenate locally
  cd "$LOCAL_OUTPUTS"
  ls chain_${stamp}_seg*.mp4 2>/dev/null | sort > /tmp/concat_list.txt
  if [ -s /tmp/concat_list.txt ]; then
    sed 's|^|file |' /tmp/concat_list.txt > /tmp/concat_list_ffmpeg.txt
    ffmpeg -y -f concat -safe 0 -i /tmp/concat_list_ffmpeg.txt -c copy "chain_${stamp}_full.mp4" 2>/dev/null && \
      echo "[done] concatenated -> $LOCAL_OUTPUTS/chain_${stamp}_full.mp4"
  fi
else
  out_name="omni_$(date +%Y%m%d_%H%M%S).mp4"
  run_one "$PROMPT" "$TASK" "$REMOTE_IMG_ARGS" "$out_name"
  sync_outputs
fi
echo "[done] outputs in $LOCAL_OUTPUTS/"
