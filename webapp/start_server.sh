#!/bin/bash
# Start the OmniWeaving web server on the rtxserver inside a detached tmux session.
set -e
SESSION="omni-web"
HOST="${OMNI_HOST:-127.0.0.1}"
PORT="${OMNI_PORT:-8000}"
ROOT="/var/tmp/nishkal/aryan/OmniWeaving"
APP="$ROOT/server_app"

mkdir -p "$APP"
cp -f "$(dirname "$0")/server.py" "$APP/server.py" 2>/dev/null || true

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "[server] already running in tmux session '$SESSION' on $HOST:$PORT"
  tmux capture-pane -t "$SESSION" -p | tail -5
  exit 0
fi

tmux new-session -d -s "$SESSION" "
source ~/anaconda3/etc/profile.d/conda.sh
conda activate omni
pip install -q fastapi uvicorn[standard] 2>&1 | tail -1
cd $APP
OMNI_HOST=$HOST OMNI_PORT=$PORT python server.py
"
echo "[server] started in tmux '$SESSION' on $HOST:$PORT"
sleep 2
tmux capture-pane -t "$SESSION" -p | tail -8
