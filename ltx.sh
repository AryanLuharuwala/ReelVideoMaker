#!/bin/bash
set -e

# Start ComfyUI on the rtxserver and tunnel its port to localhost.
# Stops the running server, downloads workflows, or just forwards.

REMOTE_HOST="nishkal@10.171.18.104"
SSH_KEY="$HOME/.ssh/server_id"
SSH="ssh -o ConnectTimeout=15 -i $SSH_KEY $REMOTE_HOST"
REMOTE_DIR="/var/tmp/nishkal/aryan/ComfyUI"
REMOTE_PORT=8188
LOCAL_PORT=8188
WORKFLOWS_LOCAL="$HOME/startup/Server/ltx_workflows"

cmd="${1:-up}"

case "$cmd" in
  up)
    # Idempotent: if not running, start; always (re)open the tunnel.
    if ! $SSH "tmux has-session -t comfyui 2>/dev/null"; then
      echo "[start] launching ComfyUI on server..."
      $SSH "cat > /tmp/comfyui_start.sh" <<'REMOTE_EOF'
#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate comfyui
cd /var/tmp/nishkal/aryan/ComfyUI
exec python main.py --listen 127.0.0.1 --port 8188 2>&1 | tee /tmp/comfyui.log
REMOTE_EOF
      $SSH "chmod +x /tmp/comfyui_start.sh && tmux new-session -d -s comfyui 'bash /tmp/comfyui_start.sh'"
      echo "[start] waiting for ComfyUI to bind..."
      for i in $(seq 1 30); do
        if $SSH "grep -q 'To see the GUI' /tmp/comfyui.log 2>/dev/null"; then break; fi
        sleep 2
      done
    else
      echo "[start] ComfyUI already running on server"
    fi

    # Kill any existing tunnel on local port
    pkill -f "ssh.*$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" 2>/dev/null || true
    sleep 1
    echo "[tunnel] forwarding localhost:$LOCAL_PORT -> server:$REMOTE_PORT"
    ssh -o ConnectTimeout=15 -i "$SSH_KEY" -N -L "$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" "$REMOTE_HOST" &
    TUNNEL_PID=$!
    sleep 2
    echo
    echo "  ComfyUI UI:  http://localhost:$LOCAL_PORT"
    echo "  Tunnel PID:  $TUNNEL_PID  (kill it with: $0 tunnel-stop)"
    echo
    echo "  Workflows:   $0 workflows    (sync example workflows locally)"
    echo "  Status:      $0 status"
    echo "  Stop server: $0 down"
    ;;

  status)
    if $SSH "tmux has-session -t comfyui 2>/dev/null"; then
      echo "[status] ComfyUI running on server"
      $SSH "tail -5 /tmp/comfyui.log | tr '\r' '\n'"
    else
      echo "[status] not running"
    fi
    ;;

  logs)
    trap 'echo; echo "[detached]"; exit 0' INT
    $SSH "tail -f /tmp/comfyui.log" | tr '\r' '\n'
    ;;

  down)
    $SSH "tmux kill-session -t comfyui 2>/dev/null && echo killed || echo 'not running'"
    pkill -f "ssh.*$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" 2>/dev/null && echo "[tunnel] closed" || true
    ;;

  tunnel-stop)
    pkill -f "ssh.*$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" 2>/dev/null && echo closed || echo "no tunnel"
    ;;

  workflows)
    mkdir -p "$WORKFLOWS_LOCAL"
    rsync -av -e "ssh -i $SSH_KEY" \
      "$REMOTE_HOST:$REMOTE_DIR/custom_nodes/ComfyUI-LTXVideo/example_workflows/2.3/" \
      "$WORKFLOWS_LOCAL/"
    echo
    echo "Workflows in $WORKFLOWS_LOCAL/"
    echo "Drag any .json onto the ComfyUI page to load it."
    ;;

  *)
    cat <<EOF
usage: $0 [up|status|logs|down|workflows|tunnel-stop]

  up          (default) start ComfyUI on server if needed, open SSH tunnel
  status      check if ComfyUI is running
  logs        live-tail server logs (Ctrl+C detaches)
  down        stop ComfyUI on server and close tunnel
  workflows   sync example LTX 2.3 workflows to ~/startup/Server/ltx_workflows/
  tunnel-stop just close the local tunnel (server keeps running)

After running '$0 up', open http://localhost:$LOCAL_PORT in your browser.
Then '$0 workflows' once, drag a JSON into the page, edit prompt, click Run.
EOF
    ;;
esac
