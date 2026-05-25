#!/bin/bash
# Open a reverse SSH tunnel from the rtxserver to your public VM.
# After this is running, point your browser at http://VM_HOST:VM_REMOTE_PORT
# (or whatever your nginx serves) to reach the server on the rtxserver.
#
# Usage:
#   VM_USER=ubuntu VM_HOST=1.2.3.4 ./tunnel.sh
#   (optional) VM_REMOTE_PORT=8080  LOCAL_PORT=8000  SSH_KEY=~/.ssh/id_rsa

set -e
: "${VM_USER:?set VM_USER=ubuntu (or whatever)}"
: "${VM_HOST:?set VM_HOST=1.2.3.4 (your VM's public IP/hostname)}"
VM_REMOTE_PORT="${VM_REMOTE_PORT:-8080}"
LOCAL_PORT="${LOCAL_PORT:-8000}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_rsa}"

# Use autossh if available so the tunnel auto-reconnects after network blips.
RUNNER="ssh"
if command -v autossh >/dev/null 2>&1; then
  RUNNER="autossh -M 0"
fi

echo "[tunnel] rtxserver:$LOCAL_PORT -> $VM_USER@$VM_HOST:$VM_REMOTE_PORT (binding 0.0.0.0)"
exec $RUNNER \
  -N \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=accept-new \
  -i "$SSH_KEY" \
  -R 0.0.0.0:${VM_REMOTE_PORT}:127.0.0.1:${LOCAL_PORT} \
  "$VM_USER@$VM_HOST"
