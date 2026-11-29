#!/usr/bin/env bash
# One command on the Raspberry Pi: hub + dashboard + health logger for one session.
#   ./deploy/pi/run_session.sh S01 --protocol      a recorded protocol session (about 15 min)
#   ./deploy/pi/run_session.sh DEMO                 free demo (type L5, L31, R in this window)
# The dashboard is then open to the laptop or a phone on the same Wi-Fi at  http://<pi-ip>:8501
set -u
SESSION="${1:?give a session name, e.g. S01}"; shift
PORT="${PORT:-/dev/ttyUSB0}"
cd "$(dirname "$0")/../.." || exit 1
source .venv/bin/activate
mkdir -p data/sessions logs
IP=$(hostname -I | awk '{print $1}')
python -m phase2.hardware.hub.pi_health --session "$SESSION" > "logs/${SESSION}_health.out" 2>&1 &
HEALTH=$!
streamlit run phase2/hardware/dashboard/app.py --server.address 0.0.0.0 --server.port 8501 \
  --server.headless true -- --log "data/sessions/${SESSION}.jsonl" > "logs/${SESSION}_dash.out" 2>&1 &
DASH=$!
trap 'kill $HEALTH $DASH 2>/dev/null; echo; echo "stopped dashboard and health logger"' EXIT
echo "dashboard:  http://${IP}:8501   (open this on the laptop or phone)"
echo "session:    ${SESSION}   port: ${PORT}"
python -m phase2.hardware.hub.live --port "$PORT" --session "$SESSION" --raw "$@"
