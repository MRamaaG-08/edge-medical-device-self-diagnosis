#!/usr/bin/env bash
# Started by systemd at boot (edge-hub.service): the Pi becomes a stand-alone bedside unit.
# Plug in the ESP32, power the Pi, wait about 2 minutes, open http://<pi-ip>:8501.
cd "$(dirname "$0")/../.." || exit 1
source .venv/bin/activate
SESSION="AUTO_$(date +%m%d_%H%M)"
mkdir -p data/sessions logs
for i in $(seq 1 30); do [ -e /dev/ttyUSB0 ] && break; sleep 2; done    # wait for the ESP32
python -m phase2.hardware.hub.pi_health --session "$SESSION" > "logs/${SESSION}_health.out" 2>&1 &
streamlit run phase2/hardware/dashboard/app.py --server.address 0.0.0.0 --server.port 8501 \
  --server.headless true -- --log "data/sessions/${SESSION}.jsonl" > "logs/${SESSION}_dash.out" 2>&1 &
exec python -m phase2.hardware.hub.live --port /dev/ttyUSB0 --session "$SESSION" --raw < /dev/null
