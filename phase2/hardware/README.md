# phase2/hardware (Ramaa)
- `firmware/max30102_check/`  day-one wiring and sample-rate check (with `hub/check_stream.py`)
- `firmware/sensor_node/`     the real node (needs Bhumika's C files: `python -m phase2.edge.b4_make_sketches`)
- `hub/`                      make_key, node_sim (pretend ESP32), live (the hub), note_hr, store, protocol
- `protocol/`                 consent template, session checklist
- `analysis/`                 r1 labels, r2 the central experiment, r3 system report, r4 report pack (figures + numbers)
- `hub/tamper_test.py`        security test on real signed packets (record with `--raw`)
- `hub/pi_health.py`          Pi temperature, load and throttling during a session
- `../../deploy/pi/`          run_session.sh (hub + dashboard + health in one command), appliance mode service
