"""Hub health logger: how hard the Raspberry Pi works while it runs the hub.

Every 10 s it writes CPU temperature, CPU load, memory used and the throttle flags
(under-voltage or overheating) to data/sessions/<SESSION>_health.csv. Run it in a
second terminal next to the hub, for the whole session or the soak test.

    python -m phase2.hardware.hub.pi_health --session S01

Works on a laptop too (temperature and throttle columns are then left empty).
"""
import argparse
import os
import shutil
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--session", required=True)
ap.add_argument("--every", type=float, default=10.0)
a = ap.parse_args()


def cpu_temp():
    try:
        return round(int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000, 1)
    except Exception:                                     # noqa: BLE001
        return ""


def throttled():
    if not shutil.which("vcgencmd"):
        return ""
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                              timeout=3).stdout.strip().split("=")[-1]
    except Exception:                                     # noqa: BLE001
        return ""


def cpu_times():
    try:
        v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        return sum(v), v[3] + v[4]
    except Exception:                                     # noqa: BLE001
        return None


def mem_used_mb():
    try:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return round((m["MemTotal"] - m["MemAvailable"]) / 1024, 1)
    except Exception:                                     # noqa: BLE001
        return ""


os.makedirs("data/sessions", exist_ok=True)
path = f"data/sessions/{a.session}_health.csv"
new = not os.path.exists(path)
fh = open(path, "a")
if new:
    fh.write("wall_time,cpu_temp_c,cpu_load_pct,mem_used_mb,throttled\n")
print(f"logging hub health every {a.every:.0f} s to {path}  (Ctrl+C to stop)")
prev = cpu_times()
try:
    while True:
        time.sleep(a.every)
        cur = cpu_times()
        load = ""
        if prev and cur and cur[0] != prev[0]:
            load = round(100 * (1 - (cur[1] - prev[1]) / (cur[0] - prev[0])), 1)
        prev = cur
        row = [f"{time.time():.1f}", cpu_temp(), load, mem_used_mb(), throttled()]
        fh.write(",".join(str(x) for x in row) + "\n"); fh.flush()
        print(f"  temp {row[1]} C   load {row[2]} %   mem {row[3]} MB   throttled {row[4] or '-'}", end="\r")
except KeyboardInterrupt:
    pass
finally:
    fh.close()
    print(f"\nsaved {path}")
