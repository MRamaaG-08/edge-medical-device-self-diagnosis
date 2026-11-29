"""R4. Everything the final report needs from the recorded sessions, in one run.

Reads what the hub and the helper scripts saved for each session:
    data/sessions/<S>.jsonl          one line per window (must be recorded with windows kept)
    data/sessions/<S>_refhr.csv      reference heart rates typed in note_hr.py      (optional)
    data/sessions/<S>_health.csv     Pi temperature and load from pi_health.py       (optional)
    data/sessions/<S>_status.json    rejected-packet counter                         (optional)
    results/phase2/security_test.json from tamper_test.py                            (optional)

Writes
    results/figures/phase2_real_*.png        report figures (tracked by Git)
    results/phase2/r4_summary_<tag>.json     every number, machine readable
    results/phase2/r4_summary_<tag>.md       the same numbers as tables to paste in the report
    results/phase2/report_pack_<tag>_<date>.zip  all of the above in one file

    python -m phase2.hardware.analysis.r4_report_pack --sessions S01 S02 S03
    python -m phase2.hardware.analysis.r4_report_pack --sessions AUTO_1128_1530 --tag soak --no-protocol
"""
import argparse
import csv
import json
import os
import time
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

import config                     # noqa: E402
from phase2.common import ensure_dir, hr_estimate      # noqa: E402
from phase2.contracts import FS, WIN, ec13_tolerance  # noqa: E402
from phase2.hardware.hub.protocol import BLOCKS, FADE_START, FADE_END, GUARD_S, block_at  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sessions", nargs="+", required=True)
ap.add_argument("--tag", default="real", help="name used in the output files (real, soak ...)")
ap.add_argument("--no-protocol", action="store_true",
                help="sessions that did NOT follow the recording protocol (demo, soak test)")
a = ap.parse_args()
PROTO = not a.no_protocol

CLASSES = list(config.CLASSES)
FIG = ensure_dir(os.path.join(config.RESULTS, "figures"))
OUT = ensure_dir(os.path.join(config.RESULTS, "phase2"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
SHADE = {"CLEAN": "#ffffff", "NOISY": "#f2d7a6", "DRIFTED": "#d9cdea", "ATTENUATED": "#c9dcea", "SPIKED": "#efc4c4"}
made = []


def threshold():
    try:
        return json.load(open("models/gate.json"))["threshold"]
    except Exception:                                     # noqa: BLE001
        return None


TH = threshold()


def load_rows(s):
    p = f"data/sessions/{s}.jsonl"
    rows = [json.loads(x) for x in open(p) if x.strip()]
    if not rows:
        raise SystemExit(f"{p} is empty")
    return rows


def load_ref(s):
    p = f"data/sessions/{s}_refhr.csv"
    if not os.path.exists(p):
        return None
    r = [(float(x["wall_time"]), float(x["hr_bpm"])) for x in csv.DictReader(open(p))]
    return np.array(r) if r else None


def label_of(r):
    """Protocol label of a window from the clock only, with the same guard as r1."""
    end = r["t_node_s"]; start = end - WIN / FS
    b = next((b for b in BLOCKS if b[0] + GUARD_S <= start and end <= b[1] - GUARD_S), None)
    if b is None or b[2] in ("calibrate", "slow_fade"):
        return None
    return b[3]


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p); plt.close(fig); made.append(p)
    print(f"  figure  {p}")


summary = {"generated": time.strftime("%Y-%m-%d %H:%M"), "gate_threshold": TH, "sessions": {}}
pool = {"true": [], "chip": [], "hub": [], "node_ms": [], "hub_ms": [], "hr_est": [], "hr_ref": [],
        "released": [], "trust": [], "block_class": []}

for s in a.sessions:
    rows = load_rows(s)
    ref = load_ref(s)
    t0 = rows[0]["t"]
    seq = np.array([r["seq"] for r in rows])
    n = len(rows)
    expected = int(seq.max() - seq.min() + 1)
    agree = [r["node_class"] == r["hub_class"] for r in rows if r.get("hub_class")]
    rel = np.array([bool(r["released"]) for r in rows])
    trust = np.array([r["trust"] if r["trust"] is not None else np.nan for r in rows])
    hr_all = np.array([hr_estimate(r["window"]) if "window" in r else np.nan for r in rows])
    href = np.full(n, np.nan)
    if ref is not None:
        for i, r in enumerate(rows):
            d = np.abs(ref[:, 0] - r["t"])
            if d.min() <= 20:
                href[i] = ref[np.argmin(d), 1]
    rejected = None
    sp = f"data/sessions/{s}_status.json"
    if os.path.exists(sp):
        try:
            rejected = json.load(open(sp)).get("rejected")
        except Exception:                                 # noqa: BLE001
            pass
    info = {"windows": n, "minutes": round((rows[-1]["t"] - t0) / 60, 1),
            "packets_expected": expected, "packets_missing_upper_bound": expected - n,
            "packets_rejected": rejected,
            "chip_hub_class_agreement": round(float(np.mean(agree)), 4) if agree else None,
            "released_share": round(float(rel.mean()), 3),
            "node_ms_median": round(float(np.median([r.get("node_ms", 0) for r in rows])), 1),
            "hub_ms_median": round(float(np.median([r.get("hub_ms", 0) for r in rows])), 1),
            "class_counts_chip": {c: int(sum(r["node_class"] == c for r in rows)) for c in CLASSES},
            "reference_hr_points": int(np.isfinite(href).sum())}

    # ---- figure: trust over time, protocol blocks shaded
    tn = np.array([r["t_node_s"] for r in rows])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for b in (BLOCKS if PROTO else []):
        if b[2] not in ("calibrate",):
            ax.axvspan(b[0], b[1], color=SHADE.get(b[3], "#ffffff") if b[2] != "slow_fade" else "#e6e6e6", lw=0)
    ax.scatter(tn[rel], trust[rel], s=10, c="#1b7a3a", label="heart rate shown")
    ax.scatter(tn[~rel], trust[~rel], s=10, c="#b22222", marker="x", label="withheld")
    if TH is not None:
        ax.axhline(TH, ls="--", c="black", lw=1, label=f"gate threshold {TH:.3f}")
    ax.set_xlabel("time since session start (s)"); ax.set_ylabel("trust score")
    ax.set_ylim(-0.02, 1.02); ax.legend(loc="lower left", fontsize=9, frameon=False, ncol=3)
    ax.set_title(f"Session {s}: trust score per window" + (", shaded by protocol block" if PROTO else ""))
    save(fig, f"phase2_{a.tag}_timeline_{s}.png")

    # ---- figure: drift monitor during the slow LED fade (if the session ran the protocol)
    fade = (tn >= FADE_START - 60) & (tn <= FADE_END + 60)
    if PROTO and fade.sum() > 20:
        dc = np.array([r["telemetry"].get("dc_level", np.nan) for r in rows])
        alarms = [r["t_node_s"] for r in rows if r["drift_alarms"]]
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(tn[fade], dc[fade], c="black", lw=1)
        ax.axvspan(FADE_START, FADE_END, color="#e6e6e6", lw=0, label="LED fades 100% to 70%")
        for k, t in enumerate([t for t in alarms if FADE_START - 60 <= t <= FADE_END + 60]):
            ax.axvline(t, c="#b22222", lw=1, label="drift alarm" if k == 0 else None)
        ax.set_xlabel("time since session start (s)"); ax.set_ylabel("DC light level (telemetry)")
        ax.legend(frameon=False, fontsize=9); ax.set_title(f"Session {s}: slow LED fade and the drift monitor")
        save(fig, f"phase2_{a.tag}_drift_fade_{s}.png")
        hits = [t for t in alarms if t >= FADE_START]
        info["drift_alarm_delay_s"] = round(hits[0] - FADE_START, 1) if hits else None
        first_att = next((r["t_node_s"] for r in rows if r["t_node_s"] >= FADE_START and r["node_class"] == "ATTENUATED"), None)
        info["classifier_first_attenuated_delay_s"] = round(first_att - FADE_START, 1) if first_att else None

    # ---- heart rate against the reference, this session
    m = np.isfinite(href) & np.isfinite(hr_all)
    if m.sum() >= 5:
        err = hr_all[m] - href[m]
        tol = ec13_tolerance(href[m])
        info["hr_all_windows"] = {"n": int(m.sum()), "mae_bpm": round(float(np.mean(np.abs(err))), 2),
                                  "bias_bpm": round(float(np.mean(err)), 2),
                                  "within_ec13": round(float(np.mean(np.abs(err) <= tol)), 3)}
        ms = m & rel
        if ms.sum() >= 3:
            e2 = hr_all[ms] - href[ms]
            info["hr_shown_windows"] = {"n": int(ms.sum()), "mae_bpm": round(float(np.mean(np.abs(e2))), 2),
                                        "within_ec13": round(float(np.mean(np.abs(e2) <= ec13_tolerance(href[ms]))), 3)}
    summary["sessions"][s] = info

    for r, h, hr_ in zip(rows, href, hr_all):
        lab = label_of(r) if PROTO else None
        if lab is not None:
            pool["true"].append(lab); pool["chip"].append(r["node_class"]); pool["hub"].append(r.get("hub_class"))
        pool["node_ms"].append(r.get("node_ms", 0)); pool["hub_ms"].append(r.get("hub_ms", 0))
        pool["hr_est"].append(hr_); pool["hr_ref"].append(h); pool["released"].append(bool(r["released"]))
        pool["trust"].append(r["trust"] if r["trust"] is not None else np.nan)
        b = block_at(r["t_node_s"] - WIN / FS / 2) if PROTO else None
        pool["block_class"].append(None if b is None else ("SLOW_FADE" if b[2] == "slow_fade" else b[3]))

# ---- pooled confusion matrix: chip decision against the protocol label
P = {}
if pool["true"]:
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(pool["true"], pool["chip"]):
        cm[CLASSES.index(t), CLASSES.index(p)] += 1
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    present = cm.sum(1) > 0
    P["labelled_windows"] = int(cm.sum())
    P["chip_accuracy_vs_protocol"] = round(float(np.trace(cm) / cm.sum()), 4)
    P["chip_balanced_accuracy_vs_protocol"] = round(float(rec[present].mean()), 4)
    P["chip_recall_per_class"] = {c: round(float(rec[i]), 3) for i, c in enumerate(CLASSES) if present[i]}
    P["clean_vs_fault_accuracy"] = round(float(np.mean([(t == "CLEAN") == (p == "CLEAN")
                                                        for t, p in zip(pool["true"], pool["chip"])])), 4)
    P["confusion_matrix"] = cm.tolist()
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([c.title() for c in CLASSES], rotation=30)
    ax.set_yticks(range(5)); ax.set_yticklabels([c.title() for c in CLASSES])
    ax.set_xlabel("decision on the ESP32"); ax.set_ylabel("protocol label (what was done)")
    ax.set_title("Real sensor: on-chip classifier vs protocol")
    save(fig, f"phase2_{a.tag}_confusion.png")

# ---- heart rate agreement (pooled) and the gate on real data
hr_e, hr_r = np.array(pool["hr_est"], float), np.array(pool["hr_ref"], float)
rel = np.array(pool["released"])
m = np.isfinite(hr_e) & np.isfinite(hr_r)
if m.sum() >= 10:
    err = hr_e - hr_r
    tol = ec13_tolerance(np.nan_to_num(hr_r, nan=60))
    wrong = np.abs(err) > tol
    P["gate_on_real_data"] = {"windows_with_reference": int(m.sum()),
                              "ungated_wrong": round(float(wrong[m].mean()), 3),
                              "shown_share": round(float(rel[m].mean()), 3),
                              "wrong_among_shown": round(float(wrong[m & rel].mean()), 3) if (m & rel).any() else None,
                              "wrong_among_withheld": round(float(wrong[m & ~rel].mean()), 3) if (m & ~rel).any() else None,
                              "reference": "manual wrist pulse count (15 s x 4)"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    lo, hi = np.nanmin(hr_r[m]) - 10, np.nanmax(hr_r[m]) + 10
    ax.plot([lo, hi], [lo, hi], c="black", lw=1)
    ax.scatter(hr_r[m & rel], hr_e[m & rel], s=14, c="#1b7a3a", label="shown")
    ax.scatter(hr_r[m & ~rel], hr_e[m & ~rel], s=14, c="#b22222", marker="x", label="withheld")
    ax.set_xlabel("reference heart rate (bpm)"); ax.set_ylabel("sensor heart rate (bpm)")
    ax.legend(frameon=False); ax.set_title("Sensor vs reference")
    ax = axs[1]
    mm = m & rel
    if mm.sum() >= 5:
        mean_, diff = (hr_e[mm] + hr_r[mm]) / 2, hr_e[mm] - hr_r[mm]
        b_, sd = diff.mean(), diff.std(ddof=1)
        ax.scatter(mean_, diff, s=14, c="black")
        for y, ls in ((b_, "-"), (b_ + 1.96 * sd, "--"), (b_ - 1.96 * sd, "--")):
            ax.axhline(y, c="black", ls=ls, lw=1)
        P["bland_altman_shown"] = {"bias_bpm": round(float(b_), 2), "loa_low": round(float(b_ - 1.96 * sd), 2),
                                   "loa_high": round(float(b_ + 1.96 * sd), 2), "n": int(mm.sum())}
        ax.set_xlabel("mean of the two (bpm)"); ax.set_ylabel("sensor minus reference (bpm)")
        ax.set_title("Bland-Altman, shown readings")
    save(fig, f"phase2_{a.tag}_hr_agreement.png")

# ---- share of heart rates shown per kind of block
bc = [(c, r) for c, r in zip(pool["block_class"], pool["released"]) if c]
if bc:
    order = [c for c in CLASSES + ["SLOW_FADE"] if any(x == c for x, _ in bc)]
    share = [np.mean([r for x, r in bc if x == c]) for c in order]
    P["shown_share_by_block"] = {c: round(float(v), 3) for c, v in zip(order, share)}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar([c.replace("_", " ").title() for c in order], [100 * v for v in share], color="#7f7f7f", edgecolor="black")
    for i, v in enumerate(share):
        ax.text(i, 100 * v + 2, f"{100 * v:.0f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 110); ax.set_ylabel("heart rates shown (%)")
    ax.set_title("What the gate let through, by protocol block")
    save(fig, f"phase2_{a.tag}_release_by_block.png")

# ---- latency
node_ms = np.array(pool["node_ms"], float); hub_ms = np.array(pool["hub_ms"], float)
P["latency_ms"] = {"node_median": round(float(np.median(node_ms)), 1), "node_p95": round(float(np.percentile(node_ms, 95)), 1),
                   "hub_median": round(float(np.median(hub_ms)), 1), "hub_p95": round(float(np.percentile(hub_ms, 95)), 1),
                   "budget": 2500.0}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].hist(node_ms[node_ms > 0], bins=30, color="#7f7f7f", edgecolor="black"); axs[0].set_title("ESP32 time per window")
axs[0].set_xlabel("milliseconds"); axs[0].set_ylabel("windows")
axs[1].hist(hub_ms, bins=30, color="#7f7f7f", edgecolor="black"); axs[1].set_title("Hub time per window")
axs[1].set_xlabel("milliseconds")
save(fig, f"phase2_{a.tag}_latency.png")

# ---- Pi health (if logged)
health = []
for s in a.sessions:
    p = f"data/sessions/{s}_health.csv"
    if os.path.exists(p):
        health += [r for r in csv.DictReader(open(p))]
temps = [float(r["cpu_temp_c"]) for r in health if r.get("cpu_temp_c")]
loads = [float(r["cpu_load_pct"]) for r in health if r.get("cpu_load_pct")]
if temps or loads:
    P["hub_health"] = {"samples": len(health), "cpu_temp_max_c": max(temps) if temps else None,
                       "cpu_temp_mean_c": round(float(np.mean(temps)), 1) if temps else None,
                       "cpu_load_mean_pct": round(float(np.mean(loads)), 1) if loads else None,
                       "cpu_load_max_pct": max(loads) if loads else None,
                       "throttled_ever": any(r.get("throttled") not in ("", "0x0", None) for r in health)}
    fig, ax = plt.subplots(figsize=(8, 3))
    tt = np.array([float(r["wall_time"]) for r in health]); tt = (tt - tt.min()) / 60
    if temps:
        ax.plot(tt[:len(temps)], temps, c="black", label="CPU temperature (C)")
    if loads:
        ax.plot(tt[:len(loads)], loads, c="#7f7f7f", ls="--", label="CPU load (%)")
    ax.set_xlabel("minutes"); ax.legend(frameon=False); ax.set_title("Hub health during the sessions")
    save(fig, f"phase2_{a.tag}_hub_health.png")

if os.path.exists(os.path.join(OUT, "security_test.json")):
    P["security_test"] = json.load(open(os.path.join(OUT, "security_test.json")))
summary["pooled"] = P

json.dump(summary, open(os.path.join(OUT, f"r4_summary_{a.tag}.json"), "w"), indent=2, default=float)
md = [f"# Real-sensor results ({summary['generated']})", "",
      "| Session | Windows | Minutes | Chip-hub agreement | Shown | Missing packets (max) | Rejected |",
      "|---|---|---|---|---|---|---|"]
for s, i in summary["sessions"].items():
    md.append(f"| {s} | {i['windows']} | {i['minutes']} | {i['chip_hub_class_agreement']} | "
              f"{i['released_share']:.0%} | {i['packets_missing_upper_bound']} | {i['packets_rejected']} |")
md += ["", "## Pooled", "", "```json", json.dumps(P, indent=2, default=float), "```"]
open(os.path.join(OUT, f"r4_summary_{a.tag}.md"), "w").write("\n".join(md) + "\n")
zp = os.path.join(OUT, f"report_pack_{a.tag}_{time.strftime('%Y%m%d_%H%M')}.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in made + [os.path.join(OUT, x) for x in os.listdir(OUT) if x.endswith((".json", ".md", ".txt"))]:
        z.write(f, f)
print(json.dumps(P, indent=2, default=float)[:3000])
print(f"\nsaved {OUT}/r4_summary_{a.tag}.json, r4_summary_{a.tag}.md and {zp}")
