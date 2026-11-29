"""Security test of the signed link, on REAL packets from our ESP32.

Takes the signed lines a live session saved with --raw, and attacks them five ways
using the hub's own Verifier (the exact code the live hub runs):

    original      every real line, in order            -> all must be ACCEPTED
    bit_flip      one character of the payload changed  -> must be REJECTED
    value_edit    the class number edited (cls 3 -> 0)   -> must be REJECTED
    wrong_key     re-signed with a different key         -> must be REJECTED
    replay        an old valid line sent again later     -> must be REJECTED
    no_tag        the signature removed                  -> must be REJECTED

    python -m phase2.hardware.hub.tamper_test --session S01
    python -m phase2.hardware.hub.tamper_test --raw-file data/sessions/S01_raw.txt

Writes results/phase2/security_test.json
"""
import argparse
import hashlib
import hmac
import json
import os
import random

import config
from phase2.common import ensure_dir
from phase2.hardware.hub.packets import Verifier, load_key

ap = argparse.ArgumentParser()
ap.add_argument("--session")
ap.add_argument("--raw-file")
ap.add_argument("--n", type=int, default=200, help="how many attacked lines per attack")
a = ap.parse_args()
path = a.raw_file or f"data/sessions/{a.session}_raw.txt"
if not os.path.exists(path):
    raise SystemExit(f"{path} not found. Record a session with --raw first.")
key = load_key()
lines = [x.strip() for x in open(path) if x.strip().startswith("{")]
if len(lines) < 20:
    raise SystemExit(f"only {len(lines)} signed lines in {path}; record at least a few minutes")
rng = random.Random(config.SEED)


def run(seq_of_lines):
    v = Verifier(key)
    ok = [v.check(x) is not None for x in seq_of_lines]
    return ok, v.rejected


res = {"source": path, "real_lines": len(lines)}
ok, rej = run(lines)
res["original"] = {"sent": len(lines), "accepted": sum(ok), "rejected": rej}


def attack(name, make):
    """Interleave one attacked line after a real one; count how many attacked lines got through."""
    picks = sorted(rng.sample(range(1, len(lines)), min(a.n, len(lines) - 1)))
    v = Verifier(key)
    through = 0
    for i, x in enumerate(lines):
        v.check(x)
        if i in picks:
            bad = make(i, x)
            if bad is not None and v.check(bad) is not None:
                through += 1
    res[name] = {"attacked": len(picks), "got_through": through, "rejected": len(picks) - through}


def bit_flip(i, x):
    payload, tag = x.rsplit(" ", 1)
    j = rng.randrange(1, len(payload) - 1)
    c = payload[j]
    new = "1" if c != "1" else "2"
    return payload[:j] + new + payload[j + 1:] + " " + tag


def value_edit(i, x):
    payload, tag = x.rsplit(" ", 1)
    d = json.loads(payload)
    if "cls" not in d:
        return None
    d["cls"] = (d["cls"] + 1) % 5
    d["seq"] = d["seq"] + 1000000                     # also make the sequence look fresh
    return json.dumps(d, separators=(",", ":")) + " " + tag


def wrong_key(i, x):
    payload, _ = x.rsplit(" ", 1)
    d = json.loads(payload)
    d["seq"] = d["seq"] + 1000000
    p2 = json.dumps(d, separators=(",", ":"))
    return p2 + " " + hmac.new(b"not-the-real-key", p2.encode(), hashlib.sha256).hexdigest()


def replay(i, x):
    return lines[max(0, i - rng.randint(1, 10))]       # an older, genuinely signed line


def no_tag(i, x):
    payload, _ = x.rsplit(" ", 1)
    d = json.loads(payload)
    d["seq"] = d["seq"] + 1000000
    return json.dumps(d, separators=(",", ":"))


for n, f in [("bit_flip", bit_flip), ("value_edit", value_edit), ("wrong_key", wrong_key),
             ("replay", replay), ("no_tag", no_tag)]:
    attack(n, f)

passed = res["original"]["rejected"] == 0 and all(res[k]["got_through"] == 0 for k in
                                                   ("bit_flip", "value_edit", "wrong_key", "replay", "no_tag"))
res["passed"] = passed
print(f"real lines accepted: {res['original']['accepted']} of {res['original']['sent']}")
for k in ("bit_flip", "value_edit", "wrong_key", "replay", "no_tag"):
    r = res[k]
    print(f"{k:<11} attacked {r['attacked']:4d}   rejected {r['rejected']:4d}   got through {r['got_through']}")
print("SECURITY TEST PASSED" if passed else "SECURITY TEST FAILED")
p = os.path.join(ensure_dir(os.path.join(config.RESULTS, "phase2")), "security_test.json")
json.dump(res, open(p, "w"), indent=2)
print(f"saved {p}")
