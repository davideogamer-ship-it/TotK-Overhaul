#!/usr/bin/env python3
"""Deterministic frame-capture harness for the TotK graphics overhaul.

Certifies that a change (e.g. the shared-include refactor) is pixel-identical by
hashing one dumped frame before and after. Uses only shipped facilities, so no
game code is touched:

  - TOTK_INPUT_SCRIPT / TOTK_INPUT=none : replayable, frame-rate-independent input
  - free-cam chord (ZL+ZR+L3=LCLICK) + lock stage : frozen deterministic camera
  - TOTK_DUMP=<frame> / TOTK_DUMP_DIR : per-pass target PNGs + images.txt + passes.txt
  - TOTK_INPUT_RECORD : a one-time manual flight can replace composed segments

Workflow:
  make-script --out pose.txt [--flight flight.json]   (save load + flight + lock)
  launch --script pose.txt --frame N --dump-dir d1 --info i1.json
  wait   --info i1.json [--max-seconds S]             (poll, settle, kill, report)
  hash   --dump-dir d1 --out m1.json
  (make the change, rebuild)
  launch/ wait / hash again for d2 -> m2.json
  compare --a m1.json --b m2.json                     (exact hashes expected)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOAD_SAVE = REPO_ROOT / "tools" / "input" / "load_save.txt"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _timed(button: str, at_ms: int, hold_ms: int | None = None) -> str:
    return f"@{at_ms} {button}" + (f" {hold_ms}" if hold_ms is not None else "")


def _chord(at_ms: int, hold_ms: int = 400, step_ms: int = 60) -> list[str]:
    """Free-cam activation chord: ZL+ZR held while L3 (script name LCLICK) presses."""
    return [
        _timed("ZL", at_ms, hold_ms),
        _timed("ZR", at_ms + step_ms, hold_ms),
        _timed("LCLICK", at_ms + 2 * step_ms, 120),
    ]


# ------------------------------------------------------------- make-script

def cmd_make_script(a: argparse.Namespace) -> None:
    out: list[str] = [LOAD_SAVE.read_text(encoding="utf-8", errors="replace").strip("\n")]
    if a.flight:
        f = json.loads(Path(a.flight).read_text(encoding="utf-8"))
        t0 = int(f.get("start_ms", 3000))
        hold = int(f.get("combo_hold_ms", 400))
        out.append(f"# --- free camera: activate (stage: move) at world-clock +{t0} ms ---")
        out.extend(_chord(t0, hold))
        t_end = t0 + 2000
        for s in f.get("segments", []):
            at = int(s["at_ms"])
            h = int(s.get("hold_ms", 250))
            stick = str(s.get("stick", "RSTICK")).upper()
            out.append(f"@{at} {stick} {int(s['x'])} {int(s['y'])} {h}")
            t_end = max(t_end, at + h + 300)
        lock_at = t_end + int(f.get("lock_gap_ms", 1000))
        out.append(f"# --- free camera: lock (stage: locked view) at +{lock_at} ms ---")
        out.extend(_chord(lock_at, hold))
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {dst} ({len(out)} lines)")


# ------------------------------------------------------------------ launch

def cmd_launch(a: argparse.Namespace) -> None:
    dump = Path(a.dump_dir).resolve()
    if dump.exists() and any(dump.iterdir()):
        sys.exit(f"dump dir not empty: {dump} — move it aside or pick a new --dump-dir")
    env = dict(os.environ)
    env.update({
        "TOTK_INPUT_SCRIPT": str(Path(a.script).resolve()),
        "TOTK_INPUT": "none",
        "TOTK_DUMP": str(a.frame),
        "TOTK_DUMP_DIR": str(dump),
    })
    exe = Path(a.exe).resolve()
    workdir = Path(a.workdir).resolve()
    log = Path(a.launch_log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen([str(exe)], cwd=str(workdir), env=env, stdout=lf, stderr=subprocess.STDOUT)
    info = {
        "pid": proc.pid, "exe": str(exe), "workdir": str(workdir),
        "dump_dir": str(dump), "script": str(Path(a.script).resolve()),
        "frame": a.frame, "t0": time.time(),
    }
    Path(a.info).parent.mkdir(parents=True, exist_ok=True)
    Path(a.info).write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"launched pid {proc.pid}; dump -> {dump}; info -> {a.info}")


# -------------------------------------------------------------------- wait

def _proc_alive(pid: int) -> bool:
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
    return str(pid) in (r.stdout or "")


def cmd_wait(a: argparse.Namespace) -> None:
    info = json.loads(Path(a.info).read_text(encoding="utf-8"))
    dump = Path(info["dump_dir"])
    pid = int(info["pid"])
    deadline = time.time() + a.max_seconds
    last, stable = -1, 0
    crashed = False
    while time.time() < deadline:
        if not _proc_alive(pid):
            crashed = True
            break
        pngs = sorted(dump.glob("*.png")) if dump.exists() else []
        ok = (dump / "passes.txt").exists() and len(pngs) > 0 and len(pngs) == last
        stable = stable + 1 if ok else 0
        last = len(pngs)
        if stable >= a.stable_polls:
            break
        time.sleep(a.poll_s)
    time.sleep(a.settle)
    if _proc_alive(pid):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    n = len(list(dump.glob("*.png"))) if dump.exists() else 0
    if crashed:
        print(f"WARNING: game exited before the dump frame (crash?). Check run/logs/totk.log and {info.get('dump_dir')}.")
    elif n == 0:
        print(f"WARNING: timeout with no dump files. Check run/logs/totk.log for script/dump lines.")
    else:
        print(f"dump complete: {n} PNGs (+texts) in {dump}; game killed")


# -------------------------------------------------------------------- hash

def cmd_hash(a: argparse.Namespace) -> None:
    dump = Path(a.dump_dir)
    m: dict = {"dump_dir": str(dump), "hash_t": time.time(), "pngs": {}, "texts": {}}
    for p in sorted(dump.rglob("*.png")):
        rel = str(p.relative_to(dump)).replace("\\", "/")
        m["pngs"][rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    for name in ("images.txt", "passes.txt"):
        p = dump / name
        if p.exists():
            t = p.read_text(encoding="utf-8", errors="replace")
            b = t.encode("utf-8", "replace")
            m["texts"][name] = {"sha256": hashlib.sha256(b).hexdigest(), "lines": t.count("\n") + 1, "bytes": len(b)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"{len(m['pngs'])} PNGs hashed -> {out}")


# ----------------------------------------------------------------- compare

def cmd_compare(a: argparse.Namespace) -> None:
    A = json.loads(Path(a.a).read_text(encoding="utf-8"))
    B = json.loads(Path(a.b).read_text(encoding="utf-8"))
    ka, kb = set(A["pngs"]), set(B["pngs"])
    common = ka & kb
    diff = sorted(k for k in common if A["pngs"][k]["sha256"] != B["pngs"][k]["sha256"])
    only_a, only_b = sorted(ka - kb), sorted(kb - ka)
    ia, ib = A["texts"].get("images.txt"), B["texts"].get("images.txt")
    stats_match = bool(ia) and bool(ib) and ia["sha256"] == ib["sha256"]
    verdict = "PIXEL-IDENTICAL" if not diff and not only_a and not only_b and stats_match else "DIFFERS"
    print(f"verdict: {verdict}")
    print(f"pngs: {len(common)} common, {len(diff)} differing, {len(only_a)} only-A, {len(only_b)} only-B")
    print(f"images.txt stats: {'match' if stats_match else 'DIFFER'}")
    for k in diff[:25]:
        print(f"  DIFF  {k}  ({A['pngs'][k]['bytes']} vs {B['pngs'][k]['bytes']} bytes)")
    for k in only_a[:10]:
        print(f"  ONLY-A {k}")
    for k in only_b[:10]:
        print(f"  ONLY-B {k}")
    sys.exit(0 if verdict == "PIXEL-IDENTICAL" else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make-script", help="build a replayable input script (save load + optional free-cam flight + lock)")
    p.add_argument("--out", required=True)
    p.add_argument("--flight", help="JSON: {start_ms, combo_hold_ms, segments:[{at_ms,stick,x,y,hold_ms}], lock_gap_ms}")
    p.set_defaults(fn=cmd_make_script)

    p = sub.add_parser("launch", help="start the game detached with scripted input + frame dump env")
    p.add_argument("--exe", default=str(REPO_ROOT / "run" / "totk-overhaul.exe"))
    p.add_argument("--workdir", default=str(REPO_ROOT / "run"))
    p.add_argument("--script", required=True)
    p.add_argument("--frame", type=int, required=True, help="TOTK_DUMP frame (60 Hz game-time ticks since first frame)")
    p.add_argument("--dump-dir", required=True)
    p.add_argument("--info", required=True)
    p.add_argument("--launch-log", default=None)
    p.set_defaults(fn=cmd_launch)

    p = sub.add_parser("wait", help="poll for dump completion, settle, kill the game, report")
    p.add_argument("--info", required=True)
    p.add_argument("--max-seconds", type=int, default=420)
    p.add_argument("--poll-s", type=int, default=3)
    p.add_argument("--stable-polls", type=int, default=3)
    p.add_argument("--settle", type=int, default=5)
    p.set_defaults(fn=cmd_wait)

    p = sub.add_parser("hash", help="manifest: sha256 of every dump PNG + images.txt/passes.txt stats")
    p.add_argument("--dump-dir", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_hash)

    p = sub.add_parser("compare", help="exact comparison of two manifests (exit 0 = PIXEL-IDENTICAL)")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.set_defaults(fn=cmd_compare)

    a = ap.parse_args()
    if a.cmd == "launch" and a.launch_log is None:
        a.launch_log = str(Path(a.info).with_suffix(".launch.log"))
    a.fn(a)


if __name__ == "__main__":
    main()
