#!/usr/bin/env python3
"""Live remote-control CLI for TotK-Overhaul via TOTK_AGENT_CTL.

Subcommands:
  launch    --work-dir <dir> [--exe run/totk-overhaul.exe] [--save-from run/profile] [--env K=V ...]
  send      --work-dir <dir> [--timeout 20] <cmd ...>
  load-save --work-dir <dir> [--timeout 90]
  stop      --work-dir <dir>
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(0.02)


def _keep_in_background(proc: subprocess.Popen, stop: threading.Event) -> None:
    if os.name != "nt":
        return
    user32 = ctypes.windll.user32
    user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    user32.SetWindowPos.argtypes = (
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
    )
    found: list[int] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def match(hwnd, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == proc.pid and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    cb = enum_proc(match)
    while proc.poll() is None and not found and not stop.is_set():
        user32.EnumWindows(cb, 0)
        stop.wait(0.05)
    for hwnd in found:
        user32.SetWindowPos(hwnd, 1, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)  # HWND_BOTTOM | NOSIZE | NOMOVE | NOACTIVATE


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in (out or "")
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _kill_pid(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, text=True)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _send_raw(ctl_dir: Path, cmd: str, timeout: float = 20.0) -> dict:
    cmd_path = ctl_dir / "cmd.txt"
    resp_path = ctl_dir / "resp.json"
    if resp_path.exists():
        resp_path.unlink(missing_ok=True)
    _atomic_write(cmd_path, cmd.strip() + "\n")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if resp_path.exists():
            try:
                raw = resp_path.read_text(encoding="utf-8")
                data = json.loads(raw)
                resp_path.unlink(missing_ok=True)
                return data
            except (OSError, json.JSONDecodeError):
                time.sleep(0.02)
                continue
        time.sleep(0.03)
    raise TimeoutError(f"Timed out waiting for response to: {cmd}")


def _load_session(work_dir: Path) -> dict:
    p = work_dir / "session.json"
    if not p.exists():
        sys.exit(f"agent_ctl: no session.json in {work_dir}")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_launch(a: argparse.Namespace) -> None:
    work_dir = a.work_dir.resolve()
    exe = a.exe.resolve()
    save_from = a.save_from.resolve()
    ctl_dir = work_dir / "ctl"
    dump_dir = work_dir / "dump"
    prof_dir = work_dir / "profile"
    log_path = work_dir / "totk.log"

    if not exe.exists():
        sys.exit(f"agent_ctl: exe not found: {exe}")
    if not save_from.exists():
        sys.exit(f"agent_ctl: profile source not found: {save_from}")

    work_dir.mkdir(parents=True, exist_ok=True)
    ctl_dir.mkdir(parents=True, exist_ok=True)
    dump_dir.mkdir(parents=True, exist_ok=True)
    for f in (ctl_dir / "cmd.txt", ctl_dir / "resp.json"):
        f.unlink(missing_ok=True)

    if prof_dir.exists():
        shutil.rmtree(prof_dir, ignore_errors=True)
    shutil.copytree(save_from, prof_dir)

    if a.slot:
        save_root = prof_dir / "save"
        uids = [p for p in save_root.iterdir() if p.is_dir()] if save_root.exists() else []
        if not uids:
            sys.exit(f"agent_ctl: no save UID folder under {save_root}")
        uid_dir = uids[0]
        src_slot = uid_dir / a.slot
        if not src_slot.exists():
            sys.exit(f"agent_ctl: slot {a.slot} not found in {uid_dir}")
        tmp_slot = uid_dir / "__selected_slot__"
        shutil.copytree(src_slot, tmp_slot)
        for sdir in list(uid_dir.glob("slot_*")):
            shutil.rmtree(sdir, ignore_errors=True)
        dst_slot = uid_dir / "slot_02"
        tmp_slot.rename(dst_slot)
        # Touch mtime on slot_02 files so Continue always picks it.
        now = time.time()
        for f in dst_slot.rglob("*"):
            if f.is_file():
                os.utime(f, (now, now))

    env = dict(os.environ)
    env.update({
        "TOTK_BACKGROUND_WINDOW": "1",
        "TOTK_ASSUME_FOCUS": "1",
        "TOTK_INPUT": "none",
        "TOTK_AGENT_CTL": str(ctl_dir),
        "TOTK_DUMP_DIR": str(dump_dir),
    })
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v

    args = [str(exe), "--profile", str(prof_dir)]
    lf = open(log_path, "w", encoding="utf-8", errors="replace")
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(args, cwd=str(exe.parent), env=env, stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=creationflags)

    # Brief background nudge in case TOTK_BACKGROUND_WINDOW hasn't positioned it yet.
    stop_ev = threading.Event()
    bg = threading.Thread(target=_keep_in_background, args=(proc, stop_ev), daemon=True)
    bg.start()

    session = {
        "pid": proc.pid,
        "exe": str(exe),
        "work_dir": str(work_dir),
        "ctl_dir": str(ctl_dir),
        "dump_dir": str(dump_dir),
        "profile_dir": str(prof_dir),
        "log_path": str(log_path),
    }
    (work_dir / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")

    deadline = time.time() + a.timeout
    last_err = None
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                sys.exit(f"agent_ctl: game exited early with code {proc.returncode}; see {log_path}")
            try:
                res = _send_raw(ctl_dir, "ping", timeout=2.0)
                if res.get("ok"):
                    print(json.dumps({"ok": True, "pid": proc.pid, "ping": res, "log": str(log_path)}))
                    return
            except TimeoutError as e:
                last_err = str(e)
            time.sleep(0.5)
    finally:
        stop_ev.set()
        bg.join(timeout=1.0)
        lf.close()

    _kill_pid(proc.pid)
    sys.exit(f"agent_ctl: timed out waiting for ping ({last_err}); see {log_path}")


def cmd_send(a: argparse.Namespace) -> None:
    s = _load_session(a.work_dir.resolve())
    ctl_dir = Path(s["ctl_dir"])
    cmd_str = " ".join(a.command)
    # Normalize screenshot path to absolute path with forward slashes so cwd never matters.
    if a.command and a.command[0] == "screenshot" and len(a.command) >= 2:
        shot = Path(" ".join(a.command[1:])).resolve()
        shot.parent.mkdir(parents=True, exist_ok=True)
        cmd_str = f"screenshot {shot.as_posix()}"
    elif a.command and a.command[0] in ("burst", "watch_start") and len(a.command) >= 2:
        target = a.command[1].strip('"')
        rest = " ".join(a.command[2:])
        cmd_str = f'{a.command[0]} "{target}"' + (f" {rest}" if rest else "")
    res = _send_raw(ctl_dir, cmd_str, timeout=a.timeout)
    print(json.dumps(res))
    if not res.get("ok"):
        sys.exit(1)


def cmd_load_save(a: argparse.Namespace) -> None:
    s = _load_session(a.work_dir.resolve())
    ctl_dir = Path(s["ctl_dir"])
    deadline = time.time() + a.timeout
    while time.time() < deadline:
        res = _send_raw(ctl_dir, "ping", timeout=5.0)
        if res.get("world_ms", -1) > 0:
            time.sleep(2.0)
            res2 = _send_raw(ctl_dir, "ping", timeout=5.0)
            print(json.dumps({"ok": True, "loaded": True, "ping": res2}))
            return
        _send_raw(ctl_dir, "press A 150", timeout=5.0)
        time.sleep(2.0)
    sys.exit(f"agent_ctl: world clock did not start within {a.timeout:.0f}s")


def cmd_stop(a: argparse.Namespace) -> None:
    work_dir = a.work_dir.resolve()
    s = _load_session(work_dir)
    ctl_dir = Path(s["ctl_dir"])
    pid = int(s["pid"])
    prof_dir = Path(s["profile_dir"])

    if _pid_alive(pid):
        try:
            _send_raw(ctl_dir, "quit", timeout=5.0)
        except TimeoutError:
            pass
        deadline = time.time() + 8.0
        while time.time() < deadline and _pid_alive(pid):
            time.sleep(0.25)
        if _pid_alive(pid):
            _kill_pid(pid)
            time.sleep(0.5)

    if prof_dir.exists():
        shutil.rmtree(prof_dir, ignore_errors=True)
    for f in (ctl_dir / "cmd.txt", ctl_dir / "resp.json"):
        f.unlink(missing_ok=True)
    print(json.dumps({"ok": True, "stopped_pid": pid, "alive": _pid_alive(pid)}))


def main() -> None:
    ap = argparse.ArgumentParser(description="Live remote-control CLI for TotK-Overhaul")
    sub = ap.add_subparsers(dest="sub", required=True)

    p_l = sub.add_parser("launch", help="Launch isolated background instance")
    p_l.add_argument("--work-dir", type=Path, required=True)
    p_l.add_argument("--exe", type=Path, default=ROOT / "run" / "totk-overhaul.exe")
    p_l.add_argument("--save-from", type=Path, default=ROOT / "run" / "profile")
    p_l.add_argument("--slot", help="Optional save slot name (e.g. slot_01) to load exclusively in the scratch copy")
    p_l.add_argument("--timeout", type=float, default=60.0)
    p_l.add_argument("--env", action="append", default=[], metavar="K=V")
    p_l.set_defaults(func=cmd_launch)

    p_s = sub.add_parser("send", help="Send a live command")
    p_s.add_argument("--work-dir", type=Path, required=True)
    p_s.add_argument("--timeout", type=float, default=20.0)
    p_s.add_argument("command", nargs=argparse.REMAINDER)
    p_s.set_defaults(func=cmd_send)

    p_ls = sub.add_parser("load-save", help="Press A until world clock starts")
    p_ls.add_argument("--work-dir", type=Path, required=True)
    p_ls.add_argument("--timeout", type=float, default=90.0)
    p_ls.set_defaults(func=cmd_load_save)

    p_st = sub.add_parser("stop", help="Quit game cleanly and delete scratch profile")
    p_st.add_argument("--work-dir", type=Path, required=True)
    p_st.set_defaults(func=cmd_stop)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
