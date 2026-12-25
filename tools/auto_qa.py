#!/usr/bin/env python3
"""Automated QA runner for TotK-Overhaul built on tools/agent_ctl.py.

Pure-Python pixel spike analysis, A/B diff heatmaps (PIL + numpy, 0 VRAM),
and log/NaN telemetry parsing. Never modifies totk.ini or run/profile.

Subcommands:
  b9    --work-dir <dir> [--duration 60]
  sweep --work-dir <dir>
  all   --work-dir <dir> [--duration 60]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
AGENT_CTL = ROOT / "tools" / "agent_ctl.py"


def _run_ctl(*args: str, check: bool = True) -> dict:
    cmd = [sys.executable, str(AGENT_CTL), *args]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"agent_ctl failed ({p.returncode}): {' '.join(args)}\n{p.stdout}\n{p.stderr}")
    out = (p.stdout or "").strip().splitlines()
    if out:
        try:
            return json.loads(out[-1])
        except json.JSONDecodeError:
            return {"ok": p.returncode == 0, "raw": p.stdout}
    return {"ok": p.returncode == 0, "raw": p.stderr}


def _launch(work_dir: Path, extra_env: list[str] | None = None) -> dict:
    args = ["launch", "--work-dir", str(work_dir)]
    for kv in extra_env or []:
        args.extend(["--env", kv])
    return _run_ctl(*args)


def _send(work_dir: Path, *parts: str, timeout: float = 25.0) -> dict:
    return _run_ctl("send", "--work-dir", str(work_dir), "--timeout", str(timeout), *parts)


def _stop(work_dir: Path) -> dict:
    return _run_ctl("stop", "--work-dir", str(work_dir), check=False)


def _load_save_fast(work_dir: Path, timeout: float = 90.0, settle_s: float = 0.0, min_world_ms: int = 0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = _send(work_dir, "ping", timeout=10.0)
        if res.get("world_ms", -1) >= min_world_ms:
            if settle_s > 0:
                time.sleep(settle_s)
                res = _send(work_dir, "ping", timeout=10.0)
            return res
        if res.get("world_ms", -1) < 0:
            _send(work_dir, "press", "A", "150", timeout=10.0)
            time.sleep(2.0)
        else:
            time.sleep(0.25)
    raise TimeoutError(f"world clock did not reach {min_world_ms}ms within {timeout:.0f}s")


def _image_diff(path_a: Path, path_b: Path, out_heatmap: Path, amplify: float = 6.0) -> dict:
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        return {"error": f"shape mismatch: {a.shape} vs {b.shape}"}
    diff = np.abs(a - b)
    mae = float(diff.mean())
    mse = float(((a - b) ** 2).mean())
    psnr = float("inf") if mse == 0.0 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    max_diff = float(diff.max())
    pct_over_5 = float((diff.max(axis=2) > 5.0).mean() * 100.0)
    pct_over_20 = float((diff.max(axis=2) > 20.0).mean() * 100.0)

    mag = np.clip(diff.mean(axis=2) * amplify, 0.0, 255.0)
    heat = np.zeros((*mag.shape, 3), dtype=np.uint8)
    heat[..., 0] = np.clip(mag * 1.5, 0, 255).astype(np.uint8)
    heat[..., 1] = np.clip((mag - 85.0) * 1.8, 0, 255).astype(np.uint8)
    heat[..., 2] = np.clip((mag - 170.0) * 3.0, 0, 255).astype(np.uint8)
    out_heatmap.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heat, mode="RGB").save(out_heatmap)

    return {
        "a": path_a.name,
        "b": path_b.name,
        "heatmap": out_heatmap.name,
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "psnr_db": None if math.isinf(psnr) else round(psnr, 2),
        "max_diff": round(max_diff, 1),
        "pct_px_gt_5": round(pct_over_5, 3),
        "pct_px_gt_20": round(pct_over_20, 3),
    }


def _parse_log(log_path: Path) -> dict:
    info: dict = {
        "fatal_lines": [],
        "error_lines": [],
        "hdr_lines": [],
        "dlss_features": [],
        "frametime_lines": [],
        "waits_lines": [],
        "pipeline_lines": [],
        "version": None,
        "overhaul_lines": [],
    }
    if not log_path.exists():
        return info
    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "version: TotK Recomp" in raw:
            info["version"] = raw.strip()
        if "FATAL" in raw or "access violation" in raw.lower():
            info["fatal_lines"].append(raw.strip())
        elif "[host] ERROR" in raw or "ERROR:" in raw or "device lost" in raw.lower():
            info["error_lines"].append(raw.strip())
        if "hdr:" in raw and ("tonemap" in raw or "swapchain" in raw or "FSR" in raw):
            info["hdr_lines"].append(raw.strip())
        if "dlaa: DLSS feature created" in raw or "dlaa: DLSS preset" in raw:
            info["dlss_features"].append(raw.strip())
        if "frametime:" in raw:
            info["frametime_lines"].append(raw.strip())
        if "waits: at frame" in raw:
            info["waits_lines"].append(raw.strip())
        if "pipelines built" in raw or "draws skipped" in raw or "pipe_skip" in raw or "prebuild" in raw:
            info["pipeline_lines"].append(raw.strip())
        if "vk_overhaul:" in raw and ("error" in raw.lower() or "fail" in raw.lower() or "warn" in raw.lower() or "auto preset" in raw.lower()):
            info["overhaul_lines"].append(raw.strip())
    return info


def _parse_dump_nans(dump_dir: Path) -> dict:
    images_txt = dump_dir / "images.txt"
    if not images_txt.exists():
        return {"present": False}
    lines = images_txt.read_text(encoding="utf-8", errors="replace").splitlines()
    nan_hits = []
    inf_hits = []
    nan_re = re.compile(r"\bnan\s+(\d+)\b", re.IGNORECASE)
    inf_re = re.compile(r"\binf\s+(\d+)\b", re.IGNORECASE)
    for ln in lines:
        m = nan_re.search(ln)
        if m and int(m.group(1)) > 0:
            nan_hits.append(ln.strip())
        mi = inf_re.search(ln)
        if mi and int(mi.group(1)) > 0:
            inf_hits.append(ln.strip())
    return {
        "present": True,
        "entries": len(lines),
        "nan_count": len(nan_hits),
        "nan_hits": nan_hits[:20],
        "inf_count": len(inf_hits),
        "inf_hits": inf_hits[:20],
    }


def _parse_watch_csv(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {"present": False}
    rows = []
    spikes = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
            if row.get("spike") == "1":
                spikes.append({
                    "frame": int(row["frame"]),
                    "world_ms": int(row["world_ms"]),
                    "mean_luma": float(row["mean_luma"]),
                    "dark_pct": float(row["dark_pct"]),
                    "max_tile_drop": float(row["max_tile_drop"]),
                })
    lumas = [float(r["mean_luma"]) for r in rows] if rows else []
    tile_drops = [float(r["max_tile_drop"]) for r in rows] if rows else []
    return {
        "present": True,
        "rows": len(rows),
        "spike_rows": len(spikes),
        "spikes": spikes[:25],
        "luma_min": round(min(lumas), 3) if lumas else None,
        "luma_max": round(max(lumas), 3) if lumas else None,
        "max_tile_drop": round(max(tile_drops), 3) if tile_drops else None,
    }


def run_b9(work_dir: Path, duration: int, pan: bool = False, extra_env: list[str] | None = None) -> dict:
    work_dir = work_dir.resolve()
    watch_dir = work_dir / "b9_watch"
    report: dict = {
        "mode": "b9",
        "work_dir": str(work_dir),
        "duration_s": duration,
        "pan": pan,
        "extra_env": extra_env or [],
        "stats_samples": [],
    }
    launched = False
    try:
        report["launch"] = _launch(work_dir, extra_env=extra_env)
        launched = True
        # Wait past the initial loading-screen black wipe (world_ms >= 2000).
        report["loaded"] = _load_save_fast(work_dir, timeout=90.0, settle_s=0.0, min_world_ms=2000)
        # Start watching with quoted path for spaces.
        report["watch_start"] = _send(work_dir, "watch_start", f'"{watch_dir.as_posix()}"', "14.0", "0.06", "28.0")
        t_end = time.time() + duration
        next_stat = time.time() + 10.0
        next_pan = time.time() + 6.0
        pan_moves = [
            ("stick", "RSTICK", "20000", "0", "900"),
            ("stick", "RSTICK", "-20000", "0", "900"),
            ("stick", "RSTICK", "0", "14000", "700"),
            ("stick", "LSTICK", "0", "18000", "900"),
            ("stick", "RSTICK", "22000", "0", "1000"),
            ("stick", "RSTICK", "0", "-14000", "700"),
        ]
        pan_idx = 0
        while time.time() < t_end:
            time.sleep(1.0)
            now = time.time()
            if pan and now >= next_pan:
                mv = pan_moves[pan_idx % len(pan_moves)]
                _send(work_dir, *mv)
                pan_idx += 1
                next_pan = now + 8.0
            if now >= next_stat:
                report["stats_samples"].append(_send(work_dir, "stats"))
                next_stat = now + 10.0
        report["watch_stop"] = _send(work_dir, "watch_stop")
        report["final_stats"] = _send(work_dir, "stats")
    finally:
        if launched:
            report["stop"] = _stop(work_dir)

    report["watch_csv"] = _parse_watch_csv(watch_dir / "watch.csv")
    report["saved_spike_files"] = sorted(p.name for p in watch_dir.glob("spike_*.png")) if watch_dir.exists() else []
    report["log"] = _parse_log(work_dir / "totk.log")

    out = work_dir / "b9_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "report": str(out),
        "frames_checked": report.get("watch_stop", {}).get("frames_checked"),
        "spikes_found": report.get("watch_stop", {}).get("spikes_found"),
        "spike_rows": report["watch_csv"].get("spike_rows"),
        "max_tile_drop": report["watch_csv"].get("max_tile_drop"),
        "fatal": len(report["log"]["fatal_lines"]),
        "errors": len(report["log"]["error_lines"]),
    }, indent=2))
    return report


def run_v5v6(work_dir: Path) -> dict:
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"mode": "v5v6", "work_dir": str(work_dir), "steps": {}}
    launched = False
    try:
        report["launch"] = _launch(work_dir)
        launched = True
        report["loaded"] = _load_save_fast(work_dir, timeout=90.0, settle_s=2.0)

        before = _send(work_dir, "stats")
        report["steps"]["before"] = before

        # V5: Force budget tight (1.00 ms) so Ultra (~2.9 ms) steps down within ~60 frames.
        _send(work_dir, "set", "TOTK_OVERHAUL_AUTO_BUDGET", "100")
        _send(work_dir, "set", "TOTK_OVERHAUL_AUTO_PRESET", "1")
        time.sleep(5.0)
        after_v5 = _send(work_dir, "stats")
        report["steps"]["v5_after"] = after_v5
        _send(work_dir, "set", "TOTK_OVERHAUL_AUTO_PRESET", "0")
        _send(work_dir, "set", "TOTK_OVERHAUL_PRESET", "2")
        time.sleep(0.5)

        # V6: Switch apply_mode to staged (0), verify stats mirror it, restore immediate (1).
        _send(work_dir, "set", "TOTK_OVERHAUL_APPLY_MODE", "0")
        time.sleep(0.5)
        after_v6 = _send(work_dir, "stats")
        report["steps"]["v6_staged"] = after_v6
        _send(work_dir, "set", "TOTK_OVERHAUL_APPLY_MODE", "1")
        time.sleep(0.5)
        report["steps"]["restored"] = _send(work_dir, "stats")

        report["v5_pass"] = bool(after_v5.get("preset_auto") == 1 and after_v5.get("preset_auto_cur", 99) < before.get("overhaul_preset", 2))
        report["v6_pass"] = bool(after_v6.get("apply_mode") == 0)
    finally:
        if launched:
            report["stop"] = _stop(work_dir)

    report["log"] = _parse_log(work_dir / "totk.log")
    out = work_dir / "v5v6_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "report": str(out),
        "v5_pass": report.get("v5_pass"),
        "v6_pass": report.get("v6_pass"),
        "v5_after": {k: report["steps"].get("v5_after", {}).get(k) for k in ("overhaul_preset", "preset_auto", "preset_auto_cur", "preset_auto_ms")},
        "v6_staged": {k: report["steps"].get("v6_staged", {}).get(k) for k in ("apply_mode", "overhaul_preset")},
        "fatal": len(report["log"]["fatal_lines"]),
        "errors": len(report["log"]["error_lines"]),
    }, indent=2))
    return report


def run_sweep(work_dir: Path) -> dict:
    work_dir = work_dir.resolve()
    shots = work_dir / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    report: dict = {"mode": "sweep", "work_dir": str(work_dir), "steps": {}, "diffs": {}}
    launched = False
    try:
        report["launch"] = _launch(work_dir)
        launched = True
        report["loaded"] = _load_save_fast(work_dir, timeout=90.0, settle_s=2.5)

        # 1. B1 / V1: Normal vs Overhaul OFF vs Debug 16 (SunVis)
        report["steps"]["normal_stats"] = _send(work_dir, "stats")
        report["steps"]["normal_shot"] = _send(work_dir, "screenshot", (shots / "normal.png").as_posix())

        _send(work_dir, "set", "TOTK_OVERHAUL", "0")
        time.sleep(1.0)
        report["steps"]["overhaul_off_stats"] = _send(work_dir, "stats")
        report["steps"]["overhaul_off_shot"] = _send(work_dir, "screenshot", (shots / "overhaul_off.png").as_posix())

        _send(work_dir, "set", "TOTK_OVERHAUL", "1")
        _send(work_dir, "set", "TOTK_OVERHAUL_DEBUG", "16")
        time.sleep(1.0)
        report["steps"]["debug16_stats"] = _send(work_dir, "stats")
        report["steps"]["debug16_shot"] = _send(work_dir, "screenshot", (shots / "debug16_sunvis.png").as_posix())

        _send(work_dir, "set", "TOTK_OVERHAUL_DEBUG", "0")
        time.sleep(0.5)

        # 2. V7: DLAA <-> Quality live switch + Debug 15 + NaN pass dump
        report["steps"]["dlaa_stats"] = _send(work_dir, "stats")
        report["steps"]["dlaa_shot"] = _send(work_dir, "screenshot", (shots / "dlaa.png").as_posix())

        _send(work_dir, "set", "TOTK_DLSS", "quality")
        time.sleep(2.5)
        report["steps"]["quality_stats"] = _send(work_dir, "stats")
        report["steps"]["quality_shot"] = _send(work_dir, "screenshot", (shots / "dlss_quality.png").as_posix())

        _send(work_dir, "set", "TOTK_OVERHAUL_DEBUG", "15")
        time.sleep(0.8)
        report["steps"]["debug15_shot"] = _send(work_dir, "screenshot", (shots / "debug15_quality.png").as_posix())

        _send(work_dir, "set", "TOTK_OVERHAUL_DEBUG", "0")
        time.sleep(0.5)
        report["steps"]["dump"] = _send(work_dir, "dump", "2")
        time.sleep(4.5)

        _send(work_dir, "set", "TOTK_DLSS", "dlaa")
        time.sleep(2.5)
        report["steps"]["dlaa_return_stats"] = _send(work_dir, "stats")
        report["steps"]["dlaa_return_shot"] = _send(work_dir, "screenshot", (shots / "dlaa_return.png").as_posix())

        # 3. V5 / V6: Staged apply-mode & auto-preset (non-destructive)
        _send(work_dir, "set", "TOTK_OVERHAUL_APPLY_MODE", "0")
        time.sleep(0.5)
        report["steps"]["v6_staged_stats"] = _send(work_dir, "stats")
        _send(work_dir, "set", "TOTK_OVERHAUL_AUTO_PRESET", "1")
        time.sleep(0.8)
        report["steps"]["v5_autopreset_stats"] = _send(work_dir, "stats")
        _send(work_dir, "set", "TOTK_OVERHAUL_AUTO_PRESET", "0")
        _send(work_dir, "set", "TOTK_OVERHAUL_APPLY_MODE", "1")
    finally:
        if launched:
            report["stop"] = _stop(work_dir)

    if (shots / "normal.png").exists() and (shots / "overhaul_off.png").exists():
        report["diffs"]["overhaul_ab"] = _image_diff(
            shots / "normal.png", shots / "overhaul_off.png", shots / "diff_overhaul_ab.png"
        )
    if (shots / "dlaa.png").exists() and (shots / "dlaa_return.png").exists():
        report["diffs"]["dlaa_return"] = _image_diff(
            shots / "dlaa.png", shots / "dlaa_return.png", shots / "diff_dlaa_return.png"
        )

    report["dump_nans"] = _parse_dump_nans(work_dir / "dump")
    report["log"] = _parse_log(work_dir / "totk.log")

    out = work_dir / "sweep_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "report": str(out),
        "overhaul_ab": report["diffs"].get("overhaul_ab"),
        "dlaa_return": report["diffs"].get("dlaa_return"),
        "dump_nans": {k: v for k, v in report["dump_nans"].items() if k in ("present", "entries", "nan_count", "inf_count")},
        "dlss_features": len(report["log"]["dlss_features"]),
        "fatal": len(report["log"]["fatal_lines"]),
        "errors": len(report["log"]["error_lines"]),
    }, indent=2))
    return report


def _dark_pct(path: Path, thresh: float = 12.0) -> float:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return round(float((luma < thresh).mean() * 100.0), 4)


def _crop_zoom(src: Path, dst: Path, box_frac: tuple[float, float, float, float], scale: int = 2) -> None:
    im = Image.open(src).convert("RGB")
    w, h = im.size
    box = (int(box_frac[0] * w), int(box_frac[1] * h), int(box_frac[2] * w), int(box_frac[3] * h))
    crop = im.crop(box)
    if scale > 1:
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.NEAREST)
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst)


def run_verify_v(work_dir: Path) -> dict:
    work_dir = work_dir.resolve()
    run_a = work_dir / "run_legacy"
    run_b = work_dir / "run_soft"
    shots = work_dir / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    report: dict = {"mode": "verify-v", "work_dir": str(work_dir), "steps": {}, "diffs": {}}

    # Run A: Legacy contact shadows (restart A/B)
    launched = False
    try:
        report["launch_a"] = _launch(run_a, extra_env=["TOTK_CONTACT_SOFT=0", "TOTK_FRAME_GEN=off"])
        launched = True
        report["loaded_a"] = _load_save_fast(run_a, timeout=90.0, min_world_ms=2500)
        _send(run_a, "stick", "RSTICK", "0", "-10000", "300")
        time.sleep(0.8)
        report["steps"]["v4_legacy_stats"] = _send(run_a, "stats")
        report["steps"]["v4_legacy_shot"] = _send(run_a, "screenshot", (shots / "v4_legacy.png").as_posix())
    finally:
        if launched:
            report["stop_a"] = _stop(run_a)

    # Run B: Soft contact shadows + V1 (night gate) + V3 (volumetric fog/Debug 5) + V2 (VFX occlusion)
    launched = False
    try:
        report["launch_b"] = _launch(run_b, extra_env=["TOTK_CONTACT_SOFT=1", "TOTK_FRAME_GEN=off"])
        launched = True
        report["loaded_b"] = _load_save_fast(run_b, timeout=90.0, min_world_ms=2500)
        _send(run_b, "stick", "RSTICK", "0", "-10000", "300")
        time.sleep(0.8)
        report["steps"]["v4_soft_stats"] = _send(run_b, "stats")
        report["steps"]["v4_soft_shot"] = _send(run_b, "screenshot", (shots / "v4_soft.png").as_posix())

        # V1: Night shadow gate 100 vs 0
        report["steps"]["v1_gate100_shot"] = _send(run_b, "screenshot", (shots / "v1_gate100.png").as_posix())
        _send(run_b, "set", "TOTK_OVERHAUL_SHADOW_GATE", "0")
        time.sleep(0.8)
        report["steps"]["v1_gate0_stats"] = _send(run_b, "stats")
        report["steps"]["v1_gate0_shot"] = _send(run_b, "screenshot", (shots / "v1_gate0.png").as_posix())
        _send(run_b, "set", "TOTK_OVERHAUL_SHADOW_GATE", "100")

        # V3: Volumetric fog 55 vs 0 + Debug 5
        _send(run_b, "stick", "RSTICK", "0", "12000", "350")
        time.sleep(0.8)
        report["steps"]["v3_fog55_shot"] = _send(run_b, "screenshot", (shots / "v3_fog55.png").as_posix())
        _send(run_b, "set", "TOTK_OVERHAUL_FOG", "0")
        time.sleep(0.8)
        report["steps"]["v3_fog0_shot"] = _send(run_b, "screenshot", (shots / "v3_fog0.png").as_posix())
        _send(run_b, "set", "TOTK_OVERHAUL_FOG", "55")
        _send(run_b, "set", "TOTK_OVERHAUL_DEBUG", "5")
        time.sleep(0.8)
        report["steps"]["v3_debug5_shot"] = _send(run_b, "screenshot", (shots / "v3_debug5_volfog.png").as_posix())
        _send(run_b, "set", "TOTK_OVERHAUL_DEBUG", "0")

        # V2: VFX occlusion 100 vs 0
        _send(run_b, "set", "TOTK_OVERHAUL_VFX_OCCL", "100")
        time.sleep(0.6)
        report["steps"]["v2_occl100_stats"] = _send(run_b, "stats")
        report["steps"]["v2_occl100_shot"] = _send(run_b, "screenshot", (shots / "v2_occl100.png").as_posix())
        _send(run_b, "set", "TOTK_OVERHAUL_VFX_OCCL", "0")
        time.sleep(0.6)
        report["steps"]["v2_occl0_stats"] = _send(run_b, "stats")
        report["steps"]["v2_occl0_shot"] = _send(run_b, "screenshot", (shots / "v2_occl0.png").as_posix())
        _send(run_b, "set", "TOTK_OVERHAUL_VFX_OCCL", "100")
    finally:
        if launched:
            report["stop_b"] = _stop(run_b)

    pairs = [
        ("v4_contact_soft", "v4_legacy.png", "v4_soft.png", "diff_v4_contact_soft.png", 8.0),
        ("v1_night_gate", "v1_gate100.png", "v1_gate0.png", "diff_v1_night_gate.png", 8.0),
        ("v3_fog", "v3_fog55.png", "v3_fog0.png", "diff_v3_fog.png", 8.0),
        ("v2_vfx_occl", "v2_occl100.png", "v2_occl0.png", "diff_v2_vfx_occl.png", 8.0),
    ]
    for key, fa, fb, fheat, amp in pairs:
        pa, pb = shots / fa, shots / fb
        if pa.exists() and pb.exists():
            report["diffs"][key] = _image_diff(pa, pb, shots / fheat, amplify=amp)

    if (shots / "v4_legacy.png").exists() and (shots / "v4_soft.png").exists():
        feet_box = (0.38, 0.56, 0.62, 0.90)
        _crop_zoom(shots / "v4_legacy.png", shots / "v4_legacy_feet.png", feet_box, scale=2)
        _crop_zoom(shots / "v4_soft.png", shots / "v4_soft_feet.png", feet_box, scale=2)

    if (shots / "v1_gate100.png").exists() and (shots / "v1_gate0.png").exists():
        report["v1_dark_pct"] = {
            "gate100": _dark_pct(shots / "v1_gate100.png"),
            "gate0": _dark_pct(shots / "v1_gate0.png"),
        }

    report["log_a"] = _parse_log(run_a / "totk.log")
    report["log_b"] = _parse_log(run_b / "totk.log")

    out = work_dir / "verify_v_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "report": str(out),
        "diffs": {k: {"mae": v.get("mae"), "psnr_db": v.get("psnr_db"), "pct_gt_5": v.get("pct_px_gt_5")} for k, v in report["diffs"].items()},
        "v1_dark_pct": report.get("v1_dark_pct"),
        "fatal": len(report["log_a"]["fatal_lines"]) + len(report["log_b"]["fatal_lines"]),
        "errors": len(report["log_a"]["error_lines"]) + len(report["log_b"]["error_lines"]),
    }, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Automated QA runner for TotK-Overhaul")
    sub = ap.add_subparsers(dest="sub", required=True)

    p_b9 = sub.add_parser("b9", help="Watch first 60s after save load for 1-2 frame spikes (B9)")
    p_b9.add_argument("--work-dir", type=Path, required=True)
    p_b9.add_argument("--duration", type=int, default=60)
    p_b9.add_argument("--pan", action="store_true", help="Pan camera and walk gently during watch")
    p_b9.add_argument("--env", action="append", default=[], metavar="K=V")

    p_sw = sub.add_parser("sweep", help="Run B1/V1/V5/V6/V7 A/B + debug + NaN pass dump sweep")
    p_sw.add_argument("--work-dir", type=Path, required=True)

    p_v5 = sub.add_parser("v5v6", help="Verify V5 auto-preset step-down and V6 staged apply_mode")
    p_v5.add_argument("--work-dir", type=Path, required=True)

    p_vv = sub.add_parser("verify-v", help="Run V4/V1/V3/V2 A/B verification captures and diffs")
    p_vv.add_argument("--work-dir", type=Path, required=True)

    p_all = sub.add_parser("all", help="Run b9 then sweep")
    p_all.add_argument("--work-dir", type=Path, required=True)
    p_all.add_argument("--duration", type=int, default=60)

    a = ap.parse_args()
    if a.sub == "b9":
        run_b9(a.work_dir, a.duration, pan=a.pan, extra_env=a.env)
    elif a.sub == "sweep":
        run_sweep(a.work_dir)
    elif a.sub == "v5v6":
        run_v5v6(a.work_dir)
    elif a.sub == "verify-v":
        run_verify_v(a.work_dir)
    elif a.sub == "all":
        b9_r = run_b9(a.work_dir / "b9", a.duration)
        sw_r = run_sweep(a.work_dir / "sweep")
        summary = a.work_dir / "summary.json"
        summary.write_text(json.dumps({"b9": b9_r["watch_csv"], "diffs": sw_r["diffs"], "dump_nans": sw_r["dump_nans"]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
