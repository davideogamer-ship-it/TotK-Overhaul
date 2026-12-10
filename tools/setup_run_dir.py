#!/usr/bin/env python3
"""Set up an isolated runtime staging folder at TotK-Overhaul/run/.

Leaves F:\\Games\\TOTK (including saves in profile/ and totk.ini) 100% untouched:
  - Directory junctions (mklink /J) for read-only asset folders (exefs, romfs, romfs-patches*)
  - Copies totk-overhaul.exe, totk.ini, profile/ (saves), DLLs, and shader/pipeline caches
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = REPO_ROOT / "run"
BUILD_EXE = REPO_ROOT / "build" / "totk-overhaul.exe"
TOTK_SRC = Path(r"F:\Games\TOTK")

JUNCTION_DIRS = [
    "exefs",
    "romfs",
    "romfs-patches",
    "romfs-patches-pc",
    "romfs-patches-xbox",
    "romfs-patches-xbox-label",
    "romfs-patches-playstation",
    "romfs-patches-playstation-xbox",
]

COPY_FILES = [
    "SDL3.dll",
    "libopus-0.dll",
    "nvngx_dlss.dll",
    "totk_xlate.exe",
    "totk_xlate.id",
    "totk-install.json",
    "romfs-index.bin",
    "seed-programs.bin",
    "seed-answers.bin",
    "shader-prepared.bin",
    "shader-programs.bin",
    "shader-answers.bin",
    "pipeline-keys.bin",
    "pipeline-cache.bin",
]


def ensure_junction(link: Path, target: Path) -> None:
    if link.exists() or link.is_symlink():
        return
    if not target.is_dir():
        return
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, stdout=subprocess.DEVNULL)
    print(f"[junction] {link.name} -> {target}")


def copy_if_missing_or_newer(src: Path, dst: Path) -> None:
    if not src.is_file():
        return
    if dst.is_file() and dst.stat().st_size == src.stat().st_size and int(dst.stat().st_mtime) == int(src.stat().st_mtime):
        return
    shutil.copy2(src, dst)
    print(f"[copy] {dst.name} ({src.stat().st_size / (1024 * 1024):.1f} MiB)")


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "mods").mkdir(exist_ok=True)
    (RUN_DIR / "logs").mkdir(exist_ok=True)
    (RUN_DIR / "shader-cache").mkdir(exist_ok=True)

    for d in JUNCTION_DIRS:
        ensure_junction(RUN_DIR / d, TOTK_SRC / d)

    for f in COPY_FILES:
        copy_if_missing_or_newer(TOTK_SRC / f, RUN_DIR / f)

    # Copy totk.ini only if missing so user dev tweaks in run/totk.ini are preserved
    ini_dst = RUN_DIR / "totk.ini"
    if not ini_dst.is_file() and (TOTK_SRC / "totk.ini").is_file():
        shutil.copy2(TOTK_SRC / "totk.ini", ini_dst)
        print("[copy] totk.ini (isolated copy)")

    # Copy profile/ (saves) once so dev runs never touch F:\Games\TOTK\profile
    prof_dst = RUN_DIR / "profile"
    if not prof_dst.is_dir() and (TOTK_SRC / "profile").is_dir():
        shutil.copytree(TOTK_SRC / "profile", prof_dst)
        print("[copy] profile/ (isolated save copy)")

    # Copy shader-cache files (read-only from F:\Games\TOTK) so first launch has zero cold-compile stutter
    sc_src = TOTK_SRC / "shader-cache"
    sc_dst = RUN_DIR / "shader-cache"
    if sc_src.is_dir():
        copied_sc = 0
        for f in sc_src.rglob("*"):
            if f.is_file():
                rel = f.relative_to(sc_src)
                dst_f = sc_dst / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                if not (dst_f.is_file() and dst_f.stat().st_size == f.stat().st_size and int(dst_f.stat().st_mtime) == int(f.stat().st_mtime)):
                    shutil.copy2(f, dst_f)
                    copied_sc += 1
        if copied_sc:
            print(f"[copy] shader-cache/ ({copied_sc} files synced)")

    # Always refresh totk-overhaul.exe from build/
    if BUILD_EXE.is_file():
        copy_if_missing_or_newer(BUILD_EXE, RUN_DIR / "totk-overhaul.exe")

    print(f"setup_run_dir: ready -> {RUN_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
