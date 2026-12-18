#!/usr/bin/env python3
"""Isolated fast-relink build driver for TotK-Overhaul.

Compiles all runtime C/C++/RC sources from this repository into build/obj/rt/
and links them against the read-only prebuilt lifted-game .o files in
F:\\Games\\TOTK\\build-cache\\work\\build\\obj\\ without modifying F:\\Games\\TOTK.
"""

from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
RUNTIME = REPO_ROOT / "runtime"

TOTK_INSTALL = Path(r"F:\Games\TOTK")
KIT = TOTK_INSTALL / "build-kit"
LLVM_BIN = KIT / "llvm" / "bin"
NINJA = KIT / "bin" / "ninja.exe"
WORK_BUILD = TOTK_INSTALL / "build-cache" / "work" / "build"
WORK_GEN = TOTK_INSTALL / "build-cache" / "work" / "gen"
PGO_PROF = KIT / "data" / "pgo-v143.profdata"


def configure(install) -> None:
    """Point the build at an install folder (the installer passes the chosen install dir).
    The defaults stay the dev machine's F:\\Games\\TOTK, so the dev workflow is unchanged."""
    global TOTK_INSTALL, KIT, LLVM_BIN, NINJA, WORK_BUILD, WORK_GEN, PGO_PROF
    TOTK_INSTALL = Path(install)
    KIT = TOTK_INSTALL / "build-kit"
    LLVM_BIN = KIT / "llvm" / "bin"
    NINJA = KIT / "bin" / "ninja.exe"
    WORK_BUILD = TOTK_INSTALL / "build-cache" / "work" / "build"
    WORK_GEN = TOTK_INSTALL / "build-cache" / "work" / "gen"
    PGO_PROF = KIT / "data" / "pgo-v143.profdata"


def p(path: Path) -> str:
    return path.as_posix().replace(":", "$:").replace(" ", "$ ")


def q(path: Path) -> str:
    s = path.as_posix()
    return f'"{s}"' if " " in s else s


def other_os(name: str) -> bool:
    stem = name.rsplit(".", 1)[0]
    return stem.endswith("_sdl") or name == "linux.c"


def collect_runtime_sources() -> list[Path]:
    pats = (
        "*.c",
        "*.cpp",
        "platform/*.c",
        "*.rc",
        "ui/*.cpp",
        "third_party/imgui/*.cpp",
        "third_party/imgui/backends/*.cpp",
        "third_party/FidelityFX/sdk/src/shared/*.cpp",
        "third_party/FidelityFX/sdk/src/backends/vk/*.cpp",
        "third_party/FidelityFX/sdk/src/components/*/*.cpp",
    )
    return sorted(
        src for pat in pats for src in RUNTIME.glob(pat) if not other_os(src.name)
    )


def collect_lifted_objects() -> list[Path]:
    objs: list[Path] = []
    for sub in ("main", "subsdk0", "sdk"):
        objs.extend(sorted((WORK_BUILD / "obj" / sub).glob("*.o")))
    modules_o = WORK_BUILD / "obj" / "runtime" / "modules.o"
    if not modules_o.is_file():
        sys.exit(f"Missing prebuilt modules.o: {modules_o}")
    objs.append(modules_o)
    return objs


def ensure_overhaul_shaders() -> None:
    """Regenerate runtime/overhaul_*_spv.h when stale (headers are gitignored)."""
    import hashlib

    def src_hash(src):
        data = src.read_bytes().replace(bytes([13, 10]), bytes([10]))
        return hashlib.sha256(data).hexdigest()

    stale = []
    for src in sorted((RUNTIME / "shaders").glob("overhaul_*.comp")):
        hdr = RUNTIME / f"{src.stem}_spv.h"
        if not hdr.is_file() or ("// source sha256 " + src_hash(src)) not in hdr.read_text(encoding="utf-8"):
            stale.append(src)
    if not stale:
        return
    script = REPO_ROOT / "tools" / "build_overhaul_shaders.py"
    print(f"build_overhaul: regenerating {len(stale)} stale overhaul shader header(s)...")
    res = subprocess.run([sys.executable, str(script)], check=False)
    if res.returncode != 0:
        sys.exit(f"Shader header regeneration failed ({script}); fix the GLSL compiler setup and retry.")


def emit_ninja() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ninja_path = BUILD_DIR / "build.ninja"

    includes = [
        RUNTIME,
        RUNTIME / "third_party" / "streamline" / "include",
        WORK_GEN,
        WORK_BUILD,
        KIT / "runtime" / "deps" / "include",
        KIT / "runtime" / "deps" / "include" / "vma",
        RUNTIME / "third_party" / "imgui",
        RUNTIME / "third_party" / "FidelityFX" / "sdk" / "include",
        RUNTIME / "third_party" / "FidelityFX" / "sdk" / "src" / "backends" / "shared",
        RUNTIME / "third_party" / "FidelityFX" / "spirv",
    ]
    inc_flags = " ".join(f"-I {q(i)}" for i in includes)

    common_flags = (
        f"-O2 -g -Wall -fno-strict-aliasing -march=x86-64-v3 "
        f"-D_WIN32_WINNT=0x0A00 -DRT_CPU_LEVEL=3 "
        f"-fprofile-use={q(PGO_PROF)} "
        f"-Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date "
        f"-Wno-backend-plugin -mllvm -static-func-full-module-prefix=false "
        f"-resource-dir {q(KIT / 'llvm' / 'lib' / 'clang' / '23')} "
        f"--sysroot={q(KIT / 'llvm')} {inc_flags}"
    )

    ffx_extra = (
        f"-include ffx_compat.h "
        f"-I {q(RUNTIME / 'third_party' / 'FidelityFX')} "
        f"-I {q(RUNTIME / 'third_party' / 'FidelityFX' / 'sdk' / 'src' / 'shared')} -w"
    )

    libs = (
        f"-L {q(KIT / 'runtime' / 'deps' / 'lib')} "
        "-lpsapi -lbcrypt -luser32 -lgdi32 -ldwmapi -limm32 -lwinmm -lole32 "
        "-lshell32 -luuid -lvulkan-1 -lSDL3 -lopus -l:libvpx.a -l:libzstd.a "
        "-l:libc++.a -l:libc++abi.a -l:libunwind.a -l:libwinpthread.a"
    )

    lines = [
        "# Generated by tools/build_overhaul.py",
        "ninja_required_version = 1.10",
        f"cc = {q(LLVM_BIN / 'clang.exe')}",
        f"cxx = {q(LLVM_BIN / 'clang++.exe')}",
        f"windres = {q(LLVM_BIN / 'llvm-windres.exe')}",
        f"cflags = {common_flags}",
        f"cxxflags = {common_flags} -std=c++17",
        f"ffxflags = {common_flags} -std=c++17 {ffx_extra}",
        f"ldflags = -fuse-ld=lld -Wl,--stack,16777216 -resource-dir {q(KIT / 'llvm' / 'lib' / 'clang' / '23')} --sysroot={q(KIT / 'llvm')}",
        f"libs = {libs}",
        "",
        "rule cc_rt",
        "  command = $cc $cflags -MD -MF $out.d -c $in -o $out",
        "  deps = gcc",
        "  depfile = $out.d",
        "  description = CC $out",
        "",
        "rule cxx_rt",
        "  command = $cxx $cxxflags -MD -MF $out.d -c $in -o $out",
        "  deps = gcc",
        "  depfile = $out.d",
        "  description = CXX $out",
        "",
        "rule cxx_ffx",
        "  command = $cxx $ffxflags -MD -MF $out.d -c $in -o $out",
        "  deps = gcc",
        "  depfile = $out.d",
        "  description = FFX $out",
        "",
        "rule rc",
        f"  command = $windres -I {q(RUNTIME)} -O coff $in -o $out",
        "  description = RC $out",
        "",
        "rule link",
        "  command = $cc $ldflags @$out.rsp $libs -o $out",
        "  rspfile = $out.rsp",
        "  rspfile_content = $in_newline",
        "  description = LINK $out",
        "",
    ]

    rt_objs: list[Path] = []
    for src in collect_runtime_sources():
        rel = src.relative_to(RUNTIME)
        obj = BUILD_DIR / "obj" / "rt" / rel.with_suffix(".o")
        rt_objs.append(obj)
        if src.suffix == ".rc":
            rule = "rc"
        elif "FidelityFX" in rel.parts:
            rule = "cxx_ffx"
        elif src.suffix == ".cpp":
            rule = "cxx_rt"
        else:
            rule = "cc_rt"
        lines.append(f"build {p(obj)}: {rule} {p(src)}")

    lifted_objs = collect_lifted_objects()
    all_objs = " ".join(p(o) for o in (lifted_objs + rt_objs))
    exe_out = BUILD_DIR / "totk-overhaul.exe"
    lines.append("")
    lines.append(f"build {p(exe_out)}: link {all_objs}")
    lines.append(f"default {p(exe_out)}")

    ninja_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ninja_path


def check_overhaul_bindings() -> None:
    """Fail fast on host/shader descriptor drift (the F2-class bug the checker caught)."""
    script = REPO_ROOT / "tools" / "check_overhaul_bindings.py"
    res = subprocess.run([sys.executable, str(script)], check=False)
    if res.returncode != 0:
        sys.exit("build_overhaul: descriptor binding check failed; fix vk_overhaul.c kPipes or the shader layout() declarations.")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Isolated fast-relink build driver for TotK-Overhaul.")
    ap.add_argument("--install", default=str(TOTK_INSTALL),
                    help=r"install folder holding build-kit/ and build-cache/ (default: the dev machine's F:\Games\TOTK)")
    ap.add_argument("--work", default=None,
                    help="override work folder holding gen/ and build/ (keeps --install strictly read-only)")
    ap.add_argument("--out", default=None,
                    help="also copy the linked exe here (e.g. the install folder's totk-overhaul.exe)")
    args = ap.parse_args()
    configure(args.install)
    if args.work:
        global WORK_BUILD, WORK_GEN
        work = Path(args.work).resolve()
        WORK_GEN = work / "gen"
        WORK_BUILD = work / "build"
    t0 = time.perf_counter()
    ensure_overhaul_shaders()
    check_overhaul_bindings()
    emit_ninja()
    res = subprocess.run([str(NINJA), "-C", str(BUILD_DIR)], check=False)
    dt = time.perf_counter() - t0
    if res.returncode == 0:
        exe = BUILD_DIR / "totk-overhaul.exe"
        size_mb = exe.stat().st_size / (1024 * 1024)
        print(f"build_overhaul: OK in {dt:.2f}s -> {exe} ({size_mb:.1f} MiB)")
        if args.out:
            import shutil as _sh2
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                _sh2.copyfile(exe, out)
                print(f"build_overhaul: installed -> {out}")
            except OSError as e:
                print(f"build_overhaul: WARNING could not copy to {out}: {e}")
        # Deploy to run/ so the exe the user launches is never silently stale
        # (a Dec-10 run/ exe once masked a whole shadow feature set). Refuses
        # while the game is running (file locked) instead of corrupting it.
        import shutil as _sh
        dst = REPO_ROOT / "run" / "totk-overhaul.exe"
        try:
            _sh.copyfile(exe, dst)
            print(f"build_overhaul: deployed -> {dst}")
        except OSError as e:
            print(f"build_overhaul: WARNING could not deploy to {dst} ({e}); "
                  "is the game running? run/ still holds the previous build.")
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
