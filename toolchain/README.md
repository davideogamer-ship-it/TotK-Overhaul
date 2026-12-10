# toolchain/ — downloaded shader tools (gitignored, do not commit binaries)

This directory holds locally downloaded shader-compiler binaries so shader
rebuilds work without a system MSYS2/Vulkan SDK install. Everything here is
gitignored (`/toolchain/` in `.gitignore`); only this README is tracked.

## What's here

| Path | What |
|---|---|
| `glslang/bin/glslang.exe`, `glslangValidator.exe` | glslang 16.7.0 (MSYS2 UCRT64 `mingw-w64-ucrt-x86_64-glslang`) |
| `glslang/bin/*.dll` | Runtime DLLs glslang needs (`glslang.dll`, `SPIRV.dll`, `libwinpthread-1.dll`, SPIRV-Tools DLLs) |
| `spirv-tools/bin/spirv-dis.exe` | SPIRV-Tools 1.4.363 (`spirv-dis`, `spirv-val`, `spirv-as`, `spirv-opt`, …) |

## Why this exists

The build scripts resolve compilers in this order: `$GLSLANG`/`$GLSLC` env vars,
then PATH, then MSYS2 UCRT64 (`C:\msys64\ucrt64\bin`), then this directory.
`tools/build_overhaul_shaders.py` and `tools/build_shaders.py` both fall back
here automatically, so no env setup is needed on this machine.

Verified 2026-12-10: all 13 overhaul shaders recompile word-identical to the
committed `runtime/overhaul_*_spv.h` headers, and `spirv-val --target-env
vulkan1.3` passes on each.

## Re-fetching (if this directory is wiped)

Download the `.pkg.tar.zst` files from <https://repo.msys2.org/mingw/ucrt64/>
and extract `ucrt64/bin/*`:

- `mingw-w64-ucrt-x86_64-glslang-16.7.0-1-any.pkg.tar.zst` → `glslang/bin/`
  (plus `libwinpthread-1.dll` from `mingw-w64-ucrt-x86_64-libwinpthread-git-*`,
  and `libSPIRV-Tools*.dll` from the spirv-tools package below)
- `mingw-w64-ucrt-x86_64-spirv-tools-3~1.4.363.0-1-any.pkg.tar.zst` → `spirv-tools/bin/`

Note: `C:\msys64` itself is not installed on this machine, and the sibling
WhiteRecomp tree's `tools/glslang/bin/glslang.exe` is the MSVC build of the
same version — either works.
