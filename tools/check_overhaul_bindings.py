#!/usr/bin/env python3
"""Overhaul descriptor-binding checker (audit F2-class drift guard).

Verifies that every overhaul shader's layout(binding=N) declarations match
the compact type strings in vk_overhaul.c's kPipes table (S = combined image
sampler, I = storage image, B = storage buffer, U = uniform buffer; index =
binding). A mismatch means the descriptor set layout the host creates does
not match what the pipeline expects -- undefined behaviour that drivers
usually tolerate silently (the local-exposure rgba16f vs B10G11R11 format
bug survived exactly this way).

Also asserts storage-image format qualifiers: scene writers must declare
r11f_g11f_b10f (the lit-scene format); anything else bound to the scene
target is flagged.

Usage: python tools/check_overhaul_bindings.py [--verbose]
Exit code 0 = all match, 1 = drift found.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERBOSE = "--verbose" in sys.argv

# Scene-writing storage-image bindings (shader -> binding index). Only these
# must declare r11f_g11f_b10f; other storage images in the same shaders
# (temporal histories, masks) legitimately use other formats.
SCENE_BINDINGS = {
    "composite": 1, "local_exposure": 1, "water_apply": 5, "dof": 1,
    "vfx_apply": 6, "motes_draw": 1,
}


def host_types() -> dict:
    vk = (ROOT / "runtime" / "vk_overhaul.c").read_text(encoding="utf-8")
    return {name: types for types, name in
            re.findall(r'\{\s*"([SUBI]+)",\s*overhaul_(\w+)_spv', vk)}


def shader_bindings(name: str) -> dict:
    src = ROOT / "runtime" / "shaders" / f"overhaul_{name}.comp"
    txt = src.read_text(encoding="utf-8")
    txt = re.sub(r"OVERHAUL_GICAM_PREFIX\((\d+)\)",
                 r"layout(binding = \1, std140) uniform GiCam {", txt)
    txt = re.sub(r"//[^\n]*", "", txt)
    binds = {}
    fmts = {}
    # GLSL declarations here are `uniform sampler2D x`, `uniform image2D x`,
    # `readonly buffer B { ... }`, or `uniform Block { ... }` (UBO). Match the
    # leading `uniform` keyword if present, then classify by the TYPE token.
    pat = re.compile(
        r"layout\(binding\s*=\s*(\d+)([^)]*)\)\s*"
        r"(?:uniform\s+)?"
        r"((?:readonly\s+|writeonly\s+|coherent\s+|volatile\s+|restrict\s+)*)"
        r"(sampler2D|samplerCube|image2DArray|image2D|buffer\b|\w+)")
    for m in pat.finditer(txt):
        n = int(m.group(1))
        qual = m.group(2)
        typ = m.group(4)
        if typ in ("sampler2D", "samplerCube"):
            kind = "S"
        elif typ in ("image2D", "image2DArray"):
            kind = "I"
            fm = re.search(r"\b(rgba16f|r11f_g11f_b10f|rgba8|rg32f|r32f)\b", qual)
            fmts[n] = fm.group(1) if fm else "(none)"
        elif typ == "buffer":
            kind = "B"
        else:
            kind = "U"
        if n in binds and binds[n] != kind:
            print(f"  !! {name}: binding {n} declared twice with different kinds")
        binds[n] = kind
    return binds, fmts


def main() -> int:
    hosts = host_types()
    bad = 0
    for name, types in sorted(hosts.items()):
        binds, fmts = shader_bindings(name)
        exp = {i: c for i, c in enumerate(types)}
        if binds == exp:
            if VERBOSE:
                print(f"OK   {name:18s} {types}")
        else:
            bad += 1
            width = max(len(types), (max(binds) + 1) if binds else 0)
            got = "".join(binds.get(i, ".") for i in range(width))
            print(f"DRIFT {name:18s} host={types:<16s} shader={got}")
            for i in range(width):
                h, s = exp.get(i), binds.get(i)
                if h != s:
                    print(f"      binding {i}: host={h} shader={s}")
        if name in SCENE_BINDINGS:
            n = SCENE_BINDINGS[name]
            f = fmts.get(n, "(missing)")
            if f != "r11f_g11f_b10f":
                bad += 1
                print(f"FORMAT {name}: scene binding {n} declares {f}, "
                      f"expected r11f_g11f_b10f (lit-scene format)")
    if bad:
        print(f"\ncheck_overhaul_bindings: {bad} problem(s)")
        return 1
    print(f"check_overhaul_bindings: all {len(hosts)} shaders match host layouts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
