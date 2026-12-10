#!/usr/bin/env python3
"""Generate a complete numerical optical parameter diff between TotK and OoT Remake.

Writes docs/phase1-agl-optical-diff.md.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nintendo_formats import (
    AAMP_COLOR4F,
    AAMP_VEC2,
    AAMP_VEC3,
    AAMP_VEC4,
    AampList,
    ZstdCodec,
    aamp_crc32,
    build_crc_map_from_oot_agl,
    parse_aamp,
    parse_byml,
    parse_sarc,
    pascal_to_snake,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_MD = REPO_ROOT / "docs" / "phase1-agl-optical-diff.md"

TOTK_ROMFS = Path(r"F:\Games\TOTK\romfs")
OOT_ROMFS = Path(r"E:\Games\ZELDA OOT\LongshotLauncher-data\builds\stable\v3.2.0\romfs")


def flatten_aamp_params(lst: AampList, cmap: dict[int, str], prefix: str = "") -> dict[str, tuple[int, Any]]:
    out: dict[str, tuple[int, Any]] = {}
    for obj in lst.objects:
        oname = cmap.get(obj.name_hash, f"0x{obj.name_hash:08x}")
        for p in obj.params:
            pname = cmap.get(p.name_hash, f"0x{p.name_hash:08x}")
            key = f"{prefix}{oname}.{pname}" if prefix else f"{oname}.{pname}"
            out[key] = (p.ptype, p.value)
    for sub in lst.lists:
        sname = cmap.get(sub.name_hash, f"0x{sub.name_hash:08x}")
        out.update(flatten_aamp_params(sub, cmap, f"{prefix}{sname}/"))
    return out


def normalize_byml_val(val: Any) -> Any:
    if isinstance(val, dict):
        if set(val.keys()) == {"X", "Y"}:
            return (val["X"], val["Y"])
        if set(val.keys()) == {"X", "Y", "Z"}:
            return (val["X"], val["Y"], val["Z"])
        if set(val.keys()) == {"R", "G", "B", "A"}:
            return (val["R"], val["G"], val["B"], val["A"])
        if set(val.keys()) == {"R", "G", "B"}:
            return (val["R"], val["G"], val["B"])
    return val


def fmt_val(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, tuple):
        return "(" + ", ".join(f"{x:.5g}" if isinstance(x, float) else str(x) for x in v) + ")"
    if isinstance(v, bytes):
        return f"<bytes:{len(v)}>"
    return str(v)


def vals_close(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-6)
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return all(vals_close(x, y) for x, y in zip(a, b))
    return a == b


def analyze_skybin(totk_buf: bytes, oot_buf: bytes) -> list[str]:
    # Check float16 (half-float) statistics: 1,212,416 bytes = 606,208 float16s
    n_f16 = len(totk_buf) // 2
    t_vals = struct.unpack(f"<{n_f16}e", totk_buf)
    o_vals = struct.unpack(f"<{n_f16}e", oot_buf)
    t_nan = sum(1 for x in t_vals if math.isnan(x) or math.isinf(x))
    o_nan = sum(1 for x in o_vals if math.isnan(x) or math.isinf(x))
    diffs = [abs(a - b) for a, b in zip(t_vals, o_vals) if not (math.isnan(a) or math.isnan(b))]
    nz_diffs = sum(1 for d in diffs if d > 1e-6)
    rms = math.sqrt(sum(d * d for d in diffs) / max(len(diffs), 1))
    return [
        f"- **Size:** `{len(totk_buf):,}` bytes (`{n_f16:,}` float16 values)",
        f"- **TotK float16:** min=`{min(t_vals):.5g}`, max=`{max(t_vals):.5g}`, NaN/Inf=`{t_nan}`",
        f"- **OoT float16:** min=`{min(o_vals):.5g}`, max=`{max(o_vals):.5g}`, NaN/Inf=`{o_nan}`",
        f"- **Diff:** `{nz_diffs:,}` / `{len(diffs):,}` non-zero deltas, max_abs=`{max(diffs):.5g}`, RMS=`{rms:.5g}`",
    ]


def main() -> int:
    idx = json.loads((TOTK_ROMFS / "index.json").read_text(encoding="utf-8"))
    files = {e["path"]: (e["offset"], e["size"]) for e in idx["files"]}
    with (TOTK_ROMFS / "romfs.bin").open("rb") as f:
        def read_t(p: str) -> bytes:
            o, s = files[p]
            f.seek(o)
            return f.read(s)

        codec = ZstdCodec()
        codec.load_zsdic_pack("totk", read_t("Pack/ZsDic.pack.zs"))
        codec.load_zsdic_pack("oot", (OOT_ROMFS / "Pack" / "ZsDic.pack.zs").read_bytes())

        t_genvb_raw, t_dict = codec.decompress(read_t("Env/GameScene.Nin_NX_NVN.genvb.zs"), "totk")
        o_genvb_raw, o_dict = codec.decompress((OOT_ROMFS / "Env" / "GameScene.Nin_Ounce_NVN2.genvb.zs").read_bytes(), "oot")

    t_sarc = parse_sarc(t_genvb_raw)
    o_sarc = parse_sarc(o_genvb_raw)
    cmap = build_crc_map_from_oot_agl(OOT_ROMFS / "agl")

    md: list[str] = [
        "# Phase 1 Numerical Optical Parameter Diff: TotK (1.4.3) vs. Switch 2 OoT Remake",
        "",
        f"- TotK `GameScene.Nin_NX_NVN.genvb.zs` Zstd dict: `{t_dict}`",
        f"- OoT `GameScene.Nin_Ounce_NVN2.genvb.zs` Zstd dict: `{o_dict}`",
        "",
        "---",
        "",
    ]

    pairs = [
        ("SkyParam (`postfx/master_field.baglsky` vs. `SkyParam/MainField`)",
         "postfx/master_field.baglsky", OOT_ROMFS / "agl/SkyParam/MainField.agl__SkyParam.bgyml"),
        ("BloomParam (`postfx/master_field.baglblm` vs. `BloomParam/MainField`)",
         "postfx/master_field.baglblm", OOT_ROMFS / "agl/BloomParam/MainField.agl__BloomParam.bgyml"),
        ("DepthOfFieldParam (`postfx/master_field.bagldof` vs. `DepthOfFieldParam/MainField`)",
         "postfx/master_field.bagldof", OOT_ROMFS / "agl/DepthOfFieldParam/MainField.agl__DepthOfFieldParam.bgyml"),
        ("ColorCorrectionParam (`postfx/master_field.baglccr` vs. `ColorCorrectionParam/MainField`)",
         "postfx/master_field.baglccr", OOT_ROMFS / "agl/ColorCorrectionParam/MainField.agl__ColorCorrectionParam.bgyml"),
        ("ShadowPrePassParam (`postfx/common.baglshpp` vs. `ShadowPrePassParam/Common`)",
         "postfx/common.baglshpp", OOT_ROMFS / "agl/ShadowPrePassParam/Common.agl__ShadowPrePassParam.bgyml"),
    ]

    for title, t_entry, o_path in pairs:
        md.append(f"## {title}")
        md.append("")
        t_doc = parse_aamp(t_sarc[t_entry])
        t_flat = flatten_aamp_params(t_doc.root, cmap)
        # Index TotK params by leaf param name (snake_case)
        t_by_leaf: dict[str, tuple[str, int, Any]] = {}
        for full_k, (pt, val) in t_flat.items():
            leaf = full_k.rsplit(".", 1)[-1]
            t_by_leaf[leaf] = (full_k, pt, val)

        o_byml = parse_byml(o_path.read_bytes())
        matched = 0
        changed = 0
        rows: list[str] = [
            "| Parameter | TotK Value | OoT Switch 2 Value | Status |",
            "| :--- | :--- | :--- | :---: |",
        ]
        if isinstance(o_byml, dict):
            for ok, ov in sorted(o_byml.items()):
                snake = pascal_to_snake(ok)
                if snake in t_by_leaf:
                    matched += 1
                    _fk, _pt, tv = t_by_leaf[snake]
                    nv = normalize_byml_val(ov)
                    same = vals_close(tv, nv)
                    if not same:
                        changed += 1
                    status = "same" if same else "**DIFF**"
                    rows.append(f"| `{snake}` (`{ok}`) | `{fmt_val(tv)}` | `{fmt_val(nv)}` | {status} |")
        md.append(f"- Matched `{matched}` parameters (`{changed}` differ).")
        md.append("")
        md.extend(rows)
        md.append("")

    md.append("## Precomputed Sky Scattering LUT (`res/Master_Field.skybin`)")
    md.append("")
    md.append(f"- TotK `Master_Field.skybin == master_field.skybin`: `{t_sarc['res/Master_Field.skybin'] == t_sarc['res/master_field.skybin']}`")
    md.append(f"- OoT `Master_Field.skybin == master_field.skybin`: `{o_sarc['res/Master_Field.skybin'] == o_sarc['res/master_field.skybin']}`")
    md.extend(analyze_skybin(t_sarc["res/Master_Field.skybin"], o_sarc["res/Master_Field.skybin"]))
    md.append("")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote numerical diff -> {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
