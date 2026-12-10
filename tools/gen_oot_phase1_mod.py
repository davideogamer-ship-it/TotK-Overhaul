#!/usr/bin/env python3
"""Clean-room MIT Phase 1 RomFS Mod Generator (OoT Switch 2 Optical -> TotK 1.4.3).

Reads strictly read-only from:
  - TotK: F:\\Games\\TOTK\\romfs\\
  - OoT:  E:\\Games\\ZELDA OOT\\LongshotLauncher-data\\builds\\stable\\v3.2.0\\romfs\\

Writes a toggleable TotK RomFS mod under run/mods/OoT_Switch2_Optical_Phase1/
plus mod_manifest.json documenting every modified parameter.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nintendo_formats import (
    AAMP_F32,
    AampDoc,
    AampList,
    ZstdCodec,
    aamp_crc32,
    pack_aamp,
    pack_sarc,
    parse_aamp,
    parse_byml,
    parse_sarc,
    pascal_to_snake,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOTK_ROMFS = Path(r"F:\Games\TOTK\romfs")
OOT_ROMFS = Path(r"E:\Games\ZELDA OOT\LongshotLauncher-data\builds\stable\v3.2.0\romfs")
DEFAULT_OUT = REPO_ROOT / "run" / "mods" / "OoT_Switch2_Optical_Phase1"

# Curated faithful optical-only keys (strictly excluding biome/tint colors and open-world range caps)
SKY_OPTICAL_KEYS = {
    "scatter_fog_atten": "ScatterFogAtten",
    "static_rayleigh_base_height": "StaticRayleighBaseHeight",
}

BLOOM_OPTICAL_KEYS = {
    "clamped_luminance": "ClampedLuminance",
    "threshhold": "Threshhold",
    "threshold_range": "ThresholdRange",
    "intensity": "Intensity",
}


def patch_aamp_floats(
    doc: AampDoc,
    oot_byml: dict[str, Any],
    key_map: dict[str, str],
    blend: float,
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    target_hashes = {aamp_crc32(snake): (snake, oot_key) for snake, oot_key in key_map.items()}

    def walk(lst: AampList) -> None:
        for obj in lst.objects:
            for prm in obj.params:
                if prm.name_hash in target_hashes and prm.ptype == AAMP_F32:
                    snake, oot_key = target_hashes[prm.name_hash]
                    if oot_key in oot_byml:
                        old_v = float(prm.value)
                        oot_v = float(oot_byml[oot_key])
                        new_v = old_v + (oot_v - old_v) * blend
                        prm.value = new_v
                        changes.append({
                            "param": snake,
                            "oot_key": oot_key,
                            "old": round(old_v, 6),
                            "oot": round(oot_v, 6),
                            "new": round(new_v, 6),
                        })
        for sub in lst.lists:
            walk(sub)

    walk(doc.root)
    return changes


def blend_skybin_f16(totk_buf: bytes, oot_buf: bytes, blend: float) -> bytes:
    if blend >= 0.9999:
        return oot_buf
    if blend <= 0.0001:
        return totk_buf
    n = len(totk_buf) // 2
    tv = struct.unpack(f"<{n}e", totk_buf)
    ov = struct.unpack(f"<{n}e", oot_buf)
    bv = [a + (b - a) * blend for a, b in zip(tv, ov)]
    return struct.pack(f"<{n}e", *bv)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Phase 1 OoT Switch 2 Optical RomFS mod for TotK.")
    ap.add_argument("--profile", choices=("faithful", "sky-only", "bloom-only"), default="faithful")
    ap.add_argument("--blend", type=float, default=0.75, help="Optical blend factor 0.0..1.0 (default: 0.75)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--verify", action="store_true", help="Round-trip verify generated GameScene.Nin_NX_NVN.genvb.zs")
    args = ap.parse_args()

    blend = max(0.0, min(1.0, args.blend))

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
        o_genvb_raw, _o_dict = codec.decompress((OOT_ROMFS / "Env" / "GameScene.Nin_Ounce_NVN2.genvb.zs").read_bytes(), "oot")

    orig_sarc = parse_sarc(t_genvb_raw)
    mod_sarc = dict(orig_sarc)
    o_sarc = parse_sarc(o_genvb_raw)

    manifest: dict[str, Any] = {
        "profile": args.profile,
        "blend": blend,
        "zstd_dict": t_dict,
        "modified_entries": [],
        "changes": {},
    }

    if args.profile in ("faithful", "sky-only"):
        sky_doc = parse_aamp(mod_sarc["postfx/master_field.baglsky"])
        oot_sky = parse_byml((OOT_ROMFS / "agl/SkyParam/MainField.agl__SkyParam.bgyml").read_bytes())
        sky_changes = patch_aamp_floats(sky_doc, oot_sky, SKY_OPTICAL_KEYS, blend)
        mod_sarc["postfx/master_field.baglsky"] = pack_aamp(sky_doc)
        manifest["modified_entries"].append("postfx/master_field.baglsky")
        manifest["changes"]["postfx/master_field.baglsky"] = sky_changes

        blended_skybin = blend_skybin_f16(orig_sarc["res/Master_Field.skybin"], o_sarc["res/Master_Field.skybin"], blend)
        mod_sarc["res/Master_Field.skybin"] = blended_skybin
        mod_sarc["res/master_field.skybin"] = blended_skybin
        manifest["modified_entries"].extend(["res/Master_Field.skybin", "res/master_field.skybin"])
        manifest["changes"]["res/Master_Field.skybin"] = [{"blend": blend, "bytes": len(blended_skybin)}]

    if args.profile in ("faithful", "bloom-only"):
        blm_doc = parse_aamp(mod_sarc["postfx/master_field.baglblm"])
        oot_blm = parse_byml((OOT_ROMFS / "agl/BloomParam/MainField.agl__BloomParam.bgyml").read_bytes())
        blm_changes = patch_aamp_floats(blm_doc, oot_blm, BLOOM_OPTICAL_KEYS, blend)
        mod_sarc["postfx/master_field.baglblm"] = pack_aamp(blm_doc)
        manifest["modified_entries"].append("postfx/master_field.baglblm")
        manifest["changes"]["postfx/master_field.baglblm"] = blm_changes

    out_sarc_bytes = pack_sarc(mod_sarc)
    out_zs_bytes = codec.compress(out_sarc_bytes, domain="totk", dict_name=t_dict, level=12)

    out_genvb = args.out / "romfs" / "Env" / "GameScene.Nin_NX_NVN.genvb.zs"
    out_genvb.parent.mkdir(parents=True, exist_ok=True)
    out_genvb.write_bytes(out_zs_bytes)

    manifest_path = args.out / "mod_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated mod -> {out_genvb} ({len(out_zs_bytes):,} B compressed, dict={t_dict})")
    print(f"Manifest      -> {manifest_path}")

    if args.verify:
        dec_bytes, dec_dict = codec.decompress(out_genvb.read_bytes(), "totk")
        assert dec_dict == t_dict, f"Expected dict {t_dict}, got {dec_dict}"
        ver_sarc = parse_sarc(dec_bytes)
        assert set(ver_sarc.keys()) == set(orig_sarc.keys()), "SARC entry set mismatch"
        untouched = 0
        for k in orig_sarc:
            if k not in manifest["modified_entries"]:
                assert ver_sarc[k] == orig_sarc[k], f"Untouched entry mutated: {k}"
                untouched += 1
        for k in ("postfx/master_field.baglsky", "postfx/master_field.baglblm"):
            if k in manifest["modified_entries"]:
                _ = parse_aamp(ver_sarc[k])
        print(f"[verify] PASS: {len(manifest['modified_entries'])} entries modified, {untouched} entries 100% byte-identical, AAMP/SARC/Zstd valid.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
