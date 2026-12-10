#!/usr/bin/env python3
"""Phase 0 Clean-Room Audit: Switch 2 OoT Remake (Longshot) vs. TotK (1.4.3).

Reads strictly read-only from:
  - TotK: F:\\Games\\TOTK\\romfs\\index.json + romfs.bin
  - OoT:  E:\\Games\\ZELDA OOT\\LongshotLauncher-data\\builds\\stable\\v3.2.0\\romfs\\

Writes a structured Markdown report to docs/phase0-oot-totk-audit.md.
"""

from __future__ import annotations

import compression.zstd as zstd
import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_MD = REPO_ROOT / "docs" / "phase0-oot-totk-audit.md"

TOTK_ROMFS_DIR = Path(r"F:\Games\TOTK\romfs")
TOTK_INDEX = TOTK_ROMFS_DIR / "index.json"
TOTK_ROMFS_BIN = TOTK_ROMFS_DIR / "romfs.bin"

from lsri_reader import LsriRomfs

OOT_ROMFS = LsriRomfs()



def parse_sarc(data: bytes) -> dict[str, bytes]:
    """Parse a little-endian Nintendo SARC archive into {name: slice}."""
    if len(data) < 20 or data[:4] != b"SARC":
        raise ValueError(f"Not a SARC archive (magic={data[:4]!r})")
    hdr_len, bom, _file_size, data_off, _ver = struct.unpack_from("<HHIII", data, 4)
    if bom != 0xFEFF:
        raise ValueError(f"Unsupported SARC BOM: {bom:#x}")
    sfat_off = hdr_len
    if data[sfat_off : sfat_off + 4] != b"SFAT":
        raise ValueError("Missing SFAT")
    sfat_hdr_len, node_count, _hash_key = struct.unpack_from("<HHI", data, sfat_off + 4)
    nodes_off = sfat_off + sfat_hdr_len
    sfnt_off = nodes_off + node_count * 16
    if data[sfnt_off : sfnt_off + 4] != b"SFNT":
        raise ValueError("Missing SFNT")
    sfnt_hdr_len = struct.unpack_from("<H", data, sfnt_off + 4)[0]
    names_base = sfnt_off + sfnt_hdr_len

    entries: dict[str, bytes] = {}
    for i in range(node_count):
        name_hash, name_attrs, node_begin, node_end = struct.unpack_from(
            "<IIII", data, nodes_off + i * 16
        )
        has_name = (name_attrs >> 24) & 0xFF
        if has_name:
            name_off = (name_attrs & 0xFFFFFF) * 4
            end = data.find(b"\x00", names_base + name_off)
            name = data[names_base + name_off : end].decode("utf-8", errors="replace")
        else:
            name = f"0x{name_hash:08x}"
        entries[name] = data[data_off + node_begin : data_off + node_end]
    return entries


class ZstdHelper:
    def __init__(self) -> None:
        self.dicts: list[tuple[str, zstd.ZstdDict]] = []

    def load_zsdic_pack(self, label: str, pack_zs: bytes) -> None:
        try:
            raw = zstd.decompress(pack_zs)
            sarc = parse_sarc(raw)
            for name, content in sarc.items():
                self.dicts.append((f"{label}:{name}", zstd.ZstdDict(content)))
        except Exception as exc:
            print(f"[warn] Failed to load ZsDic {label}: {exc}", file=sys.stderr)

    def decompress(self, data: bytes, prefer: str = "") -> bytes:
        if len(data) < 4 or data[:4] != b"\x28\xb5\x2f\xfd":
            return data
        try:
            return zstd.decompress(data)
        except Exception:
            ordered = [d for name, d in self.dicts if not prefer or name.startswith(prefer + ":")]
            if prefer:
                ordered += [d for name, d in self.dicts if not name.startswith(prefer + ":")]
            for d in ordered:
                try:
                    return zstd.decompress(data, zstd_dict=d)
                except Exception:
                    continue
            raise


def inspect_byml_header(data: bytes) -> dict[str, object]:
    if len(data) < 16 or data[:2] not in (b"YB", b"BY"):
        return {"magic": data[:4].hex(), "is_byml": False, "size": len(data)}
    le = data[:2] == b"YB"
    fmt = "<" if le else ">"
    ver, hash_off, str_off, root_off = struct.unpack_from(f"{fmt}HIII", data, 2)
    keys: list[str] = []
    if hash_off and hash_off < len(data):
        node_type = data[hash_off]
        if node_type == 0xC2:
            count = int.from_bytes(data[hash_off + 1 : hash_off + 4], "little" if le else "big")
            for i in range(min(count, 200)):
                off = struct.unpack_from(f"{fmt}I", data, hash_off + 4 + i * 4)[0]
                end = data.find(b"\x00", hash_off + off)
                if end != -1:
                    keys.append(data[hash_off + off : end].decode("utf-8", errors="replace"))
    return {
        "is_byml": True,
        "magic": data[:2].decode("ascii"),
        "version": ver,
        "size": len(data),
        "key_count": len(keys),
        "sample_keys": keys[:30],
    }


def main() -> int:
    print("Loading TotK romfs index.json...")
    idx_data = json.loads(TOTK_INDEX.read_text(encoding="utf-8"))
    totk_files: dict[str, tuple[int, int]] = {
        e["path"]: (e["offset"], e["size"]) for e in idx_data["files"]
    }

    totk_bin = TOTK_ROMFS_BIN.open("rb")

    def read_totk(path: str) -> bytes | None:
        info = totk_files.get(path)
        if not info:
            return None
        totk_bin.seek(info[0])
        return totk_bin.read(info[1])

    zs = ZstdHelper()
    totk_zsdic = read_totk("Pack/ZsDic.pack.zs")
    if totk_zsdic:
        zs.load_zsdic_pack("totk", totk_zsdic)
    if "Pack/ZsDic.pack.zs" in OOT_ROMFS:
        zs.load_zsdic_pack("oot", OOT_ROMFS.read("Pack/ZsDic.pack.zs"))

    md: list[str] = [
        "# Phase 0 Audit: Switch 2 OoT Remake (Longshot v3.2.0) vs. TotK (1.4.3)",
        "",
        "Generated read-only by `tools/oot_audit.py`.",
        "",
        f"- **TotK RomFS entries:** {len(totk_files):,}",
        f"- **Loaded Zstd dictionaries:** {len(zs.dicts)}",
        "",
        "---",
        "",
        "## 1. Layer A — `Env/GameScene.*.genvb.zs` & `agl` Parameters",
        "",
    ]

    # Compare GameScene.genvb.zs
    totk_genvb_raw = read_totk("Env/GameScene.Nin_NX_NVN.genvb.zs")
    oot_genvb_raw = OOT_ROMFS.read("Env/GameScene.Nin_Ounce_NVN2.genvb.zs") if "Env/GameScene.Nin_Ounce_NVN2.genvb.zs" in OOT_ROMFS else None

    for label, raw, pref in [("TotK `Env/GameScene.Nin_NX_NVN.genvb.zs`", totk_genvb_raw, "totk"),
                             ("OoT `Env/GameScene.Nin_Ounce_NVN2.genvb.zs`", oot_genvb_raw, "oot")]:
        if not raw:
            md.append(f"- {label}: **NOT FOUND**")
            continue
        dec = zs.decompress(raw, prefer=pref)
        magic = dec[:4]
        md.append(f"### {label}")
        md.append(f"- Compressed: `{len(raw):,}` bytes -> Decompressed: `{len(dec):,}` bytes, magic: `{magic!r}` (`{magic.hex()}`)")
        if magic == b"SARC":
            sarc = parse_sarc(dec)
            md.append(f"- SARC entry count: `{len(sarc)}`")
            md.append("- Sample entries: " + ", ".join(f"`{k}` ({len(v):,} B)" for k, v in list(sarc.items())[:25]))
        elif magic[:2] in (b"YB", b"BY"):
            info = inspect_byml_header(dec)
            md.append(f"- BYML v{info['version']}, keys={info['key_count']}, sample: `{info['sample_keys'][:15]}`")
        else:
            # Show first 32 bytes hex
            md.append(f"- First 32 bytes: `{dec[:32].hex()}`")
        md.append("")

    # Inventory OoT agl/*.bgyml (via LSRI romfs)
    md.append("### OoT `romfs/agl/` Inventory")
    agl_files = [n for n in OOT_ROMFS.names() if n.startswith("agl/") and n.endswith(".bgyml")]
    if agl_files:
        md.append("| Category | File Count | Sample File | BYML Ver | Key Count | Sample Keys |")
        md.append("| :--- | :---: | :--- | :---: | :---: | :--- |")
        cats: dict[str, list[str]] = {}
        for n in agl_files:
            parts = n.split("/")
            cat = parts[1] if len(parts) > 2 else "(root)"
            cats.setdefault(cat, []).append(n)
        for cat in sorted(cats):
            files = sorted(cats[cat])
            sample_name = next((n for n in files if "MainField" in n), files[0])
            info = inspect_byml_header(OOT_ROMFS.read(sample_name))
            keys_str = ", ".join(f"`{k}`" for k in list(info.get("sample_keys", []))[:8])
            md.append(
                f"| `{cat}` | {len(files)} | `{Path(sample_name).name}` | {info.get('version', '?')} | {info.get('key_count', 0)} | {keys_str} |"
            )
    md.append("")

    # Check TotK top-level directories
    totk_top: dict[str, int] = {}
    for p in totk_files:
        top = p.split("/", 1)[0]
        totk_top[top] = totk_top.get(top, 0) + 1
    md.append("### TotK Top-Level RomFS Directories (Graphics-Relevant)")
    for d in ("Env", "agl", "Shader", "Effect", "Bake", "WorldMgr", "Foliage", "Pack"):
        md.append(f"- `{d}/`: `{totk_top.get(d, 0)}` files")
    md.append("")

    # Layer B: Shader/ApplicationPackage diff
    md.extend([
        "---",
        "",
        "## 2. Layer B — `Shader/ApplicationPackage.*.release.sarc.zs` Diff",
        "",
    ])
    totk_app_raw = read_totk("Shader/ApplicationPackage.Nin_NX_NVN.release.sarc.zs")
    oot_app_raw = OOT_ROMFS.read("Shader/ApplicationPackage.Nin_Ounce_NVN2.release.sarc.zs") if "Shader/ApplicationPackage.Nin_Ounce_NVN2.release.sarc.zs" in OOT_ROMFS else None

    if totk_app_raw and oot_app_raw:
        totk_app_dec = zs.decompress(totk_app_raw, prefer="totk")
        oot_app_dec = zs.decompress(oot_app_raw, prefer="oot")

        def try_parse_sarc(label: str, buf: bytes) -> dict[str, bytes] | None:
            if buf[:4] == b"SARC":
                return parse_sarc(buf)
            idx = buf.find(b"SARC")
            md.append(f"- **{label}:** non-SARC header `magic={buf[:8]!r}` (`{buf[:16].hex()}`), size=`{len(buf):,}` B, embedded `SARC` offset=`{idx}`")
            if idx != -1:
                try:
                    return parse_sarc(buf[idx:])
                except Exception as exc:
                    md.append(f"  - Embedded SARC parse failed: `{exc}`")
            return None

        totk_app = try_parse_sarc("TotK ApplicationPackage", totk_app_dec)
        oot_app = try_parse_sarc("OoT ApplicationPackage", oot_app_dec)
        if totk_app is not None and oot_app is not None:
            totk_keys = set(totk_app.keys())
            oot_keys = set(oot_app.keys())
            only_oot = sorted(oot_keys - totk_keys)
            only_totk = sorted(totk_keys - oot_keys)
            shared = sorted(oot_keys & totk_keys)

            md.append(f"- **TotK `ApplicationPackage` entries:** `{len(totk_app)}`")
            md.append(f"- **OoT `ApplicationPackage` entries:** `{len(oot_app)}`")
            md.append(f"- **Shared:** `{len(shared)}` | **OoT-only (Switch 2 additions/renames):** `{len(only_oot)}` | **TotK-only:** `{len(only_totk)}`")
            md.append("")
            md.append("### OoT-Only `ApplicationPackage` Entries (Potential Switch 2 Upgrades)")
            for k in only_oot:
                md.append(f"- `{k}` ({len(oot_app[k]):,} B)")
            md.append("")
            md.append("### Shared `ApplicationPackage` Entries (Size Comparison: TotK vs. OoT)")
            md.append("| Entry | TotK (B) | OoT (B) | Delta |")
            md.append("| :--- | ---: | ---: | ---: |")
            for k in shared:
                ts, osz = len(totk_app[k]), len(oot_app[k])
                md.append(f"| `{k}` | {ts:,} | {osz:,} | {osz - ts:+,} |")
            md.append("")
            md.append("### TotK-Only `ApplicationPackage` Entries (first 30)")
            for k in only_totk[:30]:
                md.append(f"- `{k}` ({len(totk_app[k]):,} B)")
            md.append("")
        else:
            for lbl, d in [("TotK", totk_app), ("OoT", oot_app)]:
                if d is not None:
                    md.append(f"### {lbl} `ApplicationPackage` Entries (`{len(d)}`)")
                    for k in sorted(d.keys())[:40]:
                        md.append(f"- `{k}` ({len(d[k]):,} B)")
                    md.append("")

    # Longshot shaders bin header
    ls_bin = OOT_BUILD_DIR / "longshot_shaders.bin"
    if ls_bin.is_file():
        with ls_bin.open("rb") as f:
            hdr = f.read(64)
        md.append(f"### Longshot `longshot_shaders.bin`")
        md.append(f"- Size: `{ls_bin.stat().st_size:,}` bytes, header (first 32B): `{hdr[:32].hex()}` (`{hdr[:8]!r}`)")
        md.append("")

    # Layer C: Effect & Foliage
    md.extend([
        "---",
        "",
        "## 3. Layer C — `Effect` (`Vfx3`) & `Foliage` Compatibility",
        "",
    ])
    totk_eff = next((k for k in totk_files if k.startswith("Effect/") and k.endswith(".esetb.byml.zs")), None)
    oot_eff_files = [n for n in OOT_ROMFS.names() if n.startswith("Effect/") and n.endswith(".esetb.byml.zs")]
    if totk_eff:
        dec = zs.decompress(read_totk(totk_eff))
        info = inspect_byml_header(dec)
        md.append(f"- **TotK sample Effect (`{totk_eff}`):** BYML v{info.get('version')}, size={info.get('size'):,} B, keys={info.get('key_count')}")
    if oot_eff_files:
        dec = zs.decompress(OOT_ROMFS.read(oot_eff_files[0]))
        info = inspect_byml_header(dec)
        md.append(f"- **OoT sample Effect (`{Path(oot_eff_files[0]).name}`):** BYML v{info.get('version')}, size={info.get('size'):,} B, keys={info.get('key_count')}")
    md.append(f"- **OoT `Foliage/` subfolders:** {len(set(n.split('/')[1] for n in OOT_ROMFS.names() if n.startswith('Foliage/') and '/' in n[8:]))}")
    md.append(f"- **TotK `Foliage/` files in `index.json`:** {totk_top.get('Foliage', 0)}")
    md.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    totk_bin.close()
    print(f"Wrote audit report -> {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
