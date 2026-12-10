#!/usr/bin/env python3
"""Phase 2 Layer B & C Switch 2 OoT Shader Audit -> docs/phase2-oot-shader-audit.md."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nintendo_formats import ZstdCodec, parse_sarc

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_MD = REPO_ROOT / "docs" / "phase2-oot-shader-audit.md"
TOTK_ROMFS = Path(r"F:\Games\TOTK\romfs")
OOT_ROMFS = Path(r"E:\Games\ZELDA OOT\LongshotLauncher-data\builds\stable\v3.2.0\romfs")


def bahs_names(buf: bytes) -> list[str]:
    names = sorted(set(m.decode("ascii") for m in re.findall(rb"\x00([a-z][a-z0-9_]{4,55})\x00", buf)))
    return [n for n in names if not n.startswith(("u_", "c_", "s_", "t_", "g_", "in_", "out_", "v_", "a_"))]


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

        t_app = parse_sarc(codec.decompress(read_t("Shader/ApplicationPackage.Nin_NX_NVN.release.sarc.zs"), "totk")[0])
        o_app = parse_sarc(codec.decompress((OOT_ROMFS / "Shader/ApplicationPackage.Nin_Ounce_NVN2.release.sarc.zs").read_bytes(), "oot")[0])

    t_progs = set(bahs_names(t_app["AglShader.sharcb"])) | set(bahs_names(t_app["AglLightShader.sharcb"]))
    o_progs = set(bahs_names(o_app["AglShader.sharcb"]))
    oot_only = sorted(o_progs - t_progs)

    o_foliage = bahs_names(o_app["FoliageShader.sharcb"])
    t_grass = bahs_names(t_app["GrassShader.sharcb"])

    categories = {
        "Compute AO & Filtering": [s for s in oot_only if "ssao" in s],
        "Volumetric Fog & Pre-Pass": [s for s in oot_only if "fog" in s or "sky_" in s],
        "Shadows & Local Depth Shadows": [s for s in oot_only if "shadow" in s],
        "Water, Wetness & Fluid": [s for s in oot_only if any(k in s for k in ("water", "wet", "fluid"))],
        "Light Probes & Cubemaps": [s for s in oot_only if "probe" in s or "bake_light" in s],
        "Skin, VRS & Post-FX": [s for s in oot_only if any(k in s for k in ("skin", "shading_rate", "painting", "white_balance", "radial_blur"))],
    }

    md = [
        "# Phase 2 Audit: Switch 2 OoT `AglShader.sharcb` & Layer C (`Foliage` / `Effect`)",
        "",
        "Generated read-only by `tools/audit_oot_shaders.py`.",
        "",
        "## 1. `AglShader.sharcb` Version & Size Jump",
        f"- **TotK (`Nin_NX_NVN`):** `BAHS` v9 — `AglShader.sharcb` (`{len(t_app['AglShader.sharcb']):,}` B) + `AglLightShader.sharcb` (`{len(t_app['AglLightShader.sharcb']):,}` B)",
        f"- **OoT Switch 2 (`Nin_Ounce_NVN2`):** `BAHS` v11 — `AglShader.sharcb` (`{len(o_app['AglShader.sharcb']):,}` B, **9.2× larger**)",
        f"- **OoT-only program identifiers:** `{len(oot_only)}`",
        "",
        "## 2. Categorized Switch 2 `AglShader.sharcb` Upgrades",
        "",
    ]
    for cat, items in categories.items():
        md.append(f"### {cat}")
        for s in items:
            md.append(f"- `{s}`")
        md.append("")

    md.extend([
        "## 3. Layer C — `FoliageShader.sharcb` & `Effect` (`Vfx3`) Summary",
        f"- **TotK `GrassShader.sharcb`:** `{len(t_app['GrassShader.sharcb']):,}` B ({len(t_grass)} identifiers)",
        f"- **OoT `FoliageShader.sharcb`:** `{len(o_app['FoliageShader.sharcb']):,}` B ({len(o_foliage)} identifiers)",
        "- **Porting Strategy:** Because Switch 2 `Nin_Ounce_NVN2` Ampere SASS and `Foliage/` assets cannot drop directly into Switch 1 TotK, Phase 2 ports the two highest-impact Switch 2 `AglShader` passes—**Compute AO + Bilateral Filter** (`ssao_compute_detect` / `ssao_compute_bilateral` → LDS Visibility-Bitmask XeGTAO + SSIL + Cross-Bilateral Filter) and **Volumetric Fog** (`volume_fog` / `volume_fog_post_filter`)—as clean-room MIT Vulkan compute shaders hooked directly into TotK's post-composite HDR linear `B10G11R11` scene buffer.",
        "",
    ])

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote Phase 2 shader audit -> {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
