# Phase 5 Research: Vfx3 (Effect) & Foliage Format Mapping

Generated 2026-12-10 by read-only inspection of both games' romfs data
(`archive/tools-phase0-2/lsri_reader.py` for OoT, `index.json`+`romfs.bin`
for TotK). No game files were modified. This is the item-5 deliverable from
the design-guidance assessment: a format map, not a runtime change.

## 1. Effect (Vfx3) — both games

| | TotK (1.4.3) | OoT (Switch 2) |
|---|---|---|
| Files | 1,976 under `Effect/` | 1,435 under `Effect/` |
| Naming | `*.Nin_NX_NVN.esetb.byml.zs` | `*.Nin_Ounce_NVN2.vsetb.byml.zs` |
| Wrapper | BYML v5 (thin) | BYML v5 (thin) + `Textures` list |
| Wrapper keys | `Esets` (emitter names), `PtclBin` | `Esets`, `PtclBin`, `Textures` [{guid,name}] |
| Blob container | `VFXB` chunked (`ESTA`/`ESET` chunks, u32 sizes) | `BFFH` (`.NET Nintendo.Vfx3.ResourceModel.Core.Vfx3ResData`) |

`PtclBin` is BYML type `0xA2` (external ref): `{u32 size, u32 align}` header
at the referenced offset, then the blob inline in the same file. The blob
holds per-emitter records (name strings visible: `Obj_AncientBall_Light_Green`,
`PointLight`, `EMTR`, `CADPD`…). Emitter parameters (colour, intensity,
curves) live inside the chunked blob — **fully reversing the chunk layout is
required before any value edit** (e.g. the "fire HDR boost" in-place mod).
That parse is a bounded but real research task; the wrapper layer alone
tells us emitter names and counts, nothing tunable.

Sample sizes: TotK `AncientBall` wrapper 14,000 B → blob 9,868 B (2 emitters);
OoT `Animal_Butterfly_Minigame` wrapper 374,660 B → blob 370,187 B (2 emitters,
13 textures).

**GPL caution (unchanged):** do not copy code from GPL-licensed
Byoml/oead tooling. `archive/tools-phase0-2/nintendo_formats.py` is our own
MIT clean-room implementation and is the right base for any future parser.

## 2. Foliage — OoT only

TotK has **zero** `Foliage/` files: the whole subsystem is new in the
Switch 2 remake. OoT has 1,493 files in 24 subfolders:

| Subfolder | Files | Role |
|---|---|---|
| `Placement/` | 304 | Per-scene instance placement (multi-MB binary lists) |
| `NodeTreeShootLeaf/` | 101 | Leaf node definitions |
| `NodeTreeShootBranch/` | 45 | Branch node definitions |
| `ResFlower/`, `ResForest/`, `ResFoliageScene/` | 41/7/43 | Resource/preset foliage |
| `ImpostorInfo/` | 3 | LOD impostor (billboard) data |
| (16 more) | ~1,100 | Scene-specific sets |

Format: custom binary (`*.flnt.zs`, versioned u32 header — samples seen:
version 2 header `02 00 00 00…`, version 4 `04 00 00 00 9f 07…`, one file
starting `08 13 00 01`). Not BYML/AAMP. Placement files are instance
matrices + per-instance data (BottomOfTheWell moss: 4.8 MB decompressed).

**Three-bucket mapping for our purposes:**
1. *Placement* — where foliage instances are (irrelevant to our passes;
   TotK draws its grass/trees from its own systems).
2. *Node definitions* (ShootLeaf/ShootBranch) — material/shading params per
   foliage type. This is the bucket that would matter for tuning our
   foliage transmission (6b) — but the data describes *OoT's* foliage
   assets, which don't exist in TotK. Not portable.
3. *ImpostorInfo* — LOD billboard thresholds. Also OoT-asset-specific.

## 3. Conclusions for the overhaul

- **No runtime action.** Both systems are game-data formats; our VFX GI
  injection (from rendered pixels) and foliage transmission (from G-buffer
  class + cache lookup) already cover the visual goals without touching
  emitter data.
- **Future option (needs the VFXB parse first):** an in-place HDR boost mod
  for fire/light emitters (value edit, sizes unchanged) — the *only*
  item-5 idea with a plausible payoff, and it is gated on reversing the
  `VFXB`/`BFFH` chunk formats. Estimated effort: days, plus byte-identical
  round-trip validation before shipping anything.
- **Foliage data is a dead end for TotK** (subsystem doesn't exist there).
  6b tuning stays G-buffer-driven, as built.
