# Archived Phase 0–2 tools

One-off research scripts used to produce `docs/phase0-oot-totk-audit.md`,
`docs/phase1-agl-optical-diff.md`, and `docs/phase2-oot-shader-audit.md`.
They read from hardcoded local paths and are kept for provenance only —
not part of the build. `nintendo_formats.py` is the shared library the
others import.

## OoT archive location (restored 2026-12-10)

Longshot v4.1.0 no longer extracts a loose `romfs/` tree. The current
layout under `E:\Games\ZELDA OOT\LongshotLauncher-data\`:

- `versions/fd8d744381967c7c/builds/default/data/longshot_romfs.idx` —
  LSRI index (184-byte header, 186,583 × 32-byte records
  {u64 offset, u64 size, u64 dup, u32 name_off, u32 name_len}, then a
  concatenated names blob). File bytes live at (offset, size) inside the
  original `.nup` in Downloads; entries carry an `AIB ` container header
  with uncompressed payloads.
- `lsri_reader.py` (this folder) reads it read-only:
  `LsriRomfs().read("agl/BloomParam/MainField.agl__BloomParam.bgyml")`.

All four audit tools (`oot_audit.py`, `diff_oot_agl.py`,
`gen_oot_phase1_mod.py`, `audit_oot_shaders.py`) now read OoT data through
`LsriRomfs` instead of the removed `builds/stable/v3.2.0/romfs/` tree.

Verified values from the restored archive:
- OoT `LocalExposureParam/MainField`: `IsEnabled: false`,
  `HighlightsContrast: 1.0`, `ShadowContrast: 1.0`,
  `AdaptationRangeExp {X: -50, Y: 2}` (local exposure ships disabled).
- OoT `BloomParam/MainField`: `ClampedLuminance: 10.0` (TotK uses 64).
- `Foliage/` has 24 subfolders; `Effect/` files are `*.vsetb.byml.zs`
  in this build (no `esetb`).
