# TotK-Overhaul bug tracker

Living list of known bugs, suspected issues, and verification debt for the
stability phase (feature development frozen 2026-12-11). Status key:
**open** = reproduced or code-confirmed, **verify** = needs in-game test,
**fixed** = landed (kept for history, pruned periodically).

## Open bugs

### B1 — Vis descriptor layout swap (fixed in code, needs soak) — `7d004b9` follow-up
`kPipes` declared vis as `SSSSIU` (image@4, UBO@5); shader has UBO@4 (GiCam),
image@5. Caught by `tools/check_overhaul_bindings.py`. The pass ran anyway
(driver tolerance / push-descriptor path), so impact was latent UB.
**Status:** host string corrected to `SSSSUI`. Needs a soak run to confirm
debug 16 + gate still behave identically.

### B2 — Character stipple at night (historical, recheck)
Link-at-night stipple lattice. Wide char-pixel blur in composite was the
round-2 fix. ADR-002 notes it "confirmed fixed by user" in an earlier pass,
but the GI-cache sparse-cell mechanism may still bite in other scenes.
**Status:** verify — night Depths/field soak, watch Link close-up.

### B3 — Water reflection bounce — RESOLVED (three mechanisms, all logged in ADR-002)
1. **Camera race (Phase 8):** live guest-memory camera read racing frame N+1
   under `sync_ahead` (~60px bounce in motion). Fixed: frozen submit-time
   snapshot via `vk_usnap_bytes`.
2. **Depth linearization sawtooth (still-camera 5Hz bounce):** `d_lin*z_far`
   without `z_near` sawtoothed `z_opaque` by 0.90m at 5Hz. Fixed: exact
   `lin_to_z()` in all 10 compute shaders + D32F `z_scene` in water shaders.
3. **Snapshot-mismatch flicker (6a restoration `5d42fde`):** main-hook and
   water-hook Hi-Z builds read *different* depth snapshots; water hook must
   always rebuild its own. A perf dedup guard (`8b28ea5`) briefly skipped the
   rebuild and was reverted — do not re-add without proving identical depth
   images per frame.
**Status:** resolved. Regression watch: any water flicker report → check
Hi-Z snapshot provenance first.

### B4 — PCSS 0019 cost at high `pcss_search`
Search-16/disc-8 rebuilt translator; user-reported Main-ms rise with the
original disc-12 build. **Status:** verify — F1 Main ms at Ultra, search 6
(default) vs 10. If >+0.3ms over stock, consider cascade-selective density
(SPIR-V branch on layer — layer is a per-fragment runtime value, so this
needs a translator branch, not a loop bound).

### B5 — Toggle/INSERT interactions (recently reworked, needs soak)
INSERT now zeroes/restores PCSS+contact live; tab toggles write base keys
directly. **Status:** verify matrix — INSERT off/on × tab toggle off/on ×
apply-mode staged/immediate. Known-good path documented in overhaul_tab.cpp.
Static trace found a mirror-sync hazard: Screen-tab writes canonical keys
while the Overhaul tab edited cached mirrors, so a later struct commit could
overwrite a Screen change. Fixed by refreshing mirrors before drawing,
guarded so effective zeroes (feature off / INSERT off) do not erase stored
slider values. Still needs the in-game matrix soak.

## Verification debt (no known bug, unproven areas)

- **V1 — Night over-darkening:** gate + contact + vis at night/moonlight.
  Floors should prevent crush; unproven in-game.
- **V2 — VFX occlusion:** torch/fire behind wall, `vfx_occl` 0 vs 100.
- **V3 — Volumetric 3D shafts:** forest at low sun with fog; canopy gaps.
- **V4 — Soft contact vs legacy:** feet/crate close-up, `contact_soft` 0/1
  restart A/B for pixel-diff and acne/halo soak.
- **V5 — Auto-preset ladder:** enable, watch EMA line + step logs; budget
  slider behaviour at 1440p.
- **V6 — Apply-mode staged:** preset change with apply-mode off must not
  move the running config (except shadow/debug/enabled session tools).
- **V7 — DLSS mode switching:** DLAA↔Quality live switch — histories clear,
  no NaN poisoning, sun-vis tolerance at odd resolutions.

## Fixed (history)

- **F1 (audit)** — `dep_mid` src masks lacked reader accesses (WAR hazard vs
  GI inject + composite). Fixed `7d004b9`.
- **F2 (audit)** — local-exposure storage-image format `rgba16f` vs bound
  B10G11R11 view (UB). Fixed `7d004b9`.
- **F4 (audit)** — UBO ring 32→64 slots. `7d004b9`.
- **F5 (audit)** — `ensure_target_fmt` reuse ignored format. `7d004b9`.
- **Water Hi-Z double-build** — guard added `8b28ea5`, **reverted**: the two
  hooks read different depth snapshots (see B3.3); unconditional rebuild is
  load-bearing. Image-scoped mip barriers from that batch kept.
- **`support_in` typo** — `in[0]` used `pass_h`; plus 4×/draw redundant
  calls memoised. `b64c749` / `8b28ea5`.
- **PCSS log spam** — float-equality de-dup flicker (105 identical lines).
  `b382870`.
- **Contact layout bindingCount=3 with 5 bindings** — soft-mode G-buffer
  bindings missing. Fixed in live-settings rework (`d93167e` batch).
- **Stale `run/` exe masking new builds** — build now auto-deploys with
  loud failure. `d93167e`.
- **Descriptor drift guard** — `tools/check_overhaul_bindings.py` now runs in
  `build_overhaul.py`, `build_game.py`, the pre-commit hook and CI. It caught
  the vis layout swap and is regression-tested against the F2 format drift.
