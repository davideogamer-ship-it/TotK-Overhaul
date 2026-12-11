# Shadow Tier 2 / Tier 3 evaluation (2026-12-11)

Decision record for the shadow work that followed the shadow-integration gate
(`5beb746`). Criterion, in order: in-game quality, in-game stability, then cost.
Stability rule (clarified): base-game (`totk-pc-recomp`) code may change only
where proven stable and pixel-identical when off; overhaul-only equivalents
ship first.

## What shipped (this change)

1. **Unified visibility buffer** (`overhaul_vis.comp`, `O.vis_t` RGBA16F full-res).
   `.r` = cascade sun visibility, joint-bilateral upsampled from the game's
   half-res lighting alpha with depth + G-buffer-normal weights (gate edge
   lands on geometry instead of bleeding ~2 px). `.g` = soft screen-space
   contact factor (transmittance accumulation, G-buffer normals, class-masked
   occluders). `.b = .r * .g`. Built once per frame in the main hook before
   XeGTAO/volumetric/SSSR; every gate consumer (XeGTAO SSIL, SSSR confidence,
   composite bounce/spec/transmission/skin, volumetric, VFX scatter) reads
   `.b` through its existing sampler slot when `TOTK_OVERHAUL_VIS_MODE = 1`
   (meta.w bit 4). Mode 0 / gate 0 = byte-identical legacy `.a` path.
   Settings: `TOTK_OVERHAUL_VIS_MODE` (default 1), `TOTK_OVERHAUL_VIS_CONTACT`
   (default 60). Debug view 16 shows cascade/contact/combined.
2. **VFX midpoint occlusion** (`overhaul_vfx_apply.comp` Part A). Each scatter
   tap tests the segment at 1/3, 1/2, 2/3 against scene depth; an occluder
   attenuates to a 0.12 floor instead of a hard cut. `TOTK_OVERHAUL_VFX_OCCL`
   (default 100; 0 = legacy unoccluded). The scatter sum is additionally
   scaled by unified visibility (0.6 mix) when the buffer is active.
3. **3D-correct volumetric shafts** (`overhaul_volumetric.comp`). When the
   unified buffer is active, each volume sample marches 4 steps toward the
   sun in view space and samples `.b` at the projected point
   (transmittance-weighted minimum). Legacy UV-offset path preserved when
   the buffer is off.
4. **Base contact soft mode** (`contact_shadow.comp` + `vk_contact.c`).
   `TOTK_CONTACT_SOFT` (default 1, restart): G-buffer receiver normals,
   soft transmittance occupancy, character-class occluder exclusion, sky-gap
   skip. 0 = legacy binary march, kept byte-identical. This pass darkens the
   game's own light in place, so it is the only shipped change to base-game
   behaviour; it is setting-gated and A/B-able live via restart.
5. **PCSS radius tuning** (`vk_exec_draw.c`, `pcss_params`). `TOTK_PCSS_MAXR`
   / `TOTK_PCSS_SEARCH` (cascade-2 texels, 0 = stock 5/4, clamped 20).
   Zero risk when 0; lets penumbra width/search be tuned without a
   translator rebuild.

All overhaul-side items default to the new behaviour only where the shadow
gate is on (`TOTK_OVERHAUL_SHADOW_GATE`, still default 0 = fully legacy).
VFX occlusion defaults on (it only ever removes leaked light).

## Tier 3 verdicts

- **Voxel/SDF shadow field: not pursued beyond this analysis.** The feasible
  runtime variant (depth-splatted occupancy clipmap) is coarser than the
  cascades everywhere it can afford to exist (0.5 m cells vs ~1-17 cm cascade
  texels inside 240 m; parity only at cascade 3, ~900 m, where a dense grid
  is unaffordable). Single-view splat holes leak through camera-occluded
  casters; foliage dapple becomes a solid blob or Swiss cheese; thin
  geometry leaks (the documented SDF overestimate failure). UE distance-field
  shadows work because they fill the gap *beyond* CSM range; TotK cascades
  already reach 900 m, leaving no gap. The unified buffer + soft contact
  capture the achievable benefit at pixel resolution. Revisit only if a
  demonstrated residual needs offscreen casters the cascades miss.
- **Hardware RT shadows: parked.** Still the only exact offscreen solution,
  but geometry capture (transform-feedback decoration on translated vertex
  shaders) + AS updates for skinned/wind-blown geometry remain a multi-day
  spike with a 4070 crash-soak requirement. Cascades already cover offscreen
  casters at ~0.6 m far texels. Instrumentation-first if ever funded.
- **Full-res PCSS recompute: closed.** The game target alpha is already
  PCSS-soft (the translator patch feeds the same compares the lighting pass
  composites), so recomputing duplicates the game's own result. The unified
  buffer's job is faithful upsampling, not re-derivation.
- **PCSS tap density (translator patch 0019): drafted, not built here.**
  16-tap Vogel blocker search + 12-tap disc, same `pcss.x > 0` gate so
  `pcss = 0` stays the game's single compare. This machine has no .NET SDK
  (runtime-only install), so the patch could not be compiled or validated
  here; `tools/build_xlate.py` patch count updated 17 -> 18. Build with
  `python tools/build_xlate.py` on an SDK machine, verify the hunk context
  against `GeneratePcssSample` (patch 0010), then A/B `pcss` 60 vs 100-150
  on ground tree/building shadows. Until then `PCSS_MAXR`/`PCSS_SEARCH`
  above are the available penumbra levers.
- **Hi-Z contact traversal: deferred.** The linear 16-step march is bounded
  and profiled-cheap; Hi-Z only pays if the contact pass shows up hot in
  per-pass timings. The soft transmittance accumulation is Hi-Z-hostile
  (needs per-step depth), so revisit only with timing evidence.

## Validation checklist (in-game, user runs)

1. Gate A/B at 0/50/100 on a hard shadow edge (wall/foliage): no double-dark
   crush where base contact also lands; floors (SSIL 0.30, SSR 0.25) hold.
2. Debug 16: cascade edge aligns to geometry (no 2 px bleed vs debug 6);
   contact factor shows under stones/feet/grass, 1.0 in open sun.
3. Fire/torch behind a wall: no light on the far side with `vfx_occl = 100`;
   visible leak with 0 (confirms the test, not a regression).
4. Forest at low sun: shafts occlude correctly through canopy gaps.
5. `contact_soft = 0` vs 1 (restart): pixel-diff the legacy march; soak
   Link feet / foliage / water scenes for acne or haloing.
6. Per-pass GPU ms from the F1 status line: vis build is inside the main
   hook total; confirm the overhaul total stays within the auto-preset
   budget expectation (~0.1-0.3 ms added at 1440p).
