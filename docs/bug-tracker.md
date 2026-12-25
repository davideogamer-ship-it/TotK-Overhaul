# TotK-Overhaul bug tracker

Living list of open watch items and resolved bugs. Status key:
**open** = reproduced or code-confirmed, **watch** = awaiting a matching scene or
unreproduced report, **fixed** = landed and verified.

## Open / watch items

### B9 — Intermittent load-in shadow/occlusion pop — **watch**
Reported as brief (~couple-frame) random shadow or dark artifacts during the
first ~60 s after load-in, reduced with overhaul effects off. Unreproduced
across 3,693+ automated frames on warm shader/pipeline cache. Keep on watch
during cold driver-cache starts and daytime geometry loads.

### V2 / V3 — Optional scene-specific visual checks — **watch**
- **V2 (torch behind wall):** Needs a save with a torch/fire emitter occluded
  by a wall to confirm VFX midpoint wall occlusion in-game.
- **V3 (daytime forest):** Needs a daytime forest save to inspect volumetric
  canopy shafts (night fog and smoke tests already passed).

### Pre-existing exit-time crash (`_nvngx.dll+0xa5a00`) — **verifying fix**
Access violation during process exit when `sl.dlss_g.dll` / `sl.common.dll`
teardown ran before `vkDestroyInstance()`. Fixed by splitting
`vk_dlssg_release_device()` (pre-`vkDestroyDevice`) from `vk_dlssg_shutdown()`
(post-`vkDestroyInstance`).

## Resolved bugs

| ID | Issue | Resolution |
| :--- | :--- | :--- |
| **B1** | Vis descriptor layout swap (`SSSSIU` vs `SSSSUI`) | Fixed host layout string in `kPipes`; verified `18/18` bindings and clean `debug16_sunvis` |
| **B2** | Character stipple lattice at night | Fixed wide char-pixel blur in composite; verified clean on Great Sky Island (DLAA & Quality) |
| **B3** | Water reflection bounce / flicker | Fixed camera race (`vk_usnap_bytes`), exact `lin_to_z()`, and water Hi-Z rebuild provenance |
| **B4** | PCSS `0019` cost at high `pcss_search` | Closed (default shipping point is `search = 6`) |
| **B6** | Startup tonemapping / local-exposure colour flashes | Resolved (LEX gated on `D.ended` instead of `D.bloom`) |
| **B8** | Sword-over-water foreground-disocclusion ghosting | Fixed (`5c9567d0`) |
| **DLSS-1** | Sub-native DLSS blurriness & dynres stacking | Matched `LINEAR_MIPMAP_NEAREST` in `dlss_biased()` and locked `dynres = 100%` for DLSS (`c610cb42`) |
| **DLSS-2** | Horizontal stripes on `DLAA -> Ultra Perf -> DLAA` | Refreshed `Width/Height/OutWidth/OutHeight/PerfQualityValue` on every `evaluate()`; moved `rec_drain()` before `fg_prepare()` (`c610cb42`) |
