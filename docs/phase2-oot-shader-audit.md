# Phase 2 Audit: Switch 2 OoT `AglShader.sharcb` & Layer C (`Foliage` / `Effect`)

Generated read-only by `archive/tools-phase0-2/audit_oot_shaders.py`.

## 1. `AglShader.sharcb` Version & Size Jump
- **TotK (`Nin_NX_NVN`):** `BAHS` v9 — `AglShader.sharcb` (`692,224` B) + `AglLightShader.sharcb` (`1,028,096` B)
- **OoT Switch 2 (`Nin_Ounce_NVN2`):** `BAHS` v11 — `AglShader.sharcb` (`6,377,472` B, **9.2× larger**)
- **OoT-only program identifiers:** `51`

## 2. Categorized Switch 2 `AglShader.sharcb` Upgrades

### Compute AO & Filtering
- `ssao_compute_bilateral`
- `ssao_compute_copy`
- `ssao_compute_detect`
- `ssao_compute_gaussian`

### Volumetric Fog & Pre-Pass
- `fog_pre_pass`
- `sky_analyze`
- `volume_fog`
- `volume_fog_post_filter`

### Shadows & Local Depth Shadows
- `local_depth_shadow`
- `local_depth_shadow_analyze`
- `screen_space_shadow`
- `shadow_analyze`
- `shadow_pre_pass_merge`
- `shadow_pre_pass_write_back`
- `static_local_depth_shadow`

### Water, Wetness & Fluid
- `eularian_fluid_simulation_draw`
- `water_surface_simulation`
- `water_volume`
- `water_volume_mask`
- `wet_mask`
- `wet_occlusion_mask`

### Light Probes & Cubemaps
- `bake_light_resource`
- `cube_map_probe_analyze`
- `inner_mask_probe`
- `light_probe_debug`
- `light_probe_interpolator`
- `light_probe_lerp_info_writer_debug`
- `light_probe_lerped_debug`
- `probe_analyze`

### Skin, VRS & Post-FX
- `painting_filter`
- `painting_filter_calc_distortion`
- `painting_filter_draw_distortion`
- `painting_filter_stroke`
- `radial_blur_util`
- `shading_rate_image`
- `shading_rate_rectangle`
- `skin_shading_scatter`
- `white_balance`

## 3. Layer C — `FoliageShader.sharcb` & `Effect` (`Vfx3`) Summary
- **TotK `GrassShader.sharcb`:** `69,632` B (9 identifiers)
- **OoT `FoliageShader.sharcb`:** `5,320,704` B (29 identifiers)
- **Porting Strategy:** Because Switch 2 `Nin_Ounce_NVN2` Ampere SASS and `Foliage/` assets cannot drop directly into Switch 1 TotK, Phase 2 ports the two highest-impact Switch 2 `AglShader` passes—**Compute AO + Bilateral Filter** (`ssao_compute_detect` / `ssao_compute_bilateral` → LDS Visibility-Bitmask XeGTAO + SSIL + Cross-Bilateral Filter) and **Volumetric Fog** (`volume_fog` / `volume_fog_post_filter`)—as clean-room MIT Vulkan compute shaders hooked directly into TotK's post-composite HDR linear `B10G11R11` scene buffer.

