// Clean-room MIT Graphics Overhaul runtime module for TotK-Overhaul.
// Runs Switch 2-inspired compute passes (Visibility-Bitmask XeGTAO + SSIL Colored Bounce +
// Cross-Bilateral Filter + Volumetric Fog/Sun-Shafts) in linear HDR space right after TotK's
// lighting composite pass.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VkExec VkExec;
typedef struct VkExecJob VkExecJob;
typedef struct VkExecTarget VkExecTarget;

typedef struct {
    int enabled;        // 0 = off, 1 = on (live A/B toggle via INSERT)
    int preset;         // 0 = Performance, 1 = Balanced, 2 = Ultra, 3 = Max, 4 = Cinematic
    int ao_strength;    // 0..100 (%)
    int ao_radius_cm;   // 40..200 (cm)
    int ssil_strength;  // 0..130 (%)
    int gi_strength;    // 0..130 (%)
    int ssr_strength;   // 0..120 (%)
    int water_strength; // 0..100 (%)
    int wet_strength;   // 0..100 (%)
    int skin_strength;  // 0..100 (%)
    int fog_strength;   // 0..100 (%)
    int dof_strength;   // 0..100 (%) (default 45, gated by dof_on)
    int bloom_strength; // 0..200 (%): scales TotK's HDR bloom pre-tonemap (100 = vanilla, 0 = off)
    int lod_bias_100;   // -100..0 (hundredths of a mip level, default -50 = -0.50)
    int debug_view;     // 0=Off, 1..11=Phase3/4, 12=SSSR, 13=Roughness+Wet, 14=ClassMask, 15=WaterSSR, 16=SunVis, 17=EnvCube
    // Per-effect ON/OFF toggles (preserve slider values when toggled off; 0.00 ms GPU bypass)
    int ao_on;
    int ssil_on;
    int gi_on;
    int ssr_on;
    int water_on;
    int vfx_on;
    int wet_on;
    int skin_on;
    int fog_on;
    int rfog_on;
    int motes_on;
    int motes_strength; // 0..100 (%) fluid-advected dust, pollen, snow & Eldin volcanic embers
    int dof_on;
    int auto_preset;      // 1 = ladder steps the preset from overhaul GPU time (see vk_overhaul.c)
    int auto_budget_100;  // overhaul GPU budget in hundredths of a ms (150 = 1.50 ms)
    int lexp_on;          // 1 = local exposure pass runs post-DLAA (default 0; OoT ships its version disabled too)
    int lexp_strength;    // 0..100 (%) master strength of the local EV correction
    int shadow_gate;      // 0..100 (%): scales sun-driven overhaul additions (SSIL/SSR/transmission/skin) by game sun visibility; 0 = off (default)
    int vis_contact;      // 0..100 (%): soft contact factor folded into the unified visibility buffer (0 = cascade vis only)
    int vfx_occl;         // 0..100 (%): midpoint occlusion strength for VFX point-light scatter (0 = legacy unoccluded)
    int vis_mode;         // 0 = gates read the raw half-res sun target (legacy), 1 = gates read the unified full-res visibility buffer
    int apply_mode;       // 0 = preset/slider changes stage until restart, 1 = apply immediately (default)
    int pcss_on;          // shadow section master toggle for PCSS (slider value preserved while off)
    int contact_on;       // shadow section master toggle for base contact shadows (slider preserved while off)
    int pcss_strength;    // 0..200 (%): base-game PCSS penumbra (TOTK_PCSS mirror, live)
    int contact_strength; // 0..100 (%): base-game contact shadow strength (TOTK_CONTACT_SHADOWS mirror, live)
    int contact_soft;     // 0 = legacy binary march, 1 = soft occupancy + G-buffer normals (TOTK_CONTACT_SOFT mirror, live)
    int pcss_maxr;        // 0..20 texels: widest PCSS disc radius (TOTK_PCSS_MAXR mirror, live; 0 = stock)
    int pcss_search;      // 0..20 texels: PCSS blocker search radius (TOTK_PCSS_SEARCH mirror, live; 0 = stock)
} VkOverhaulCfg;

typedef struct {
    int hook_active;
    int gi_active;
    int ssr_active;
    int has_gbuf_albedo;
    uint32_t width, height;
    uint32_t ao_w, ao_h;
    uint32_t vol_w, vol_h;
    uint32_t ssr_w, ssr_h;
    float gpu_ms;     // main hook: AO/SSIL/GI, fog, SSSR, composite
    float water_ms;   // water SSR chain (Hi-Z, trace, resolve, apply)
    float dof_ms;     // bokeh DoF (inside the water hook)
    float vfx_ms;     // post-particle GI / reflections
    float lexp_ms;    // local exposure (post-DLAA, pre-tonemap)
    uint32_t frame_count;
    int preset_auto;        // 1 while the auto-preset ladder is driving
    int preset_auto_cur;    // ladder's current preset (mirrors cfg.preset while driving)
    float preset_auto_ms;   // EMA of overhaul GPU time the ladder decided on (0 = no decision yet)
} VkOverhaulStats;

// Always 1 so B10G11R11 scene color targets receive STORAGE_BIT at creation for live ON/OFF toggling.
int vk_overhaul_want_hook(void);
float vk_overhaul_lod_bias(void);

// Thread-safe config accessors for the F1 ImGui Overhaul tab and INSERT hotkey.
void vk_overhaul_get_cfg(VkOverhaulCfg *out);
void vk_overhaul_set_cfg(const VkOverhaulCfg *in, int save_ini);
int  vk_overhaul_toggle(void);   // returns new enabled state (0 or 1)
void vk_overhaul_apply_preset(int preset, int save_ini);
void vk_overhaul_reset_defaults(int save_ini);
void vk_overhaul_clear_gi_cache(void);
void vk_overhaul_run_test(void);   // F1 Overhaul tab: arm a one-frame dump of the passes (test button)
void vk_overhaul_get_stats(VkOverhaulStats *out);

// Replay hooks (called from vk_contact.c and vk_dlaa.c).
void vk_overhaul_log_gbuffer(const VkExec *ex);
void vk_overhaul_exec(VkExec *ex, const VkExecJob *j);
int  vk_overhaul_active(void);
int  vk_overhaul_want_vfx_gi(void);
int vk_overhaul_water_exec(VkExec *ex, const VkExecTarget *color, const VkExecTarget *depth, VkImageView depth_v, VkImageView dlss_mask_v, uint64_t cam_addr, float jx, float jy);  // 1 if reactive mask was written this frame
void vk_overhaul_vfx_gi_exec(VkExec *ex, const VkExecTarget *color, const VkExecTarget *depth, VkImageView pre_vfx_v);
int  vk_overhaul_want_local_exposure(void);
void vk_overhaul_local_exposure_exec(VkExec *ex, const VkExecTarget *color);
int  vk_overhaul_want_bloom_scale(void);
void vk_overhaul_bloom_scale_exec(VkExec *ex, const VkExecTarget *bloom);
void vk_overhaul_release(void);

#ifdef __cplusplus
}
#endif
