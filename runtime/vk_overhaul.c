// Clean-room MIT Graphics Overhaul runtime implementation (vk_overhaul.c).
// FF13 (WhiteRecomp-Overhaul) optimized: concurrent XeGTAO + Quarter-Res Volumetric Fog behind
// a single stage-scoped compute barrier, Half-Res Balanced / Full-Res Ultra+Max scaling,
// zero ALL_COMMANDS_BIT stalls, and DLSS-safe negative Mip-LOD bias.
#include "vk_overhaul.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk_dlssg.h"
#include "overhaul_bloom_scale_spv.h"
#include "overhaul_color_pyr_spv.h"
#include "overhaul_composite_spv.h"
#include "overhaul_dof_spv.h"
#include "overhaul_env_prefilter_spv.h"
#include "overhaul_env_update_spv.h"
#include "overhaul_gi_cache_spv.h"
#include "overhaul_hiz_spv.h"
#include "overhaul_local_exposure_spv.h"
#include "overhaul_motes_draw_spv.h"
#include "overhaul_motes_update_spv.h"
#include "overhaul_rfog_advect_spv.h"
#include "overhaul_rfog_div_spv.h"
#include "overhaul_rfog_jacobi_spv.h"
#include "overhaul_rfog_project_spv.h"
#include "overhaul_sssr_resolve_spv.h"
#include "overhaul_sssr_spv.h"
#include "overhaul_vfx_apply_spv.h"
#include "overhaul_vfx_gi_spv.h"
#include "overhaul_volumetric_spv.h"
#include "overhaul_water_apply_spv.h"
#include "overhaul_water_resolve_spv.h"
#include "overhaul_vis_spv.h"
#include "overhaul_water_ssr_spv.h"
#include "overhaul_xegtao_spv.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"

#define OVH_GI_CELLS      524288u
#define OVH_GI_BYTES      ((VkDeviceSize)(OVH_GI_CELLS * 16u))
#define OVH_UBO_SLOTS     64u   // 2 slots/frame (main+water) = 32-frame CPU-write horizon; 16 KB total
#define OVH_UBO_STRIDE    256u
#define OVH_GI_CELL_SIZE  0.35f
#define OVH_HIZ_MIPS      5u
#define OVH_COLOR_MIPS    4u
#define OVH_ENV_RES       64u
#define OVH_ENV_MIPS      6u
#define OVH_RFOG_RES        128u
#define OVH_RFOG_BOX        48.0f
#define OVH_MOTE_COUNT      1024u
#define OVH_MOTE_TILE_SIZE  32u
#define OVH_MOTE_MAX_TILES  9216u
#define OVH_MOTE_PER_TILE   16u

typedef struct {
    float cam_right[4];
    float cam_up[4];
    float cam_back[4];
    float cam_pos[4];
    float proj_info[4];
    uint32_t meta[4];
    float prev_vp[16];
    float p5_cfg[4];
    float proj_z[4];
    float proj_w[4];
    float p5_extra[4];
    float sun_dir[4];
    float env_tint[4];
} OvhGiUbo;
_Static_assert(sizeof(OvhGiUbo) <= OVH_UBO_STRIDE, "OvhGiUbo exceeds 256-byte stride");

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    uint32_t w, h;
    VkFormat fmt;       // creation format (F5: reuse must check it, not just w/h)
    int initialized;
} OvhTarget;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView full_view;
    VkImageView mip_view[OVH_HIZ_MIPS];
    uint32_t w, h;
    int initialized;
} OvhHiZ;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView full_view;
    VkImageView mip_view[OVH_COLOR_MIPS];
    uint32_t w, h;
    int initialized;
} OvhColorPyr;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView cube_view;
    VkImageView mip_cube_view[OVH_ENV_MIPS];
    VkImageView mip_arr_view[OVH_ENV_MIPS];
    uint32_t res;
    int initialized;
    volatile int clear_req;
    int prev_depths;
    int warm_frames;
} OvhEnvCube;

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// Single source of truth for preset values (index: 0 Performance, 1 Balanced,
// 2 Ultra [default], 3 Max, 4 Cinematic). O.cfg initialises from kPresets[2];
// vk_overhaul_reset_defaults() restores it; cfg.c metas mirror Ultra and must
// be updated together with this table.
typedef struct {
    int ao_strength, ao_radius_cm, ssil_strength, gi_strength, ssr_strength;
    int water_strength, wet_strength, skin_strength, fog_strength, dof_strength, bloom_strength;
    int lod_bias_100;
    int ao_on, ssil_on, gi_on, ssr_on, water_on, vfx_on, wet_on, skin_on, fog_on, dof_on;
    // Shadow stack (base-game PCSS/contact + overhaul gate/vis). Costs at
    // 1440p measured in-game: PCSS 0019 (search16/disc8) ~+0.3 ms over stock
    // single-compare in the half-res lighting pass; base contact march
    // ~0.15 ms; unified vis build ~0.15 ms (10-step, 35 m gate); gate itself
    // is free (reads). Presets trade these explicitly now.
    int pcss_strength, contact_strength, contact_soft, pcss_maxr, pcss_search;
    int pcss_on, contact_on;
    int shadow_gate, vis_contact, vis_mode, vfx_occl;
    int rfog_on;
    int motes_on, motes_strength;
} OvhPreset;
static const OvhPreset kPresets[5] = {
    // Performance (~1.6 ms @ 1440p + stock shadows): Half-Res 3x5 AO/SSIL/GI,
    // SSSR/Wet/Skin/DoF/RFog/Motes OFF, PCSS stock single-compare (on=0), base contact
    // OFF, gate off (no vis build at all). Fastest clean floor.
    {60, 90, 70, 65, 65, 75, 30, 35, 35, 45, 100, -35, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0,
     0, 0, 1, 0, 0, 0, 0, 0, 60, 0, 100, 0, 0, 50},
    // Balanced (~1.9 ms @ 1440p): Half-Res 3x5 AO + Full Suite, DoF OFF,
    // PCSS 40 stock radii, contact 50 soft, gate 75 (vis built).
    {70, 100, 80, 75, 65, 80, 30, 35, 40, 45, 100, -50, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
     40, 50, 1, 0, 0, 1, 1, 75, 50, 1, 100, 1, 1, 50},
    // Ultra (~2.9 ms @ 1440p, Default): Full-Res 2x4 AO + Full Suite,
    // PCSS 60 search 6/maxR 7, contact 60 soft, gate 100 + vis contact 60.
    {75, 110, 85, 85, 80, 85, 35, 40, 45, 45, 100, -50, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
     60, 60, 1, 7, 6, 1, 1, 100, 60, 1, 100, 1, 1, 50},
    // Max (~3.7 ms @ 1440p): Full-Res 3x5 AO + 20-Step SSSR, DoF OFF,
    // PCSS 100 search 8/maxR 9, contact 80 soft, gate 100 + vis contact 80.
    {82, 125, 95, 95, 95, 95, 45, 50, 55, 45, 100, -70, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
     100, 80, 1, 9, 8, 1, 1, 100, 80, 1, 100, 1, 1, 50},
    // Cinematic (~3.9 ms @ 1440p): Max tier + rich atmosphere + Bokeh DoF ON,
    // PCSS 120 search 10/maxR 11, contact 80 soft, gate 100 + vis contact 80.
    {82, 125, 95, 95, 90, 95, 50, 50, 60, 45, 100, -75, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
     120, 80, 1, 11, 10, 1, 1, 100, 80, 1, 100, 1, 1, 50},
};
static void preset_into_cfg(VkOverhaulCfg *c, int preset) {
    const OvhPreset *pr = &kPresets[clampi(preset, 0, 4)];
    c->preset = clampi(preset, 0, 4);
    c->ao_strength = pr->ao_strength; c->ao_radius_cm = pr->ao_radius_cm;
    c->ssil_strength = pr->ssil_strength; c->gi_strength = pr->gi_strength;
    c->ssr_strength = pr->ssr_strength; c->water_strength = pr->water_strength;
    c->wet_strength = pr->wet_strength; c->skin_strength = pr->skin_strength;
    c->fog_strength = pr->fog_strength; c->dof_strength = pr->dof_strength;
    c->bloom_strength = pr->bloom_strength;
    c->lod_bias_100 = pr->lod_bias_100;
    c->ao_on = pr->ao_on; c->ssil_on = pr->ssil_on; c->gi_on = pr->gi_on;
    c->ssr_on = pr->ssr_on; c->water_on = pr->water_on; c->vfx_on = pr->vfx_on;
    c->wet_on = pr->wet_on; c->skin_on = pr->skin_on; c->fog_on = pr->fog_on;
    c->rfog_on = pr->rfog_on;
    c->motes_on = pr->motes_on; c->motes_strength = pr->motes_strength;
    c->dof_on = pr->dof_on;
    c->pcss_strength = pr->pcss_strength; c->contact_strength = pr->contact_strength;
    c->contact_soft = pr->contact_soft; c->pcss_maxr = pr->pcss_maxr; c->pcss_search = pr->pcss_search;
    c->pcss_on = pr->pcss_on; c->contact_on = pr->contact_on;
    c->shadow_gate = pr->shadow_gate; c->vis_contact = pr->vis_contact;
    c->vis_mode = pr->vis_mode; c->vfx_occl = pr->vfx_occl;
}

// --- Auto-preset ladder (6d) ---------------------------------------------------
// Steps the preset up/down so the OVERHAUL passes' own GPU time tracks a budget
// (default 1.50 ms). Deliberately gated on our own share, never total frame
// time: the frame is GPU-bound by the game (Phase 14), so chasing total GPU
// p95 would yo-yo against DLSS/game load. Only strength/step-count rungs
// change (the preset table's effect toggles and strengths); resolution,
// DLSS mode and history-affecting settings are never touched, so no history
// reset is needed. Steps are +-1 preset, at most one per 90 frames, only
// after 60 consecutive eligible frames; manual preset/slider changes pause
// the ladder (it re-arms after the next 60 eligible frames at the new preset).
// auto_preset=0 (default) = ladder off, zero behaviour change.
static void auto_preset_step(void);
static void auto_preset_note_manual(void);

// Ring slot layout in qring (7 queries per frame, 4 frames = 28):
//   0 main start, 1 main end, 2 water start, 3 dof start, 4 water end,
//   5 vfx start, 6 vfx end.
#define OVH_QRING_FRAMES 4
#define OVH_QRING_QPF 7
#define OVH_QRING_BASE(f) (((f) % OVH_QRING_FRAMES) * OVH_QRING_QPF)

static struct {
    int cfg_loaded;
    volatile VkOverhaulCfg cfg;
    volatile VkOverhaulStats stats;

    int tried, ok, gbuf_logged;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl_ao, dsl_vol, dsl_comp, dsl_gi, dsl_ssr, dsl_ssr_res, dsl_hiz, dsl_water_ssr, dsl_water_res, dsl_water_apply, dsl_dof, dsl_vfx_gi, dsl_vfx_apply, dsl_lexp, dsl_vis, dsl_cpyr, dsl_env_upd, dsl_env_pre, dsl_bloom, dsl_rfog_adv, dsl_rfog_div, dsl_rfog_jac, dsl_rfog_proj, dsl_motes_upd, dsl_motes_draw;
    VkPipelineLayout lay_ao, lay_vol, lay_comp, lay_gi, lay_ssr, lay_ssr_res, lay_hiz, lay_water_ssr, lay_water_res, lay_water_apply, lay_dof, lay_vfx_gi, lay_vfx_apply, lay_lexp, lay_vis, lay_cpyr, lay_env_upd, lay_env_pre, lay_bloom, lay_rfog_adv, lay_rfog_div, lay_rfog_jac, lay_rfog_proj, lay_motes_upd, lay_motes_draw;
    VkPipeline pipe_ao, pipe_vol, pipe_comp, pipe_gi, pipe_ssr, pipe_ssr_res, pipe_hiz, pipe_water_ssr, pipe_water_res, pipe_water_apply, pipe_dof, pipe_vfx_gi, pipe_vfx_apply, pipe_lexp, pipe_vis, pipe_cpyr, pipe_env_upd, pipe_env_pre, pipe_bloom, pipe_rfog_adv, pipe_rfog_div, pipe_rfog_jac, pipe_rfog_proj, pipe_motes_upd, pipe_motes_draw;
    VkSampler samp_nearest, samp_linear, samp_trilinear;

    OvhTarget ao_t;             // Half-res (Balanced) or Full-res (Ultra/Max) RGBA16F
    OvhTarget ao_hist_t[2];     // Full-res (W x H) RGBA16F ping-pong temporal XeGTAO+SSIL history
    OvhTarget vol_t;            // Quarter-res (W/4 x H/4) RGBA16F
    OvhTarget rfog_state_t[2];  // 256x256 RGBA16F 2D reactive fog fluid state ping-pong
    OvhTarget rfog_mid_t;       // 256x256 RGBA16F advected intermediate state
    OvhTarget rfog_div_t;       // 256x256 R16F velocity divergence
    OvhTarget rfog_press_t[2];  // 256x256 R16F pressure ping-pong
    OvhTarget rfog_encl_t;      // 1x1 R16F temporally smoothed enclosure cover
    int rfog_hist_idx;
    int rfog_init;
    int rfog_prev_gx, rfog_prev_gz;
    int rfog_has_prev_pos;
    int rfog_miss_frames;
    float rfog_prev_pos[3];
    float rfog_smooth_ground_y;
    uint64_t rfog_last_ns;
    float rfog_sim_time;
    int rfog_env_init;
    float rfog_env_den, rfog_env_h, rfog_env_cave, rfog_env_eldin, rfog_env_refill;
    float rfog_env_wind[2];
    float rfog_env_tint[3];
    float rfog_mote_den, rfog_mote_buoy, rfog_mote_eldin, rfog_mote_snow, rfog_mote_night;
    float rfog_mote_rgb[3];
    VkBuffer motes_buf, motes_screen_buf, motes_tile_cnt_buf, motes_tile_idx_buf;
    VkDeviceMemory motes_mem, motes_screen_mem, motes_tile_cnt_mem, motes_tile_idx_mem;
    int motes_buf_ok, motes_inited;
    OvhTarget ssr_raw_t;        // Half-res (W/2 x H/2) RGBA16F hit buffer (hit_uv, hit_dist, ray_pdf)
    OvhTarget ssr_hist_t[2];    // Half-res (W/2 x H/2) RGBA16F ping-pong temporal SSSR history
    OvhHiZ    hiz;              // 5-mip linear view-Z Min/Max pyramid (RG32F) for deterministic Water SSR
    OvhColorPyr color_pyr;      // 4-mip Karis-filtered HDR color pyramid (RGBA16F) for Frostbite cone-mip SSR
    OvhEnvCube  env_cube;       // 64x64x6 persistent HDR far-world/sky cubemap cache (RGBA16F)
    OvhTarget water_t;          // Full-res (W x H) RGBA16F raw Pre-DLAA Water SSR
    OvhTarget water_meta_t;     // Full-res (W x H) R16F signed hit distance for virtual-point reprojection
    OvhTarget water_hist_t[2];  // Full-res (W x H) RGBA16F ping-pong virtual-point temporal Water SSR history
    OvhTarget dof_tmp_t;        // Full-res (W x H) lazy scene copy for toggleable Bokeh DoF
    OvhTarget vfx_t;            // Half-res (W/2 x H/2) RGBA16F Post-Particle isolated VFX delta
    OvhTarget dummy_r8;         // 1x1 R8_UNORM fallback when DLAA reactive mask is absent
    OvhTarget vis_t;            // Full-res (W x H) RGBA16F unified sun visibility (.r cascade, .g contact, .b combined)
    OvhTarget gbuf3_snap_t;     // Sub-native DLSS snapshot of G-buffer color[3] (immune to post-pass NVN pool aliasing)
    OvhTarget gbuf0_snap_t;     // Sub-native DLSS snapshot of G-buffer color[0]
    OvhTarget lin_snap_t;       // Sub-native DLSS snapshot of linear depth (R32F)
    int gbuf_snap_valid;
    int ao_hist_idx;
    int ssr_hist_idx;
    int water_hist_idx;
    int prev_vp_valid;
    float prev_cam_vp[16];
    int prev_water_vp_valid;
    float prev_water_vp[16];
    uint64_t t0_ns;
    float env_tint[4];          // CPU-smoothed biome/time-of-day atmospheric tint + fog scale
    int env_tint_init;

    // Saved per-frame G-buffer handles for Pre-DLAA Water SSR & Post-VFX GI hooks
    const VkTexImage *frame_sun_img;   // this frame's half-res sun target (for the post-particle VFX hook)
    const VkTexImage *frame_depth_img;
    const VkTexImage *frame_gbuf0_img;
    const VkTexImage *frame_gbuf1_img;
    const VkTexImage *frame_gbuf3_img;
    VkFormat frame_gbuf0_fmt, frame_gbuf1_fmt, frame_gbuf3_fmt;
    uint32_t frame_ubo_slot, frame_w, frame_h;
    int frame_ready;

    VkBuffer gi_buf;
    VkDeviceMemory gi_mem;
    VkBuffer vfx_flag_buf;
    VkDeviceMemory vfx_flag_mem;
    int gi_initialized;
    volatile int gi_clear_req;
    float prev_cam_pos[3];
    int prev_cam_valid;
    int gi_teleport_streak;

    VkBuffer ubo_buf;
    VkDeviceMemory ubo_mem;
    uint8_t *ubo_map;
    uint32_t ubo_slot;
    VkQueryPool qpool;
    float ts_period_ns;
    int q_primed;
    VkQueryPool qpool2;   // 0 water start, 1 dof start, 2 water end, 3 vfx start, 4 vfx end, 5 lexp start, 6 lexp end
    int q2_w_primed, q2_v_primed, q2_l_primed;
    // Timestamp ring for the auto-preset ladder: 4 slots x (main pair + water
    // triple + vfx pair). Frame N's queries are read back once frame N+2 is
    // recorded, so a slow GPU completion can never be read mid-write and a
    // reset can never clobber an unread result (the old single pools reset
    // every frame). Slot = frame_idx % 4; a slot is only reset when the
    // previous frame's results for it have been consumed.
    VkQueryPool qring;
    float auto_ema_ms;        // EMA of total overhaul GPU ms (ladder input)
    int auto_frames;          // consecutive ladder-eligible frames seen
    int auto_cooldown;        // frames to wait after a step before the next
    int auto_cur_preset;      // preset the ladder currently believes is applied
    uint32_t frame_idx;
} O = {
    .cfg = {
        .enabled = 1,
        .preset = 2,
        .ao_strength = 75,
        .ao_radius_cm = 110,
        .ssil_strength = 85,
        .gi_strength = 85,
        .ssr_strength = 80,
        .water_strength = 85,
        .wet_strength = 35,
        .skin_strength = 40,
        .fog_strength = 45,
        .dof_strength = 45,
        .bloom_strength = 100,
        .lod_bias_100 = -50,
        .debug_view = 0,
        .ao_on = 1,
        .ssil_on = 1,
        .gi_on = 1,
        .ssr_on = 1,
        .water_on = 1,
        .vfx_on = 1,
        .wet_on = 1,
        .skin_on = 1,
        .fog_on = 1,
        .rfog_on = 1,
        .motes_on = 1,
        .motes_strength = 65,
        .dof_on = 0,
        .auto_preset = 0,
        .auto_budget_100 = 150,
        .lexp_on = 0,
        .lexp_strength = 50,
        .shadow_gate = 0,
        .vis_contact = 60,
        .vfx_occl = 100,
        .vis_mode = 1,
        .apply_mode = 1,
        .pcss_on = 1,
        .contact_on = 1,
        .pcss_strength = 60,
        .contact_strength = 60,
        .contact_soft = 1,
        .pcss_maxr = 0,
        .pcss_search = 0,
    },
};


// Map 5 UI presets (0=Performance, 1=Balanced, 2=Ultra, 3=Max, 4=Cinematic) to 3 shader quality tiers (0..2).
static int preset_shader_tier(int preset) {
    return (preset <= 1) ? 0 : (preset == 2) ? 1 : 2;
}

static void load_cfg_once(void) {
    if (O.cfg_loaded) return;
    O.cfg_loaded = 1;
    // Start from the Ultra preset table (single source of truth), then let
    // totk.ini / environment overrides win field by field below.
    preset_into_cfg((VkOverhaulCfg *)&O.cfg, 2);
    O.cfg.enabled = 1;
    O.cfg.debug_view = 0;
    const char *s;
    if ((s = cfg_get("TOTK_OVERHAUL")) != NULL) O.cfg.enabled = atoi(s) != 0;
    if ((s = cfg_get("TOTK_OVERHAUL_PRESET")) != NULL) O.cfg.preset = clampi(atoi(s), 0, 4);
    if ((s = cfg_get("TOTK_OVERHAUL_AO")) != NULL) O.cfg.ao_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_AO_RADIUS")) != NULL) O.cfg.ao_radius_cm = clampi(atoi(s), 40, 200);
    if ((s = cfg_get("TOTK_OVERHAUL_SSIL")) != NULL) O.cfg.ssil_strength = clampi(atoi(s), 0, 130);
    if ((s = cfg_get("TOTK_OVERHAUL_GI")) != NULL) O.cfg.gi_strength = clampi(atoi(s), 0, 130);
    if ((s = cfg_get("TOTK_OVERHAUL_SSR")) != NULL) O.cfg.ssr_strength = clampi(atoi(s), 0, 120);
    if ((s = cfg_get("TOTK_OVERHAUL_WATER")) != NULL) O.cfg.water_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_WET")) != NULL) O.cfg.wet_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_SKIN")) != NULL) O.cfg.skin_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_FOG")) != NULL) O.cfg.fog_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_RFOG")) != NULL) O.cfg.rfog_on = atoi(s) != 0 ? 1 : 0;
    if ((s = cfg_get("TOTK_OVERHAUL_MOTES")) != NULL) O.cfg.motes_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_MOTES_ON")) != NULL) O.cfg.motes_on = atoi(s) != 0 ? 1 : 0;
    if ((s = cfg_get("TOTK_OVERHAUL_DOF")) != NULL) O.cfg.dof_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_BLOOM")) != NULL) O.cfg.bloom_strength = clampi(atoi(s), 0, 200);
    if ((s = cfg_get("TOTK_OVERHAUL_LOD_BIAS")) != NULL) O.cfg.lod_bias_100 = clampi(atoi(s), -100, 0);
    if ((s = cfg_get("TOTK_OVERHAUL_AUTO_PRESET")) != NULL) O.cfg.auto_preset = atoi(s) != 0;
    if ((s = cfg_get("TOTK_OVERHAUL_AUTO_BUDGET")) != NULL) O.cfg.auto_budget_100 = clampi(atoi(s), 30, 1000);
    if ((s = cfg_get("TOTK_OVERHAUL_LEXP")) != NULL) O.cfg.lexp_on = atoi(s) != 0;
    if ((s = cfg_get("TOTK_OVERHAUL_LEXP_STRENGTH")) != NULL) O.cfg.lexp_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_SHADOW_GATE")) != NULL) O.cfg.shadow_gate = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_VIS_CONTACT")) != NULL) O.cfg.vis_contact = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_VFX_OCCL")) != NULL) O.cfg.vfx_occl = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_VIS_MODE")) != NULL) O.cfg.vis_mode = atoi(s) != 0 ? 1 : 0;
    if ((s = cfg_get("TOTK_OVERHAUL_APPLY_MODE")) != NULL) O.cfg.apply_mode = atoi(s) != 0 ? 1 : 0;
    if ((s = cfg_get("TOTK_OVERHAUL_PCSS_ON")) != NULL) O.cfg.pcss_on = atoi(s) != 0 ? 1 : 0;
    if ((s = cfg_get("TOTK_OVERHAUL_CONTACT_ON")) != NULL) O.cfg.contact_on = atoi(s) != 0 ? 1 : 0;
    // Base-game shadow mirrors: the ini/Screen values win; the Overhaul tab
    // writes back through cfg_set so both menus always agree (live).
    if ((s = cfg_get("TOTK_OVERHAUL_PCSS_STR")) != NULL) O.cfg.pcss_strength = clampi(atoi(s), 0, 200);
    else if ((s = cfg_get("TOTK_PCSS")) != NULL) O.cfg.pcss_strength = clampi(atoi(s), 0, 200);
    if ((s = cfg_get("TOTK_OVERHAUL_CONTACT_STR")) != NULL) O.cfg.contact_strength = clampi(atoi(s), 0, 100);
    else if ((s = cfg_get("TOTK_CONTACT_SHADOWS")) != NULL) O.cfg.contact_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_CONTACT_SOFT")) != NULL) O.cfg.contact_soft = atoi(s) != 0 ? 1 : 0;
    if ((s = cfg_get("TOTK_PCSS_MAXR")) != NULL) O.cfg.pcss_maxr = clampi(atoi(s), 0, 20);
    if ((s = cfg_get("TOTK_PCSS_SEARCH")) != NULL) O.cfg.pcss_search = clampi(atoi(s), 0, 20);
    if ((s = cfg_get("TOTK_OVERHAUL_FLAGS")) != NULL) {
        unsigned f = (unsigned)atoi(s);
        O.cfg.ao_on    = (f & (1u << 0)) ? 1 : 0;
        O.cfg.ssil_on  = (f & (1u << 1)) ? 1 : 0;
        O.cfg.gi_on    = (f & (1u << 2)) ? 1 : 0;
        O.cfg.ssr_on   = (f & (1u << 3)) ? 1 : 0;
        O.cfg.water_on = (f & (1u << 4)) ? 1 : 0;
        O.cfg.vfx_on   = (f & (1u << 5)) ? 1 : 0;
        O.cfg.wet_on   = (f & (1u << 6)) ? 1 : 0;
        O.cfg.skin_on  = (f & (1u << 7)) ? 1 : 0;
        O.cfg.fog_on   = (f & (1u << 8)) ? 1 : 0;
        O.cfg.dof_on   = (f & (1u << 9)) ? 1 : 0;
    } else {
        // Backwards-compatible default for older totk.ini without TOTK_OVERHAUL_FLAGS
        O.cfg.ao_on = O.cfg.ssil_on = O.cfg.gi_on = O.cfg.ssr_on = O.cfg.water_on = 1;
        O.cfg.vfx_on = O.cfg.wet_on = O.cfg.skin_on = O.cfg.fog_on = 1;
        O.cfg.dof_on = (cfg_get("TOTK_OVERHAUL_DOF") != NULL && O.cfg.dof_strength > 0) ? 1 : 0;
        if (O.cfg.dof_strength == 0) O.cfg.dof_strength = 45;
    }
}

static void save_cfg_ini(const VkOverhaulCfg *c) {
    char buf[32];
    unsigned flags =
        (c->ao_on    ? (1u << 0) : 0u) |
        (c->ssil_on  ? (1u << 1) : 0u) |
        (c->gi_on    ? (1u << 2) : 0u) |
        (c->ssr_on   ? (1u << 3) : 0u) |
        (c->water_on ? (1u << 4) : 0u) |
        (c->vfx_on   ? (1u << 5) : 0u) |
        (c->wet_on   ? (1u << 6) : 0u) |
        (c->skin_on  ? (1u << 7) : 0u) |
        (c->fog_on   ? (1u << 8) : 0u) |
        (c->dof_on   ? (1u << 9) : 0u);
    snprintf(buf, sizeof buf, "%d", c->enabled); cfg_set("TOTK_OVERHAUL", buf);
    snprintf(buf, sizeof buf, "%d", c->preset); cfg_set("TOTK_OVERHAUL_PRESET", buf);
    snprintf(buf, sizeof buf, "%d", c->ao_strength); cfg_set("TOTK_OVERHAUL_AO", buf);
    snprintf(buf, sizeof buf, "%d", c->ao_radius_cm); cfg_set("TOTK_OVERHAUL_AO_RADIUS", buf);
    snprintf(buf, sizeof buf, "%d", c->ssil_strength); cfg_set("TOTK_OVERHAUL_SSIL", buf);
    snprintf(buf, sizeof buf, "%d", c->gi_strength); cfg_set("TOTK_OVERHAUL_GI", buf);
    snprintf(buf, sizeof buf, "%d", c->ssr_strength); cfg_set("TOTK_OVERHAUL_SSR", buf);
    snprintf(buf, sizeof buf, "%d", c->water_strength); cfg_set("TOTK_OVERHAUL_WATER", buf);
    snprintf(buf, sizeof buf, "%d", c->wet_strength); cfg_set("TOTK_OVERHAUL_WET", buf);
    snprintf(buf, sizeof buf, "%d", c->skin_strength); cfg_set("TOTK_OVERHAUL_SKIN", buf);
    snprintf(buf, sizeof buf, "%d", c->fog_strength); cfg_set("TOTK_OVERHAUL_FOG", buf);
    snprintf(buf, sizeof buf, "%d", c->rfog_on); cfg_set("TOTK_OVERHAUL_RFOG", buf);
    snprintf(buf, sizeof buf, "%d", c->motes_strength); cfg_set("TOTK_OVERHAUL_MOTES", buf);
    snprintf(buf, sizeof buf, "%d", c->motes_on); cfg_set("TOTK_OVERHAUL_MOTES_ON", buf);
    snprintf(buf, sizeof buf, "%d", c->dof_strength); cfg_set("TOTK_OVERHAUL_DOF", buf);
    snprintf(buf, sizeof buf, "%d", c->bloom_strength); cfg_set("TOTK_OVERHAUL_BLOOM", buf);
    snprintf(buf, sizeof buf, "%d", c->lod_bias_100); cfg_set("TOTK_OVERHAUL_LOD_BIAS", buf);
    snprintf(buf, sizeof buf, "%u", flags); cfg_set("TOTK_OVERHAUL_FLAGS", buf);
    snprintf(buf, sizeof buf, "%d", c->auto_preset); cfg_set("TOTK_OVERHAUL_AUTO_PRESET", buf);
    snprintf(buf, sizeof buf, "%d", c->auto_budget_100); cfg_set("TOTK_OVERHAUL_AUTO_BUDGET", buf);
    snprintf(buf, sizeof buf, "%d", c->lexp_on); cfg_set("TOTK_OVERHAUL_LEXP", buf);
    snprintf(buf, sizeof buf, "%d", c->lexp_strength); cfg_set("TOTK_OVERHAUL_LEXP_STRENGTH", buf);
    snprintf(buf, sizeof buf, "%d", c->shadow_gate); cfg_set("TOTK_OVERHAUL_SHADOW_GATE", buf);
    snprintf(buf, sizeof buf, "%d", c->vis_contact); cfg_set("TOTK_OVERHAUL_VIS_CONTACT", buf);
    snprintf(buf, sizeof buf, "%d", c->vfx_occl); cfg_set("TOTK_OVERHAUL_VFX_OCCL", buf);
    snprintf(buf, sizeof buf, "%d", c->vis_mode); cfg_set("TOTK_OVERHAUL_VIS_MODE", buf);
    snprintf(buf, sizeof buf, "%d", c->apply_mode); cfg_set("TOTK_OVERHAUL_APPLY_MODE", buf);
    snprintf(buf, sizeof buf, "%d", c->pcss_on); cfg_set("TOTK_OVERHAUL_PCSS_ON", buf);
    snprintf(buf, sizeof buf, "%d", c->contact_on); cfg_set("TOTK_OVERHAUL_CONTACT_ON", buf);
    // Base-game shadow keys are written directly by the Overhaul tab (and
    // the Screen tab) via cfg_set -- single writer, no struct round-trip, so
    // a toggle can never be clobbered by a stale struct copy. The mirrors
    // below only persist the tab's own on/off + slider state for restart.
    snprintf(buf, sizeof buf, "%d", c->pcss_strength); cfg_set("TOTK_OVERHAUL_PCSS_STR", buf);
    snprintf(buf, sizeof buf, "%d", c->contact_strength); cfg_set("TOTK_OVERHAUL_CONTACT_STR", buf);
    snprintf(buf, sizeof buf, "%d", c->contact_soft); cfg_set("TOTK_CONTACT_SOFT", buf);
    snprintf(buf, sizeof buf, "%d", c->pcss_maxr); cfg_set("TOTK_PCSS_MAXR", buf);
    snprintf(buf, sizeof buf, "%d", c->pcss_search); cfg_set("TOTK_PCSS_SEARCH", buf);
}

int vk_overhaul_want_hook(void) {
    load_cfg_once();
    return 1;
}

int vk_overhaul_active(void) {
    load_cfg_once();
    return O.cfg.enabled != 0;
}

float vk_overhaul_lod_bias(void) {
    load_cfg_once();
    return O.cfg.enabled ? (float)O.cfg.lod_bias_100 * 0.01f : 0.0f;
}

void vk_overhaul_get_cfg(VkOverhaulCfg *out) {
    load_cfg_once();
    *out = O.cfg;
}

void vk_overhaul_set_cfg(const VkOverhaulCfg *in, int save_ini) {
    load_cfg_once();
    VkOverhaulCfg c = *in;
    c.enabled = c.enabled ? 1 : 0;
    c.preset = clampi(c.preset, 0, 4);
    c.ao_strength = clampi(c.ao_strength, 0, 100);
    c.ao_radius_cm = clampi(c.ao_radius_cm, 40, 200);
    c.ssil_strength = clampi(c.ssil_strength, 0, 130);
    c.gi_strength = clampi(c.gi_strength, 0, 130);
    c.ssr_strength = clampi(c.ssr_strength, 0, 120);
    c.water_strength = clampi(c.water_strength, 0, 100);
    c.wet_strength = clampi(c.wet_strength, 0, 100);
    c.skin_strength = clampi(c.skin_strength, 0, 100);
    c.fog_strength = clampi(c.fog_strength, 0, 100);
    c.dof_strength = clampi(c.dof_strength, 0, 100);
    c.bloom_strength = clampi(c.bloom_strength, 0, 200);
    c.lod_bias_100 = clampi(c.lod_bias_100, -100, 0);
    c.debug_view = clampi(c.debug_view, 0, 18);
    c.ao_on = c.ao_on ? 1 : 0;
    c.ssil_on = c.ssil_on ? 1 : 0;
    c.gi_on = c.gi_on ? 1 : 0;
    c.ssr_on = c.ssr_on ? 1 : 0;
    c.water_on = c.water_on ? 1 : 0;
    c.vfx_on = c.vfx_on ? 1 : 0;
    c.wet_on = c.wet_on ? 1 : 0;
    c.skin_on = c.skin_on ? 1 : 0;
    c.fog_on = c.fog_on ? 1 : 0;
    c.rfog_on = c.rfog_on ? 1 : 0;
    c.motes_on = c.motes_on ? 1 : 0;
    c.motes_strength = clampi(c.motes_strength, 0, 100);
    c.dof_on = c.dof_on ? 1 : 0;
    c.auto_preset = c.auto_preset ? 1 : 0;
    c.auto_budget_100 = clampi(c.auto_budget_100, 30, 1000);
    c.lexp_on = c.lexp_on ? 1 : 0;
    c.lexp_strength = clampi(c.lexp_strength, 0, 100);
    c.shadow_gate = clampi(c.shadow_gate, 0, 100);
    c.vis_contact = clampi(c.vis_contact, 0, 100);
    c.vfx_occl = clampi(c.vfx_occl, 0, 100);
    c.vis_mode = c.vis_mode ? 1 : 0;
    c.apply_mode = c.apply_mode ? 1 : 0;
    c.pcss_on = c.pcss_on ? 1 : 0;
    c.contact_on = c.contact_on ? 1 : 0;
    c.pcss_strength = clampi(c.pcss_strength, 0, 200);
    c.contact_strength = clampi(c.contact_strength, 0, 100);
    c.contact_soft = c.contact_soft ? 1 : 0;
    c.pcss_maxr = clampi(c.pcss_maxr, 0, 20);
    c.pcss_search = clampi(c.pcss_search, 0, 20);
    // Apply mode: 1 = immediate (default). 0 = stage: persist to the ini but
    // keep the running O.cfg untouched, so preset/slider changes only take
    // effect at the next start (the get_cfg path below always reads O.cfg).
    // The apply-mode toggle itself always applies immediately (it is the
    // switch that decides), as do debug_view and the INSERT enable toggle,
    // which are session tools rather than picture settings.
    // Shadow toggles/sliders always land immediately (base-game session
    // tools, like debug_view/INSERT): write the effective base keys now --
    // unless the overhaul is INSERT-off, in which case only an explicit
    // shadow-field change may resurrect them (a stray set_cfg from the debug
    // combo must not undo the INSERT zeroing).
    {
        int shadow_changed = (c.pcss_on != O.cfg.pcss_on || c.contact_on != O.cfg.contact_on ||
                              c.pcss_strength != O.cfg.pcss_strength || c.contact_strength != O.cfg.contact_strength ||
                              c.contact_soft != O.cfg.contact_soft || c.pcss_maxr != O.cfg.pcss_maxr ||
                              c.pcss_search != O.cfg.pcss_search);
        if (c.enabled || shadow_changed) {
            char b2[16];
            snprintf(b2, sizeof b2, "%d", c.pcss_on ? c.pcss_strength : 0); cfg_set("TOTK_PCSS", b2);
            snprintf(b2, sizeof b2, "%d", c.contact_on ? c.contact_strength : 0); cfg_set("TOTK_CONTACT_SHADOWS", b2);
            snprintf(b2, sizeof b2, "%d", c.contact_soft); cfg_set("TOTK_CONTACT_SOFT", b2);
            snprintf(b2, sizeof b2, "%d", c.pcss_maxr); cfg_set("TOTK_PCSS_MAXR", b2);
            snprintf(b2, sizeof b2, "%d", c.pcss_search); cfg_set("TOTK_PCSS_SEARCH", b2);
        }
    }
    if (!c.apply_mode && O.cfg_loaded) {
        VkOverhaulCfg live = O.cfg;
        live.apply_mode = 0;
        live.debug_view = c.debug_view;
        live.enabled = c.enabled;
        live.pcss_on = c.pcss_on;
        live.contact_on = c.contact_on;
        live.pcss_strength = c.pcss_strength;
        live.contact_strength = c.contact_strength;
        live.contact_soft = c.contact_soft;
        live.pcss_maxr = c.pcss_maxr;
        live.pcss_search = c.pcss_search;
        O.cfg = live;
        if (save_ini) save_cfg_ini(&c);
        return;
    }
    O.cfg = c;
    if (!O.cfg.enabled) {
        O.stats.gpu_ms = O.stats.water_ms = O.stats.dof_ms = O.stats.vfx_ms = O.stats.lexp_ms = 0.0f;
    }
    if (save_ini) save_cfg_ini(&c);
}

int vk_overhaul_toggle(void) {
    load_cfg_once();
    int next = O.cfg.enabled ? 0 : 1;
    O.cfg.enabled = next;
    if (!next) {
        O.stats.gpu_ms = O.stats.water_ms = O.stats.dof_ms = O.stats.vfx_ms = O.stats.lexp_ms = 0.0f;
    }
    char buf[8];
    snprintf(buf, sizeof buf, "%d", next);
    cfg_set("TOTK_OVERHAUL", buf);
    // INSERT is the master A/B switch: turning the overhaul OFF also zeroes
    // the base-game PCSS/contact strengths live (and restores the tab sliders
    // when turned back on), so a single keypress gives a true vanilla-vs-
    // overhaul comparison AND sheds their GPU cost (pcss.x==0 takes the
    // game's single compare; contact strength 0 skips the march entirely).
    // The tab's on/off toggles remain the fine-grained control; this only
    // drives the effective base keys, never the stored slider values.
    {
        char b2[16];
        snprintf(b2, sizeof b2, "%d", next ? (O.cfg.pcss_on ? O.cfg.pcss_strength : 0) : 0);
        cfg_set("TOTK_PCSS", b2);
        snprintf(b2, sizeof b2, "%d", next ? (O.cfg.contact_on ? O.cfg.contact_strength : 0) : 0);
        cfg_set("TOTK_CONTACT_SHADOWS", b2);
    }
    rt_log("vk_overhaul: live toggle -> %s%s", next ? "ON" : "OFF",
           next ? "" : " (PCSS/contact zeroed)");
    return next;
}


void vk_overhaul_apply_preset(int preset, int save_ini) {
    VkOverhaulCfg c;
    vk_overhaul_get_cfg(&c);
    preset_into_cfg(&c, preset);
    vk_overhaul_set_cfg(&c, save_ini);
    auto_preset_note_manual();
}

void vk_overhaul_reset_defaults(int save_ini) {
    VkOverhaulCfg c;
    vk_overhaul_get_cfg(&c);   // keep session fields (apply mode, shadow mirrors) across the reset
    c.enabled = 1;
    c.debug_view = 0;
    preset_into_cfg(&c, 2);   // Ultra (default preset)
    vk_overhaul_set_cfg(&c, save_ini);
}

void vk_overhaul_clear_gi_cache(void) {
    O.gi_clear_req = 1;
    O.env_cube.clear_req = 1;
}

void vk_overhaul_run_test(void) {
    vk_dump_arm_next(3);   // 3 presents of margin: the click lands between frames
}

void vk_overhaul_get_stats(VkOverhaulStats *out) {
    out->hook_active = O.stats.hook_active;
    out->gi_active = O.stats.gi_active;
    out->ssr_active = O.stats.ssr_active;
    out->has_gbuf_albedo = O.stats.has_gbuf_albedo;
    out->width = O.stats.width;
    out->height = O.stats.height;
    out->ao_w = O.stats.ao_w;
    out->ao_h = O.stats.ao_h;
    out->vol_w = O.stats.vol_w;
    out->vol_h = O.stats.vol_h;
    out->ssr_w = O.stats.ssr_w;
    out->ssr_h = O.stats.ssr_h;
    out->gpu_ms = O.stats.gpu_ms;
    out->water_ms = O.stats.water_ms;
    out->dof_ms = O.stats.dof_ms;
    out->vfx_ms = O.stats.vfx_ms;
    out->lexp_ms = O.stats.lexp_ms;
    out->frame_count = O.stats.frame_count;
    out->preset_auto = (O.cfg.auto_preset && O.cfg.enabled) ? 1 : 0;
    out->preset_auto_cur = O.auto_cur_preset;
    out->preset_auto_ms = O.auto_ema_ms;
}

// Manual preset change: adopt it as the ladder's current rung and re-arm the
// 60-frame settle before the ladder may step again. The EMA is kept (same
// scene, new preset) so the ladder re-decides quickly but still needs the
// full settle window at the new rung before acting.
static void auto_preset_note_manual(void) {
    O.auto_cur_preset = clampi(O.cfg.preset, 0, 4);
    O.auto_frames = 0;
    O.auto_cooldown = 0;
}

// Called once per frame from the main exec hook (before the cfg snapshot).
// Reads the ring slot recorded two frames ago (the GPU has had a full frame
// to finish it), updates the EMA of overhaul GPU time, and steps the preset
// ladder when the EMA sits outside the budget band for a sustained window.
// No-op (apart from keeping auto_cur_preset in sync) when the ladder is off.
static void auto_preset_step(void) {
    if (!O.qring || !O.ts_period_ns) return;
    VkOverhaulCfg cfg;
    vk_overhaul_get_cfg(&cfg);
    if (!cfg.auto_preset || !cfg.enabled) {
        O.auto_cur_preset = cfg.preset;
        O.auto_frames = 0;
        O.auto_cooldown = 0;
        return;
    }
    if (cfg.preset != O.auto_cur_preset) {   // manual change (UI/ini) or first enable
        O.auto_cur_preset = cfg.preset;
        O.auto_frames = 0;
        O.auto_cooldown = 0;
    }
    if (O.frame_idx < 3) return;   // no complete slot yet
    uint32_t rf = O.frame_idx - 2;
    uint32_t qb = OVH_QRING_BASE(rf);
    VkCtx *c = vk_ctx();
    if (!c) return;
    // Interleaved layout (stride 2*8): ts[2*i] = value, ts[2*i+1] = availability
    // bit for query i (same pattern as vk_astc.c's timestamp slots).
    uint64_t ts[OVH_QRING_QPF * 2];
    if (vkGetQueryPoolResults(c->device, O.qring, qb, OVH_QRING_QPF, sizeof ts, ts, sizeof(uint64_t) * 2,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS)
        return;   // not available yet; try again next frame (slot not reset until frame+2 again)
    // Availability is definitive: set iff the query was written since its
    // last reset. Without this, a frame whose main hook never ran (overhaul
    // toggled off mid-flight) would read back the previous occupant's
    // perfectly-ordered stale timestamps and pollute the EMA. Main (0,1)
    // must both be present; water (2,3,4) / VFX (5,6) contribute only when
    // fully written, which is exactly what the overhaul spent.
    if (!ts[1] || !ts[3]) return;
    double k = (double)O.ts_period_ns * 1e-6;
    if (!(ts[2] > ts[0])) return;
    float main_ms = (float)((ts[2] - ts[0]) * k);
    float water_ms = 0.0f, vfx_ms = 0.0f;
    if (ts[5] && ts[7] && ts[9] && ts[8] > ts[4] && ts[6] >= ts[4] && ts[8] >= ts[6])
        water_ms = (float)((ts[8] - ts[4]) * k);
    if (ts[11] && ts[13] && ts[12] > ts[10])
        vfx_ms = (float)((ts[12] - ts[10]) * k);
    float total = main_ms + water_ms + vfx_ms;
    if (total <= 0.0f) return;   // timestamps unavailable this frame; don't pollute the EMA
    if (O.auto_frames == 0 && O.auto_cooldown == 0 && O.auto_ema_ms == 0.0f) O.auto_ema_ms = total;
    else O.auto_ema_ms += 0.05f * (total - O.auto_ema_ms);
    O.stats.preset_auto_ms = O.auto_ema_ms;
    if (O.auto_cooldown > 0) { O.auto_cooldown--; return; }
    if (++O.auto_frames < 60) return;
    float budget = (float)cfg.auto_budget_100 * 0.01f;
    int next = O.auto_cur_preset;
    if (O.auto_ema_ms > budget * 1.15f && next > 0) next--;
    else if (O.auto_ema_ms < budget * 0.65f && next < 4) next++;
    if (next == O.auto_cur_preset) { O.auto_frames = 0; return; }   // at a rail or inside the band
    VkOverhaulCfg nc;
    vk_overhaul_get_cfg(&nc);
    preset_into_cfg(&nc, next);
    nc.auto_preset = cfg.auto_preset;          // keep the ladder armed
    nc.apply_mode = 1;                         // the ladder is a live perf governor: never staged
    nc.auto_budget_100 = cfg.auto_budget_100;
    // Shadow fields now live in the preset table (preset_into_cfg above):
    // ladder steps deliberately change them with everything else.
    vk_overhaul_set_cfg(&nc, 1);
    O.auto_cur_preset = next;
    O.auto_frames = 0;
    O.auto_cooldown = 90;
    rt_log("vk_overhaul: auto preset %d -> %d (overhaul %.2f ms vs budget %.2f ms)",
           cfg.preset, next, (double)O.auto_ema_ms, (double)budget);
}

void vk_overhaul_log_gbuffer(const VkExec *ex) {
    if (O.gbuf_logged) return;
    O.gbuf_logged = 1;
    rt_log("vk_overhaul: G-buffer detected (%ux%u, ncolor=%u, depth_fmt=%u):",
           ex->pass_w, ex->pass_h, ex->pass_ncolor, (unsigned)ex->depth.format);
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++) {
        const VkExecTarget *t = &ex->color[i];
        rt_log("vk_overhaul:   color[%u]: fmt=%u %ux%u", i, (unsigned)t->format, t->width, t->height);
    }
}

static void destroy_target(VkDevice dev, OvhTarget *t) {
    if (t->view) { vkDestroyImageView(dev, t->view, NULL); t->view = VK_NULL_HANDLE; }
    if (t->img)  { vkDestroyImage(dev, t->img, NULL); t->img = VK_NULL_HANDLE; }
    if (t->mem)  { vkFreeMemory(dev, t->mem, NULL); t->mem = VK_NULL_HANDLE; }
    t->w = t->h = 0;
    t->initialized = 0;
}

static int ensure_target_fmt(VkCtx *c, OvhTarget *t, uint32_t w, uint32_t h, VkFormat fmt, const char *label) {
    if (t->img && t->w == w && t->h == h && t->fmt == fmt) return 1;
    if (t->img) {
        vk_queue_lock();
        vk_dlssg_device_wait_idle(c->device);
        vk_queue_unlock();
        destroy_target(c->device, t);
    }
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(c->device, &ici, NULL, &t->img) != VK_SUCCESS) return 0;

    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->device, t->img, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mem_idx = i;
            break;
        }
    }
    if (mem_idx == UINT32_MAX) { destroy_target(c->device, t); return 0; }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory(c->device, &mai, NULL, &t->mem) != VK_SUCCESS ||
        vkBindImageMemory(c->device, t->img, t->mem, 0) != VK_SUCCESS) {
        destroy_target(c->device, t);
        return 0;
    }

    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = t->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(c->device, &vci, NULL, &t->view) != VK_SUCCESS) {
        destroy_target(c->device, t);
        return 0;
    }
    t->w = w;
    t->h = h;
    t->fmt = fmt;
    t->initialized = 0;
    rt_log("vk_overhaul: allocated DEVICE_LOCAL %s target %ux%u", label, w, h);
    return 1;
}

static int ensure_target(VkCtx *c, OvhTarget *t, uint32_t w, uint32_t h, const char *label) {
    return ensure_target_fmt(c, t, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, label);
}

static int create_compute_pipe(VkDevice dev, const uint32_t *spv, size_t spv_bytes,
                               const VkDescriptorSetLayoutBinding *binds, uint32_t nbinds,
                               VkDescriptorSetLayout *out_dsl, VkPipelineLayout *out_lay, VkPipeline *out_pipe) {
    VkDescriptorSetLayoutCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        .bindingCount = nbinds,
        .pBindings = binds,
    };
    if (vkCreateDescriptorSetLayout(dev, &dci, NULL, out_dsl) != VK_SUCCESS) return 0;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo li = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = out_dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pr,
    };
    if (vkCreatePipelineLayout(dev, &li, NULL, out_lay) != VK_SUCCESS) return 0;
    VkShaderModuleCreateInfo mi = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes, .pCode = spv,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &mi, NULL, &mod) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main",
        },
        .layout = *out_lay,
    };
    VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, out_pipe);
    vkDestroyShaderModule(dev, mod, NULL);
    return r == VK_SUCCESS;
}

static int create_buffer_mem(VkCtx *c, VkDeviceSize size, VkBufferUsageFlags usage,
                             VkMemoryPropertyFlags props, VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(c->device, &bci, NULL, out_buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, *out_buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) {
            mem_idx = i;
            break;
        }
    }
    if (mem_idx == UINT32_MAX) {
        vkDestroyBuffer(c->device, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return 0;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory(c->device, &mai, NULL, out_mem) != VK_SUCCESS ||
        vkBindBufferMemory(c->device, *out_buf, *out_mem, 0) != VK_SUCCESS) {
        if (*out_mem) { vkFreeMemory(c->device, *out_mem, NULL); *out_mem = VK_NULL_HANDLE; }
        vkDestroyBuffer(c->device, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return 0;
    }
    return 1;
}

static void destroy_hiz(VkDevice dev, OvhHiZ *h) {
    if (h->full_view) vkDestroyImageView(dev, h->full_view, NULL);
    for (uint32_t m = 0; m < OVH_HIZ_MIPS; m++) {
        if (h->mip_view[m]) vkDestroyImageView(dev, h->mip_view[m], NULL);
    }
    if (h->img) vkDestroyImage(dev, h->img, NULL);
    if (h->mem) vkFreeMemory(dev, h->mem, NULL);
    memset(h, 0, sizeof *h);
}

static int ensure_hiz(VkCtx *c, OvhHiZ *h, uint32_t full_w, uint32_t full_h) {
    uint32_t w0 = ((full_w + 31u) / 32u) * 16u;
    uint32_t h0 = ((full_h + 31u) / 32u) * 16u;
    if (w0 < 16u) w0 = 16u;
    if (h0 < 16u) h0 = 16u;
    if (h->img && h->w == w0 && h->h == h0) return 1;
    if (h->img) {
        vk_queue_lock();
        vk_dlssg_device_wait_idle(c->device);
        vk_queue_unlock();
        destroy_hiz(c->device, h);
    }
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R32G32_SFLOAT,
        .extent = {w0, h0, 1},
        .mipLevels = OVH_HIZ_MIPS,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(c->device, &ici, NULL, &h->img) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->device, h->img, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mem_idx = i;
            break;
        }
    }
    if (mem_idx == UINT32_MAX) { destroy_hiz(c->device, h); return 0; }
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mem_idx};
    if (vkAllocateMemory(c->device, &mai, NULL, &h->mem) != VK_SUCCESS ||
        vkBindImageMemory(c->device, h->img, h->mem, 0) != VK_SUCCESS) {
        destroy_hiz(c->device, h);
        return 0;
    }
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = h->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R32G32_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_HIZ_MIPS, 0, 1},
    };
    if (vkCreateImageView(c->device, &vci, NULL, &h->full_view) != VK_SUCCESS) {
        destroy_hiz(c->device, h);
        return 0;
    }
    for (uint32_t m = 0; m < OVH_HIZ_MIPS; m++) {
        vci.subresourceRange.baseMipLevel = m;
        vci.subresourceRange.levelCount = 1;
        if (vkCreateImageView(c->device, &vci, NULL, &h->mip_view[m]) != VK_SUCCESS) {
            destroy_hiz(c->device, h);
            return 0;
        }
    }
    h->w = w0;
    h->h = h0;
    h->initialized = 0;
    return 1;
}

static void init_hiz_layout_if_needed(VkCommandBuffer cb, OvhHiZ *h) {
    if (h->initialized) return;
    VkImageMemoryBarrier2 ib = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .image = h->img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_HIZ_MIPS, 0, 1},
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &dep);
    h->initialized = 1;
}

static void dispatch_hiz_lds(VkCommandBuffer cb, VkImageView d32_v, uint32_t full_w, uint32_t full_h, const VkDescriptorBufferInfo *bi_ubo) {
    VkDescriptorImageInfo di_src = {O.samp_nearest, d32_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_m0  = {VK_NULL_HANDLE, O.hiz.mip_view[0], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_m1  = {VK_NULL_HANDLE, O.hiz.mip_view[1], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_m2  = {VK_NULL_HANDLE, O.hiz.mip_view[2], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_m3  = {VK_NULL_HANDLE, O.hiz.mip_view[3], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_m4  = {VK_NULL_HANDLE, O.hiz.mip_view[4], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w_hz[7] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_src},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_m0},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_m1},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_m2},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_m3},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_m4},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = bi_ubo},
    };
    float pc_hz[16] = {(float)O.hiz.w, (float)O.hiz.h, (float)full_w, (float)full_h,
                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_hiz);
    rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_hiz, 0, 7, w_hz);
    vkCmdPushConstants(cb, O.lay_hiz, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_hz, pc_hz);
    vkCmdDispatch(cb, O.hiz.w / 16u, O.hiz.h / 16u, 1u);
}

static void destroy_color_pyr(VkDevice dev, OvhColorPyr *p) {
    if (p->full_view) vkDestroyImageView(dev, p->full_view, NULL);
    for (uint32_t m = 0; m < OVH_COLOR_MIPS; m++) {
        if (p->mip_view[m]) vkDestroyImageView(dev, p->mip_view[m], NULL);
    }
    if (p->img) vkDestroyImage(dev, p->img, NULL);
    if (p->mem) vkFreeMemory(dev, p->mem, NULL);
    memset(p, 0, sizeof *p);
}

static int ensure_color_pyr(VkCtx *c, OvhColorPyr *p, uint32_t full_w, uint32_t full_h) {
    uint32_t w0 = (full_w + 1u) / 2u;
    uint32_t h0 = (full_h + 1u) / 2u;
    if (w0 < 1u) w0 = 1u;
    if (h0 < 1u) h0 = 1u;
    if (p->img && p->w == w0 && p->h == h0) return 1;
    if (p->img) {
        vk_queue_lock();
        vk_dlssg_device_wait_idle(c->device);
        vk_queue_unlock();
        destroy_color_pyr(c->device, p);
    }
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = {w0, h0, 1},
        .mipLevels = OVH_COLOR_MIPS,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(c->device, &ici, NULL, &p->img) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->device, p->img, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mem_idx = i;
            break;
        }
    }
    if (mem_idx == UINT32_MAX) { destroy_color_pyr(c->device, p); return 0; }
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mem_idx};
    if (vkAllocateMemory(c->device, &mai, NULL, &p->mem) != VK_SUCCESS ||
        vkBindImageMemory(c->device, p->img, p->mem, 0) != VK_SUCCESS) {
        destroy_color_pyr(c->device, p);
        return 0;
    }
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = p->img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_COLOR_MIPS, 0, 1},
    };
    if (vkCreateImageView(c->device, &vci, NULL, &p->full_view) != VK_SUCCESS) {
        destroy_color_pyr(c->device, p);
        return 0;
    }
    for (uint32_t m = 0; m < OVH_COLOR_MIPS; m++) {
        vci.subresourceRange.baseMipLevel = m;
        vci.subresourceRange.levelCount = 1;
        if (vkCreateImageView(c->device, &vci, NULL, &p->mip_view[m]) != VK_SUCCESS) {
            destroy_color_pyr(c->device, p);
            return 0;
        }
    }
    p->w = w0;
    p->h = h0;
    p->initialized = 0;
    rt_log("vk_overhaul: allocated DEVICE_LOCAL ColorPyr target %ux%u (%u mips)", w0, h0, OVH_COLOR_MIPS);
    return 1;
}

static void init_color_pyr_layout_if_needed(VkCommandBuffer cb, OvhColorPyr *p) {
    if (p->initialized) return;
    VkImageMemoryBarrier2 ib = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .image = p->img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_COLOR_MIPS, 0, 1},
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &dep);
    p->initialized = 1;
}

static void record_color_pyr(VkCommandBuffer cb, VkImageView src_view, uint32_t src_full_w, uint32_t src_full_h, float clamp_luma, uint32_t max_mips) {
    init_color_pyr_layout_if_needed(cb, &O.color_pyr);
    if (max_mips > OVH_COLOR_MIPS) max_mips = OVH_COLOR_MIPS;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_cpyr);
    uint32_t src_w = src_full_w, src_h = src_full_h;
    for (uint32_t m = 0; m < max_mips; m++) {
        uint32_t dst_w = O.color_pyr.w >> m;
        uint32_t dst_h = O.color_pyr.h >> m;
        if (dst_w < 1u) dst_w = 1u;
        if (dst_h < 1u) dst_h = 1u;
        VkDescriptorImageInfo di_src = {O.samp_linear, (m == 0u) ? src_view : O.color_pyr.mip_view[m - 1u], VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_dst = {VK_NULL_HANDLE, O.color_pyr.mip_view[m], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_cp[2] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_src},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_dst},
        };
        float pc_cp[16] = {(float)dst_w, (float)dst_h, 1.0f / (float)src_w, 1.0f / (float)src_h,
                           (m == 0u) ? 0.0f : 1.0f, clamp_luma, 0.0f, 0.0f,
                           0, 0, 0, 0, 0, 0, 0, 0};
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_cpyr, 0, 2, w_cp);
        vkCmdPushConstants(cb, O.lay_cpyr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_cp, pc_cp);
        vkCmdDispatch(cb, (dst_w + 7u) / 8u, (dst_h + 7u) / 8u, 1u);
        VkImageMemoryBarrier2 ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .image = O.color_pyr.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1},
        };
        VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
        vkCmdPipelineBarrier2(cb, &dep);
        src_w = dst_w;
        src_h = dst_h;
    }
}

static void destroy_env_cube(VkDevice dev, OvhEnvCube *e) {
    if (e->cube_view) vkDestroyImageView(dev, e->cube_view, NULL);
    for (uint32_t m = 0; m < OVH_ENV_MIPS; m++) {
        if (e->mip_cube_view[m]) vkDestroyImageView(dev, e->mip_cube_view[m], NULL);
        if (e->mip_arr_view[m]) vkDestroyImageView(dev, e->mip_arr_view[m], NULL);
    }
    if (e->img) vkDestroyImage(dev, e->img, NULL);
    if (e->mem) vkFreeMemory(dev, e->mem, NULL);
    memset(e, 0, sizeof *e);
}

static int ensure_env_cube(VkCtx *c, OvhEnvCube *e) {
    if (e->img && e->res == OVH_ENV_RES) return 1;
    if (e->img) {
        vk_queue_lock();
        vk_dlssg_device_wait_idle(c->device);
        vk_queue_unlock();
        destroy_env_cube(c->device, e);
    }
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent = {OVH_ENV_RES, OVH_ENV_RES, 1},
        .mipLevels = OVH_ENV_MIPS,
        .arrayLayers = 6,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(c->device, &ici, NULL, &e->img) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->device, e->img, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            mem_idx = i;
            break;
        }
    }
    if (mem_idx == UINT32_MAX) { destroy_env_cube(c->device, e); return 0; }
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mem_idx};
    if (vkAllocateMemory(c->device, &mai, NULL, &e->mem) != VK_SUCCESS ||
        vkBindImageMemory(c->device, e->img, e->mem, 0) != VK_SUCCESS) {
        destroy_env_cube(c->device, e);
        return 0;
    }
    VkImageViewCreateInfo cv = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = e->img,
        .viewType = VK_IMAGE_VIEW_TYPE_CUBE,
        .format = VK_FORMAT_R16G16B16A16_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_ENV_MIPS, 0, 6},
    };
    if (vkCreateImageView(c->device, &cv, NULL, &e->cube_view) != VK_SUCCESS) {
        destroy_env_cube(c->device, e);
        return 0;
    }
    for (uint32_t m = 0; m < OVH_ENV_MIPS; m++) {
        cv.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
        cv.subresourceRange.baseMipLevel = m;
        cv.subresourceRange.levelCount = 1;
        VkImageViewCreateInfo av = cv;
        av.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        if (vkCreateImageView(c->device, &cv, NULL, &e->mip_cube_view[m]) != VK_SUCCESS ||
            vkCreateImageView(c->device, &av, NULL, &e->mip_arr_view[m]) != VK_SUCCESS) {
            destroy_env_cube(c->device, e);
            return 0;
        }
    }
    e->res = OVH_ENV_RES;
    e->initialized = 0;
    e->clear_req = 1;
    rt_log("vk_overhaul: allocated DEVICE_LOCAL EnvCube target %ux%ux6 (%u mips)", OVH_ENV_RES, OVH_ENV_RES, OVH_ENV_MIPS);
    return 1;
}

static void clear_env_cube_if_needed(VkCommandBuffer cb, OvhEnvCube *e, int cur_depths, const char *reason) {
    int need = (!e->initialized || e->clear_req || (e->initialized && cur_depths != e->prev_depths));
    if (!need) return;
    VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_ENV_MIPS, 0, 6};
    VkImageMemoryBarrier2 ib0 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = e->initialized ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = e->initialized ? (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) : VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .oldLayout = e->initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .image = e->img,
        .subresourceRange = rng,
    };
    VkDependencyInfo dep0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib0};
    vkCmdPipelineBarrier2(cb, &dep0);
    VkClearColorValue zero = {{0.0f, 0.0f, 0.0f, 0.0f}};
    vkCmdClearColorImage(cb, e->img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    VkImageMemoryBarrier2 ib1 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .image = e->img,
        .subresourceRange = rng,
    };
    VkDependencyInfo dep1 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib1};
    vkCmdPipelineBarrier2(cb, &dep1);
    e->initialized = 1;
    e->clear_req = 0;
    e->prev_depths = cur_depths;
    e->warm_frames = 0;
    rt_log("vk_overhaul: cleared EnvCube (%s, depths=%d)", reason ? reason : "refresh", cur_depths);
}

static float znear_from_proj(const float proj_z[4], const float proj_w[4]) {
    double den0 = -1.0 * (double)proj_w[2] - (double)proj_z[2];
    double den1 =  1.0 * (double)proj_w[2] - (double)proj_z[2];
    double z0 = (fabs(den0) > 1e-9) ? ((-1.0 * (double)proj_w[3] - (double)proj_z[3]) / den0) : 1e9;
    double z1 = (fabs(den1) > 1e-9) ? (( 1.0 * (double)proj_w[3] - (double)proj_z[3]) / den1) : 1e9;
    double zn = (z0 > 0.0 && z1 > 0.0) ? (z0 < z1 ? z0 : z1) : (z0 > 0.0 ? z0 : (z1 > 0.0 ? z1 : 0.1));
    return (zn > 0.01 && zn < 100.0) ? (float)zn : 0.1f;
}

static int extract_cam_from_block(const float *u, float cam_right[3], float cam_up[3], float cam_back[3], float cam_pos[3],
                                  float *out_px, float *out_py, float *out_zfar, float *out_znear, float vp_unjit[16], float proj_z[4], float proj_w[4]) {
    if (!u) return 0;
    const float *v0 = u + 0, *v1 = u + 4, *v2 = u + 8;
    float rlen = sqrtf(v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]);
    float ulen = sqrtf(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
    float blen = sqrtf(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
    float px = u[28], py = u[33], zfar = u[57];
    if (!(rlen > 0.5f && rlen < 2.0f && ulen > 0.5f && ulen < 2.0f && blen > 0.5f && blen < 2.0f) ||
        !isfinite(v0[3]) || !isfinite(v1[3]) || !isfinite(v2[3]) || !(px > 0.0f) || !(py > 0.0f)) {
        return 0;
    }
    cam_right[0] = v0[0] / rlen; cam_right[1] = v0[1] / rlen; cam_right[2] = v0[2] / rlen;
    cam_up[0]    = v1[0] / ulen; cam_up[1]    = v1[1] / ulen; cam_up[2]    = v1[2] / ulen;
    cam_back[0]  = v2[0] / blen; cam_back[1]  = v2[1] / blen; cam_back[2]  = v2[2] / blen;
    for (int k = 0; k < 3; k++) {
        double pk = -((double)v0[k] * (double)v0[3] + (double)v1[k] * (double)v1[3] + (double)v2[k] * (double)v2[3]);
        cam_pos[k] = (float)pk;
    }
    *out_px = px;
    *out_py = py;
    if (zfar > 1.0f && isfinite(zfar)) *out_zfar = zfar;
    memcpy(vp_unjit, u + 12, 16 * sizeof(float));
    float sx = -u[30], sy = -u[34];
    if (fabsf(sx) < 0.05f && fabsf(sy) < 0.05f) {
        for (int k = 0; k < 4; k++) {
            vp_unjit[k]     -= sx * vp_unjit[12 + k];
            vp_unjit[4 + k] -= sy * vp_unjit[12 + k];
        }
    }
    memcpy(proj_z, u + 36, 4 * sizeof(float));
    memcpy(proj_w, u + 40, 4 * sizeof(float));
    if (out_znear) *out_znear = znear_from_proj(proj_z, proj_w);
    return 1;
}

static int init_overhaul(VkCtx *c) {
    O.tried = 1;
    load_cfg_once();
    O.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!O.push) return 0;

    VkSamplerCreateInfo sn = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxLod = 16.0f,
    };
    VkSamplerCreateInfo sl = sn;
    sl.magFilter = VK_FILTER_LINEAR;
    sl.minFilter = VK_FILTER_LINEAR;
    VkSamplerCreateInfo st = sl;
    st.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    if (vkCreateSampler(c->device, &sn, NULL, &O.samp_nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &O.samp_linear) != VK_SUCCESS ||
        vkCreateSampler(c->device, &st, NULL, &O.samp_trilinear) != VK_SUCCESS) return 0;

    if (!create_buffer_mem(c, OVH_GI_BYTES,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &O.gi_buf, &O.gi_mem) ||
        !create_buffer_mem(c, 16u,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &O.vfx_flag_buf, &O.vfx_flag_mem) ||
        !create_buffer_mem(c, (VkDeviceSize)(OVH_UBO_SLOTS * OVH_UBO_STRIDE),
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           &O.ubo_buf, &O.ubo_mem) ||
        vkMapMemory(c->device, O.ubo_mem, 0, VK_WHOLE_SIZE, 0, (void **)&O.ubo_map) != VK_SUCCESS) {
        rt_log("vk_overhaul: failed to allocate GI SSBO, camera ring UBO");
        return 0;
    }

    // Descriptor layouts from compact type strings (S = combined image sampler,
    // I = storage image, B = storage buffer, U = uniform buffer); index = binding.
    // Must match each shader's layout() declarations in runtime/shaders/.
    typedef struct { const char *types; const uint32_t *spv; size_t spv_bytes;
                     VkDescriptorSetLayout *dsl; VkPipelineLayout *lay; VkPipeline *pipe; } OvhPipeDef;
    static const OvhPipeDef kPipes[] = {
        {"SSIBUSSSS",    overhaul_xegtao_spv,       sizeof overhaul_xegtao_spv,       &O.dsl_ao,         &O.lay_ao,         &O.pipe_ao},
        {"SSIBUSS",      overhaul_volumetric_spv,   sizeof overhaul_volumetric_spv,   &O.dsl_vol,        &O.lay_vol,        &O.pipe_vol},
        {"SISSSSSSBUSSIS", overhaul_composite_spv,  sizeof overhaul_composite_spv,    &O.dsl_comp,       &O.lay_comp,       &O.pipe_comp},
        {"SSBUSS",       overhaul_gi_cache_spv,     sizeof overhaul_gi_cache_spv,     &O.dsl_gi,         &O.lay_gi,         &O.pipe_gi},
        {"SSSSIBUSS",    overhaul_sssr_spv,         sizeof overhaul_sssr_spv,         &O.dsl_ssr,        &O.lay_ssr,        &O.pipe_ssr},
        {"SSISSUSSBSS",  overhaul_sssr_resolve_spv, sizeof overhaul_sssr_resolve_spv, &O.dsl_ssr_res,    &O.lay_ssr_res,    &O.pipe_ssr_res},
        {"SIIIIIU",      overhaul_hiz_spv,          sizeof overhaul_hiz_spv,          &O.dsl_hiz,        &O.lay_hiz,        &O.pipe_hiz},
        {"SSSSSIBUSIS",  overhaul_water_ssr_spv,    sizeof overhaul_water_ssr_spv,    &O.dsl_water_ssr,  &O.lay_water_ssr,  &O.pipe_water_ssr},
        {"SSSISSSU",     overhaul_water_resolve_spv, sizeof overhaul_water_resolve_spv, &O.dsl_water_res, &O.lay_water_res, &O.pipe_water_res},
        {"SSSSSIUIS",    overhaul_water_apply_spv,  sizeof overhaul_water_apply_spv,  &O.dsl_water_apply, &O.lay_water_apply, &O.pipe_water_apply},
        {"SISSS",        overhaul_dof_spv,          sizeof overhaul_dof_spv,          &O.dsl_dof,        &O.lay_dof,        &O.pipe_dof},
        {"SSSSIBUB",     overhaul_vfx_gi_spv,       sizeof overhaul_vfx_gi_spv,       &O.dsl_vfx_gi,     &O.lay_vfx_gi,     &O.pipe_vfx_gi},
        {"SSSSSSIUBS",  overhaul_vfx_apply_spv,    sizeof overhaul_vfx_apply_spv,    &O.dsl_vfx_apply,  &O.lay_vfx_apply,  &O.pipe_vfx_apply},
        {"SI",          overhaul_local_exposure_spv, sizeof overhaul_local_exposure_spv, &O.dsl_lexp,    &O.lay_lexp,       &O.pipe_lexp},
        {"SSSSUI",      overhaul_vis_spv,          sizeof overhaul_vis_spv,          &O.dsl_vis,     &O.lay_vis,      &O.pipe_vis},   // UBO@4 (GiCam), image@5 -- was SSSSIU (swap drift, checker-caught)
        {"SI",          overhaul_color_pyr_spv,    sizeof overhaul_color_pyr_spv,    &O.dsl_cpyr,    &O.lay_cpyr,     &O.pipe_cpyr},
        {"SSSIU",       overhaul_env_update_spv,   sizeof overhaul_env_update_spv,   &O.dsl_env_upd, &O.lay_env_upd,  &O.pipe_env_upd},
        {"SI",          overhaul_env_prefilter_spv, sizeof overhaul_env_prefilter_spv, &O.dsl_env_pre, &O.lay_env_pre, &O.pipe_env_pre},
        {"I",           overhaul_bloom_scale_spv,   sizeof overhaul_bloom_scale_spv,   &O.dsl_bloom,   &O.lay_bloom,   &O.pipe_bloom},
        {"SISI",        overhaul_rfog_advect_spv,   sizeof overhaul_rfog_advect_spv,   &O.dsl_rfog_adv, &O.lay_rfog_adv, &O.pipe_rfog_adv},
        {"SII",         overhaul_rfog_div_spv,      sizeof overhaul_rfog_div_spv,      &O.dsl_rfog_div, &O.lay_rfog_div, &O.pipe_rfog_div},
        {"SSI",         overhaul_rfog_jacobi_spv,   sizeof overhaul_rfog_jacobi_spv,   &O.dsl_rfog_jac, &O.lay_rfog_jac, &O.pipe_rfog_jac},
        {"SSI",         overhaul_rfog_project_spv,  sizeof overhaul_rfog_project_spv,  &O.dsl_rfog_proj, &O.lay_rfog_proj, &O.pipe_rfog_proj},
        {"BBBBSSSSUB",  overhaul_motes_update_spv,  sizeof overhaul_motes_update_spv,  &O.dsl_motes_upd, &O.lay_motes_upd, &O.pipe_motes_upd},
        {"SIBBB",       overhaul_motes_draw_spv,    sizeof overhaul_motes_draw_spv,    &O.dsl_motes_draw, &O.lay_motes_draw, &O.pipe_motes_draw},
    };
    int pipes_ok = 1;
    for (size_t pi = 0; pi < sizeof kPipes / sizeof kPipes[0] && pipes_ok; pi++) {
        const OvhPipeDef *pd = &kPipes[pi];
        VkDescriptorSetLayoutBinding binds[16];
        uint32_t nb = 0;
        for (const char *s = pd->types; *s; s++, nb++) {
            VkDescriptorType dt = (*s == 'S') ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                              : (*s == 'I') ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                              : (*s == 'B') ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                            : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            binds[nb] = (VkDescriptorSetLayoutBinding){.binding = nb, .descriptorType = dt,
                                                       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
        }
        pipes_ok = create_compute_pipe(c->device, pd->spv, pd->spv_bytes, binds, nb, pd->dsl, pd->lay, pd->pipe);
    }
    if (!pipes_ok) {
        rt_log("vk_overhaul: failed to create compute pipelines");
        return 0;
    }

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(c->phys, &props);
    O.ts_period_ns = props.limits.timestampPeriod;
    VkQueryPoolCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2,
    };
    if (vkCreateQueryPool(c->device, &qci, NULL, &O.qpool) != VK_SUCCESS) O.qpool = VK_NULL_HANDLE;
    qci.queryCount = 7;   // 0 water start, 1 dof start, 2 water end, 3-4 vfx gi, 5-6 local exposure (see O.qpool2 uses)
    if (vkCreateQueryPool(c->device, &qci, NULL, &O.qpool2) != VK_SUCCESS) O.qpool2 = VK_NULL_HANDLE;
    qci.queryCount = OVH_QRING_FRAMES * OVH_QRING_QPF;
    if (vkCreateQueryPool(c->device, &qci, NULL, &O.qring) != VK_SUCCESS) O.qring = VK_NULL_HANDLE;

    rt_log("vk_overhaul: initialized (XeGTAO+SSIL, 8 MiB L2-Resident World-Space GI Cache, G-Buffer Albedo, VolFog, ts_period=%.2f ns)", O.ts_period_ns);
    return O.ok = 1;
}

static void init_layout_if_needed(VkCommandBuffer cb, OvhTarget *t) {
    if (t->initialized) return;
    VkImageMemoryBarrier2 ib = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
        .srcAccessMask = VK_ACCESS_2_NONE,
        .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .image = t->img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &dep);
    VkClearColorValue zero = {{0.0f, 0.0f, 0.0f, 0.0f}};
    VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, t->img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep2 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep2);
    t->initialized = 1;
}

static float rfog_smoothstep(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

// Smooth signed-distance box weight in engine XZ (X = map_X East+, Z = -map_Y South+).
static float rfog_rect_w(float x, float z, float x0, float x1, float z0, float z1, float feather) {
    float dx = fmaxf(fmaxf(x0 - x, x - x1), 0.0f);
    float dz = fmaxf(fmaxf(z0 - z, z - z1), 0.0f);
    float dist = sqrtf(dx * dx + dz * dz);
    return 1.0f - rfog_smoothstep(0.0f, feather, dist);
}

// 4-Layer Dynamic Biome / Altitude / Time-of-Day Reactive Mist Controller (0.00 ms GPU).
// Determines where ground mist belongs using verified TotK engine coordinates:
//   - Eldin / Goron City / Death Mountain (surface, caves, AND Eldin Depths lava): disabled (0.0)
//   - Gerudo Desert: disabled by day, trace chill at deep night
//   - Korok Forest / Lost Woods: thick OoT-style reactive forest mist
//   - Faron Rainforest & Swamps / Lanayru Wetlands: boosted humid/aquatic mist
//   - Hebra / Tabantha Snow: low drifting spindrift
//   - The Depths (outside Eldin lava): moody indigo-violet low mist
//   - Sky Islands (Y > 550): low open-sky base, while cave_override lets enclosure cube activate cave mist
static void compute_rfog_env(float wx, float wy, float wz, float sun_vy, int has_pos) {
    float den = 0.25f, h = 2.6f, cave = 1.05f, eldin_allow = 1.0f, refill = 0.24f;
    float wind_x = 0.35f, wind_z = 0.15f;
    float tr = 0.88f, tg = 0.90f, tb = 0.94f;

    float night_f = 1.0f - rfog_smoothstep(-0.08f, 0.25f, sun_vy);      // 1 at night, 0 midday
    float golden_f = 1.0f - rfog_smoothstep(0.05f, 0.40f, fabsf(sun_vy - 0.12f));

    float mote_den = 0.0f, mote_buoy = 0.04f, mote_eldin = 0.0f, mote_snow = 0.0f;
    float mr = 0.96f, mg = 0.94f, mb = 0.86f;

    if (has_pos) {
        // Eldin volcanic exclusion for cool mist; volcanic embers ENABLED for motes!
        float eldin_w = 0.0f;
        if (wy < 550.0f) {
            eldin_w = rfog_rect_w(wx, wz, 1150.0f, 3350.0f, -3450.0f, -1250.0f, 350.0f);
            eldin_allow = 1.0f - eldin_w;
        }

        if (wy < -120.0f) {
            // The Depths (outside Eldin lava, which eldin_allow zeroes out)
            den = 1.25f; h = 3.8f; cave = 1.05f; refill = 0.11f;
            wind_x = 0.18f; wind_z = 0.12f;
            tr = 0.62f; tg = 0.68f; tb = 1.05f;
            mote_den = 0.52f; mote_buoy = 0.12f;
            mr = 0.58f; mg = 0.72f; mb = 1.35f;
        } else if (wy > 550.0f) {
            // Sky Islands: crisp open sky, subtle night/dawn whisper; enclosure cube overrides inside caves!
            den = 0.08f + 0.14f * night_f + 0.08f * golden_f;
            h = 1.9f; cave = 0.88f; refill = 0.11f;
            wind_x = 0.70f; wind_z = 0.25f;
            tr = 0.86f; tg = 0.90f; tb = 1.00f;
            mote_den = 0.0f; mote_buoy = 0.02f;
            mr = 0.92f; mg = 0.95f; mb = 1.02f;
        } else {
            // Default surface driven by time-of-day
            den = 0.20f + 0.55f * golden_f + 0.65f * night_f;
            if (den > 0.95f) den = 0.95f;
            h = 2.6f; cave = 1.00f; refill = 0.18f;
            tr = 0.94f - 0.16f * night_f;
            tg = 0.90f - 0.06f * night_f;
            tb = 0.82f + 0.20f * night_f;
            mote_den = 0.06f * night_f; mote_buoy = 0.04f;
            mr = 0.98f; mg = 0.94f; mb = 0.82f;

            // Korok Forest / Lost Woods (+487, -2131): signature dense mist & golden-green pollen
            float korok_w = rfog_rect_w(wx, wz, -200.0f, 1050.0f, -2750.0f, -1550.0f, 250.0f);
            if (korok_w > 0.0f) {
                den += (1.45f - den) * korok_w;
                h += (3.6f - h) * korok_w;
                refill += (0.11f - refill) * korok_w;
                wind_x += (0.18f - wind_x) * korok_w;
                wind_z += (0.10f - wind_z) * korok_w;
                tr += (0.76f - tr) * korok_w;
                tg += (0.96f - tg) * korok_w;
                tb += (0.86f - tb) * korok_w;
                mote_den += (0.50f - mote_den) * korok_w;
                mote_buoy += (0.08f - mote_buoy) * korok_w;
                mr += (0.95f - mr) * korok_w;
                mg += (1.12f - mg) * korok_w;
                mb += (0.55f - mb) * korok_w;
            }

            // Faron Rainforest & Swamps
            float faron_w = rfog_rect_w(wx, wz, 200.0f, 3400.0f, 2100.0f, 3800.0f, 300.0f);
            if (faron_w > 0.0f) {
                den += (1.25f - den) * faron_w;
                h += (3.2f - h) * faron_w;
                tr += (0.86f - tr) * faron_w;
                tg += (0.96f - tg) * faron_w;
                tb += (0.82f - tb) * faron_w;
                mote_den += (0.35f - mote_den) * faron_w;
                mote_buoy += (0.06f - mote_buoy) * faron_w;
                mr += (0.90f - mr) * faron_w;
                mg += (1.08f - mg) * faron_w;
                mb += (0.72f - mb) * faron_w;
            }

            // Lanayru Wetlands & Great Spring (Zora +3294, -453)
            float lanayru_w = rfog_rect_w(wx, wz, 900.0f, 3600.0f, -1000.0f, 600.0f, 300.0f);
            if (lanayru_w > 0.0f) {
                den += (1.20f - den) * lanayru_w;
                h += (2.8f - h) * lanayru_w;
                tr += (0.80f - tr) * lanayru_w;
                tg += (0.92f - tg) * lanayru_w;
                tb += (1.00f - tb) * lanayru_w;
                mote_den += (0.24f - mote_den) * lanayru_w;
                mr += (0.82f - mr) * lanayru_w;
                mg += (0.98f - mg) * lanayru_w;
                mb += (1.10f - mb) * lanayru_w;
            }

            // Hebra / Tabantha Snow (Rito -3603, -1806): low cold spindrift & ice/snow crystals
            float hebra_w = rfog_rect_w(wx, wz, -4800.0f, -1700.0f, -3800.0f, -1100.0f, 300.0f);
            if (hebra_w > 0.0f) {
                den += (0.75f - den) * hebra_w;
                h += (2.0f - h) * hebra_w;
                refill += (0.35f - refill) * hebra_w;
                wind_x += (1.15f - wind_x) * hebra_w;
                wind_z += (0.45f - wind_z) * hebra_w;
                tr += (0.88f - tr) * hebra_w;
                tg += (0.94f - tg) * hebra_w;
                tb += (1.05f - tb) * hebra_w;
                mote_den += (0.55f - mote_den) * hebra_w;
                mote_buoy += (-0.55f - mote_buoy) * hebra_w;
                mote_snow = hebra_w;
                mr += (1.05f - mr) * hebra_w;
                mg += (1.12f - mg) * hebra_w;
                mb += (1.25f - mb) * hebra_w;
            }

            // Gerudo Desert (-3869, +2948): dry by day, trace chill at deep night, sparse warm dust
            float gerudo_w = rfog_rect_w(wx, wz, -4800.0f, -1750.0f, 1550.0f, 3800.0f, 350.0f);
            if (gerudo_w > 0.0f && wy <= 450.0f) {
                float g_den = 0.10f * night_f;
                den += (g_den - den) * gerudo_w;
                cave *= (1.0f - 0.70f * gerudo_w);
                tr += (0.98f - tr) * gerudo_w;
                tg += (0.88f - tg) * gerudo_w;
                tb += (0.72f - tb) * gerudo_w;
                mote_den += (0.0f - mote_den) * gerudo_w;
                mr += (1.06f - mr) * gerudo_w;
                mg += (0.90f - mg) * gerudo_w;
                mb += (0.68f - mb) * gerudo_w;
            }
        }

        // Eldin rising volcanic embers & ash (surface, caves, AND Eldin Depths lava pits!)
        if (eldin_w > 0.0f) {
            mote_eldin = eldin_w;
            mote_den += (0.62f - mote_den) * eldin_w;
            mote_buoy += (1.25f - mote_buoy) * eldin_w;
            mr += (2.40f - mr) * eldin_w;
            mg += (0.72f - mg) * eldin_w;
            mb += (0.14f - mb) * eldin_w;
        }
    }

    if (!O.rfog_env_init) {
        O.rfog_env_den = den;
        O.rfog_env_h = h;
        O.rfog_env_cave = cave;
        O.rfog_env_eldin = eldin_allow;
        O.rfog_env_refill = refill;
        O.rfog_env_wind[0] = wind_x;
        O.rfog_env_wind[1] = wind_z;
        O.rfog_env_tint[0] = tr;
        O.rfog_env_tint[1] = tg;
        O.rfog_env_tint[2] = tb;
        O.rfog_mote_den = mote_den;
        O.rfog_mote_buoy = mote_buoy;
        O.rfog_mote_eldin = mote_eldin;
        O.rfog_mote_snow = mote_snow;
        O.rfog_mote_night = night_f;
        O.rfog_mote_rgb[0] = mr;
        O.rfog_mote_rgb[1] = mg;
        O.rfog_mote_rgb[2] = mb;
        O.rfog_env_init = 1;
    } else {
        const float k = 0.03f;
        O.rfog_env_den += (den - O.rfog_env_den) * k;
        O.rfog_env_h += (h - O.rfog_env_h) * k;
        O.rfog_env_cave += (cave - O.rfog_env_cave) * k;
        O.rfog_env_eldin += (eldin_allow - O.rfog_env_eldin) * k;
        O.rfog_env_refill += (refill - O.rfog_env_refill) * k;
        O.rfog_env_wind[0] += (wind_x - O.rfog_env_wind[0]) * k;
        O.rfog_env_wind[1] += (wind_z - O.rfog_env_wind[1]) * k;
        O.rfog_env_tint[0] += (tr - O.rfog_env_tint[0]) * k;
        O.rfog_env_tint[1] += (tg - O.rfog_env_tint[1]) * k;
        O.rfog_env_tint[2] += (tb - O.rfog_env_tint[2]) * k;
        O.rfog_mote_den += (mote_den - O.rfog_mote_den) * k;
        O.rfog_mote_buoy += (mote_buoy - O.rfog_mote_buoy) * k;
        O.rfog_mote_eldin += (mote_eldin - O.rfog_mote_eldin) * k;
        O.rfog_mote_snow += (mote_snow - O.rfog_mote_snow) * k;
        O.rfog_mote_night += (night_f - O.rfog_mote_night) * k;
        O.rfog_mote_rgb[0] += (mr - O.rfog_mote_rgb[0]) * k;
        O.rfog_mote_rgb[1] += (mg - O.rfog_mote_rgb[1]) * k;
        O.rfog_mote_rgb[2] += (mb - O.rfog_mote_rgb[2]) * k;
    }
}

void vk_overhaul_exec(VkExec *ex, const VkExecJob *j) {
    load_cfg_once();
    O.stats.hook_active = 1;
    O.stats.width = j->scene.width;
    O.stats.height = j->scene.height;
    O.stats.frame_count = ++O.frame_idx;
    auto_preset_step();   // reads the ring slot from two frames ago; may step the preset

    VkOverhaulCfg cfg;
    vk_overhaul_get_cfg(&cfg);
    if (!cfg.enabled) {
        O.stats.gpu_ms = 0.0f;
        return;
    }

    VkCtx *c = vk_ctx();
    if (!O.tried) init_overhaul(c);
    if (!O.ok) return;

    if (O.frame_w != 0 && (j->scene.width != O.frame_w || j->scene.height != O.frame_h)) {
        O.prev_vp_valid = 0;
        O.prev_water_vp_valid = 0;
    }

    int tier = preset_shader_tier(cfg.preset);
    // Quality floor (F6 audit note): below 2000 px internal res (DLSS modes),
    // tier 0 (Performance) is promoted to tier 1 so AO/SSIL stay at render res
    // instead of quarter-res mush. Cost labels in the UI are therefore
    // resolution-dependent by design.
    if (j->scene.width < 2000 && tier == 0) tier = 1;
    int eff_ao    = cfg.ao_on    ? cfg.ao_strength    : 0;
    int eff_ssil  = cfg.ssil_on  ? cfg.ssil_strength  : 0;
    int eff_gi    = cfg.gi_on    ? cfg.gi_strength    : 0;
    int eff_ssr   = cfg.ssr_on   ? cfg.ssr_strength   : 0;
    int eff_water = cfg.water_on ? cfg.water_strength : 0;
    int eff_wet   = cfg.wet_on   ? cfg.wet_strength   : 0;
    int eff_skin  = cfg.skin_on  ? cfg.skin_strength  : 0;
    int eff_fog   = cfg.fog_on   ? cfg.fog_strength   : 0;

    uint32_t ao_w = (tier == 0) ? (j->scene.width + 1) / 2 : j->scene.width;
    uint32_t ao_h = (tier == 0) ? (j->scene.height + 1) / 2 : j->scene.height;
    uint32_t vol_w = (tier == 0) ? (j->scene.width + 3) / 4 : (j->scene.width + 1) / 2;
    uint32_t vol_h = (tier == 0) ? (j->scene.height + 3) / 4 : (j->scene.height + 1) / 2;
    uint32_t ssr_w = (j->scene.width + 1) / 2;
    uint32_t ssr_h = (j->scene.height + 1) / 2;
    if (!ensure_target(c, &O.ao_t, ao_w, ao_h, "AO/SSIL") ||
        !ensure_target(c, &O.ao_hist_t[0], j->scene.width, j->scene.height, "AO-Hist0") ||
        !ensure_target(c, &O.ao_hist_t[1], j->scene.width, j->scene.height, "AO-Hist1") ||
        !ensure_target(c, &O.vol_t, vol_w, vol_h, "VolFog") ||
        !ensure_target(c, &O.ssr_raw_t, ssr_w, ssr_h, "SSSR-Raw") ||
        !ensure_target(c, &O.ssr_hist_t[0], ssr_w, ssr_h, "SSSR-Hist0") ||
        !ensure_target(c, &O.ssr_hist_t[1], ssr_w, ssr_h, "SSSR-Hist1")) return;
    // Debug 16 builds the buffer even at gate 0 / vis_mode 0 so the view is
    // never silently greyscale: the gate slider must not change what the
    // debug view shows, only what the gates consume (meta bit4 still gates
    // consumer channel selection on vis_mode + gate > 0 below).
    int want_vis = ((cfg.vis_mode != 0 && cfg.shadow_gate > 0) || cfg.debug_view == 16) && O.pipe_vis;
    if (want_vis && !ensure_target_fmt(c, &O.vis_t, j->scene.width, j->scene.height, VK_FORMAT_R8G8B8A8_UNORM, "SunVis")) want_vis = 0;

    O.stats.ao_w = ao_w; O.stats.ao_h = ao_h;
    O.stats.vol_w = vol_w; O.stats.vol_h = vol_h;
    O.stats.ssr_w = ssr_w; O.stats.ssr_h = ssr_h;

    VkImageView depth_v = vk_exec_target_view(j->depth.img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    VkImageView scene_v = vk_exec_target_view(j->scene.img, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    if (!depth_v || !scene_v) return;
    // D32F view of the same depth image for the Hi-Z pyramid builder (Phase 15).
    VkImageView d32_v = (j->depth.format == VK_FORMAT_D32_SFLOAT)
        ? vk_exec_target_view(j->depth.img, VK_FORMAT_D32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, j->depth.level, j->depth.base_layer, 1, 0)
        : VK_NULL_HANDLE;
    VkImageView sun_v = j->sun.img ? vk_exec_target_view(j->sun.img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    VkImageView gbuf0_v = j->gbuf0.img ? vk_exec_target_view(j->gbuf0.img, j->gbuf0.format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    VkImageView gbuf1_v = j->gbuf1.img ? vk_exec_target_view(j->gbuf1.img, j->gbuf1.format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    VkImageView gbuf3_v = j->gbuf3.img ? vk_exec_target_view(j->gbuf3.img, j->gbuf3.format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;

    int cam_valid = (j->cam_basis[15] > 0.5f);
    int want_ssr = ((eff_ssr > 0 || cfg.debug_view == 12) && gbuf3_v != VK_NULL_HANDLE && O.pipe_ssr && O.pipe_ssr_res);
    O.stats.gi_active = cam_valid && (eff_gi > 0);
    O.stats.ssr_active = want_ssr;
    O.stats.has_gbuf_albedo = (gbuf1_v != VK_NULL_HANDLE);

    uint32_t ubo_slot = (O.ubo_slot++) & (OVH_UBO_SLOTS - 1u);
    OvhGiUbo *u = (OvhGiUbo *)(O.ubo_map + (size_t)ubo_slot * OVH_UBO_STRIDE);
    float cur_vp[16];
    float snap_px = j->pc[0], snap_py = j->pc[1], snap_zfar = j->pc[2], snap_znear = 0.1f;
    const float *snap_u = j->cam_addr ? (const float *)vk_usnap_bytes(j->cam_addr, 0x100) : NULL;
    int snap_ok = extract_cam_from_block(snap_u, u->cam_right, u->cam_up, u->cam_back, u->cam_pos,
                                         &snap_px, &snap_py, &snap_zfar, &snap_znear, cur_vp, u->proj_z, u->proj_w);
    if (snap_ok) {
        cam_valid = 1;
        u->cam_right[3] = OVH_GI_CELL_SIZE;
        u->cam_up[3]    = (float)eff_gi * 0.01f;
        u->cam_back[3]  = 0.0f;
        u->cam_pos[3]   = 0.0f;
        u->proj_info[0] = snap_px; u->proj_info[1] = snap_py; u->proj_info[2] = snap_zfar; u->proj_info[3] = snap_znear;
    } else {
        u->cam_right[0] = j->cam_basis[0]; u->cam_right[1] = j->cam_basis[1]; u->cam_right[2] = j->cam_basis[2]; u->cam_right[3] = OVH_GI_CELL_SIZE;
        u->cam_up[0]    = j->cam_basis[4]; u->cam_up[1]    = j->cam_basis[5]; u->cam_up[2]    = j->cam_basis[6]; u->cam_up[3]    = (float)eff_gi * 0.01f;
        u->cam_back[0]  = j->cam_basis[8]; u->cam_back[1]  = j->cam_basis[9]; u->cam_back[2]  = j->cam_basis[10]; u->cam_back[3] = 0.0f;
        u->cam_pos[0]   = j->cam_basis[12]; u->cam_pos[1]  = j->cam_basis[13]; u->cam_pos[2]  = j->cam_basis[14]; u->cam_pos[3]  = 0.0f;
        memcpy(cur_vp, j->cam_vp, sizeof cur_vp);
        memcpy(u->proj_z, j->cam_zproj, 4 * sizeof(float));
        memcpy(u->proj_w, j->cam_zproj + 4, 4 * sizeof(float));
        u->proj_info[0] = j->pc[0]; u->proj_info[1] = j->pc[1]; u->proj_info[2] = j->pc[2]; u->proj_info[3] = znear_from_proj(u->proj_z, u->proj_w);
    }
    u->meta[0] = O.frame_idx;
    u->meta[1] = cam_valid ? 1u : 0u;
    u->meta[2] = gbuf1_v ? 1u : 0u;
    u->meta[3] = (gbuf0_v ? 1u : 0u) | (gbuf3_v ? 2u : 0u) | (O.prev_vp_valid ? 8u : 0u) |
                 ((want_vis && cfg.vis_mode != 0 && cfg.shadow_gate > 0) ? 16u : 0u) |  // bit4: gates read .b combined
                 (want_vis ? 32u : 0u);  // bit5: vis buffer built (debug 16 reads it even at gate 0)
    memcpy(u->prev_vp, O.prev_cam_vp, sizeof u->prev_vp);
    u->p5_cfg[0] = (float)eff_ssr * 0.01f;
    u->p5_cfg[1] = (float)eff_wet * 0.01f;
    u->p5_cfg[2] = (float)eff_skin * 0.01f;
    u->p5_cfg[3] = (float)tier;
    u->p5_extra[0] = (float)eff_water * 0.01f;
    u->p5_extra[1] = (float)cfg.debug_view;
    u->p5_extra[2] = (float)cfg.shadow_gate * 0.01f;   // shadow integration strength; 0 = exact legacy behaviour
    u->p5_extra[3] = (sun_v || (want_vis && cfg.vis_mode != 0 && cfg.shadow_gate > 0)) ? 1.0f : 0.0f;  // gate presence: raw target, or unified buffer actually gating

    // Phase 7: CPU Biome / Elevation & Time-of-Day Optical Controller (zero GPU cost)
    float sun_vy = 0.45f;
    if (cam_valid) {
        sun_vy = j->cam_basis[1] * j->pc[4] + j->cam_basis[5] * j->pc[5] + j->cam_basis[9] * j->pc[6];
    }
    u->sun_dir[0] = j->pc[4]; u->sun_dir[1] = j->pc[5]; u->sun_dir[2] = j->pc[6]; u->sun_dir[3] = sun_vy;
    float tgt_tint[4] = {1.0f, 0.90f, 0.72f, 1.0f};
    if (cam_valid) {
        float alt = j->cam_basis[13];
        if (alt < -120.0f) {
            // The Depths: moody indigo-violet volumetric mist
            tgt_tint[0] = 0.65f; tgt_tint[1] = 0.72f; tgt_tint[2] = 1.05f; tgt_tint[3] = 1.35f;
        } else {
            float fog_scale = (alt > 550.0f) ? 0.78f : 1.0f; // Crisp Sky Islands vs Surface
            if (sun_vy <= -0.05f) {
                // Night / Moonlight
                tgt_tint[0] = 0.68f; tgt_tint[1] = 0.80f; tgt_tint[2] = 1.08f; tgt_tint[3] = fog_scale * 1.05f;
            } else if (sun_vy < 0.35f) {
                // Golden Hour (sunrise / sunset)
                float g = 1.0f - (sun_vy + 0.05f) / 0.40f;
                tgt_tint[0] = 1.00f + 0.12f * g;
                tgt_tint[1] = 0.90f - 0.14f * g;
                tgt_tint[2] = 0.72f - 0.24f * g;
                tgt_tint[3] = fog_scale * (1.0f + 0.15f * g);
            } else {
                // Crisp Midday
                tgt_tint[0] = 1.02f; tgt_tint[1] = 0.95f; tgt_tint[2] = 0.82f; tgt_tint[3] = fog_scale;
            }
        }
    }
    if (!O.env_tint_init) {
        memcpy(O.env_tint, tgt_tint, sizeof tgt_tint);
        O.env_tint_init = 1;
    } else {
        for (int k = 0; k < 4; k++) O.env_tint[k] += (tgt_tint[k] - O.env_tint[k]) * 0.02f;
    }
    memcpy(u->env_tint, O.env_tint, sizeof u->env_tint);

    O.frame_sun_img = j->sun.img;
    O.frame_depth_img = j->depth.img;
    O.frame_gbuf0_img = j->gbuf0.img;
    O.frame_gbuf0_fmt = j->gbuf0.format;
    O.frame_gbuf1_img = j->gbuf1.img;
    O.frame_gbuf1_fmt = j->gbuf1.format;
    O.frame_gbuf3_img = j->gbuf3.img;
    O.frame_gbuf3_fmt = j->gbuf3.format;
    O.frame_ubo_slot = ubo_slot;
    O.frame_w = j->scene.width;
    O.frame_h = j->scene.height;
    O.frame_ready = 1;
    O.gbuf_snap_valid = 0;

    VkDescriptorBufferInfo bi_gi = {O.gi_buf, 0, OVH_GI_BYTES};
    VkDescriptorBufferInfo bi_ubo = {O.ubo_buf, (VkDeviceSize)ubo_slot * OVH_UBO_STRIDE, sizeof(OvhGiUbo)};

    if (O.qpool && O.q_primed) {
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(c->device, O.qpool, 0, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] > ts[0]) {
            O.stats.gpu_ms = (float)((double)(ts[1] - ts[0]) * (double)O.ts_period_ns * 1e-6);
        }
    }

    VkCommandBuffer cb = ex->cb;
    if (O.qpool) {
        vkCmdResetQueryPool(cb, O.qpool, 0, 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool, 0);
    }
    if (O.qring) {   // ring slot for this frame (read back in auto_preset_step)
        uint32_t qb = OVH_QRING_BASE(O.frame_idx);
        vkCmdResetQueryPool(cb, O.qring, qb, OVH_QRING_QPF);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qring, qb + 0);
    }

    init_layout_if_needed(cb, &O.ao_t);
    init_layout_if_needed(cb, &O.ao_hist_t[0]);
    init_layout_if_needed(cb, &O.ao_hist_t[1]);
    init_layout_if_needed(cb, &O.vol_t);
    init_layout_if_needed(cb, &O.ssr_raw_t);
    init_layout_if_needed(cb, &O.ssr_hist_t[0]);
    init_layout_if_needed(cb, &O.ssr_hist_t[1]);
    if (want_vis) init_layout_if_needed(cb, &O.vis_t);

    // Sub-native DLSS runs vk_overhaul_water_exec at the scaling pass (after bloom/post),
    // by which time TotK's NVN physical pool can alias/overwrite gbuf3 (rows y=0..511).
    // Snapshot gbuf3/gbuf0/lin_depth here while they are fresh (0.00 ms at Native DLAA).
    unsigned out_sz[2] = {0, 0}, scn_sz[2] = {0, 0};
    res_sizes(out_sz, scn_sz);
    int want_gbuf_snap = (out_sz[0] > 0u && j->scene.width < out_sz[0]) &&
                         ((cfg.water_on && cfg.water_strength > 0) || cfg.debug_view == 15);
    if (want_gbuf_snap) {
        int g3_ok = j->gbuf3.img && j->gbuf3.image &&
                    j->gbuf3.width == j->scene.width && j->gbuf3.height == j->scene.height &&
                    (j->gbuf3.img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                    ensure_target_fmt(c, &O.gbuf3_snap_t, j->scene.width, j->scene.height, j->gbuf3.format, "GBuf3Snap");
        int g0_ok = j->gbuf0.img && j->gbuf0.image &&
                    j->gbuf0.width == j->scene.width && j->gbuf0.height == j->scene.height &&
                    (j->gbuf0.img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                    ensure_target_fmt(c, &O.gbuf0_snap_t, j->scene.width, j->scene.height, j->gbuf0.format, "GBuf0Snap");
        int lin_ok = j->depth.img && j->depth.image &&
                     j->depth.width == j->scene.width && j->depth.height == j->scene.height &&
                     (j->depth.img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                     ensure_target_fmt(c, &O.lin_snap_t, j->scene.width, j->scene.height, VK_FORMAT_R32_SFLOAT, "LinDepthSnap");
        if (g3_ok || g0_ok || lin_ok) {
            if (g3_ok) init_layout_if_needed(cb, &O.gbuf3_snap_t);
            if (g0_ok) init_layout_if_needed(cb, &O.gbuf0_snap_t);
            if (lin_ok) init_layout_if_needed(cb, &O.lin_snap_t);
            VkMemoryBarrier2 mb_pre = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            };
            VkDependencyInfo dep_pre = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_pre};
            vkCmdPipelineBarrier2(cb, &dep_pre);
            if (g3_ok) {
                VkImageCopy ic = {
                    .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, j->gbuf3.level, j->gbuf3.base_layer, 1},
                    .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                    .extent = {j->scene.width, j->scene.height, 1},
                };
                vkCmdCopyImage(cb, j->gbuf3.image, VK_IMAGE_LAYOUT_GENERAL, O.gbuf3_snap_t.img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
            }
            if (g0_ok) {
                VkImageCopy ic = {
                    .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, j->gbuf0.level, j->gbuf0.base_layer, 1},
                    .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                    .extent = {j->scene.width, j->scene.height, 1},
                };
                vkCmdCopyImage(cb, j->gbuf0.image, VK_IMAGE_LAYOUT_GENERAL, O.gbuf0_snap_t.img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
            }
            if (lin_ok) {
                VkImageCopy ic = {
                    .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, j->depth.level, j->depth.base_layer, 1},
                    .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                    .extent = {j->scene.width, j->scene.height, 1},
                };
                vkCmdCopyImage(cb, j->depth.image, VK_IMAGE_LAYOUT_GENERAL, O.lin_snap_t.img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
            }
            VkMemoryBarrier2 mb_post = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            };
            VkDependencyInfo dep_post = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_post};
            vkCmdPipelineBarrier2(cb, &dep_post);
            O.gbuf_snap_valid = 1;
        }
    }

    // Clear 8 MiB World-Space GI cache on first frame, manual request, or sustained teleport (> 50 m for 3 consecutive frames)
    const char *clear_reason = NULL;
    if (!O.gi_initialized) {
        clear_reason = "init";
        O.gi_teleport_streak = 0;
    } else if (O.gi_clear_req) {
        clear_reason = "manual";
        O.gi_teleport_streak = 0;
    } else if (cam_valid && O.prev_cam_valid) {
        float dx = j->cam_basis[12] - O.prev_cam_pos[0];
        float dy = j->cam_basis[13] - O.prev_cam_pos[1];
        float dz = j->cam_basis[14] - O.prev_cam_pos[2];
        if (dx * dx + dy * dy + dz * dz > 2500.0f) {
            if (++O.gi_teleport_streak >= 3) {
                clear_reason = "teleport";
                O.gi_teleport_streak = 0;
            }
        } else {
            O.gi_teleport_streak = 0;
        }
    }
    if (cam_valid && (O.gi_teleport_streak == 0 || !O.prev_cam_valid)) {
        O.prev_cam_pos[0] = j->cam_basis[12];
        O.prev_cam_pos[1] = j->cam_basis[13];
        O.prev_cam_pos[2] = j->cam_basis[14];
        O.prev_cam_valid = 1;
    }
    if (clear_reason && O.gi_buf) {
        vkCmdFillBuffer(cb, O.gi_buf, 0, OVH_GI_BYTES, 0);
        VkMemoryBarrier2 mb_clr = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        };
        VkDependencyInfo dep_clr = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_clr};
        vkCmdPipelineBarrier2(cb, &dep_clr);
        O.gi_initialized = 1;
        O.gi_clear_req = 0;
        if (strcmp(clear_reason, "teleport") == 0) {
            O.prev_vp_valid = 0;
            u->meta[3] &= ~8u;
        }
        rt_log("vk_overhaul: cleared 8 MiB World-Space GI cache (%s)", clear_reason);
    }

    float phase = (float)(O.frame_idx & 63u);
    VkDescriptorImageInfo di_depth_n = {O.samp_nearest, depth_v, VK_IMAGE_LAYOUT_GENERAL};
    int vis_dispatched = 0;   // set when the early (Hi-Z-overlapped) vis dispatch ran

    // Hi-Z pyramid for SSSR skip-ahead + GI probe visibility (Phase 15).
    // Built here (exec hook) when SSSR or GI is on. The water hook rebuilds it
    // later from ITS depth snapshot (see vk_overhaul_water_exec) -- the two
    // snapshots can differ, and sharing one build caused flicker (5d42fde).
    int want_hiz = (d32_v != VK_NULL_HANDLE) && (want_ssr || (eff_gi > 0 && cam_valid));
    float hiz_has = 0.0f;
    if (want_hiz) {
        if (!ensure_hiz(c, &O.hiz, j->scene.width, j->scene.height)) {
            want_hiz = 0;
        } else {
            init_hiz_layout_if_needed(cb, &O.hiz);
            VkMemoryBarrier2 mb_hz0 = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            VkDependencyInfo dep_hz0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_hz0};
            vkCmdPipelineBarrier2(cb, &dep_hz0);
            dispatch_hiz_lds(cb, d32_v, j->scene.width, j->scene.height, &bi_ubo);
            if (want_vis) {
                // Vis runs fully concurrently with the fused LDS Hi-Z dispatch (disjoint outputs).
                VkDescriptorImageInfo di_vis_w0 = {VK_NULL_HANDLE, O.vis_t.view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo di_g0e = {O.samp_nearest, gbuf0_v ? gbuf0_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo di_g3e = {O.samp_nearest, gbuf3_v ? gbuf3_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo di_sune = {O.samp_linear, sun_v ? sun_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
                float pc_vise[16] = {
                    j->pc[0], j->pc[1], j->pc[2], 0.0f,
                    sun_v ? 1.0f : 0.0f, (float)cfg.vis_contact * 0.01f, phase, 0.0f,
                    (float)j->scene.width, (float)j->scene.height, 1.0f / (float)j->scene.width, 1.0f / (float)j->scene.height,
                    j->pc[4], j->pc[5], j->pc[6], 0.0f,
                };
                VkWriteDescriptorSet w_vise[6] = {
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sune},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3e},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0e},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_vis_w0},
                };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_vis);
                rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_vis, 0, 6, w_vise);
                vkCmdPushConstants(cb, O.lay_vis, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_vise, pc_vise);
                vkCmdDispatch(cb, (j->scene.width + 7) / 8, (j->scene.height + 7) / 8, 1);
                vis_dispatched = 1;
            }
            VkImageMemoryBarrier2 ib_hiz_vis[2];
            uint32_t n_ib = 0;
            ib_hiz_vis[n_ib++] = (VkImageMemoryBarrier2){
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .image = O.hiz.img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_HIZ_MIPS, 0, 1},
            };
            if (vis_dispatched) {
                ib_hiz_vis[n_ib++] = (VkImageMemoryBarrier2){
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .image = O.vis_t.img,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                };
            }
            VkDependencyInfo dep_hz = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = n_ib, .pImageMemoryBarriers = ib_hiz_vis};
            vkCmdPipelineBarrier2(cb, &dep_hz);
            hiz_has = 1.0f;
        }
    }
    // Valid fallback view when Hi-Z was not built (shaders gate on has_hiz).
    VkDescriptorImageInfo di_hiz_full = {O.samp_nearest, (hiz_has > 0.5f && O.hiz.full_view) ? O.hiz.full_view : depth_v, VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorImageInfo di_sun = {O.samp_linear, sun_v ? sun_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};

    // --- Pass 0: Unified sun-visibility buffer (Tier 2) ---
    // Full-res joint-bilateral cascade upsample + soft contact factor, built
    // once before every gate consumer when gating (vis_mode + gate > 0) or
    // when debug 16 needs it. Consumers select .a vs .b via meta bit4, so
    // gate-off paths remain byte-identical legacy behaviour.
    int vis_active = 0;
    if (want_vis && !vis_dispatched) {
        // Late dispatch (Hi-Z off, so no overlap available): build here with
        // its own barrier before the Pass 1A readers.
        VkDescriptorImageInfo di_vis_w = {VK_NULL_HANDLE, O.vis_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_g0v = {O.samp_nearest, gbuf0_v ? gbuf0_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_g3v = {O.samp_nearest, gbuf3_v ? gbuf3_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
        float pc_vis[16] = {
            j->pc[0], j->pc[1], j->pc[2], 0.0f,
            sun_v ? 1.0f : 0.0f, (float)cfg.vis_contact * 0.01f, phase, 0.0f,
            (float)j->scene.width, (float)j->scene.height, 1.0f / (float)j->scene.width, 1.0f / (float)j->scene.height,
            j->pc[4], j->pc[5], j->pc[6], 0.0f,
        };
        VkWriteDescriptorSet w_vis[6] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3v},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0v},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_vis_w},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_vis);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_vis, 0, 6, w_vis);
        vkCmdPushConstants(cb, O.lay_vis, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_vis, pc_vis);
        vkCmdDispatch(cb, (j->scene.width + 7) / 8, (j->scene.height + 7) / 8, 1);
        // Image-scoped (was global): only vis_t writes feed the readers.
        VkImageMemoryBarrier2 ib_vis = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .image = O.vis_t.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        VkDependencyInfo dep_vis = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib_vis};
        vkCmdPipelineBarrier2(cb, &dep_vis);
    }
    if (want_vis) {
        // Consumers read .b (combined) through the same sampler slot; shaders
        // select the channel via meta bit4 so mode 0 / gate 0 stays legacy.
        // The binding itself always swaps to the built buffer: debug 16 reads
        // .r/.g/.b from it via bit5 even at gate 0, while gate consumers stay
        // on .a semantics via bit4/p5_extra.
        di_sun = (VkDescriptorImageInfo){O.samp_linear, O.vis_t.view, VK_IMAGE_LAYOUT_GENERAL};
        vis_active = (cfg.vis_mode != 0 && cfg.shadow_gate > 0) ? 1 : 0;
    }

    // --- Pass 1A: LDS Visibility-Bitmask XeGTAO + SSIL + World-Space GI Query (with real G-Buffer normals) ---
    VkDescriptorImageInfo di_scene_s = {O.samp_linear, scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_ao_w = {VK_NULL_HANDLE, O.ao_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_g0 = {O.samp_nearest, gbuf0_v ? gbuf0_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_g1 = {O.samp_nearest, gbuf1_v ? gbuf1_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_g3 = {O.samp_nearest, gbuf3_v ? gbuf3_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
    if (eff_ao > 0 || eff_ssil > 0 || eff_gi > 0 || cfg.debug_view == 1 || cfg.debug_view == 2) {
        float pc_ao[16] = {
            j->pc[0], j->pc[1], j->pc[2], (float)cfg.ao_radius_cm * 0.01f,
            (float)eff_ao * 0.01f, (float)eff_ssil * 0.01f, phase, (float)tier,
            (float)ao_w, (float)ao_h, 1.0f / (float)ao_w, 1.0f / (float)ao_h,
            (float)j->scene.width, (float)j->scene.height, (tier == 0) ? 2.0f : 1.0f, hiz_has,
        };
        VkWriteDescriptorSet w_ao[9] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_scene_s},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ao_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_hiz_full},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_ao);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_ao, 0, 9, w_ao);
        vkCmdPushConstants(cb, O.lay_ao, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_ao, pc_ao);
        vkCmdDispatch(cb, (ao_w + 15) / 16, (ao_h + 15) / 16, 1);
    }

    // --- Pass 1B: 2D Reactive Fluid Mist Sim + Quarter-Res Volumetric Fog & Sun-Shafts ---
    VkDescriptorImageInfo di_vol_w = {VK_NULL_HANDLE, O.vol_t.view, VK_IMAGE_LAYOUT_GENERAL};
    int in_world = (frame_step_world_us() > 0);
    float anchor[3] = {0.0f, 0.0f, 0.0f};
    int got_player = in_world ? frame_step_player_pos(anchor) : 0;
    if (got_player) {
        O.rfog_miss_frames = 0;
    } else if (in_world && O.rfog_has_prev_pos && O.rfog_miss_frames < 30) {
        memcpy(anchor, O.rfog_prev_pos, sizeof anchor);
        got_player = 1;
        O.rfog_miss_frames++;
    }
    int eff_motes = cfg.motes_on ? cfg.motes_strength : 0;
    int want_motes = in_world && got_player && eff_motes > 0 && cfg.debug_view == 0 &&
                     O.pipe_motes_upd && O.pipe_motes_draw;
    int want_rfog = ((((eff_fog > 0 && cfg.rfog_on) || want_motes) && got_player) || cfg.debug_view == 18) &&
                    O.pipe_rfog_adv && O.pipe_rfog_div && O.pipe_rfog_jac && O.pipe_rfog_proj;
    if (!in_world || (!got_player && cfg.debug_view != 18)) {
        O.rfog_init = 0;
        O.rfog_has_prev_pos = 0;
        O.rfog_env_init = 0;
        O.rfog_miss_frames = 0;
        O.motes_inited = 0;
    }
    if (want_motes && !O.motes_buf_ok) {
        VkDeviceSize b_motes = (VkDeviceSize)OVH_MOTE_COUNT * 32u;
        VkDeviceSize b_cnt   = (VkDeviceSize)OVH_MOTE_MAX_TILES * 4u;
        VkDeviceSize b_idx   = (VkDeviceSize)OVH_MOTE_MAX_TILES * OVH_MOTE_PER_TILE * 4u;
        VkBufferUsageFlags sb_dst = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (create_buffer_mem(c, b_motes, sb_dst, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &O.motes_buf, &O.motes_mem) &&
            create_buffer_mem(c, b_motes, sb_dst, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &O.motes_screen_buf, &O.motes_screen_mem) &&
            create_buffer_mem(c, b_cnt, sb_dst, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &O.motes_tile_cnt_buf, &O.motes_tile_cnt_mem) &&
            create_buffer_mem(c, b_idx, sb_dst, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &O.motes_tile_idx_buf, &O.motes_tile_idx_mem)) {
            vkCmdFillBuffer(cb, O.motes_buf, 0, b_motes, 0);
            vkCmdFillBuffer(cb, O.motes_screen_buf, 0, b_motes, 0);
            vkCmdFillBuffer(cb, O.motes_tile_cnt_buf, 0, b_cnt, 0);
            vkCmdFillBuffer(cb, O.motes_tile_idx_buf, 0, b_idx, 0);
            VkMemoryBarrier2 mb_m0 = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            VkDependencyInfo dep_m0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_m0};
            vkCmdPipelineBarrier2(cb, &dep_m0);
            O.motes_buf_ok = 1;
            rt_log("vk_overhaul: allocated fluid-advected motes buffers (%u particles, %ux%u tile bins)", OVH_MOTE_COUNT, OVH_MOTE_TILE_SIZE, OVH_MOTE_PER_TILE);
        } else {
            want_motes = 0;
        }
    }
    if (want_motes && (!O.motes_buf_ok || !want_rfog)) want_motes = 0;
    float motes_dt = 1.0f / 60.0f;
    int motes_reset = 0;
    if (want_rfog) {
        if (!ensure_target(c, &O.rfog_state_t[0], OVH_RFOG_RES, OVH_RFOG_RES, "RFogState0") ||
            !ensure_target(c, &O.rfog_state_t[1], OVH_RFOG_RES, OVH_RFOG_RES, "RFogState1") ||
            !ensure_target(c, &O.rfog_mid_t, OVH_RFOG_RES, OVH_RFOG_RES, "RFogMid") ||
            !ensure_target_fmt(c, &O.rfog_div_t, OVH_RFOG_RES, OVH_RFOG_RES, VK_FORMAT_R16_SFLOAT, "RFogDiv") ||
            !ensure_target_fmt(c, &O.rfog_press_t[0], OVH_RFOG_RES, OVH_RFOG_RES, VK_FORMAT_R16_SFLOAT, "RFogPress0") ||
            !ensure_target_fmt(c, &O.rfog_press_t[1], OVH_RFOG_RES, OVH_RFOG_RES, VK_FORMAT_R16_SFLOAT, "RFogPress1") ||
            !ensure_target_fmt(c, &O.rfog_encl_t, 1, 1, VK_FORMAT_R16_SFLOAT, "RFogEncl")) {
            want_rfog = 0;
        }
    }
    VkImageView encl_up_v = VK_NULL_HANDLE;
    if (want_rfog && j->encl.use_seq) {
        vk_texture_lock();
        const VkTexImage *cube = vk_texture_resolve_locked(j->encl);
        if (cube) encl_up_v = vk_exec_target_view(cube, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                  VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0);
        vk_texture_unlock();
    }
    VkImageView rfog_view = di_depth_n.imageView;
    VkImageView encl_smooth_view = di_depth_n.imageView;
    int rfog_has_encl = 0;
    float rfog_origin_x = 0.0f, rfog_origin_z = 0.0f;
    if (want_rfog) {
        init_layout_if_needed(cb, &O.rfog_state_t[0]);
        init_layout_if_needed(cb, &O.rfog_state_t[1]);
        init_layout_if_needed(cb, &O.rfog_mid_t);
        init_layout_if_needed(cb, &O.rfog_div_t);
        init_layout_if_needed(cb, &O.rfog_press_t[0]);
        init_layout_if_needed(cb, &O.rfog_press_t[1]);
        init_layout_if_needed(cb, &O.rfog_encl_t);

        uint64_t now_ns = plat_now_ns();
        float dt = O.rfog_last_ns ? (float)(now_ns - O.rfog_last_ns) * 1e-9f : (1.0f / 60.0f);
        O.rfog_last_ns = now_ns;
        if (dt < 0.001f) dt = 0.001f;
        if (dt > 0.05f) dt = 0.05f;
        O.rfog_sim_time += dt;

        compute_rfog_env(anchor[0], anchor[1], anchor[2], u->sun_dir[3], got_player);

        const float texel_m = OVH_RFOG_BOX / (float)OVH_RFOG_RES;
        int gx = (int)floorf(anchor[0] / texel_m);
        int gz = (int)floorf(anchor[2] / texel_m);
        rfog_origin_x = (float)gx * texel_m;
        rfog_origin_z = (float)gz * texel_m;

        int scroll_x = 0, scroll_z = 0;
        int reset_sim = !O.rfog_init;
        float vel[3] = {0.0f, 0.0f, 0.0f};
        if (!O.rfog_has_prev_pos || !got_player) {
            O.rfog_smooth_ground_y = anchor[1];
            reset_sim = 1;
            if (got_player) {
                memcpy(O.rfog_prev_pos, anchor, sizeof anchor);
                O.rfog_has_prev_pos = 1;
            }
        } else {
            float dx = anchor[0] - O.rfog_prev_pos[0];
            float dy = anchor[1] - O.rfog_prev_pos[1];
            float dz = anchor[2] - O.rfog_prev_pos[2];
            scroll_x = gx - O.rfog_prev_gx;
            scroll_z = gz - O.rfog_prev_gz;
            if (dx * dx + dy * dy + dz * dz > 25.0f * 25.0f || abs(scroll_x) >= 32 || abs(scroll_z) >= 32) {
                O.rfog_smooth_ground_y = anchor[1];
                scroll_x = scroll_z = 0;
                reset_sim = 1;
            } else {
                vel[0] = dx / dt;
                vel[1] = dy / dt;
                vel[2] = dz / dt;
                O.rfog_smooth_ground_y += (anchor[1] - O.rfog_smooth_ground_y) * (1.0f - expf(-dt / 0.7f));
            }
            memcpy(O.rfog_prev_pos, anchor, sizeof anchor);
        }
        O.rfog_prev_gx = gx;
        O.rfog_prev_gz = gz;
        O.rfog_init = 1;

        float link_uv_x = 0.5f + (anchor[0] - rfog_origin_x) / OVH_RFOG_BOX;
        float link_uv_z = 0.5f + (anchor[2] - rfog_origin_z) / OVH_RFOG_BOX;

        int prev_rf = O.rfog_hist_idx & 1;
        int cur_rf = prev_rf ^ 1;
        O.rfog_hist_idx = cur_rf;

        VkMemoryBarrier2 mb_rf = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        };
        VkDependencyInfo dep_rf = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_rf};
        uint32_t rg = (OVH_RFOG_RES + 7u) / 8u;

        // Pre-barrier closes any prior-frame SAMPLED_READ -> WRITE WAR hazard on rfog_state/rfog_encl
        // and any in-frame render-pass write to the game's enclosure cube (j->encl).
        VkMemoryBarrier2 mb_rf_pre = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        };
        VkDependencyInfo dep_rf_pre = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_rf_pre};
        vkCmdPipelineBarrier2(cb, &dep_rf_pre);

        // 1) Advect + scroll + refill + Link splat + 1.8 s smoothed enclosure cover
        float pc_adv[16] = {
            (float)scroll_x, (float)scroll_z, dt, reset_sim ? 1.0f : 0.0f,
            link_uv_x, link_uv_z, vel[0], vel[2],
            vel[1], O.rfog_env_refill, O.rfog_env_wind[0], O.rfog_env_wind[1],
            OVH_RFOG_BOX, 1.0f / (float)OVH_RFOG_RES, 2.35f, encl_up_v ? 1.0f : 0.0f,
        };
        VkDescriptorImageInfo di_rf_prev = {O.samp_linear, O.rfog_state_t[prev_rf].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_rf_mid_w = {VK_NULL_HANDLE, O.rfog_mid_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_rf_encl_r = {O.samp_linear, encl_up_v ? encl_up_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_rf_encl_rw = {VK_NULL_HANDLE, O.rfog_encl_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_adv[4] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_rf_prev},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_rf_mid_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_rf_encl_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_rf_encl_rw},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_rfog_adv);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_rfog_adv, 0, 4, w_adv);
        vkCmdPushConstants(cb, O.lay_rfog_adv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_adv, pc_adv);
        vkCmdDispatch(cb, rg, rg, 1);
        vkCmdPipelineBarrier2(cb, &dep_rf);

        // 2) Divergence + pressure clear
        VkDescriptorImageInfo di_rf_mid_r = {O.samp_nearest, O.rfog_mid_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_rf_div_w = {VK_NULL_HANDLE, O.rfog_div_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_rf_p0_w = {VK_NULL_HANDLE, O.rfog_press_t[0].view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_div[3] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_rf_mid_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_rf_div_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_rf_p0_w},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_rfog_div);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_rfog_div, 0, 3, w_div);
        vkCmdDispatch(cb, rg, rg, 1);
        vkCmdPipelineBarrier2(cb, &dep_rf);

        // 3) 4x Jacobi pressure iterations
        VkDescriptorImageInfo di_rf_div_r = {O.samp_nearest, O.rfog_div_t.view, VK_IMAGE_LAYOUT_GENERAL};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_rfog_jac);
        int p_cur = 0;
        for (int it = 0; it < 4; it++) {
            int p_nxt = p_cur ^ 1;
            VkDescriptorImageInfo di_pi = {O.samp_nearest, O.rfog_press_t[p_cur].view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo di_po = {VK_NULL_HANDLE, O.rfog_press_t[p_nxt].view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w_jac[3] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_pi},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_rf_div_r},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_po},
            };
            rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_rfog_jac, 0, 3, w_jac);
            vkCmdDispatch(cb, rg, rg, 1);
            vkCmdPipelineBarrier2(cb, &dep_rf);
            p_cur = p_nxt;
        }

        // 4) Gradient subtract + vorticity confinement
        float pc_proj[4] = {dt, 0.42f, 1.0f / (float)OVH_RFOG_RES, 16.0f};
        VkDescriptorImageInfo di_rf_pfinal = {O.samp_nearest, O.rfog_press_t[p_cur].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_rf_out_w = {VK_NULL_HANDLE, O.rfog_state_t[cur_rf].view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_proj[3] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_rf_mid_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_rf_pfinal},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_rf_out_w},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_rfog_proj);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_rfog_proj, 0, 3, w_proj);
        vkCmdPushConstants(cb, O.lay_rfog_proj, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_proj, pc_proj);
        vkCmdDispatch(cb, rg, rg, 1);
        vkCmdPipelineBarrier2(cb, &dep_rf);

        motes_dt = dt;
        motes_reset = reset_sim || !O.motes_inited;
        rfog_view = O.rfog_state_t[cur_rf].view;
        encl_smooth_view = O.rfog_encl_t.view;
        rfog_has_encl = 1;

        // 5) Fluid-advected Dust, Pollen, Snow & Eldin Volcanic Ember Motes (update + 32x32 tile bin)
        if (want_motes) {
            uint32_t tiles_x = (j->scene.width + OVH_MOTE_TILE_SIZE - 1u) / OVH_MOTE_TILE_SIZE;
            uint32_t tiles_y = (j->scene.height + OVH_MOTE_TILE_SIZE - 1u) / OVH_MOTE_TILE_SIZE;
            if ((uint64_t)tiles_x * (uint64_t)tiles_y > OVH_MOTE_MAX_TILES) {
                want_motes = 0;
            } else {
                // Close cross-frame WAR hazard against prior-frame motes_draw reading tile_cnt_buf.
                VkMemoryBarrier2 mb_mp = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                };
                VkDependencyInfo dep_mp = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_mp};
                vkCmdPipelineBarrier2(cb, &dep_mp);
                vkCmdFillBuffer(cb, O.motes_tile_cnt_buf, 0, (VkDeviceSize)tiles_x * tiles_y * 4u, 0);
                VkMemoryBarrier2 mb_mc = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                };
                VkDependencyInfo dep_mc = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_mc};
                vkCmdPipelineBarrier2(cb, &dep_mc);

                VkDescriptorBufferInfo bi_m0 = {O.motes_buf, 0, (VkDeviceSize)OVH_MOTE_COUNT * 32u};
                VkDescriptorBufferInfo bi_m1 = {O.motes_screen_buf, 0, (VkDeviceSize)OVH_MOTE_COUNT * 32u};
                VkDescriptorBufferInfo bi_mc = {O.motes_tile_cnt_buf, 0, (VkDeviceSize)OVH_MOTE_MAX_TILES * 4u};
                VkDescriptorBufferInfo bi_mi = {O.motes_tile_idx_buf, 0, (VkDeviceSize)OVH_MOTE_MAX_TILES * OVH_MOTE_PER_TILE * 4u};
                VkDescriptorImageInfo di_m_rf = {O.samp_linear, rfog_view, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo di_m_en = {O.samp_nearest, encl_smooth_view, VK_IMAGE_LAYOUT_GENERAL};
                float pc_mu[32] = {
                    anchor[0], anchor[1], anchor[2], motes_dt,
                    rfog_origin_x, rfog_origin_z, 1.0f / OVH_RFOG_BOX, motes_reset ? 1.0f : 0.0f,
                    (float)j->scene.width, (float)j->scene.height, (float)tiles_x, (float)tiles_y,
                    O.rfog_mote_den, (float)eff_motes * 0.01f, O.rfog_mote_buoy, O.rfog_mote_eldin,
                    O.rfog_mote_rgb[0], O.rfog_mote_rgb[1], O.rfog_mote_rgb[2], O.rfog_sim_time,
                    O.rfog_env_wind[0], O.rfog_env_wind[1], vis_active ? 1.0f : 0.0f, (sun_v || vis_active) ? 1.0f : 0.0f,
                    rfog_has_encl ? 1.0f : 0.0f, O.rfog_mote_night, O.rfog_mote_snow, 0.0f,
                    0, 0, 0, 0,
                };
                VkWriteDescriptorSet w_mu[10] = {
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_m0},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_m1},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_mc},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_mi},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_m_rf},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_m_en},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
                };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_motes_upd);
                rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_motes_upd, 0, 10, w_mu);
                vkCmdPushConstants(cb, O.lay_motes_upd, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_mu, pc_mu);
                vkCmdDispatch(cb, (OVH_MOTE_COUNT + 63u) / 64u, 1, 1);
                O.motes_inited = 1;
            }
        }
    }

    if (eff_fog > 0 || cfg.debug_view == 5 || cfg.debug_view == 18) {
        VkDescriptorImageInfo di_rfog = {O.samp_linear, rfog_view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_encl = {O.samp_nearest, encl_smooth_view, VK_IMAGE_LAYOUT_GENERAL};
        float pc_vol[32] = {
            j->pc[0], j->pc[1], j->pc[2], (float)eff_fog * 0.01f,
            j->pc[4], j->pc[5], j->pc[6], (sun_v || vis_active) ? 1.0f : 0.0f,
            (float)vol_w, (float)vol_h, 1.0f / (float)vol_w, 1.0f / (float)vol_h,
            phase, vis_active ? 1.0f : 0.0f, O.rfog_sim_time, rfog_has_encl ? 1.0f : 0.0f,
            rfog_origin_x, rfog_origin_z, 1.0f / OVH_RFOG_BOX, O.rfog_smooth_ground_y,
            O.rfog_env_den, O.rfog_env_h, O.rfog_env_cave, O.rfog_env_eldin,
            O.rfog_env_tint[0], O.rfog_env_tint[1], O.rfog_env_tint[2], (want_rfog && cfg.rfog_on && got_player) ? 1.0f : 0.0f,
            O.rfog_env_wind[0], O.rfog_env_wind[1], (cfg.debug_view == 18) ? 1.0f : 0.0f, in_world ? 1.0f : 0.0f,
        };
        VkWriteDescriptorSet w_vol[7] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_vol_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_rfog},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_encl},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_vol);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_vol, 0, 7, w_vol);
        vkCmdPushConstants(cb, O.lay_vol, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_vol, pc_vol);
        vkCmdDispatch(cb, (vol_w + 7) / 8, (vol_h + 7) / 8, 1);
    }

    // --- Pass 1C: Half-Res G-Buffer Stochastic SSR (CONCURRENT with Pass 1A & 1B, zero barrier between!) ---
    if (want_ssr) {
        float pc_ssr[16] = {
            (float)ssr_w, (float)ssr_h, 1.0f / (float)ssr_w, 1.0f / (float)ssr_h,
            (float)j->scene.width, (float)j->scene.height, phase, 0.0f,
            (float)O.hiz.w, (float)O.hiz.h, hiz_has, 0.0f, 0, 0, 0, 0,
        };
        VkDescriptorImageInfo di_ssr_w = {VK_NULL_HANDLE, O.ssr_raw_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_ssr[9] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_scene_s},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ssr_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_hiz_full},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_ssr);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_ssr, 0, 9, w_ssr);
        vkCmdPushConstants(cb, O.lay_ssr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_ssr, pc_ssr);
        vkCmdDispatch(cb, (ssr_w + 7) / 8, (ssr_h + 7) / 8, 1);
    }

    // Single stage-scoped compute-to-compute barrier covering Pass 1A, 1B, and 1C
    VkMemoryBarrier2 mb_mid = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        // F1 (audit): include the reader accesses too -- 1A/1B/1C sample the
        // scene and read gi_buf before this barrier; without them in src the
        // driver may overlap those reads with the GI-inject/composite writes
        // that follow (WAR hazard). Reads precede writes within each
        // workgroup, so this extends the wait negligibly.
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep_mid = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_mid};
    vkCmdPipelineBarrier2(cb, &dep_mid);

    int cur_hist = O.ssr_hist_idx & 1;
    int prev_hist = cur_hist ^ 1;
    int need_mid2 = 0;

    int env_ok = ensure_env_cube(c, &O.env_cube);
    int cur_depths = (cam_valid && u->cam_pos[1] < -120.0f) ? 1 : 0;
    int is_outdoor = cur_depths ? 0 : 1;
    if (clear_reason && env_ok) O.env_cube.clear_req = 1;
    if (env_ok) clear_env_cube_if_needed(cb, &O.env_cube, cur_depths, clear_reason ? clear_reason : (cur_depths != O.env_cube.prev_depths ? "depths" : "init"));
    if (!env_ok) want_ssr = 0; // samplerCube descriptor requires a valid cube view

    // Prefiltered HDR color pyramid (opaque scene) for Frostbite cone-mip SSSR.
    int want_cpyr = want_ssr && O.pipe_cpyr && ensure_color_pyr(c, &O.color_pyr, j->scene.width, j->scene.height);
    if (want_cpyr) {
        if (!want_hiz) {
            VkMemoryBarrier2 mb_cp0 = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            VkDependencyInfo dep_cp0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_cp0};
            vkCmdPipelineBarrier2(cb, &dep_cp0);
        }
        record_color_pyr(cb, scene_v, j->scene.width, j->scene.height, 8.0f, OVH_COLOR_MIPS);
    }
    VkDescriptorImageInfo di_cpyr_tri = {O.samp_trilinear, (want_cpyr && O.color_pyr.full_view) ? O.color_pyr.full_view : scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_env_tri = {O.samp_trilinear, env_ok ? O.env_cube.cube_view : VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};

    // --- Pass 1D: Half-Res Frostbite Ratio-Estimator SSSR Resolve + Multi-Step GI + EnvCube Fallback ---
    if (want_ssr && env_ok) {
        float pc_res[16] = {
            (float)ssr_w, (float)ssr_h, 1.0f / (float)ssr_w, 1.0f / (float)ssr_h,
            (float)j->scene.width, (float)j->scene.height, phase, env_ok ? 1.0f : 0.0f,
            (float)is_outdoor, 0.0f, 0.0f, 0.0f, 0, 0, 0, 0,
        };
        VkDescriptorImageInfo di_ssr_raw = {O.samp_nearest, O.ssr_raw_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_ssr_prev = {O.samp_linear, O.ssr_hist_t[prev_hist].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_ssr_out = {VK_NULL_HANDLE, O.ssr_hist_t[cur_hist].view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_res[11] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ssr_raw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ssr_prev},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ssr_out},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_cpyr_tri},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_env_tri},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_ssr_res);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_ssr_res, 0, 11, w_res);
        vkCmdPushConstants(cb, O.lay_ssr_res, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_res, pc_res);
        vkCmdDispatch(cb, (ssr_w + 7) / 8, (ssr_h + 7) / 8, 1);
        need_mid2 = 1;
    }

    int want_gi_inject = ((eff_gi > 0 || cfg.debug_view == 7) && cam_valid && O.pipe_gi && O.gi_buf);
    uint32_t gw = (j->scene.width + 3) / 4;
    uint32_t gh = (j->scene.height + 3) / 4;
    float pc_gi[16] = {
        (float)gw, (float)gh, (float)j->scene.width, (float)j->scene.height,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    VkWriteDescriptorSet w_gi[6] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_scene_s},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
    };

    // Run Pass 3 (GI Cache Injection) concurrently with Pass 1D BEFORE Pass 2:
    // eliminates 1 full GPU compute barrier every frame and keeps added VolFog haze out of the GI cache!
    if (want_gi_inject) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_gi);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_gi, 0, 6, w_gi);
        vkCmdPushConstants(cb, O.lay_gi, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_gi, pc_gi);
        vkCmdDispatch(cb, (gw + 15) / 16, (gh + 15) / 16, 1);
        need_mid2 = 1;
    }

    if (need_mid2) vkCmdPipelineBarrier2(cb, &dep_mid);

    // --- Pass 2: Full-Res Composite (AO/SSIL/GI + Lagarde Specular Occlusion + Denoised SSSR + Wet/Skin + VolFog) ---
    float pc_comp[16] = {
        j->pc[0], j->pc[1], j->pc[2], (float)eff_ao * 0.01f,
        1.0f / (float)ao_w, 1.0f / (float)ao_h, (float)ao_w, (float)ao_h,
        j->pc[8], j->pc[9], j->pc[10], j->pc[11],
        (float)eff_fog * 0.01f, (float)cfg.debug_view, (sun_v || vis_active) ? 1.0f : 0.0f,
        (float)(eff_ssil + eff_gi) * 0.01f,
    };
    int cur_ao_hist = O.ao_hist_idx & 1;
    int prev_ao_hist = cur_ao_hist ^ 1;
    VkDescriptorImageInfo di_scene_rw = {VK_NULL_HANDLE, scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_ao_r = {O.samp_nearest, O.ao_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_vol_r = {O.samp_linear, O.vol_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_ssr_r = {O.samp_linear, O.ssr_hist_t[cur_hist].view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_ao_hist_in = {O.samp_linear, O.ao_hist_t[prev_ao_hist].view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_ao_hist_out = {VK_NULL_HANDLE, O.ao_hist_t[cur_ao_hist].view, VK_IMAGE_LAYOUT_GENERAL};
    if (env_ok) {
        VkWriteDescriptorSet w_comp[14] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_scene_rw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ao_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_vol_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g1},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ssr_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ao_hist_in},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ao_hist_out},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 13, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_env_tri},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_comp);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_comp, 0, 14, w_comp);
        vkCmdPushConstants(cb, O.lay_comp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_comp, pc_comp);
        vkCmdDispatch(cb, (j->scene.width + 7) / 8, (j->scene.height + 7) / 8, 1);
    }

    // --- Pass 2B: Fluid-Advected Dust, Pollen, Snow & Eldin Ember Motes (tiled native-res draw) ---
    if (want_motes && env_ok) {
        vkCmdPipelineBarrier2(cb, &dep_mid);
        uint32_t tiles_x = (j->scene.width + OVH_MOTE_TILE_SIZE - 1u) / OVH_MOTE_TILE_SIZE;
        uint32_t tiles_y = (j->scene.height + OVH_MOTE_TILE_SIZE - 1u) / OVH_MOTE_TILE_SIZE;
        VkDescriptorBufferInfo bi_m1 = {O.motes_screen_buf, 0, (VkDeviceSize)OVH_MOTE_COUNT * 32u};
        VkDescriptorBufferInfo bi_mc = {O.motes_tile_cnt_buf, 0, (VkDeviceSize)OVH_MOTE_MAX_TILES * 4u};
        VkDescriptorBufferInfo bi_mi = {O.motes_tile_idx_buf, 0, (VkDeviceSize)OVH_MOTE_MAX_TILES * OVH_MOTE_PER_TILE * 4u};
        float pc_md[8] = {
            (float)j->scene.width, (float)j->scene.height, (float)tiles_x, (float)tiles_y,
            u->proj_info[3], u->proj_info[2], 0.0f, 0.0f,
        };
        VkWriteDescriptorSet w_md[5] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_scene_rw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_m1},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_mc},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_mi},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_motes_draw);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_motes_draw, 0, 5, w_md);
        vkCmdPushConstants(cb, O.lay_motes_draw, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_md, pc_md);
        vkCmdDispatch(cb, (j->scene.width + 7) / 8, (j->scene.height + 7) / 8, 1);
    }

    if (cam_valid) {
        memcpy(O.prev_cam_vp, cur_vp, sizeof O.prev_cam_vp);
        O.prev_vp_valid = 1;
    } else {
        O.prev_vp_valid = 0;
    }
    O.ao_hist_idx ^= 1;
    if (want_ssr) O.ssr_hist_idx ^= 1;

    if (O.qpool) {
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool, 1);
        O.q_primed = 1;
    }
    if (O.qring) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qring, OVH_QRING_BASE(O.frame_idx) + 1);

    vk_texture_storage_written(j->scene.img);
    // FF13 Pitfall 1.4: stage-scoped barrier (no global ALL_COMMANDS_BIT stall)
    VkMemoryBarrier2 mb_end = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    VkDependencyInfo dep_end = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_end};
    vkCmdPipelineBarrier2(cb, &dep_end);
    ex->recorded += 16;
    vk_exec_draw_new_cb(ex);
}

int vk_overhaul_want_vfx_gi(void) {
    load_cfg_once();
    return O.ok && O.frame_ready && O.cfg.enabled && O.cfg.vfx_on && O.cfg.debug_view == 0;
}

int vk_overhaul_want_local_exposure(void) {
    load_cfg_once();
    return O.ok && O.frame_ready && O.cfg.enabled && O.cfg.lexp_on && O.cfg.lexp_strength > 0 && O.cfg.debug_view == 0 && O.pipe_lexp;
}

int vk_overhaul_want_bloom_scale(void) {
    load_cfg_once();
    return O.ok && O.cfg.enabled && O.cfg.bloom_strength != 100 && O.cfg.debug_view == 0 && O.pipe_bloom;
}

int vk_overhaul_water_exec(VkExec *ex, const VkExecTarget *color, const VkExecTarget *depth, VkImageView depth_v, VkImageView dlss_mask_v, uint64_t cam_addr, float jx, float jy) {
    load_cfg_once();
    VkOverhaulCfg cfg;
    vk_overhaul_get_cfg(&cfg);
    int eff_water = cfg.water_on ? cfg.water_strength : 0;
    int eff_dof   = cfg.dof_on   ? cfg.dof_strength   : 0;
    if (!O.ok || !O.frame_ready || !cfg.enabled || (eff_water <= 0 && eff_dof <= 0 && cfg.debug_view != 15)) {
        O.stats.water_ms = O.stats.dof_ms = 0.0f;
        O.q2_w_primed = 0;
        return 0;
    }
    if (cfg.debug_view != 0 && cfg.debug_view != 15) return 0;
    if (!color || !color->img || !depth || !depth->img || !depth_v) return 0;
    if (color->width != O.frame_w || color->height != O.frame_h) return 0;
    if (!(color->img->usage & VK_IMAGE_USAGE_STORAGE_BIT)) return 0;

    uint32_t w = color->width, h = color->height;
    VkImageView scene_v = vk_exec_target_view(color->img, color->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    int use_lin_snap = (O.gbuf_snap_valid && O.lin_snap_t.view && O.lin_snap_t.w == w && O.lin_snap_t.h == h);
    int use_g0_snap  = (O.gbuf_snap_valid && O.gbuf0_snap_t.view && O.gbuf0_snap_t.w == w && O.gbuf0_snap_t.h == h);
    int use_g3_snap  = (O.gbuf_snap_valid && O.gbuf3_snap_t.view && O.gbuf3_snap_t.w == w && O.gbuf3_snap_t.h == h);
    VkImageView lin_v = use_lin_snap ? O.lin_snap_t.view : (O.frame_depth_img ? vk_exec_target_view(O.frame_depth_img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE);
    if (!scene_v || !lin_v) return 0;
    VkImageView g0_v = use_g0_snap ? O.gbuf0_snap_t.view : (O.frame_gbuf0_img ? vk_exec_target_view(O.frame_gbuf0_img, O.frame_gbuf0_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE);
    VkImageView g3_v = use_g3_snap ? O.gbuf3_snap_t.view : (O.frame_gbuf3_img ? vk_exec_target_view(O.frame_gbuf3_img, O.frame_gbuf3_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE);
    VkCtx *c = vk_ctx();
    if (!ensure_target(c, &O.water_t, w, h, "WaterSSR")) return 0;
    if (!ensure_target_fmt(c, &O.water_meta_t, w, h, VK_FORMAT_R16_SFLOAT, "WaterMeta")) return 0;
    if (!ensure_target(c, &O.water_hist_t[0], w, h, "WaterHist0")) return 0;
    if (!ensure_target(c, &O.water_hist_t[1], w, h, "WaterHist1")) return 0;
    if (!ensure_target_fmt(c, &O.dummy_r8, 1, 1, VK_FORMAT_R8_UNORM, "DummyR8")) return 0;
    if (!ensure_hiz(c, &O.hiz, w, h)) return 0;

    // Allocate a dedicated UBO slot refreshed from the exact submit-time scene camera snapshot (D.cam_addr)
    uint32_t w_ubo_slot = (O.ubo_slot++) & (OVH_UBO_SLOTS - 1u);
    OvhGiUbo *wu = (OvhGiUbo *)(O.ubo_map + (size_t)w_ubo_slot * OVH_UBO_STRIDE);
    const OvhGiUbo *base_u = (const OvhGiUbo *)(O.ubo_map + (size_t)O.frame_ubo_slot * OVH_UBO_STRIDE);
    *wu = *base_u;
    float w_vp[16];
    float w_px = wu->proj_info[0], w_py = wu->proj_info[1], w_zfar = wu->proj_info[2], w_znear = wu->proj_info[3];
    const float *w_snap = cam_addr ? (const float *)vk_usnap_bytes(cam_addr, 0x100) : NULL;
    int w_snap_ok = extract_cam_from_block(w_snap, wu->cam_right, wu->cam_up, wu->cam_back, wu->cam_pos,
                                           &w_px, &w_py, &w_zfar, &w_znear, w_vp, wu->proj_z, wu->proj_w);
    if (w_snap_ok) {
        wu->proj_info[0] = w_px;
        wu->proj_info[1] = w_py;
        wu->proj_info[2] = w_zfar;
        wu->proj_info[3] = w_znear;
        wu->meta[1] = 1u;
        if (O.prev_water_vp_valid) {
            memcpy(wu->prev_vp, O.prev_water_vp, sizeof wu->prev_vp);
            wu->meta[3] |= 8u;
        } else {
            wu->meta[3] &= ~8u;
        }
        memcpy(O.prev_water_vp, w_vp, sizeof O.prev_water_vp);
        O.prev_water_vp_valid = 1;
    } else {
        // Preserve base_u's prev_vp and meta[3] & 8u (computed in vk_overhaul_exec from
        // j->cam_vp) so temporal water reflections still work when vk_usnap is off
        // (e.g. FXAA / No-AA without upscaler or frame generation).
        O.prev_water_vp_valid = 0;
    }

    VkCommandBuffer cb = ex->cb;
    if (O.qpool2 && O.q2_w_primed) {
        uint64_t ts[3] = {0, 0, 0};
        if (vkGetQueryPoolResults(c->device, O.qpool2, 0, 3, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[2] > ts[0] && ts[1] >= ts[0] && ts[2] >= ts[1]) {
            O.stats.water_ms = (float)((double)(ts[1] - ts[0]) * (double)O.ts_period_ns * 1e-6);
            O.stats.dof_ms = (float)((double)(ts[2] - ts[1]) * (double)O.ts_period_ns * 1e-6);
        }
    }
    if (O.qpool2) {
        vkCmdResetQueryPool(cb, O.qpool2, 0, 3);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool2, 0);
    }
    if (O.qring) {   // water start (this frame's slot; the slot was reset in the main hook)
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qring, OVH_QRING_BASE(O.frame_idx) + 2);
    }
    init_layout_if_needed(cb, &O.water_t);
    init_layout_if_needed(cb, &O.water_meta_t);
    init_layout_if_needed(cb, &O.water_hist_t[0]);
    init_layout_if_needed(cb, &O.water_hist_t[1]);
    init_layout_if_needed(cb, &O.dummy_r8);
    init_hiz_layout_if_needed(cb, &O.hiz);

    int cur_wh = O.water_hist_idx & 1;
    int prev_wh = cur_wh ^ 1;

    VkDescriptorBufferInfo bi_gi = {O.gi_buf, 0, OVH_GI_BYTES};
    VkDescriptorBufferInfo bi_ubo = {O.ubo_buf, (VkDeviceSize)w_ubo_slot * OVH_UBO_STRIDE, sizeof(OvhGiUbo)};
    VkDescriptorImageInfo di_d32 = {O.samp_nearest, depth_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_lin = {O.samp_nearest, lin_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_sc_s = {O.samp_linear, scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_sc_rw = {VK_NULL_HANDLE, scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_g0 = {O.samp_nearest, g0_v ? g0_v : lin_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_g3 = {O.samp_nearest, g3_v ? g3_v : lin_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_w_out = {VK_NULL_HANDLE, O.water_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_w_raw = {O.samp_nearest, O.water_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_wm_out = {VK_NULL_HANDLE, O.water_meta_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_wm_in = {O.samp_nearest, O.water_meta_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_wh_prev = {O.samp_linear, O.water_hist_t[prev_wh].view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_wh_out = {VK_NULL_HANDLE, O.water_hist_t[cur_wh].view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_w_in = {O.samp_nearest, O.water_hist_t[cur_wh].view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_hiz_full = {O.samp_nearest, O.hiz.full_view, VK_IMAGE_LAYOUT_GENERAL};

    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};

    if (eff_water > 0 || cfg.debug_view == 15) {
        // Build 5-mip linear view-Z Min/Max pyramid from D32F depth (~0.07 ms on RTX 4070).
        // ALWAYS rebuilt here (6a restoration, 5d42fde): this hook's depth_v is
        // the DLAA-time snapshot from vk_dlaa.c, while the main hook built from
        // the job's lighting-pass depth -- when the two snapshots differ (scene
        // updates between hooks), reusing the main build caused the
        // snapshot-mismatch flicker. A perf dedup guard here (8b28ea5) was
        // reverted for exactly this reason; do not re-add it without proving
        // both hooks read the identical depth image this frame.
        dispatch_hiz_lds(cb, depth_v, w, h, &bi_ubo);
        VkImageMemoryBarrier2 ib_hw = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .image = O.hiz.img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, OVH_HIZ_MIPS, 0, 1},
        };
        VkDependencyInfo dep_hw = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib_hw};
        vkCmdPipelineBarrier2(cb, &dep_hw);

        uint64_t now_ns = plat_now_ns();
        if (!O.t0_ns) O.t0_ns = now_ns;
        float wave_t = (float)fmod((double)(now_ns - O.t0_ns) * 1e-9, 6283.18530718);
        float j_uv_x = jx / (float)w;
        float j_uv_y = jy / (float)h;

        // Update persistent far-world/sky HDR cubemap cache (throttled after initial warmup).
        int w_env_ok = O.pipe_env_upd && O.pipe_env_pre && ensure_env_cube(c, &O.env_cube);
        int w_depths = (wu->meta[1] != 0u && wu->cam_pos[1] < -120.0f) ? 1 : 0;
        int w_outdoor = w_depths ? 0 : 1;
        if (w_env_ok) {
            clear_env_cube_if_needed(cb, &O.env_cube, w_depths, (w_depths != O.env_cube.prev_depths) ? "depths" : "init");
            int run_update = (O.env_cube.warm_frames < 12) || ((O.frame_idx & 1u) == 0u);
            if (run_update) {
                uint32_t e_stride = 8u;
                uint32_t e_gw = (w + e_stride - 1u) / e_stride;
                uint32_t e_gh = (h + e_stride - 1u) / e_stride;
                VkDescriptorImageInfo di_env_m0 = {VK_NULL_HANDLE, O.env_cube.mip_arr_view[0], VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorImageInfo di_sc_env = {O.samp_nearest, scene_v, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w_eu[5] = {
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_d32},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_lin},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sc_env},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_env_m0},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
                };
                float pc_eu[16] = {(float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h,
                                   (float)e_gw, (float)e_gh, (float)OVH_ENV_RES, (float)((O.frame_idx >> 1u) & 63u),
                                   j_uv_x, j_uv_y, 0.12f, (float)w_outdoor,
                                   (float)e_stride, w_outdoor ? 120.0f : 75.0f, 6.0f, 0.0f};
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_env_upd);
                rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_env_upd, 0, 5, w_eu);
                vkCmdPushConstants(cb, O.lay_env_upd, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_eu, pc_eu);
                vkCmdDispatch(cb, (e_gw + 7u) / 8u, (e_gh + 7u) / 8u, 1u);

                VkImageMemoryBarrier2 ib_em0 = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .image = O.env_cube.img,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6},
                };
                VkDependencyInfo dep_em0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib_em0};
                vkCmdPipelineBarrier2(cb, &dep_em0);
            }

            int run_prefilter = (O.env_cube.warm_frames < 12) || ((O.frame_idx & 7u) == 0u);
            if (O.env_cube.warm_frames < 12) O.env_cube.warm_frames++;
            if (run_prefilter) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_env_pre);
                for (uint32_t m = 1; m < OVH_ENV_MIPS; m++) {
                    uint32_t dst_res = OVH_ENV_RES >> m;
                    if (dst_res < 1u) dst_res = 1u;
                    VkDescriptorImageInfo di_esrc = {O.samp_trilinear, O.env_cube.mip_cube_view[m - 1u], VK_IMAGE_LAYOUT_GENERAL};
                    VkDescriptorImageInfo di_edst = {VK_NULL_HANDLE, O.env_cube.mip_arr_view[m], VK_IMAGE_LAYOUT_GENERAL};
                    VkWriteDescriptorSet w_ep[2] = {
                        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_esrc},
                        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_edst},
                    };
                    float pc_ep[16] = {(float)dst_res, (float)dst_res, (float)m / (float)(OVH_ENV_MIPS - 1u), 0.0f,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                    rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_env_pre, 0, 2, w_ep);
                    vkCmdPushConstants(cb, O.lay_env_pre, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_ep, pc_ep);
                    vkCmdDispatch(cb, (dst_res + 7u) / 8u, (dst_res + 7u) / 8u, 6u);
                    VkImageMemoryBarrier2 ib_em = {
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .image = O.env_cube.img,
                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 6},
                    };
                    VkDependencyInfo dep_em = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib_em};
                    vkCmdPipelineBarrier2(cb, &dep_em);
                }
            }
        }

        if (w_env_ok) {
            VkDescriptorImageInfo di_env_w = {O.samp_trilinear, O.env_cube.cube_view, VK_IMAGE_LAYOUT_GENERAL};
            float pc_ws[16] = {(float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h,
                               (float)w, (float)h, (float)(O.frame_idx & 63u), 0.0f,
                               j_uv_x, j_uv_y, wave_t, 0.0f,
                               (float)O.hiz.w, (float)O.hiz.h, 1.0f, (float)w_outdoor};
            VkWriteDescriptorSet w_ws[11] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_d32},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_lin},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sc_s},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_w_out},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_hiz_full},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_wm_out},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_env_w},
            };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_water_ssr);
            rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_water_ssr, 0, 11, w_ws);
            vkCmdPushConstants(cb, O.lay_water_ssr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_ws, pc_ws);
            vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
        }

        vkCmdPipelineBarrier2(cb, &dep);

        // Optical virtual-point temporal resolve (Reinhard 3x3 variance clamp + exact P_virt reprojection)
        float pc_wr[16] = {(float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h,
                           j_uv_x, j_uv_y, 0.0f, 0.0f, 0, 0, 0, 0, 0, 0, 0, 0};
        VkWriteDescriptorSet w_wr[8] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_w_raw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_wm_in},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_wh_prev},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_wh_out},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_d32},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_lin},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_water_res);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_water_res, 0, 8, w_wr);
        vkCmdPushConstants(cb, O.lay_water_res, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_wr, pc_wr);
        vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

        vkCmdPipelineBarrier2(cb, &dep);

        float pc_wa[16] = {(float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h,
                           dlss_mask_v ? 1.0f : 0.0f, j_uv_x, j_uv_y, wave_t, 0, 0, 0, 0, 0, 0, 0, 0};
        VkDescriptorImageInfo di_dmask = {VK_NULL_HANDLE, dlss_mask_v ? dlss_mask_v : O.dummy_r8.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_wa[9] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_d32},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_lin},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_w_in},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_sc_rw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_dmask},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_wm_in},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_water_apply);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_water_apply, 0, 9, w_wa);
        vkCmdPushConstants(cb, O.lay_water_apply, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_wa, pc_wa);
        vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

        O.water_hist_idx ^= 1;
    }

    if (O.qpool2) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool2, 1);
    if (O.qring) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qring, OVH_QRING_BASE(O.frame_idx) + 3);
    // Optional Cinematic Bokeh DoF with sparse full-res thin-foliage edge repair & Link exemption (0.00 ms when Off)
    if (eff_dof > 0 && cfg.debug_view == 0 && O.pipe_dof) {
        if (ensure_target_fmt(c, &O.dof_tmp_t, w, h, color->format, "DoFTmp")) {
            init_layout_if_needed(cb, &O.dof_tmp_t);
            VkMemoryBarrier2 mb_cp = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            };
            VkDependencyInfo dep_cp = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_cp};
            vkCmdPipelineBarrier2(cb, &dep_cp);

            VkImageCopy ic = {
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, color->level, color->base_layer, 1},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .extent = {w, h, 1},
            };
            vkCmdCopyImage(cb, color->image, VK_IMAGE_LAYOUT_GENERAL, O.dof_tmp_t.img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);

            VkMemoryBarrier2 mb_dof = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            VkDependencyInfo dep_dof = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_dof};
            vkCmdPipelineBarrier2(cb, &dep_dof);

            VkImageView g1_v = O.frame_gbuf1_img ? vk_exec_target_view(O.frame_gbuf1_img, O.frame_gbuf1_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
            VkDescriptorImageInfo di_dof_in = {O.samp_linear, O.dof_tmp_t.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo di_g1_dof = {O.samp_nearest, g1_v ? g1_v : lin_v, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w_dof[5] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_dof_in},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_sc_rw},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_lin},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g1_dof},
            };
            float pc_dof[16] = {(float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h,
                                (float)eff_dof * 0.01f, wu->proj_info[2], g0_v ? 1.0f : 0.0f, g1_v ? 1.0f : 0.0f,
                                0, 0, 0, 0, 0, 0, 0, 0};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_dof);
            rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_dof, 0, 5, w_dof);
            vkCmdPushConstants(cb, O.lay_dof, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_dof, pc_dof);
            vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
        }
    }

    vk_texture_storage_written(color->img);
    VkMemoryBarrier2 mb_end = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    VkDependencyInfo dep_end = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_end};
    vkCmdPipelineBarrier2(cb, &dep_end);
    if (O.qpool2) {
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool2, 2);
        O.q2_w_primed = 1;
    }
    if (O.qring) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qring, OVH_QRING_BASE(O.frame_idx) + 4);
    ex->recorded += 10;
    vk_exec_draw_new_cb(ex);
    return (eff_water > 0 && dlss_mask_v != VK_NULL_HANDLE) ? 1 : 0;
}

void vk_overhaul_vfx_gi_exec(VkExec *ex, const VkExecTarget *color, const VkExecTarget *depth, VkImageView pre_vfx_v) {
    if (!vk_overhaul_want_vfx_gi() || !color || !color->img || !depth || !depth->img) {
        O.stats.vfx_ms = 0.0f;
        O.q2_v_primed = 0;
        return;
    }
    if (color->width != O.frame_w || color->height != O.frame_h) return;

    VkOverhaulCfg cfg;
    vk_overhaul_get_cfg(&cfg);
    VkImageView scene_v = vk_exec_target_view(color->img, color->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    VkImageView d32_v = vk_exec_target_view(depth->img, depth->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depth->level, depth->base_layer, 1, 0);
    if (!scene_v || !d32_v) return;
    VkImageView lin_v = O.frame_depth_img ? vk_exec_target_view(O.frame_depth_img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    VkImageView g0_v = O.frame_gbuf0_img ? vk_exec_target_view(O.frame_gbuf0_img, O.frame_gbuf0_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    VkImageView g1_v = O.frame_gbuf1_img ? vk_exec_target_view(O.frame_gbuf1_img, O.frame_gbuf1_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    VkImageView g3_v = O.frame_gbuf3_img ? vk_exec_target_view(O.frame_gbuf3_img, O.frame_gbuf3_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;

    uint32_t w = color->width, h = color->height;
    uint32_t vw = (w + 1) / 2, vh = (h + 1) / 2;
    VkCtx *c = vk_ctx();
    if (!ensure_target(c, &O.vfx_t, vw, vh, "VfxDelta")) return;

    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    init_layout_if_needed(cb, &O.vfx_t);
    if (O.qpool2 && O.q2_v_primed) {
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(c->device, O.qpool2, 3, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] > ts[0]) {
            O.stats.vfx_ms = (float)((double)(ts[1] - ts[0]) * (double)O.ts_period_ns * 1e-6);
        }
    }
    if (O.qpool2) {
        vkCmdResetQueryPool(cb, O.qpool2, 3, 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool2, 3);
    }
    if (O.qring) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qring, OVH_QRING_BASE(O.frame_idx) + 5);

    vkCmdFillBuffer(cb, O.vfx_flag_buf, 0, 16, 0);
    VkMemoryBarrier2 mb_clr = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep_clr = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_clr};
    vkCmdPipelineBarrier2(cb, &dep_clr);

    float pc_vfx[16] = {
        (float)vw, (float)vh, (float)w, (float)h,
        pre_vfx_v ? 1.0f : 0.0f, (cfg.gi_on && cfg.gi_strength > 0) ? 1.0f : 0.0f, 0.0f, 0.0f,
        0, 0, 0, 0, 0, 0, 0, 0,
    };
    VkDescriptorBufferInfo bi_gi = {O.gi_buf, 0, OVH_GI_BYTES};
    VkDescriptorBufferInfo bi_ubo = {O.ubo_buf, (VkDeviceSize)O.frame_ubo_slot * OVH_UBO_STRIDE, sizeof(OvhGiUbo)};
    VkDescriptorBufferInfo bi_flag = {O.vfx_flag_buf, 0, 16};
    VkDescriptorImageInfo di_sc = {O.samp_nearest, scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_pre = {O.samp_nearest, pre_vfx_v ? pre_vfx_v : scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_d32 = {O.samp_nearest, d32_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_g0 = {O.samp_nearest, g0_v ? g0_v : d32_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_vfx_w = {VK_NULL_HANDLE, O.vfx_t.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w_vfx[8] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sc},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_pre},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_d32},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_vfx_w},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_flag},
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_vfx_gi);
    rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_vfx_gi, 0, 8, w_vfx);
    vkCmdPushConstants(cb, O.lay_vfx_gi, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_vfx, pc_vfx);
    vkCmdDispatch(cb, (vw + 15) / 16, (vh + 15) / 16, 1);

    VkMemoryBarrier2 mb_mid = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        // F1 (audit): include the reader accesses too -- 1A/1B/1C sample the
        // scene and read gi_buf before this barrier; without them in src the
        // driver may overlap those reads with the GI-inject/composite writes
        // that follow (WAR hazard). Reads precede writes within each
        // workgroup, so this extends the wait negligibly.
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep_mid = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_mid};
    vkCmdPipelineBarrier2(cb, &dep_mid);

    if (lin_v && (color->img->usage & VK_IMAGE_USAGE_STORAGE_BIT) && O.pipe_vfx_apply) {
        int eff_water = cfg.water_on ? cfg.water_strength : 0;
        int eff_ssr   = cfg.ssr_on   ? cfg.ssr_strength   : 0;
        int eff_ssil  = cfg.ssil_on  ? cfg.ssil_strength  : 0;
        int eff_gi    = cfg.gi_on    ? cfg.gi_strength    : 0;
        float pc_va[16] = {
            (float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h,
            (float)eff_water * 0.01f, (float)eff_ssr * 0.01f,
            (float)(eff_ssil + eff_gi) * 0.005f, (float)(O.frame_idx & 63u),   // half composite's 0.01: VFX scatter is additive garnish, keep it subtle
            (float)cfg.vfx_occl * 0.01f, (O.vis_t.img && cfg.vis_mode != 0 && cfg.shadow_gate > 0) ? 1.0f : 0.0f,
            0, 0, 0, 0, 0, 0,
        };
        VkDescriptorImageInfo di_vfx_r = {O.samp_linear, O.vfx_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_lin = {O.samp_nearest, lin_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_g1 = {O.samp_nearest, g1_v ? g1_v : lin_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_g3 = {O.samp_nearest, g3_v ? g3_v : lin_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_sc_rw = {VK_NULL_HANDLE, scene_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_vis = {O.samp_linear, (O.vis_t.img && cfg.vis_mode != 0 && cfg.shadow_gate > 0) ? O.vis_t.view : lin_v, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_va[10] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_vfx_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_d32},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_lin},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g1},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_sc_rw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_flag},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_vis},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_vfx_apply);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_vfx_apply, 0, 10, w_va);
        vkCmdPushConstants(cb, O.lay_vfx_apply, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_va, pc_va);
        vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

        vk_texture_storage_written(color->img);
        VkMemoryBarrier2 mb_end = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        };
        VkDependencyInfo dep_end = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_end};
        vkCmdPipelineBarrier2(cb, &dep_end);
        ex->recorded += 10;
    } else {
        ex->recorded += 5;
    }
    if (O.qpool2) {
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool2, 4);
        O.q2_v_primed = 1;
    }
    if (O.qring) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qring, OVH_QRING_BASE(O.frame_idx) + 6);
    vk_exec_draw_new_cb(ex);
}

// Local exposure (4a): in-place bilateral local EV on the light target,
// planned by vk_dlaa at the bloom (after DLSS evaluate and after the VFX GI
// job, so the VFX delta still reads unexposed scene vs the DLSS picture).
// Default off; every guard failing is a silent no-op (feature degrades to
// nothing rather than touching the picture).
void vk_overhaul_local_exposure_exec(VkExec *ex, const VkExecTarget *color) {
    if (!vk_overhaul_want_local_exposure() || !color || !color->img) {
        O.stats.lexp_ms = 0.0f;
        O.q2_l_primed = 0;
        return;
    }
    if (color->width != O.frame_w || color->height != O.frame_h) return;
    if (!(color->img->usage & VK_IMAGE_USAGE_STORAGE_BIT)) return;   // scene target must be storage-writable (always 1 via want_hook)

    VkOverhaulCfg cfg;
    vk_overhaul_get_cfg(&cfg);
    VkImageView scene_v = vk_exec_target_view(color->img, color->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    if (!scene_v) return;

    VkCtx *c = vk_ctx();
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    if (O.qpool2 && O.q2_l_primed) {
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(c->device, O.qpool2, 5, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] > ts[0]) {
            O.stats.lexp_ms = (float)((double)(ts[1] - ts[0]) * (double)O.ts_period_ns * 1e-6);
        }
    }
    if (O.qpool2) {
        vkCmdResetQueryPool(cb, O.qpool2, 5, 2);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool2, 5);
    }

    uint32_t w = color->width, h = color->height;
    float pc_lexp[16] = {
        (float)w, (float)h, (float)cfg.lexp_strength * 0.01f, -2.4739f,   // log2(0.18): fixed mid-grey reference
        1.0f, 0.5f, 1.0f, 0.0f,                                            // max_ev +-1, gain 0.5, sigma 1.0 (log2)
        0, 0, 0, 0, 0, 0, 0, 0,
    };
    VkDescriptorImageInfo di_sc = {O.samp_nearest, scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_sc_rw = {VK_NULL_HANDLE, scene_v, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w_lexp[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sc},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_sc_rw},
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_lexp);
    rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_lexp, 0, 2, w_lexp);
    vkCmdPushConstants(cb, O.lay_lexp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_lexp, pc_lexp);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

    vk_texture_storage_written(color->img);
    VkMemoryBarrier2 mb_end = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    VkDependencyInfo dep_end = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_end};
    vkCmdPipelineBarrier2(cb, &dep_end);
    ex->recorded += 8;
    if (O.qpool2) {
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, O.qpool2, 6);
        O.q2_l_primed = 1;
    }
    vk_exec_draw_new_cb(ex);
}

void vk_overhaul_bloom_scale_exec(VkExec *ex, const VkExecTarget *bloom) {
    if (!vk_overhaul_want_bloom_scale() || !bloom || !bloom->img) return;
    if (bloom->format != VK_FORMAT_B10G11R11_UFLOAT_PACK32) return;
    if (!(bloom->img->usage & VK_IMAGE_USAGE_STORAGE_BIT)) return;

    VkOverhaulCfg cfg;
    vk_overhaul_get_cfg(&cfg);
    VkImageView bv = vk_exec_target_view(bloom->img, bloom->format, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, bloom->level, bloom->base_layer, 1, 0);
    if (!bv) return;

    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    uint32_t w = bloom->width, h = bloom->height;
    float pc[4] = {(float)w, (float)h, (float)cfg.bloom_strength * 0.01f, 0.0f};
    VkDescriptorImageInfo di = {VK_NULL_HANDLE, bv, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo = &di,
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_bloom);
    rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_bloom, 0, 1, &wr);
    vkCmdPushConstants(cb, O.lay_bloom, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

    vk_texture_storage_written(bloom->img);
    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep);
    ex->recorded += 6;
    vk_exec_draw_new_cb(ex);
}

void vk_overhaul_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !O.tried) return;
    destroy_target(c->device, &O.ao_t);
    destroy_target(c->device, &O.ao_hist_t[0]);
    destroy_target(c->device, &O.ao_hist_t[1]);
    destroy_target(c->device, &O.vol_t);
    destroy_target(c->device, &O.rfog_state_t[0]);
    destroy_target(c->device, &O.rfog_state_t[1]);
    destroy_target(c->device, &O.rfog_mid_t);
    destroy_target(c->device, &O.rfog_div_t);
    destroy_target(c->device, &O.rfog_press_t[0]);
    destroy_target(c->device, &O.rfog_press_t[1]);
    destroy_target(c->device, &O.rfog_encl_t);
    destroy_target(c->device, &O.ssr_raw_t);
    destroy_target(c->device, &O.ssr_hist_t[0]);
    destroy_target(c->device, &O.ssr_hist_t[1]);
    destroy_hiz(c->device, &O.hiz);
    destroy_color_pyr(c->device, &O.color_pyr);
    destroy_env_cube(c->device, &O.env_cube);
    destroy_target(c->device, &O.water_t);
    destroy_target(c->device, &O.water_meta_t);
    destroy_target(c->device, &O.water_hist_t[0]);
    destroy_target(c->device, &O.water_hist_t[1]);
    destroy_target(c->device, &O.dof_tmp_t);
    destroy_target(c->device, &O.vis_t);
    destroy_target(c->device, &O.gbuf3_snap_t);
    destroy_target(c->device, &O.gbuf0_snap_t);
    destroy_target(c->device, &O.lin_snap_t);
    destroy_target(c->device, &O.vfx_t);
    destroy_target(c->device, &O.dummy_r8);
    if (O.vfx_flag_buf) { vkDestroyBuffer(c->device, O.vfx_flag_buf, NULL); O.vfx_flag_buf = VK_NULL_HANDLE; }
    if (O.vfx_flag_mem) { vkFreeMemory(c->device, O.vfx_flag_mem, NULL); O.vfx_flag_mem = VK_NULL_HANDLE; }
    if (O.ubo_map && O.ubo_mem) { vkUnmapMemory(c->device, O.ubo_mem); O.ubo_map = NULL; }
    if (O.ubo_buf) { vkDestroyBuffer(c->device, O.ubo_buf, NULL); O.ubo_buf = VK_NULL_HANDLE; }
    if (O.ubo_mem) { vkFreeMemory(c->device, O.ubo_mem, NULL); O.ubo_mem = VK_NULL_HANDLE; }
    if (O.gi_buf) { vkDestroyBuffer(c->device, O.gi_buf, NULL); O.gi_buf = VK_NULL_HANDLE; }
    if (O.motes_buf) { vkDestroyBuffer(c->device, O.motes_buf, NULL); O.motes_buf = VK_NULL_HANDLE; }
    if (O.motes_mem) { vkFreeMemory(c->device, O.motes_mem, NULL); O.motes_mem = VK_NULL_HANDLE; }
    if (O.motes_screen_buf) { vkDestroyBuffer(c->device, O.motes_screen_buf, NULL); O.motes_screen_buf = VK_NULL_HANDLE; }
    if (O.motes_screen_mem) { vkFreeMemory(c->device, O.motes_screen_mem, NULL); O.motes_screen_mem = VK_NULL_HANDLE; }
    if (O.motes_tile_cnt_buf) { vkDestroyBuffer(c->device, O.motes_tile_cnt_buf, NULL); O.motes_tile_cnt_buf = VK_NULL_HANDLE; }
    if (O.motes_tile_cnt_mem) { vkFreeMemory(c->device, O.motes_tile_cnt_mem, NULL); O.motes_tile_cnt_mem = VK_NULL_HANDLE; }
    if (O.motes_tile_idx_buf) { vkDestroyBuffer(c->device, O.motes_tile_idx_buf, NULL); O.motes_tile_idx_buf = VK_NULL_HANDLE; }
    if (O.motes_tile_idx_mem) { vkFreeMemory(c->device, O.motes_tile_idx_mem, NULL); O.motes_tile_idx_mem = VK_NULL_HANDLE; }
    O.motes_buf_ok = O.motes_inited = 0;
    if (O.gi_mem) { vkFreeMemory(c->device, O.gi_mem, NULL); O.gi_mem = VK_NULL_HANDLE; }
    if (O.qpool) vkDestroyQueryPool(c->device, O.qpool, NULL);
    if (O.qpool2) vkDestroyQueryPool(c->device, O.qpool2, NULL);
    if (O.qring) vkDestroyQueryPool(c->device, O.qring, NULL);
    if (O.pipe_ao) vkDestroyPipeline(c->device, O.pipe_ao, NULL);
    if (O.pipe_vol) vkDestroyPipeline(c->device, O.pipe_vol, NULL);
    if (O.pipe_comp) vkDestroyPipeline(c->device, O.pipe_comp, NULL);
    if (O.pipe_gi) vkDestroyPipeline(c->device, O.pipe_gi, NULL);
    if (O.pipe_ssr) vkDestroyPipeline(c->device, O.pipe_ssr, NULL);
    if (O.pipe_ssr_res) vkDestroyPipeline(c->device, O.pipe_ssr_res, NULL);
    if (O.pipe_hiz) vkDestroyPipeline(c->device, O.pipe_hiz, NULL);
    if (O.pipe_water_ssr) vkDestroyPipeline(c->device, O.pipe_water_ssr, NULL);
    if (O.pipe_water_res) vkDestroyPipeline(c->device, O.pipe_water_res, NULL);
    if (O.pipe_water_apply) vkDestroyPipeline(c->device, O.pipe_water_apply, NULL);
    if (O.pipe_dof) vkDestroyPipeline(c->device, O.pipe_dof, NULL);
    if (O.pipe_vfx_gi) vkDestroyPipeline(c->device, O.pipe_vfx_gi, NULL);
    if (O.pipe_vfx_apply) vkDestroyPipeline(c->device, O.pipe_vfx_apply, NULL);
    if (O.pipe_lexp) vkDestroyPipeline(c->device, O.pipe_lexp, NULL);
    if (O.pipe_vis) vkDestroyPipeline(c->device, O.pipe_vis, NULL);
    if (O.pipe_cpyr) vkDestroyPipeline(c->device, O.pipe_cpyr, NULL);
    if (O.pipe_env_upd) vkDestroyPipeline(c->device, O.pipe_env_upd, NULL);
    if (O.pipe_env_pre) vkDestroyPipeline(c->device, O.pipe_env_pre, NULL);
    if (O.pipe_bloom) vkDestroyPipeline(c->device, O.pipe_bloom, NULL);
    if (O.pipe_rfog_adv) vkDestroyPipeline(c->device, O.pipe_rfog_adv, NULL);
    if (O.pipe_rfog_div) vkDestroyPipeline(c->device, O.pipe_rfog_div, NULL);
    if (O.pipe_rfog_jac) vkDestroyPipeline(c->device, O.pipe_rfog_jac, NULL);
    if (O.pipe_rfog_proj) vkDestroyPipeline(c->device, O.pipe_rfog_proj, NULL);
    if (O.pipe_motes_upd) vkDestroyPipeline(c->device, O.pipe_motes_upd, NULL);
    if (O.pipe_motes_draw) vkDestroyPipeline(c->device, O.pipe_motes_draw, NULL);
    if (O.lay_ao) vkDestroyPipelineLayout(c->device, O.lay_ao, NULL);
    if (O.lay_vol) vkDestroyPipelineLayout(c->device, O.lay_vol, NULL);
    if (O.lay_comp) vkDestroyPipelineLayout(c->device, O.lay_comp, NULL);
    if (O.lay_gi) vkDestroyPipelineLayout(c->device, O.lay_gi, NULL);
    if (O.lay_ssr) vkDestroyPipelineLayout(c->device, O.lay_ssr, NULL);
    if (O.lay_ssr_res) vkDestroyPipelineLayout(c->device, O.lay_ssr_res, NULL);
    if (O.lay_hiz) vkDestroyPipelineLayout(c->device, O.lay_hiz, NULL);
    if (O.lay_water_ssr) vkDestroyPipelineLayout(c->device, O.lay_water_ssr, NULL);
    if (O.lay_water_res) vkDestroyPipelineLayout(c->device, O.lay_water_res, NULL);
    if (O.lay_water_apply) vkDestroyPipelineLayout(c->device, O.lay_water_apply, NULL);
    if (O.lay_dof) vkDestroyPipelineLayout(c->device, O.lay_dof, NULL);
    if (O.lay_vfx_gi) vkDestroyPipelineLayout(c->device, O.lay_vfx_gi, NULL);
    if (O.lay_vfx_apply) vkDestroyPipelineLayout(c->device, O.lay_vfx_apply, NULL);
    if (O.lay_lexp) vkDestroyPipelineLayout(c->device, O.lay_lexp, NULL);
    if (O.lay_vis) vkDestroyPipelineLayout(c->device, O.lay_vis, NULL);
    if (O.lay_cpyr) vkDestroyPipelineLayout(c->device, O.lay_cpyr, NULL);
    if (O.lay_env_upd) vkDestroyPipelineLayout(c->device, O.lay_env_upd, NULL);
    if (O.lay_env_pre) vkDestroyPipelineLayout(c->device, O.lay_env_pre, NULL);
    if (O.lay_bloom) vkDestroyPipelineLayout(c->device, O.lay_bloom, NULL);
    if (O.lay_rfog_adv) vkDestroyPipelineLayout(c->device, O.lay_rfog_adv, NULL);
    if (O.lay_rfog_div) vkDestroyPipelineLayout(c->device, O.lay_rfog_div, NULL);
    if (O.lay_rfog_jac) vkDestroyPipelineLayout(c->device, O.lay_rfog_jac, NULL);
    if (O.lay_rfog_proj) vkDestroyPipelineLayout(c->device, O.lay_rfog_proj, NULL);
    if (O.lay_motes_upd) vkDestroyPipelineLayout(c->device, O.lay_motes_upd, NULL);
    if (O.lay_motes_draw) vkDestroyPipelineLayout(c->device, O.lay_motes_draw, NULL);
    if (O.dsl_ao) vkDestroyDescriptorSetLayout(c->device, O.dsl_ao, NULL);
    if (O.dsl_vol) vkDestroyDescriptorSetLayout(c->device, O.dsl_vol, NULL);
    if (O.dsl_comp) vkDestroyDescriptorSetLayout(c->device, O.dsl_comp, NULL);
    if (O.dsl_gi) vkDestroyDescriptorSetLayout(c->device, O.dsl_gi, NULL);
    if (O.dsl_ssr) vkDestroyDescriptorSetLayout(c->device, O.dsl_ssr, NULL);
    if (O.dsl_ssr_res) vkDestroyDescriptorSetLayout(c->device, O.dsl_ssr_res, NULL);
    if (O.dsl_hiz) vkDestroyDescriptorSetLayout(c->device, O.dsl_hiz, NULL);
    if (O.dsl_water_ssr) vkDestroyDescriptorSetLayout(c->device, O.dsl_water_ssr, NULL);
    if (O.dsl_water_res) vkDestroyDescriptorSetLayout(c->device, O.dsl_water_res, NULL);
    if (O.dsl_water_apply) vkDestroyDescriptorSetLayout(c->device, O.dsl_water_apply, NULL);
    if (O.dsl_dof) vkDestroyDescriptorSetLayout(c->device, O.dsl_dof, NULL);
    if (O.dsl_vfx_gi) vkDestroyDescriptorSetLayout(c->device, O.dsl_vfx_gi, NULL);
    if (O.dsl_vfx_apply) vkDestroyDescriptorSetLayout(c->device, O.dsl_vfx_apply, NULL);
    if (O.dsl_lexp) vkDestroyDescriptorSetLayout(c->device, O.dsl_lexp, NULL);
    if (O.dsl_vis) vkDestroyDescriptorSetLayout(c->device, O.dsl_vis, NULL);
    if (O.dsl_cpyr) vkDestroyDescriptorSetLayout(c->device, O.dsl_cpyr, NULL);
    if (O.dsl_env_upd) vkDestroyDescriptorSetLayout(c->device, O.dsl_env_upd, NULL);
    if (O.dsl_env_pre) vkDestroyDescriptorSetLayout(c->device, O.dsl_env_pre, NULL);
    if (O.dsl_bloom) vkDestroyDescriptorSetLayout(c->device, O.dsl_bloom, NULL);
    if (O.dsl_rfog_adv) vkDestroyDescriptorSetLayout(c->device, O.dsl_rfog_adv, NULL);
    if (O.dsl_rfog_div) vkDestroyDescriptorSetLayout(c->device, O.dsl_rfog_div, NULL);
    if (O.dsl_rfog_jac) vkDestroyDescriptorSetLayout(c->device, O.dsl_rfog_jac, NULL);
    if (O.dsl_rfog_proj) vkDestroyDescriptorSetLayout(c->device, O.dsl_rfog_proj, NULL);
    if (O.dsl_motes_upd) vkDestroyDescriptorSetLayout(c->device, O.dsl_motes_upd, NULL);
    if (O.dsl_motes_draw) vkDestroyDescriptorSetLayout(c->device, O.dsl_motes_draw, NULL);
    if (O.samp_nearest) vkDestroySampler(c->device, O.samp_nearest, NULL);
    if (O.samp_linear) vkDestroySampler(c->device, O.samp_linear, NULL);
    if (O.samp_trilinear) vkDestroySampler(c->device, O.samp_trilinear, NULL);
    O.tried = O.ok = O.q_primed = O.gi_initialized = O.prev_cam_valid = O.prev_vp_valid = O.prev_water_vp_valid = O.frame_ready = 0;
    O.ubo_slot = O.frame_ubo_slot = 0;   // ring phase restarts with the recreated UBO
    O.qpool = VK_NULL_HANDLE;
    O.qpool2 = VK_NULL_HANDLE;
    O.qring = VK_NULL_HANDLE;
    O.q2_w_primed = O.q2_v_primed = O.q2_l_primed = 0;
    O.rfog_init = O.rfog_has_prev_pos = O.rfog_miss_frames = O.rfog_env_init = O.rfog_hist_idx = 0;
    O.rfog_last_ns = 0;
    O.pipe_ao = O.pipe_vol = O.pipe_comp = O.pipe_gi = O.pipe_ssr = O.pipe_ssr_res = O.pipe_hiz = O.pipe_water_ssr = O.pipe_water_res = O.pipe_water_apply = O.pipe_dof = O.pipe_vfx_gi = O.pipe_vfx_apply = O.pipe_lexp = O.pipe_vis = O.pipe_cpyr = O.pipe_env_upd = O.pipe_env_pre = O.pipe_bloom = O.pipe_rfog_adv = O.pipe_rfog_div = O.pipe_rfog_jac = O.pipe_rfog_proj = O.pipe_motes_upd = O.pipe_motes_draw = VK_NULL_HANDLE;
    O.lay_ao = O.lay_vol = O.lay_comp = O.lay_gi = O.lay_ssr = O.lay_ssr_res = O.lay_hiz = O.lay_water_ssr = O.lay_water_res = O.lay_water_apply = O.lay_dof = O.lay_vfx_gi = O.lay_vfx_apply = O.lay_lexp = O.lay_vis = O.lay_cpyr = O.lay_env_upd = O.lay_env_pre = O.lay_bloom = O.lay_rfog_adv = O.lay_rfog_div = O.lay_rfog_jac = O.lay_rfog_proj = O.lay_motes_upd = O.lay_motes_draw = VK_NULL_HANDLE;
    O.dsl_ao = O.dsl_vol = O.dsl_comp = O.dsl_gi = O.dsl_ssr = O.dsl_ssr_res = O.dsl_hiz = O.dsl_water_ssr = O.dsl_water_res = O.dsl_water_apply = O.dsl_dof = O.dsl_vfx_gi = O.dsl_vfx_apply = O.dsl_lexp = O.dsl_vis = O.dsl_cpyr = O.dsl_env_upd = O.dsl_env_pre = O.dsl_bloom = O.dsl_rfog_adv = O.dsl_rfog_div = O.dsl_rfog_jac = O.dsl_rfog_proj = O.dsl_motes_upd = O.dsl_motes_draw = VK_NULL_HANDLE;
    O.samp_nearest = O.samp_linear = O.samp_trilinear = VK_NULL_HANDLE;
}
