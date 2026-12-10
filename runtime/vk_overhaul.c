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
#include "overhaul_composite_spv.h"
#include "overhaul_dof_spv.h"
#include "overhaul_gi_cache_spv.h"
#include "overhaul_hiz_spv.h"
#include "overhaul_sssr_resolve_spv.h"
#include "overhaul_sssr_spv.h"
#include "overhaul_vfx_apply_spv.h"
#include "overhaul_vfx_gi_spv.h"
#include "overhaul_volumetric_spv.h"
#include "overhaul_water_apply_spv.h"
#include "overhaul_water_resolve_spv.h"
#include "overhaul_water_ssr_spv.h"
#include "overhaul_xegtao_spv.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"

#define OVH_GI_CELLS      524288u
#define OVH_GI_BYTES      ((VkDeviceSize)(OVH_GI_CELLS * 16u))
#define OVH_UBO_SLOTS     32u
#define OVH_UBO_STRIDE    256u
#define OVH_GI_CELL_SIZE  0.35f
#define OVH_PROBE_BYTES   ((VkDeviceSize)4096u)
#define OVH_HIZ_MIPS      5u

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
    uint32_t frame_idx;
    int snap_ok;
    uint64_t cam_addr;
    uint64_t depth_img, color_img, lin_img;
    float cam_pos[3], cam_up[3];
    float px, py, zfar, jx, jy;
    float pz2, pz3, pw2, pw3;
} OvhWTraceCpu;

static struct {
    int cfg_loaded;
    volatile VkOverhaulCfg cfg;
    volatile VkOverhaulStats stats;

    int tried, ok, gbuf_logged;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl_ao, dsl_vol, dsl_comp, dsl_gi, dsl_ssr, dsl_ssr_res, dsl_hiz, dsl_water_ssr, dsl_water_res, dsl_water_apply, dsl_dof, dsl_vfx_gi, dsl_vfx_apply;
    VkPipelineLayout lay_ao, lay_vol, lay_comp, lay_gi, lay_ssr, lay_ssr_res, lay_hiz, lay_water_ssr, lay_water_res, lay_water_apply, lay_dof, lay_vfx_gi, lay_vfx_apply;
    VkPipeline pipe_ao, pipe_vol, pipe_comp, pipe_gi, pipe_ssr, pipe_ssr_res, pipe_hiz, pipe_water_ssr, pipe_water_res, pipe_water_apply, pipe_dof, pipe_vfx_gi, pipe_vfx_apply;
    VkSampler samp_nearest, samp_linear;

    OvhTarget ao_t;             // Half-res (Balanced) or Full-res (Ultra/Max) RGBA16F
    OvhTarget ao_hist_t[2];     // Full-res (W x H) RGBA16F ping-pong temporal XeGTAO+SSIL history
    OvhTarget vol_t;            // Quarter-res (W/4 x H/4) RGBA16F
    OvhTarget ssr_raw_t;        // Half-res (W/2 x H/2) RGBA16F raw SSSR
    OvhTarget ssr_hist_t[2];    // Half-res (W/2 x H/2) RGBA16F ping-pong temporal SSSR history
    OvhHiZ    hiz;              // 5-mip linear view-Z Min/Max pyramid (RG32F) for deterministic Water SSR
    OvhTarget water_t;          // Full-res (W x H) RGBA16F raw Pre-DLAA Water SSR
    OvhTarget water_meta_t;     // Full-res (W x H) R16F signed hit distance for virtual-point reprojection
    OvhTarget water_hist_t[2];  // Full-res (W x H) RGBA16F ping-pong virtual-point temporal Water SSR history
    OvhTarget dof_tmp_t;        // Full-res (W x H) lazy scene copy for toggleable Bokeh DoF
    OvhTarget vfx_t;            // Half-res (W/2 x H/2) RGBA16F Post-Particle isolated VFX delta
    OvhTarget dummy_r8;         // 1x1 R8_UNORM fallback when DLAA reactive mask is absent
    int ao_hist_idx;
    int ssr_hist_idx;
    int water_hist_idx;
    int water_diag_logged;
    int wtrace_prev_dbg, wtrace_state, wtrace_cnt, wtrace_wait;
    OvhWTraceCpu wtrace_cpu[32];
    uint64_t frame_c4_addr;
    int prev_vp_valid;
    float prev_cam_vp[16];
    int prev_water_vp_valid;
    float prev_water_vp[16];
    uint64_t t0_ns;
    float env_tint[4];          // CPU-smoothed biome/time-of-day atmospheric tint + fog scale
    int env_tint_init;

    // Saved per-frame G-buffer handles for Pre-DLAA Water SSR & Post-VFX GI hooks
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

    VkBuffer probe_buf;
    VkDeviceMemory probe_mem;
    float *probe_map;
    uint32_t probe_captured;
    uint32_t probe_ready_frame;
    int probe_logged;
    int probe_rearmed;

    VkQueryPool qpool;
    float ts_period_ns;
    int q_primed;
    VkQueryPool qpool2;   // 0 water start, 1 dof start, 2 water end, 3 vfx start, 4 vfx end
    int q2_w_primed, q2_v_primed;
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
        .dof_on = 0,
    },
};

static int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

// Map 5 UI presets (0=Performance, 1=Balanced, 2=Ultra, 3=Max, 4=Cinematic) to 3 shader quality tiers (0..2).
static int preset_shader_tier(int preset) {
    return (preset <= 1) ? 0 : (preset == 2) ? 1 : 2;
}

static void load_cfg_once(void) {
    if (O.cfg_loaded) return;
    O.cfg_loaded = 1;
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
    if ((s = cfg_get("TOTK_OVERHAUL_DOF")) != NULL) O.cfg.dof_strength = clampi(atoi(s), 0, 100);
    if ((s = cfg_get("TOTK_OVERHAUL_LOD_BIAS")) != NULL) O.cfg.lod_bias_100 = clampi(atoi(s), -100, 0);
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
    snprintf(buf, sizeof buf, "%d", c->dof_strength); cfg_set("TOTK_OVERHAUL_DOF", buf);
    snprintf(buf, sizeof buf, "%d", c->lod_bias_100); cfg_set("TOTK_OVERHAUL_LOD_BIAS", buf);
    snprintf(buf, sizeof buf, "%u", flags); cfg_set("TOTK_OVERHAUL_FLAGS", buf);
}

int vk_overhaul_want_hook(void) {
    load_cfg_once();
    return 1;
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
    c.lod_bias_100 = clampi(c.lod_bias_100, -100, 0);
    c.debug_view = clampi(c.debug_view, 0, 15);
    c.ao_on = c.ao_on ? 1 : 0;
    c.ssil_on = c.ssil_on ? 1 : 0;
    c.gi_on = c.gi_on ? 1 : 0;
    c.ssr_on = c.ssr_on ? 1 : 0;
    c.water_on = c.water_on ? 1 : 0;
    c.vfx_on = c.vfx_on ? 1 : 0;
    c.wet_on = c.wet_on ? 1 : 0;
    c.skin_on = c.skin_on ? 1 : 0;
    c.fog_on = c.fog_on ? 1 : 0;
    c.dof_on = c.dof_on ? 1 : 0;
    O.cfg = c;
    if (save_ini) save_cfg_ini(&c);
}

int vk_overhaul_toggle(void) {
    load_cfg_once();
    int next = O.cfg.enabled ? 0 : 1;
    O.cfg.enabled = next;
    char buf[8];
    snprintf(buf, sizeof buf, "%d", next);
    cfg_set("TOTK_OVERHAUL", buf);
    rt_log("vk_overhaul: live toggle -> %s", next ? "ON" : "OFF");
    return next;
}

void vk_overhaul_apply_preset(int preset, int save_ini) {
    VkOverhaulCfg c;
    vk_overhaul_get_cfg(&c);
    c.preset = clampi(preset, 0, 4);
    if (c.preset == 0) { // Performance (~0.8 ms: Half-Res AO/SSIL, SSSR/Wet/Skin/DoF OFF)
        c.ao_on = 1; c.ao_strength = 60; c.ao_radius_cm = 90;
        c.ssil_on = 1; c.ssil_strength = 70;
        c.gi_on = 1; c.gi_strength = 65;
        c.ssr_on = 0; c.ssr_strength = 65;
        c.water_on = 1; c.water_strength = 75;
        c.vfx_on = 1;
        c.wet_on = 0; c.wet_strength = 30;
        c.skin_on = 0; c.skin_strength = 35;
        c.fog_on = 1; c.fog_strength = 35;
        c.dof_on = 0; c.dof_strength = 45;
        c.lod_bias_100 = -35;
    } else if (c.preset == 1) { // Balanced (~1.4 ms: Half-Res AO + Full Suite, DoF OFF)
        c.ao_on = 1; c.ao_strength = 70; c.ao_radius_cm = 100;
        c.ssil_on = 1; c.ssil_strength = 80;
        c.gi_on = 1; c.gi_strength = 75;
        c.ssr_on = 1; c.ssr_strength = 65;
        c.water_on = 1; c.water_strength = 80;
        c.vfx_on = 1;
        c.wet_on = 1; c.wet_strength = 30;
        c.skin_on = 1; c.skin_strength = 35;
        c.fog_on = 1; c.fog_strength = 40;
        c.dof_on = 0; c.dof_strength = 45;
        c.lod_bias_100 = -50;
    } else if (c.preset == 2) { // Ultra (~1.9 ms, Default: Full-Res 2-Slice AO + Full Suite)
        c.ao_on = 1; c.ao_strength = 75; c.ao_radius_cm = 110;
        c.ssil_on = 1; c.ssil_strength = 85;
        c.gi_on = 1; c.gi_strength = 85;
        c.ssr_on = 1; c.ssr_strength = 80;
        c.water_on = 1; c.water_strength = 85;
        c.vfx_on = 1;
        c.wet_on = 1; c.wet_strength = 35;
        c.skin_on = 1; c.skin_strength = 40;
        c.fog_on = 1; c.fog_strength = 45;
        c.dof_on = 0; c.dof_strength = 45;
        c.lod_bias_100 = -50;
    } else if (c.preset == 3) { // Max (~2.4 ms: Full-Res 3-Slice AO + 20-Step SSSR, Crisp)
        c.ao_on = 1; c.ao_strength = 85; c.ao_radius_cm = 130;
        c.ssil_on = 1; c.ssil_strength = 100;
        c.gi_on = 1; c.gi_strength = 100;
        c.ssr_on = 1; c.ssr_strength = 95;
        c.water_on = 1; c.water_strength = 95;
        c.vfx_on = 1;
        c.wet_on = 1; c.wet_strength = 45;
        c.skin_on = 1; c.skin_strength = 50;
        c.fog_on = 1; c.fog_strength = 55;
        c.dof_on = 0; c.dof_strength = 45;
        c.lod_bias_100 = -70;
    } else { // Cinematic (Max tier + rich atmosphere + Bokeh DoF ON)
        c.ao_on = 1; c.ao_strength = 82; c.ao_radius_cm = 125;
        c.ssil_on = 1; c.ssil_strength = 95;
        c.gi_on = 1; c.gi_strength = 95;
        c.ssr_on = 1; c.ssr_strength = 90;
        c.water_on = 1; c.water_strength = 95;
        c.vfx_on = 1;
        c.wet_on = 1; c.wet_strength = 50;
        c.skin_on = 1; c.skin_strength = 50;
        c.fog_on = 1; c.fog_strength = 60;
        c.dof_on = 1; c.dof_strength = 45;
        c.lod_bias_100 = -75;
    }
    vk_overhaul_set_cfg(&c, save_ini);
}

void vk_overhaul_reset_defaults(int save_ini) {
    VkOverhaulCfg c = {
        .enabled = 1, .preset = 2, .ao_strength = 75, .ao_radius_cm = 110,
        .ssil_strength = 85, .gi_strength = 85, .ssr_strength = 80, .water_strength = 85,
        .wet_strength = 35, .skin_strength = 40, .fog_strength = 45, .dof_strength = 45,
        .lod_bias_100 = -50, .debug_view = 0,
        .ao_on = 1, .ssil_on = 1, .gi_on = 1, .ssr_on = 1, .water_on = 1,
        .vfx_on = 1, .wet_on = 1, .skin_on = 1, .fog_on = 1, .dof_on = 0,
    };
    vk_overhaul_set_cfg(&c, save_ini);
}

void vk_overhaul_clear_gi_cache(void) {
    O.gi_clear_req = 1;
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
    out->frame_count = O.stats.frame_count;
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
    if (t->img && t->w == w && t->h == h) return 1;
    if (t->img) {
        vkDeviceWaitIdle(c->device);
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
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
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
        vkDeviceWaitIdle(c->device);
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
    if (vkCreateSampler(c->device, &sn, NULL, &O.samp_nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &O.samp_linear) != VK_SUCCESS) return 0;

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
        vkMapMemory(c->device, O.ubo_mem, 0, VK_WHOLE_SIZE, 0, (void **)&O.ubo_map) != VK_SUCCESS ||
        !create_buffer_mem(c, OVH_PROBE_BYTES,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           &O.probe_buf, &O.probe_mem) ||
        vkMapMemory(c->device, O.probe_mem, 0, VK_WHOLE_SIZE, 0, (void **)&O.probe_map) != VK_SUCCESS) {
        rt_log("vk_overhaul: failed to allocate GI SSBO, camera ring UBO, or probe buffer");
        return 0;
    }
    memset(O.probe_map, 0, (size_t)OVH_PROBE_BYTES);

    VkDescriptorSetLayoutBinding b_ao[6] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_vol[5] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_comp[14] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 9, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 10, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 11, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 12, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 13, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_gi[6] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_ssr[7] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_ssr_res[6] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_hiz[3] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_water_ssr[11] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 9, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 10, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_water_res[8] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_water_apply[9] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_dof[5] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_vfx_gi[8] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    VkDescriptorSetLayoutBinding b_vfx_apply[9] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
    };
    if (!create_compute_pipe(c->device, overhaul_xegtao_spv, sizeof overhaul_xegtao_spv, b_ao, 6, &O.dsl_ao, &O.lay_ao, &O.pipe_ao) ||
        !create_compute_pipe(c->device, overhaul_volumetric_spv, sizeof overhaul_volumetric_spv, b_vol, 5, &O.dsl_vol, &O.lay_vol, &O.pipe_vol) ||
        !create_compute_pipe(c->device, overhaul_composite_spv, sizeof overhaul_composite_spv, b_comp, 14, &O.dsl_comp, &O.lay_comp, &O.pipe_comp) ||
        !create_compute_pipe(c->device, overhaul_gi_cache_spv, sizeof overhaul_gi_cache_spv, b_gi, 6, &O.dsl_gi, &O.lay_gi, &O.pipe_gi) ||
        !create_compute_pipe(c->device, overhaul_sssr_spv, sizeof overhaul_sssr_spv, b_ssr, 7, &O.dsl_ssr, &O.lay_ssr, &O.pipe_ssr) ||
        !create_compute_pipe(c->device, overhaul_sssr_resolve_spv, sizeof overhaul_sssr_resolve_spv, b_ssr_res, 6, &O.dsl_ssr_res, &O.lay_ssr_res, &O.pipe_ssr_res) ||
        !create_compute_pipe(c->device, overhaul_hiz_spv, sizeof overhaul_hiz_spv, b_hiz, 3, &O.dsl_hiz, &O.lay_hiz, &O.pipe_hiz) ||
        !create_compute_pipe(c->device, overhaul_water_ssr_spv, sizeof overhaul_water_ssr_spv, b_water_ssr, 11, &O.dsl_water_ssr, &O.lay_water_ssr, &O.pipe_water_ssr) ||
        !create_compute_pipe(c->device, overhaul_water_resolve_spv, sizeof overhaul_water_resolve_spv, b_water_res, 8, &O.dsl_water_res, &O.lay_water_res, &O.pipe_water_res) ||
        !create_compute_pipe(c->device, overhaul_water_apply_spv, sizeof overhaul_water_apply_spv, b_water_apply, 9, &O.dsl_water_apply, &O.lay_water_apply, &O.pipe_water_apply) ||
        !create_compute_pipe(c->device, overhaul_dof_spv, sizeof overhaul_dof_spv, b_dof, 5, &O.dsl_dof, &O.lay_dof, &O.pipe_dof) ||
        !create_compute_pipe(c->device, overhaul_vfx_gi_spv, sizeof overhaul_vfx_gi_spv, b_vfx_gi, 8, &O.dsl_vfx_gi, &O.lay_vfx_gi, &O.pipe_vfx_gi) ||
        !create_compute_pipe(c->device, overhaul_vfx_apply_spv, sizeof overhaul_vfx_apply_spv, b_vfx_apply, 9, &O.dsl_vfx_apply, &O.lay_vfx_apply, &O.pipe_vfx_apply)) {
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
    qci.queryCount = 5;
    if (vkCreateQueryPool(c->device, &qci, NULL, &O.qpool2) != VK_SUCCESS) O.qpool2 = VK_NULL_HANDLE;

    rt_log("vk_overhaul: initialized (Phase 4: XeGTAO+SSIL, 8 MiB L2-Resident World-Space GI Cache, G-Buffer Albedo, VolFog, ts_period=%.2f ns)", O.ts_period_ns);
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

void vk_overhaul_exec(VkExec *ex, const VkExecJob *j) {
    load_cfg_once();
    O.stats.hook_active = 1;
    O.stats.width = j->scene.width;
    O.stats.height = j->scene.height;
    O.stats.frame_count = ++O.frame_idx;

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
    if (j->scene.width < 2000 && tier == 0) tier = 1; // keep AO/SSIL at full render res under DLSS scaling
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
    uint32_t vol_w = (j->scene.width + 3) / 4;
    uint32_t vol_h = (j->scene.height + 3) / 4;
    uint32_t ssr_w = (j->scene.width + 1) / 2;
    uint32_t ssr_h = (j->scene.height + 1) / 2;
    if (!ensure_target(c, &O.ao_t, ao_w, ao_h, "AO/SSIL") ||
        !ensure_target(c, &O.ao_hist_t[0], j->scene.width, j->scene.height, "AO-Hist0") ||
        !ensure_target(c, &O.ao_hist_t[1], j->scene.width, j->scene.height, "AO-Hist1") ||
        !ensure_target(c, &O.vol_t, vol_w, vol_h, "VolFog") ||
        !ensure_target(c, &O.ssr_raw_t, ssr_w, ssr_h, "SSSR-Raw") ||
        !ensure_target(c, &O.ssr_hist_t[0], ssr_w, ssr_h, "SSSR-Hist0") ||
        !ensure_target(c, &O.ssr_hist_t[1], ssr_w, ssr_h, "SSSR-Hist1")) return;

    O.stats.ao_w = ao_w; O.stats.ao_h = ao_h;
    O.stats.vol_w = vol_w; O.stats.vol_h = vol_h;
    O.stats.ssr_w = ssr_w; O.stats.ssr_h = ssr_h;

    VkImageView depth_v = vk_exec_target_view(j->depth.img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    VkImageView scene_v = vk_exec_target_view(j->scene.img, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    if (!depth_v || !scene_v) return;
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
    if (O.probe_ready_frame == 0u) O.probe_ready_frame = 180u;
    uint32_t probe_req = 0u;
    if (!O.probe_captured && cam_valid && gbuf3_v && O.frame_idx >= O.probe_ready_frame) {
        probe_req = 4u;
        O.probe_captured = O.frame_idx;
    } else if (O.probe_captured && !O.probe_logged && O.frame_idx >= O.probe_captured + 20u && O.probe_map) {
        O.probe_logged = 1;
        for (int i = 0; i < 16; i++) {
            const float *s = O.probe_map + i * 20;
            if (s[3] > 0.1f && s[3] < 900.0f) {
                rt_log("vk_overhaul: PROBE[%02d] z=%.2f luma=%.3f nv=(%.3f,%.3f,%.3f) nw=(%.3f,%.3f,%.3f) g0=(%.3f,%.3f,%.3f,%.3f) g1=(%.3f,%.3f,%.3f,%.3f) g3=(%.3f,%.3f,%.3f,%.3f)",
                       i, s[3], s[7], s[0], s[1], s[2], s[4], s[5], s[6],
                       s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19]);
            }
        }
    }
    u->meta[0] = O.frame_idx;
    u->meta[1] = cam_valid ? 1u : 0u;
    u->meta[2] = gbuf1_v ? 1u : 0u;
    u->meta[3] = (gbuf0_v ? 1u : 0u) | (gbuf3_v ? 2u : 0u) | probe_req | (O.prev_vp_valid ? 8u : 0u);
    memcpy(u->prev_vp, O.prev_cam_vp, sizeof u->prev_vp);
    u->p5_cfg[0] = (float)eff_ssr * 0.01f;
    u->p5_cfg[1] = (float)eff_wet * 0.01f;
    u->p5_cfg[2] = (float)eff_skin * 0.01f;
    u->p5_cfg[3] = (float)tier;
    u->p5_extra[0] = (float)eff_water * 0.01f;
    u->p5_extra[1] = (float)cfg.debug_view;
    u->p5_extra[2] = 0.0f;
    u->p5_extra[3] = 0.0f;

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

    O.frame_depth_img = j->depth.img;
    O.frame_gbuf0_img = j->gbuf0.img;
    O.frame_gbuf0_fmt = j->gbuf0.format;
    O.frame_gbuf1_img = j->gbuf1.img;
    O.frame_gbuf1_fmt = j->gbuf1.format;
    O.frame_gbuf3_img = j->gbuf3.img;
    O.frame_gbuf3_fmt = j->gbuf3.format;
    O.frame_ubo_slot = ubo_slot;
    O.frame_c4_addr = j->cam_addr;
    O.frame_w = j->scene.width;
    O.frame_h = j->scene.height;
    O.frame_ready = 1;

    VkDescriptorBufferInfo bi_gi = {O.gi_buf, 0, OVH_GI_BYTES};
    VkDescriptorBufferInfo bi_ubo = {O.ubo_buf, (VkDeviceSize)ubo_slot * OVH_UBO_STRIDE, sizeof(OvhGiUbo)};
    VkDescriptorBufferInfo bi_probe = {O.probe_buf, 0, OVH_PROBE_BYTES};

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

    init_layout_if_needed(cb, &O.ao_t);
    init_layout_if_needed(cb, &O.ao_hist_t[0]);
    init_layout_if_needed(cb, &O.ao_hist_t[1]);
    init_layout_if_needed(cb, &O.vol_t);
    init_layout_if_needed(cb, &O.ssr_raw_t);
    init_layout_if_needed(cb, &O.ssr_hist_t[0]);
    init_layout_if_needed(cb, &O.ssr_hist_t[1]);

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
            if (!O.probe_rearmed) {
                O.probe_rearmed = 1;
                O.probe_captured = 0;
                O.probe_logged = 0;
                O.probe_ready_frame = O.frame_idx + 60u;
            }
        }
        rt_log("vk_overhaul: cleared 8 MiB World-Space GI cache (%s)", clear_reason);
    }

    float phase = (float)(O.frame_idx & 63u);

    // --- Pass 1A: LDS Visibility-Bitmask XeGTAO + SSIL + World-Space GI Query (with real G-Buffer normals) ---
    VkDescriptorImageInfo di_depth_n = {O.samp_nearest, depth_v, VK_IMAGE_LAYOUT_GENERAL};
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
            (float)j->scene.width, (float)j->scene.height, (tier == 0) ? 2.0f : 1.0f, 0.0f,
        };
        VkWriteDescriptorSet w_ao[6] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_scene_s},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ao_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_ao);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_ao, 0, 6, w_ao);
        vkCmdPushConstants(cb, O.lay_ao, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_ao, pc_ao);
        vkCmdDispatch(cb, (ao_w + 15) / 16, (ao_h + 15) / 16, 1);
    }

    // --- Pass 1B: Quarter-Res Volumetric Fog & Sun-Shafts (CONCURRENT with Pass 1A, zero barrier between!) ---
    VkDescriptorImageInfo di_sun = {O.samp_linear, sun_v ? sun_v : depth_v, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo di_vol_w = {VK_NULL_HANDLE, O.vol_t.view, VK_IMAGE_LAYOUT_GENERAL};
    if (eff_fog > 0 || cfg.debug_view == 5) {
        float pc_vol[16] = {
            j->pc[0], j->pc[1], j->pc[2], (float)eff_fog * 0.01f,
            j->pc[4], j->pc[5], j->pc[6], sun_v ? 1.0f : 0.0f,
            (float)vol_w, (float)vol_h, 1.0f / (float)vol_w, 1.0f / (float)vol_h,
            phase, 0, 0, 0,
        };
        VkWriteDescriptorSet w_vol[5] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_sun},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_vol_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_vol);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_vol, 0, 5, w_vol);
        vkCmdPushConstants(cb, O.lay_vol, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_vol, pc_vol);
        vkCmdDispatch(cb, (vol_w + 7) / 8, (vol_h + 7) / 8, 1);
    }

    // --- Pass 1C: Half-Res G-Buffer Stochastic SSR (CONCURRENT with Pass 1A & 1B, zero barrier between!) ---
    if (want_ssr) {
        float pc_ssr[16] = {
            (float)ssr_w, (float)ssr_h, 1.0f / (float)ssr_w, 1.0f / (float)ssr_h,
            (float)j->scene.width, (float)j->scene.height, phase, 0.0f,
            0, 0, 0, 0, 0, 0, 0, 0,
        };
        VkDescriptorImageInfo di_ssr_w = {VK_NULL_HANDLE, O.ssr_raw_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_ssr[7] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_scene_s},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ssr_w},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_gi},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_ssr);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_ssr, 0, 7, w_ssr);
        vkCmdPushConstants(cb, O.lay_ssr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_ssr, pc_ssr);
        vkCmdDispatch(cb, (ssr_w + 7) / 8, (ssr_h + 7) / 8, 1);
    }

    // Single stage-scoped compute-to-compute barrier covering Pass 1A, 1B, and 1C
    VkMemoryBarrier2 mb_mid = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep_mid = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_mid};
    vkCmdPipelineBarrier2(cb, &dep_mid);

    int cur_hist = O.ssr_hist_idx & 1;
    int prev_hist = cur_hist ^ 1;
    int need_mid2 = 0;

    // --- Pass 1D: Half-Res Spatial-Temporal SSSR Denoiser (Reinhard variance clamping) ---
    if (want_ssr) {
        float pc_res[16] = {
            (float)ssr_w, (float)ssr_h, 1.0f / (float)ssr_w, 1.0f / (float)ssr_h,
            (float)j->scene.width, (float)j->scene.height, 0.0f, 0.0f,
            0, 0, 0, 0, 0, 0, 0, 0,
        };
        VkDescriptorImageInfo di_ssr_raw = {O.samp_nearest, O.ssr_raw_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_ssr_prev = {O.samp_linear, O.ssr_hist_t[prev_hist].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_ssr_out = {VK_NULL_HANDLE, O.ssr_hist_t[cur_hist].view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_res[6] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ssr_raw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ssr_prev},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ssr_out},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_depth_n},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_ssr_res);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_ssr_res, 0, 6, w_res);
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
        (float)eff_fog * 0.01f, (float)cfg.debug_view, sun_v ? 1.0f : 0.0f,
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
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_probe},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 11, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ssr_r},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 12, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_ao_hist_in},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 13, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_ao_hist_out},
    };
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_comp);
    rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_comp, 0, 14, w_comp);
    vkCmdPushConstants(cb, O.lay_comp, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_comp, pc_comp);
    vkCmdDispatch(cb, (j->scene.width + 7) / 8, (j->scene.height + 7) / 8, 1);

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

    vk_texture_storage_written(j->scene.img);
    // FF13 Pitfall 1.4: stage-scoped barrier (no global ALL_COMMANDS_BIT stall)
    VkMemoryBarrier2 mb_end = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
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

void vk_overhaul_water_exec(VkExec *ex, const VkExecTarget *color, const VkExecTarget *depth, VkImageView depth_v, VkImageView dlss_mask_v, uint64_t cam_addr, float jx, float jy) {
    load_cfg_once();
    VkOverhaulCfg cfg;
    vk_overhaul_get_cfg(&cfg);
    int eff_water = cfg.water_on ? cfg.water_strength : 0;
    int eff_dof   = cfg.dof_on   ? cfg.dof_strength   : 0;
    if (cfg.debug_view != 15) {
        O.wtrace_state = 0;
        O.wtrace_prev_dbg = cfg.debug_view;
    }
    if (!O.ok || !O.frame_ready || !cfg.enabled || (eff_water <= 0 && eff_dof <= 0 && cfg.debug_view != 15)) {
        O.stats.water_ms = O.stats.dof_ms = 0.0f;
        O.q2_w_primed = 0;
        return;
    }
    if (cfg.debug_view != 0 && cfg.debug_view != 15) return;
    if (!color || !color->img || !depth || !depth->img || !depth_v) return;
    if (color->width != O.frame_w || color->height != O.frame_h) return;
    if (!(color->img->usage & VK_IMAGE_USAGE_STORAGE_BIT)) return;

    VkImageView scene_v = vk_exec_target_view(color->img, color->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    VkImageView lin_v = O.frame_depth_img ? vk_exec_target_view(O.frame_depth_img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    if (!scene_v || !lin_v) return;
    VkImageView g0_v = O.frame_gbuf0_img ? vk_exec_target_view(O.frame_gbuf0_img, O.frame_gbuf0_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;
    VkImageView g3_v = O.frame_gbuf3_img ? vk_exec_target_view(O.frame_gbuf3_img, O.frame_gbuf3_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0) : VK_NULL_HANDLE;

    uint32_t w = color->width, h = color->height;
    VkCtx *c = vk_ctx();
    if (!ensure_target(c, &O.water_t, w, h, "WaterSSR")) return;
    if (!ensure_target_fmt(c, &O.water_meta_t, w, h, VK_FORMAT_R16_SFLOAT, "WaterMeta")) return;
    if (!ensure_target(c, &O.water_hist_t[0], w, h, "WaterHist0")) return;
    if (!ensure_target(c, &O.water_hist_t[1], w, h, "WaterHist1")) return;
    if (!ensure_target_fmt(c, &O.dummy_r8, 1, 1, VK_FORMAT_R8_UNORM, "DummyR8")) return;
    if (!ensure_hiz(c, &O.hiz, w, h)) return;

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
        wu->meta[3] &= ~8u;
        O.prev_water_vp_valid = 0;
    }
    if (!O.water_diag_logged && O.frame_idx >= 300u) {
        O.water_diag_logged = 1;
        rt_log("vk_overhaul: water diag: snap_ok=%d cam_addr=0x%llx base_c4=0x%llx px=%.3f py=%.3f zfar=%.1f jx=%.3f jy=%.3f hiz=%ux%u prev_vp=%d",
               w_snap_ok, (unsigned long long)cam_addr, (unsigned long long)O.frame_c4_addr,
               wu->proj_info[0], wu->proj_info[1], wu->proj_info[2], jx, jy, O.hiz.w, O.hiz.h, O.prev_water_vp_valid);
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
        // Build 5-mip linear view-Z Min-Z pyramid from D32F depth (~0.07 ms on RTX 4070)
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_hiz);
        uint32_t src_w = w, src_h = h;
        for (uint32_t m = 0; m < OVH_HIZ_MIPS; m++) {
            uint32_t dst_w = O.hiz.w >> m;
            uint32_t dst_h = O.hiz.h >> m;
            if (dst_w < 1u) dst_w = 1u;
            if (dst_h < 1u) dst_h = 1u;
            VkDescriptorImageInfo di_hsrc = {O.samp_nearest, (m == 0u) ? depth_v : O.hiz.mip_view[m - 1u], VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorImageInfo di_hdst = {VK_NULL_HANDLE, O.hiz.mip_view[m], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet w_hz[3] = {
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_hsrc},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_hdst},
                {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            };
            float pc_hz[16] = {(float)dst_w, (float)dst_h, (float)src_w, (float)src_h,
                               (m == 0u) ? 0.0f : 1.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_hiz, 0, 3, w_hz);
            vkCmdPushConstants(cb, O.lay_hiz, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_hz, pc_hz);
            vkCmdDispatch(cb, (dst_w + 7u) / 8u, (dst_h + 7u) / 8u, 1u);
            vkCmdPipelineBarrier2(cb, &dep);
            src_w = dst_w;
            src_h = dst_h;
        }

        uint64_t now_ns = plat_now_ns();
        if (!O.t0_ns) O.t0_ns = now_ns;
        float wave_t = (float)fmod((double)(now_ns - O.t0_ns) * 1e-9, 6283.18530718);
        float j_uv_x = jx / (float)w;
        float j_uv_y = jy / (float)h;

        float probe_slot = -1.0f;
        if (cfg.debug_view == 15) {
            if (O.wtrace_prev_dbg != 15) {
                O.wtrace_state = 1;
                O.wtrace_cnt = 0;
                O.wtrace_wait = 20;
            }
            O.wtrace_prev_dbg = 15;
            if (O.wtrace_state == 1) {
                if (--O.wtrace_wait <= 0) { O.wtrace_state = 2; O.wtrace_cnt = 0; }
            } else if (O.wtrace_state == 2) {
                int s = O.wtrace_cnt;
                probe_slot = (float)s;
                OvhWTraceCpu *tc = &O.wtrace_cpu[s];
                tc->frame_idx = O.frame_idx;
                tc->snap_ok = w_snap_ok;
                tc->cam_addr = cam_addr;
                tc->depth_img = (uint64_t)(uintptr_t)depth->image;
                tc->color_img = (uint64_t)(uintptr_t)color->image;
                tc->lin_img = (uint64_t)(uintptr_t)(O.frame_depth_img ? O.frame_depth_img->image : VK_NULL_HANDLE);
                memcpy(tc->cam_pos, wu->cam_pos, 12);
                memcpy(tc->cam_up, wu->cam_up, 12);
                tc->px = wu->proj_info[0]; tc->py = wu->proj_info[1]; tc->zfar = wu->proj_info[2];
                tc->jx = jx; tc->jy = jy;
                tc->pz2 = wu->proj_z[2]; tc->pz3 = wu->proj_z[3];
                tc->pw2 = wu->proj_w[2]; tc->pw3 = wu->proj_w[3];
                if (++O.wtrace_cnt >= 32) { O.wtrace_state = 3; O.wtrace_wait = 10; }
            } else if (O.wtrace_state == 3) {
                if (--O.wtrace_wait <= 0 && O.probe_map) {
                    for (int s = 0; s < 32; s++) {
                        const OvhWTraceCpu *tc = &O.wtrace_cpu[s];
                        const float *p0 = O.probe_map + (s * 2 + 0) * 10;
                        const float *p1 = O.probe_map + (s * 2 + 1) * 10;
                        rt_log("vk_overhaul: WTRACE[%02d] f=%u snap=%d cam=0x%llx d=%llx c=%llx l=%llx pos=(%.3f,%.3f,%.3f) up=(%.4f,%.4f,%.4f) j=(%.3f,%.3f) | P0(w=%.0f zs=%.3f zo=%.3f wy=%.3f hit=%.0f huv=(%.4f,%.4f) hz=%.2f lum=%.3f cf=%.2f) | P1(w=%.0f zs=%.3f zo=%.3f wy=%.3f hit=%.0f huv=(%.4f,%.4f) hz=%.2f lum=%.3f cf=%.2f)",
                               s, tc->frame_idx, tc->snap_ok, (unsigned long long)tc->cam_addr,
                               (unsigned long long)(tc->depth_img & 0xFFFFu), (unsigned long long)(tc->color_img & 0xFFFFu), (unsigned long long)(tc->lin_img & 0xFFFFu),
                               tc->cam_pos[0], tc->cam_pos[1], tc->cam_pos[2],
                               tc->cam_up[0], tc->cam_up[1], tc->cam_up[2], tc->jx, tc->jy,
                               p0[0], p0[1], p0[2], p0[3], p0[4], p0[5], p0[6], p0[7], p0[8], p0[9],
                               p1[0], p1[1], p1[2], p1[3], p1[4], p1[5], p1[6], p1[7], p1[8], p1[9]);
                    }
                    O.wtrace_state = 4;
                }
            }
        }

        float pc_ws[16] = {(float)w, (float)h, 1.0f / (float)w, 1.0f / (float)h,
                           (float)w, (float)h, (float)(O.frame_idx & 63u), 0.0f,
                           j_uv_x, j_uv_y, wave_t, 0.0f,
                           (float)O.hiz.w, (float)O.hiz.h, probe_slot, 0.0f};
        VkDescriptorBufferInfo bi_probe = {O.probe_buf, 0, OVH_PROBE_BYTES};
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
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 10, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_probe},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_water_ssr);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_water_ssr, 0, 11, w_ws);
        vkCmdPushConstants(cb, O.lay_water_ssr, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc_ws, pc_ws);
        vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);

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
                           dlss_mask_v ? 1.0f : 0.0f, j_uv_x, j_uv_y, 0.0f, 0, 0, 0, 0, 0, 0, 0, 0};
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
    ex->recorded += 10;
    vk_exec_draw_new_cb(ex);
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
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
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
            (float)(eff_ssil + eff_gi) * 0.005f, (float)(O.frame_idx & 63u),
            0, 0, 0, 0, 0, 0, 0, 0,
        };
        VkDescriptorImageInfo di_vfx_r = {O.samp_linear, O.vfx_t.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_lin = {O.samp_nearest, lin_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_g1 = {O.samp_nearest, g1_v ? g1_v : lin_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_g3 = {O.samp_nearest, g3_v ? g3_v : lin_v, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo di_sc_rw = {VK_NULL_HANDLE, scene_v, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w_va[9] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_vfx_r},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_d32},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_lin},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g0},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g1},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di_g3},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di_sc_rw},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &bi_ubo},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi_flag},
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.pipe_vfx_apply);
        rec_push(O.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, O.lay_vfx_apply, 0, 9, w_va);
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
    vk_exec_draw_new_cb(ex);
}

void vk_overhaul_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !O.tried) return;
    destroy_target(c->device, &O.ao_t);
    destroy_target(c->device, &O.ao_hist_t[0]);
    destroy_target(c->device, &O.ao_hist_t[1]);
    destroy_target(c->device, &O.vol_t);
    destroy_target(c->device, &O.ssr_raw_t);
    destroy_target(c->device, &O.ssr_hist_t[0]);
    destroy_target(c->device, &O.ssr_hist_t[1]);
    destroy_hiz(c->device, &O.hiz);
    destroy_target(c->device, &O.water_t);
    destroy_target(c->device, &O.water_meta_t);
    destroy_target(c->device, &O.water_hist_t[0]);
    destroy_target(c->device, &O.water_hist_t[1]);
    destroy_target(c->device, &O.dof_tmp_t);
    destroy_target(c->device, &O.vfx_t);
    destroy_target(c->device, &O.dummy_r8);
    if (O.vfx_flag_buf) { vkDestroyBuffer(c->device, O.vfx_flag_buf, NULL); O.vfx_flag_buf = VK_NULL_HANDLE; }
    if (O.vfx_flag_mem) { vkFreeMemory(c->device, O.vfx_flag_mem, NULL); O.vfx_flag_mem = VK_NULL_HANDLE; }
    if (O.probe_map && O.probe_mem) { vkUnmapMemory(c->device, O.probe_mem); O.probe_map = NULL; }
    if (O.probe_buf) { vkDestroyBuffer(c->device, O.probe_buf, NULL); O.probe_buf = VK_NULL_HANDLE; }
    if (O.probe_mem) { vkFreeMemory(c->device, O.probe_mem, NULL); O.probe_mem = VK_NULL_HANDLE; }
    if (O.ubo_map && O.ubo_mem) { vkUnmapMemory(c->device, O.ubo_mem); O.ubo_map = NULL; }
    if (O.ubo_buf) { vkDestroyBuffer(c->device, O.ubo_buf, NULL); O.ubo_buf = VK_NULL_HANDLE; }
    if (O.ubo_mem) { vkFreeMemory(c->device, O.ubo_mem, NULL); O.ubo_mem = VK_NULL_HANDLE; }
    if (O.gi_buf) { vkDestroyBuffer(c->device, O.gi_buf, NULL); O.gi_buf = VK_NULL_HANDLE; }
    if (O.gi_mem) { vkFreeMemory(c->device, O.gi_mem, NULL); O.gi_mem = VK_NULL_HANDLE; }
    if (O.qpool) vkDestroyQueryPool(c->device, O.qpool, NULL);
    if (O.qpool2) vkDestroyQueryPool(c->device, O.qpool2, NULL);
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
    if (O.samp_nearest) vkDestroySampler(c->device, O.samp_nearest, NULL);
    if (O.samp_linear) vkDestroySampler(c->device, O.samp_linear, NULL);
    O.tried = O.ok = O.q_primed = O.gi_initialized = O.prev_cam_valid = O.prev_vp_valid = O.prev_water_vp_valid = O.water_diag_logged = O.frame_ready = 0;
    O.qpool = VK_NULL_HANDLE;
    O.qpool2 = VK_NULL_HANDLE;
    O.q2_w_primed = O.q2_v_primed = 0;
    O.pipe_ao = O.pipe_vol = O.pipe_comp = O.pipe_gi = O.pipe_ssr = O.pipe_ssr_res = O.pipe_hiz = O.pipe_water_ssr = O.pipe_water_res = O.pipe_water_apply = O.pipe_dof = O.pipe_vfx_gi = O.pipe_vfx_apply = VK_NULL_HANDLE;
    O.lay_ao = O.lay_vol = O.lay_comp = O.lay_gi = O.lay_ssr = O.lay_ssr_res = O.lay_hiz = O.lay_water_ssr = O.lay_water_res = O.lay_water_apply = O.lay_dof = O.lay_vfx_gi = O.lay_vfx_apply = VK_NULL_HANDLE;
    O.dsl_ao = O.dsl_vol = O.dsl_comp = O.dsl_gi = O.dsl_ssr = O.dsl_ssr_res = O.dsl_hiz = O.dsl_water_ssr = O.dsl_water_res = O.dsl_water_apply = O.dsl_dof = O.dsl_vfx_gi = O.dsl_vfx_apply = VK_NULL_HANDLE;
    O.samp_nearest = O.samp_linear = VK_NULL_HANDLE;
}
