// Opt-in live agent control bridge (TOTK_AGENT_CTL=<dir>).
// Polls <dir>/cmd.txt on presents when enabled, executes live commands (input, config,
// screenshot, pass dump, stats, quit), and writes atomic JSON responses to <dir>/resp.json.
#include "agent_ctl.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "input_map.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_overhaul.h"

enum { MAX_HOLDS = 16, POLL_MIN_NS = 16000000ull, WATCH_MAX_SPIKES = 12, WATCH_TILES = 64 };

typedef struct {
    int active;
    int kind;       // 0 = buttons mask, 1 = LSTICK, 2 = RSTICK
    uint64_t mask;
    int32_t x, y;
    uint64_t end_ns;
} AgentHold;

static const struct { const char *name; int bit; } k_buttons[] = {
    {"A", B_A}, {"B", B_B}, {"X", B_X}, {"Y", B_Y},
    {"LCLICK", B_STICK_L}, {"RCLICK", B_STICK_R},
    {"L", B_L}, {"R", B_R}, {"ZL", B_ZL}, {"ZR", B_ZR},
    {"PLUS", B_PLUS}, {"MINUS", B_MINUS},
    {"LEFT", B_LEFT}, {"UP", B_UP}, {"RIGHT", B_RIGHT}, {"DOWN", B_DOWN},
};

static int g_enabled;
static char g_dir[512];
static char g_cmd_path[560];
static char g_resp_path[560];
static char g_shot_path[560];
static int g_shot_pending;
static uint64_t g_last_poll_ns;
static volatile int32_t g_quit_req;

static PlatMutex g_lock = PLAT_MUTEX_INIT;
static AgentHold g_holds[MAX_HOLDS];
static int32_t g_pending_mx, g_pending_my;

static int g_watch_active;
static char g_watch_dir[512];
static FILE *g_watch_csv;
static uint8_t *g_prev_rgba;
static int g_prev_w, g_prev_h;
static float g_prev_luma, g_prev_dark;
static float g_prev_tile[WATCH_TILES];
static int g_have_prev;
static double g_luma_thresh = 14.0, g_dark_thresh = 0.06, g_tile_thresh = 28.0;
static uint64_t g_watch_frames;
static int g_watch_spikes, g_watch_post_save, g_watch_cooldown, g_watch_cur_id;

static char g_burst_dir[512];
static int g_burst_left, g_burst_idx;

static void json_escape(const char *src, char *dst, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 2 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\\' || c == '"') {
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c >= 0x20) {
            dst[j++] = (char)c;
        }
    }
    dst[j] = 0;
}

static void write_resp(const char *json) {
    plat_file_write_atomic(g_resp_path, json, strlen(json));
}

static int button_bit(const char *name) {
    for (size_t i = 0; i < sizeof k_buttons / sizeof *k_buttons; i++) {
        if (!strcmp(name, k_buttons[i].name)) return k_buttons[i].bit;
    }
    return -1;
}

static void add_hold(int kind, uint64_t mask, int32_t x, int32_t y, uint64_t hold_ms) {
    if (hold_ms < 16) hold_ms = 16;
    if (hold_ms > 30000) hold_ms = 30000;
    uint64_t end_ns = plat_now_ns() + hold_ms * 1000000ull;
    plat_mutex_lock(&g_lock);
    int slot = -1;
    uint64_t earliest = UINT64_MAX;
    int earliest_i = 0;
    for (int i = 0; i < MAX_HOLDS; i++) {
        if (!g_holds[i].active) { slot = i; break; }
        if (g_holds[i].end_ns < earliest) { earliest = g_holds[i].end_ns; earliest_i = i; }
    }
    if (slot < 0) slot = earliest_i;
    g_holds[slot].active = 1;
    g_holds[slot].kind = kind;
    g_holds[slot].mask = mask;
    g_holds[slot].x = x;
    g_holds[slot].y = y;
    g_holds[slot].end_ns = end_ns;
    plat_mutex_unlock(&g_lock);
}

static void trim_inplace(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\r' || s[n - 1] == '\n' || s[n - 1] == ' ' || s[n - 1] == '\t'))
        s[--n] = 0;
}

static void handle_cmd(char *line) {
    trim_inplace(line);
    while (*line == ' ' || *line == '\t') line++;
    if (!*line) {
        write_resp("{\"ok\":false,\"error\":\"empty command\"}\n");
        return;
    }

    char cmd[32] = {0};
    int off = 0;
    sscanf(line, "%31s%n", cmd, &off);
    const char *args = line + off;
    while (*args == ' ' || *args == '\t') args++;

    char resp[1536];
    if (!strcmp(cmd, "ping")) {
        uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        uint64_t pr = gfx_presents_shown();
        int64_t wm = frame_step_world_us();
        snprintf(resp, sizeof resp,
                 "{\"ok\":true,\"frames\":%" PRIu64 ",\"presents\":%" PRIu64 ",\"world_ms\":%" PRId64 "}\n",
                 fr, pr, wm >= 0 ? wm / 1000 : -1);
        write_resp(resp);
    } else if (!strcmp(cmd, "press")) {
        char btn[32] = {0};
        unsigned long hold_ms = 150;
        if (sscanf(args, "%31s %lu", btn, &hold_ms) < 1) {
            write_resp("{\"ok\":false,\"error\":\"usage: press <BTN> [hold_ms]\"}\n");
            return;
        }
        int bit = button_bit(btn);
        if (bit < 0) {
            write_resp("{\"ok\":false,\"error\":\"unknown button\"}\n");
            return;
        }
        add_hold(0, 1ull << bit, 0, 0, hold_ms);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"cmd\":\"press\",\"button\":\"%s\",\"hold_ms\":%lu}\n", btn, hold_ms);
        write_resp(resp);
    } else if (!strcmp(cmd, "combo")) {
        char list[128] = {0};
        unsigned long hold_ms = 350;
        if (sscanf(args, "%127s %lu", list, &hold_ms) < 1) {
            write_resp("{\"ok\":false,\"error\":\"usage: combo <B1+B2> [hold_ms]\"}\n");
            return;
        }
        uint64_t mask = 0;
        char copy[128];
        snprintf(copy, sizeof copy, "%s", list);
        char *tok = strtok(copy, "+");
        while (tok) {
            int bit = button_bit(tok);
            if (bit < 0) {
                snprintf(resp, sizeof resp, "{\"ok\":false,\"error\":\"unknown button in combo: %s\"}\n", tok);
                write_resp(resp);
                return;
            }
            mask |= 1ull << bit;
            tok = strtok(NULL, "+");
        }
        if (!mask) {
            write_resp("{\"ok\":false,\"error\":\"empty combo\"}\n");
            return;
        }
        add_hold(0, mask, 0, 0, hold_ms);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"cmd\":\"combo\",\"buttons\":\"%s\",\"hold_ms\":%lu}\n", list, hold_ms);
        write_resp(resp);
    } else if (!strcmp(cmd, "stick")) {
        char which[16] = {0};
        long x = 0, y = 0;
        unsigned long hold_ms = 300;
        if (sscanf(args, "%15s %ld %ld %lu", which, &x, &y, &hold_ms) < 3) {
            write_resp("{\"ok\":false,\"error\":\"usage: stick LSTICK|RSTICK <x> <y> [hold_ms]\"}\n");
            return;
        }
        int kind = !strcmp(which, "LSTICK") ? 1 : !strcmp(which, "RSTICK") ? 2 : 0;
        if (!kind) {
            write_resp("{\"ok\":false,\"error\":\"stick must be LSTICK or RSTICK\"}\n");
            return;
        }
        if (x < -32767) x = -32767;
        if (x > 32767) x = 32767;
        if (y < -32767) y = -32767;
        if (y > 32767) y = 32767;
        add_hold(kind, 0, (int32_t)x, (int32_t)y, hold_ms);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"cmd\":\"stick\",\"stick\":\"%s\",\"x\":%ld,\"y\":%ld,\"hold_ms\":%lu}\n",
                 which, x, y, hold_ms);
        write_resp(resp);
    } else if (!strcmp(cmd, "mouse")) {
        long dx = 0, dy = 0;
        if (sscanf(args, "%ld %ld", &dx, &dy) < 2) {
            write_resp("{\"ok\":false,\"error\":\"usage: mouse <dx> <dy>\"}\n");
            return;
        }
        plat_mutex_lock(&g_lock);
        g_pending_mx += (int32_t)dx;
        g_pending_my += (int32_t)dy;
        plat_mutex_unlock(&g_lock);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"cmd\":\"mouse\",\"dx\":%ld,\"dy\":%ld}\n", dx, dy);
        write_resp(resp);
    } else if (!strcmp(cmd, "set")) {
        char key[64] = {0};
        int koff = 0;
        if (sscanf(args, "%63s%n", key, &koff) < 1) {
            write_resp("{\"ok\":false,\"error\":\"usage: set <KEY> <VALUE>\"}\n");
            return;
        }
        const char *val = args + koff;
        while (*val == ' ' || *val == '\t') val++;
        if (!*val) {
            write_resp("{\"ok\":false,\"error\":\"usage: set <KEY> <VALUE>\"}\n");
            return;
        }
        cfg_set(key, val);
        if (!strcmp(key, "TOTK_OVERHAUL") || !strcmp(key, "TOTK_OVERHAUL_DEBUG") ||
            !strcmp(key, "TOTK_OVERHAUL_PRESET") || !strcmp(key, "TOTK_OVERHAUL_AUTO_PRESET") ||
            !strcmp(key, "TOTK_OVERHAUL_AUTO_BUDGET") || !strcmp(key, "TOTK_OVERHAUL_APPLY_MODE") ||
            !strcmp(key, "TOTK_OVERHAUL_LEXP") || !strcmp(key, "TOTK_OVERHAUL_SHADOW_GATE") ||
            !strcmp(key, "TOTK_OVERHAUL_FOG") || !strcmp(key, "TOTK_OVERHAUL_RFOG") || !strcmp(key, "TOTK_OVERHAUL_MOTES") || !strcmp(key, "TOTK_OVERHAUL_MOTES_ON") || !strcmp(key, "TOTK_OVERHAUL_VFX_OCCL") ||
            !strcmp(key, "TOTK_OVERHAUL_BLOOM")) {
            VkOverhaulCfg oc;
            vk_overhaul_get_cfg(&oc);
            if (!strcmp(key, "TOTK_OVERHAUL")) oc.enabled = atoi(val) != 0;
            else if (!strcmp(key, "TOTK_OVERHAUL_DEBUG")) oc.debug_view = atoi(val);
            else if (!strcmp(key, "TOTK_OVERHAUL_AUTO_PRESET")) oc.auto_preset = atoi(val) != 0;
            else if (!strcmp(key, "TOTK_OVERHAUL_AUTO_BUDGET")) oc.auto_budget_100 = atoi(val);
            else if (!strcmp(key, "TOTK_OVERHAUL_APPLY_MODE")) oc.apply_mode = atoi(val) != 0;
            else if (!strcmp(key, "TOTK_OVERHAUL_LEXP")) oc.lexp_on = atoi(val) != 0;
            else if (!strcmp(key, "TOTK_OVERHAUL_SHADOW_GATE")) oc.shadow_gate = atoi(val);
            else if (!strcmp(key, "TOTK_OVERHAUL_FOG")) {
                oc.fog_strength = atoi(val);
                oc.fog_on = oc.fog_strength > 0 ? 1 : 0;
            }
            else if (!strcmp(key, "TOTK_OVERHAUL_RFOG")) oc.rfog_on = atoi(val) != 0;
            else if (!strcmp(key, "TOTK_OVERHAUL_MOTES")) oc.motes_strength = atoi(val);
            else if (!strcmp(key, "TOTK_OVERHAUL_MOTES_ON")) oc.motes_on = atoi(val) != 0;
            else if (!strcmp(key, "TOTK_OVERHAUL_VFX_OCCL")) oc.vfx_occl = atoi(val);
            else if (!strcmp(key, "TOTK_OVERHAUL_BLOOM")) oc.bloom_strength = atoi(val);
            else if (!strcmp(key, "TOTK_OVERHAUL_PRESET")) {
                vk_overhaul_apply_preset(atoi(val), 0);
                vk_overhaul_get_cfg(&oc);
            }
            if (strcmp(key, "TOTK_OVERHAUL_PRESET") != 0) vk_overhaul_set_cfg(&oc, 0);
        }
        char ek[128], ev[256];
        json_escape(key, ek, sizeof ek);
        json_escape(val, ev, sizeof ev);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"cmd\":\"set\",\"key\":\"%s\",\"value\":\"%s\"}\n", ek, ev);
        write_resp(resp);
    } else if (!strcmp(cmd, "screenshot")) {
        if (!*args) {
            write_resp("{\"ok\":false,\"error\":\"usage: screenshot <path>\"}\n");
            return;
        }
        snprintf(g_shot_path, sizeof g_shot_path, "%s", args);
        g_shot_pending = 1;
        // Response is deferred until agent_ctl_shot_done().
    } else if (!strcmp(cmd, "dump")) {
        int ahead = 2;
        if (*args) {
            ahead = atoi(args);
            if (ahead < 1) ahead = 1;
        }
        vk_dump_arm_next(ahead);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"armed\":true,\"ahead\":%d}\n", ahead);
        write_resp(resp);
    } else if (!strcmp(cmd, "stats")) {
        VkOverhaulStats st;
        VkOverhaulCfg oc;
        memset(&st, 0, sizeof st);
        memset(&oc, 0, sizeof oc);
        vk_overhaul_get_stats(&st);
        vk_overhaul_get_cfg(&oc);
        const char *dlss = cfg_get("TOTK_DLSS");
        const char *fg = cfg_get("TOTK_FRAME_GEN");
        uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        uint64_t pr = gfx_presents_shown();
        int64_t wm = frame_step_world_us();
        char edlss[64], efg[64];
        json_escape(dlss ? dlss : "", edlss, sizeof edlss);
        json_escape(fg ? fg : "", efg, sizeof efg);
        snprintf(resp, sizeof resp,
                 "{\"ok\":true,\"frames\":%" PRIu64 ",\"presents\":%" PRIu64 ",\"world_ms\":%" PRId64 ","
                 "\"dlss\":\"%s\",\"frame_gen\":\"%s\","
                 "\"overhaul_enabled\":%d,\"overhaul_debug\":%d,"
                 "\"overhaul_preset\":%d,\"apply_mode\":%d,"
                 "\"preset_auto\":%d,\"preset_auto_cur\":%d,\"preset_auto_ms\":%.3f,"
                 "\"lexp_on\":%d,\"shadow_gate\":%d,"
                 "\"scene_w\":%u,\"scene_h\":%u,"
                 "\"gpu_ms\":%.3f,\"water_ms\":%.3f,\"dof_ms\":%.3f,\"vfx_ms\":%.3f,\"lexp_ms\":%.3f}\n",
                 fr, pr, wm >= 0 ? wm / 1000 : -1,
                 edlss, efg,
                 oc.enabled, oc.debug_view,
                 oc.preset, oc.apply_mode,
                 st.preset_auto, st.preset_auto_cur, st.preset_auto_ms,
                 oc.lexp_on, oc.shadow_gate,
                 st.width, st.height,
                 st.gpu_ms, st.water_ms, st.dof_ms, st.vfx_ms, st.lexp_ms);
        write_resp(resp);
    } else if (!strcmp(cmd, "watch_start")) {
        char dir[512] = {0};
        double lt = 14.0, dt = 0.06, tt = 28.0;
        const char *p = args;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '"') {
            p++;
            size_t di = 0;
            while (*p && *p != '"' && di + 1 < sizeof dir) dir[di++] = *p++;
            dir[di] = 0;
            if (*p == '"') p++;
            sscanf(p, "%lf %lf %lf", &lt, &dt, &tt);
        } else if (sscanf(p, "%511s %lf %lf %lf", dir, &lt, &dt, &tt) < 1) {
            write_resp("{\"ok\":false,\"error\":\"usage: watch_start <dir|\"dir\"> [luma_thresh] [dark_thresh] [tile_thresh]\"}\n");
            return;
        }
        if (!dir[0]) {
            write_resp("{\"ok\":false,\"error\":\"empty watch dir\"}\n");
            return;
        }
        if (g_watch_csv) { fclose(g_watch_csv); g_watch_csv = NULL; }
        free(g_prev_rgba); g_prev_rgba = NULL;
        g_prev_w = g_prev_h = 0; g_have_prev = 0;
        snprintf(g_watch_dir, sizeof g_watch_dir, "%s", dir);
        plat_file_mkdir_p(g_watch_dir);
        char csv_path[560];
        snprintf(csv_path, sizeof csv_path, "%s/watch.csv", g_watch_dir);
        g_watch_csv = fopen(csv_path, "w");
        if (!g_watch_csv) {
            write_resp("{\"ok\":false,\"error\":\"cannot open watch.csv\"}\n");
            return;
        }
        fprintf(g_watch_csv, "frame,world_ms,mean_luma,dark_pct,max_tile_drop,spike\n");
        fflush(g_watch_csv);
        g_luma_thresh = lt;
        g_dark_thresh = dt;
        g_tile_thresh = tt;
        g_watch_frames = 0;
        g_watch_spikes = 0;
        g_watch_post_save = 0;
        g_watch_cooldown = 0;
        g_watch_cur_id = 0;
        g_watch_active = 1;
        char ed[1024];
        json_escape(g_watch_dir, ed, sizeof ed);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"watching\":true,\"dir\":\"%s\"}\n", ed);
        write_resp(resp);
    } else if (!strcmp(cmd, "watch_stop")) {
        if (g_watch_csv) { fflush(g_watch_csv); fclose(g_watch_csv); g_watch_csv = NULL; }
        free(g_prev_rgba); g_prev_rgba = NULL;
        g_prev_w = g_prev_h = 0; g_have_prev = 0;
        g_watch_active = 0;
        char ed[1024];
        json_escape(g_watch_dir, ed, sizeof ed);
        snprintf(resp, sizeof resp,
                 "{\"ok\":true,\"frames_checked\":%" PRIu64 ",\"spikes_found\":%d,\"dir\":\"%s\"}\n",
                 g_watch_frames, g_watch_spikes, ed);
        write_resp(resp);
    } else if (!strcmp(cmd, "burst")) {
        char dir[512] = {0};
        int count = 12;
        const char *p = args;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '"') {
            p++;
            size_t di = 0;
            while (*p && *p != '"' && di + 1 < sizeof dir) dir[di++] = *p++;
            dir[di] = 0;
            if (*p == '"') p++;
            sscanf(p, "%d", &count);
        } else if (sscanf(p, "%511s %d", dir, &count) < 1) {
            write_resp("{\"ok\":false,\"error\":\"usage: burst <dir|\"dir\"> [count]\"}\n");
            return;
        }
        if (!dir[0]) {
            write_resp("{\"ok\":false,\"error\":\"empty burst dir\"}\n");
            return;
        }
        if (count < 1) count = 1;
        if (count > 30) count = 30;
        snprintf(g_burst_dir, sizeof g_burst_dir, "%s", dir);
        plat_file_mkdir_p(g_burst_dir);
        g_burst_idx = 0;
        g_burst_left = count;
        char ed[1024];
        json_escape(g_burst_dir, ed, sizeof ed);
        snprintf(resp, sizeof resp, "{\"ok\":true,\"burst\":%d,\"dir\":\"%s\"}\n", count, ed);
        write_resp(resp);
    } else if (!strcmp(cmd, "quit")) {
        if (g_watch_csv) { fflush(g_watch_csv); fclose(g_watch_csv); g_watch_csv = NULL; }
        free(g_prev_rgba); g_prev_rgba = NULL;
        g_watch_active = 0;
        g_burst_left = 0;
        write_resp("{\"ok\":true,\"quitting\":true}\n");
        __atomic_store_n(&g_quit_req, 1, __ATOMIC_RELEASE);
    } else {
        char ec[64];
        json_escape(cmd, ec, sizeof ec);
        snprintf(resp, sizeof resp, "{\"ok\":false,\"error\":\"unknown command: %s\"}\n", ec);
        write_resp(resp);
    }
}

void agent_ctl_init(void) {
    const char *dir = getenv("TOTK_AGENT_CTL");
    if (!dir || !*dir) {
        g_enabled = 0;
        return;
    }
    snprintf(g_dir, sizeof g_dir, "%s", dir);
    plat_file_mkdir_p(g_dir);
    snprintf(g_cmd_path, sizeof g_cmd_path, "%s/cmd.txt", g_dir);
    snprintf(g_resp_path, sizeof g_resp_path, "%s/resp.json", g_dir);
    g_shot_pending = 0;
    g_last_poll_ns = 0;
    g_quit_req = 0;
    g_enabled = 1;
    rt_log("agent_ctl: active on %s", g_dir);
}

void agent_ctl_tick(void) {
    if (!g_enabled || g_shot_pending) return;
    uint64_t now = plat_now_ns();
    if (g_last_poll_ns && now - g_last_poll_ns < POLL_MIN_NS) return;
    g_last_poll_ns = now;

    if (!plat_file_exists(g_cmd_path)) return;
    uint64_t sz = 0;
    uint8_t *buf = plat_file_read(g_cmd_path, &sz);
    if (!buf) return;   // retry next tick if transiently locked on Windows
    plat_file_delete(g_cmd_path);
    handle_cmd((char *)buf);
    free(buf);
}

void agent_ctl_apply_input(uint64_t *buttons, int32_t sl[2], int32_t sr[2],
                           int32_t *mx, int32_t *my, int32_t *wh) {
    if (!g_enabled) return;
    (void)wh;
    uint64_t now = plat_now_ns();
    plat_mutex_lock(&g_lock);
    for (int i = 0; i < MAX_HOLDS; i++) {
        AgentHold *h = &g_holds[i];
        if (!h->active) continue;
        if (now >= h->end_ns) {
            h->active = 0;
            continue;
        }
        if (h->kind == 0) *buttons |= h->mask;
        else if (h->kind == 1) { sl[0] = h->x; sl[1] = h->y; }
        else if (h->kind == 2) { sr[0] = h->x; sr[1] = h->y; }
    }
    if (g_pending_mx || g_pending_my) {
        int64_t x = (int64_t)*mx + g_pending_mx;
        int64_t y = (int64_t)*my + g_pending_my;
        *mx = (int32_t)(x < INT32_MIN ? INT32_MIN : x > INT32_MAX ? INT32_MAX : x);
        *my = (int32_t)(y < INT32_MIN ? INT32_MIN : y > INT32_MAX ? INT32_MAX : y);
        g_pending_mx = g_pending_my = 0;
    }
    plat_mutex_unlock(&g_lock);
}

const char *agent_ctl_pending_shot(void) {
    return (g_enabled && g_shot_pending) ? g_shot_path : NULL;
}

void agent_ctl_shot_done(int w, int h) {
    if (!g_enabled || !g_shot_pending) return;
    char esc[1024];
    char resp[1280];
    json_escape(g_shot_path, esc, sizeof esc);
    snprintf(resp, sizeof resp, "{\"ok\":true,\"path\":\"%s\",\"width\":%d,\"height\":%d}\n", esc, w, h);
    g_shot_pending = 0;
    write_resp(resp);
}

int agent_ctl_want_capture(void) {
    return g_enabled && (g_shot_pending || g_watch_active || g_burst_left > 0);
}

void agent_ctl_on_capture(const uint8_t *rgba, int w, int h) {
    if (!g_enabled || !rgba || w <= 0 || h <= 0) return;
    if (g_burst_left > 0) {
        char bp[640];
        snprintf(bp, sizeof bp, "%s/f%02d.png", g_burst_dir, g_burst_idx++);
        rt_write_png(bp, rgba, (uint32_t)w, (uint32_t)h);
        g_burst_left--;
    }
    if (!g_watch_active) return;
    size_t nbytes = (size_t)w * (size_t)h * 4;
    if (w != g_prev_w || h != g_prev_h || !g_prev_rgba) {
        free(g_prev_rgba);
        g_prev_rgba = malloc(nbytes);
        g_prev_w = w;
        g_prev_h = h;
        g_have_prev = 0;
    }

    double sum_luma = 0.0;
    uint64_t dark_n = 0, total_n = 0;
    double tile_sum[WATCH_TILES] = {0};
    uint64_t tile_cnt[WATCH_TILES] = {0};
    for (int y = 0; y < h; y += 8) {
        int ty = (y * 8) / h;
        if (ty > 7) ty = 7;
        const uint8_t *row = rgba + (size_t)y * (size_t)w * 4;
        for (int x = 0; x < w; x += 8) {
            int tx = (x * 8) / w;
            if (tx > 7) tx = 7;
            const uint8_t *p = row + (size_t)x * 4;
            float luma = 0.299f * (float)p[0] + 0.587f * (float)p[1] + 0.114f * (float)p[2];
            sum_luma += luma;
            if (luma < 12.0f) dark_n++;
            total_n++;
            int ti = ty * 8 + tx;
            tile_sum[ti] += luma;
            tile_cnt[ti]++;
        }
    }

    float mean_luma = total_n ? (float)(sum_luma / (double)total_n) : 0.0f;
    float dark_pct = total_n ? (float)((double)dark_n / (double)total_n) : 0.0f;
    float cur_tile[WATCH_TILES];
    float max_tile_drop = 0.0f;
    for (int i = 0; i < WATCH_TILES; i++) {
        cur_tile[i] = tile_cnt[i] ? (float)(tile_sum[i] / (double)tile_cnt[i]) : 0.0f;
        if (g_have_prev) {
            float drop = g_prev_tile[i] - cur_tile[i];
            if (drop > max_tile_drop) max_tile_drop = drop;
        }
    }

    g_watch_frames++;
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    int64_t wm = frame_step_world_us();
    char pbuf[640];

    if (g_watch_frames == 10) {
        snprintf(pbuf, sizeof pbuf, "%s/baseline.png", g_watch_dir);
        rt_write_png(pbuf, rgba, (uint32_t)w, (uint32_t)h);
    }

    if (g_watch_post_save > 0) {
        snprintf(pbuf, sizeof pbuf, "%s/spike_%02d_after.png", g_watch_dir, g_watch_cur_id);
        rt_write_png(pbuf, rgba, (uint32_t)w, (uint32_t)h);
        g_watch_post_save--;
    }

    int spike = 0;
    if (g_watch_frames > 5 && g_have_prev) {
        float dl = mean_luma - g_prev_luma;
        if (dl < 0.0f) dl = -dl;
        float dd = dark_pct - g_prev_dark;
        if (dl > (float)g_luma_thresh || dd > (float)g_dark_thresh || max_tile_drop > (float)g_tile_thresh) {
            spike = 1;
        }
    }

    if (g_watch_cooldown > 0) g_watch_cooldown--;
    if (spike && g_watch_spikes < WATCH_MAX_SPIKES && g_watch_cooldown == 0 && g_prev_rgba) {
        g_watch_cur_id = g_watch_spikes;
        snprintf(pbuf, sizeof pbuf, "%s/spike_%02d_before.png", g_watch_dir, g_watch_cur_id);
        rt_write_png(pbuf, g_prev_rgba, (uint32_t)w, (uint32_t)h);
        snprintf(pbuf, sizeof pbuf, "%s/spike_%02d_hit.png", g_watch_dir, g_watch_cur_id);
        rt_write_png(pbuf, rgba, (uint32_t)w, (uint32_t)h);
        g_watch_spikes++;
        g_watch_post_save = 1;
        g_watch_cooldown = 3;
    }

    if (g_watch_csv) {
        fprintf(g_watch_csv, "%" PRIu64 ",%" PRId64 ",%.3f,%.5f,%.3f,%d\n",
                fr, wm >= 0 ? wm / 1000 : -1, mean_luma, dark_pct, max_tile_drop, spike);
        if ((g_watch_frames % 30) == 0 || spike) fflush(g_watch_csv);
    }

    if (g_prev_rgba) memcpy(g_prev_rgba, rgba, nbytes);
    memcpy(g_prev_tile, cur_tile, sizeof cur_tile);
    g_prev_luma = mean_luma;
    g_prev_dark = dark_pct;
    g_have_prev = 1;
}

int agent_ctl_quit_requested(void) {
    return __atomic_load_n(&g_quit_req, __ATOMIC_ACQUIRE);
}
