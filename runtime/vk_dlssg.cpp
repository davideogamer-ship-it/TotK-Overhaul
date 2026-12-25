// Native 2x NVIDIA DLSS-G (Frame Generation) via NVIDIA Streamline (runtime/vk_dlssg.cpp).
// Strictly opt-in at startup via frame_gen = dlssg (TOTK_FRAME_GEN=dlssg).
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#endif

#include "vk_dlssg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
}

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <sl.h>
#include <sl_consts.h>
#include <sl_core_api.h>
#include <sl_core_types.h>
#include <sl_dlss_g.h>
#include <sl_helpers_vk.h>
#include <sl_pcl.h>
#include <sl_reflex.h>

static struct {
    int wanted;   // -1 = unchecked, 0 = off, 1 = dlssg selected at startup
    int sl_loaded;
    int sl_inited;
    int active;
    volatile int menu;
    HMODULE mod;
    PlatMutex lk;

    // Streamline core exports
    PFun_slInit *slInit;
    PFun_slShutdown *slShutdown;
    PFun_slIsFeatureSupported *slIsFeatureSupported;
    PFun_slGetFeatureFunction *slGetFeatureFunction;
    PFun_slGetNewFrameToken *slGetNewFrameToken;
    PFun_slSetConstants *slSetConstants;
    PFun_slSetTagForFrame *slSetTagForFrame;
    PFun_slFreeResources *slFreeResources;

    // Streamline feature functions (fetched after device creation)
    PFun_slDLSSGSetOptions *slDLSSGSetOptions;
    PFun_slDLSSGGetState *slDLSSGGetState;
    PFun_slReflexSetOptions *slReflexSetOptions;
    PFun_slReflexSleep *slReflexSleep;
    PFun_slPCLSetMarker *slPCLSetMarker;

    // Streamline Vulkan interposer exports
    PFN_vkCreateInstance p_vkCreateInstance;
    PFN_vkDestroyInstance p_vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices p_vkEnumeratePhysicalDevices;
    PFN_vkCreateWin32SurfaceKHR p_vkCreateWin32SurfaceKHR;
    PFN_vkDestroySurfaceKHR p_vkDestroySurfaceKHR;
    PFN_vkCreateDevice p_vkCreateDevice;
    PFN_vkDestroyDevice p_vkDestroyDevice;
    PFN_vkDeviceWaitIdle p_vkDeviceWaitIdle;
    PFN_vkGetDeviceQueue p_vkGetDeviceQueue;
    PFN_vkCreateSwapchainKHR p_vkCreateSwapchainKHR;
    PFN_vkDestroySwapchainKHR p_vkDestroySwapchainKHR;
    PFN_vkGetSwapchainImagesKHR p_vkGetSwapchainImagesKHR;
    PFN_vkAcquireNextImageKHR p_vkAcquireNextImageKHR;
    PFN_vkQueuePresentKHR p_vkQueuePresentKHR;
    PFN_vkQueueSubmit p_vkQueueSubmit;
    PFN_vkQueueSubmit2 p_vkQueueSubmit2;

    // Runtime state
    sl::FrameToken *rec_token;
    sl::FrameToken *ready_token;
    uint32_t frame_idx;
    int last_mode;   // -1 unset, 0 off, 1 on
    uint32_t last_status;
    uint32_t last_presented;
    int status_logged;
    int tag_logged;
    int tag_errs;
    int err_logged;
    volatile int presented_mult;
    int reflex_on;
    uint32_t present_cnt;

    // Previous frame view-projection (column-vector row-major 4x4) for clipToPrevClip
    double prev_vp[16];
    int prev_vp_ok;
    uint32_t last_w, last_h;

    // Persistent HUD-less copy image (kept in VK_IMAGE_LAYOUT_GENERAL)
    VkImage hl_img, hl_tmp;
    VmaAllocation hl_mem, hl_tmp_mem;
    VkImageView hl_view, hl_tmp_view;
    VkFormat hl_fmt;
    uint32_t hl_w, hl_h;
    int hl_inited;
    int hl_logged;

    // Persistent Depth & MotionVectors copy images (VMA-owned, never aliased/freed by NVN pools)
    VkImage dp_img, mv_img;
    VmaAllocation dp_mem, mv_mem;
    VkImageView dp_view, mv_view;
    VkFormat dp_fmt;
    uint32_t sc_w, sc_h;
    int sc_inited;
} G = {.wanted = -1, .lk = PLAT_MUTEX_INIT, .last_mode = -1};

static bool invert4x4_d(const double m[16], double inv[16]) {
    double a[4][8];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            a[r][c] = m[r * 4 + c];
            a[r][c + 4] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 4; col++) {
        int piv = col;
        double best = fabs(a[col][col]);
        for (int r = col + 1; r < 4; r++) {
            double v = fabs(a[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) return false;
        if (piv != col) {
            for (int c = 0; c < 8; c++) {
                double t = a[col][c]; a[col][c] = a[piv][c]; a[piv][c] = t;
            }
        }
        double d = a[col][col];
        for (int c = 0; c < 8; c++) a[col][c] /= d;
        for (int r = 0; r < 4; r++) {
            if (r == col) continue;
            double f = a[r][col];
            for (int c = 0; c < 8; c++) a[r][c] -= f * a[col][c];
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            inv[r * 4 + c] = a[r][c + 4];
    return true;
}

static void mul4x4_d(const double a[16], const double b[16], double out[16]) {
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += a[r * 4 + k] * b[k * 4 + c];
            out[r * 4 + c] = s;
        }
    }
}

// Convert column-vector row-major 4x4 (M * v) to Streamline row-vector row-major (v * M^T).
static sl::float4x4 to_sl_mat_transposed(const double m[16]) {
    sl::float4x4 o;
    for (int r = 0; r < 4; r++) {
        o.row[r] = sl::float4((float)m[0 * 4 + r], (float)m[1 * 4 + r],
                              (float)m[2 * 4 + r], (float)m[3 * 4 + r]);
    }
    return o;
}

static void destroy_hudless(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (G.hl_view)     { vkDestroyImageView(c->device, G.hl_view, NULL); G.hl_view = VK_NULL_HANDLE; }
    if (G.hl_img)      { vmaDestroyImage(c->vma, G.hl_img, G.hl_mem); G.hl_img = VK_NULL_HANDLE; G.hl_mem = NULL; }
    if (G.hl_tmp_view) { vkDestroyImageView(c->device, G.hl_tmp_view, NULL); G.hl_tmp_view = VK_NULL_HANDLE; }
    if (G.hl_tmp)      { vmaDestroyImage(c->vma, G.hl_tmp, G.hl_tmp_mem); G.hl_tmp = VK_NULL_HANDLE; G.hl_tmp_mem = NULL; }
    G.hl_w = G.hl_h = 0;
    G.hl_fmt = VK_FORMAT_UNDEFINED;
    G.hl_inited = 0;
}

static int ensure_hudless(uint32_t w, uint32_t h, VkFormat fmt, int need_tmp) {
    if (G.hl_img && G.hl_w == w && G.hl_h == h && G.hl_fmt == fmt && (!need_tmp || G.hl_tmp)) return 1;
    VkCtx *c = vk_ctx();
    if (!c || !c->vma) return 0;
    if (G.hl_img || G.hl_tmp) {
        vk_queue_lock();
        vk_dlssg_device_wait_idle(c->device);
        vk_queue_unlock();
        destroy_hudless();
    }
    VmaAllocationCreateInfo aci = {.usage = VMA_MEMORY_USAGE_GPU_ONLY};
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vmaCreateImage(c->vma, &ici, &aci, &G.hl_img, &G.hl_mem, NULL) != VK_SUCCESS) {
        destroy_hudless();
        return 0;
    }
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = G.hl_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(c->device, &vci, NULL, &G.hl_view) != VK_SUCCESS) {
        destroy_hudless();
        return 0;
    }
    if (need_tmp) {
        VkImageCreateInfo tci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .extent = {w, h, 1},
            .mipLevels = 1, .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        if (vmaCreateImage(c->vma, &tci, &aci, &G.hl_tmp, &G.hl_tmp_mem, NULL) != VK_SUCCESS) {
            destroy_hudless();
            return 0;
        }
        VkImageViewCreateInfo tvci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = G.hl_tmp,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R16G16B16A16_SFLOAT,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        if (vkCreateImageView(c->device, &tvci, NULL, &G.hl_tmp_view) != VK_SUCCESS) {
            destroy_hudless();
            return 0;
        }
    }
    G.hl_w = w; G.hl_h = h; G.hl_fmt = fmt; G.hl_inited = 0;
    return 1;
}

static void destroy_scene_copies(void) {
    VkCtx *c = vk_ctx();
    if (!c) return;
    if (G.dp_view) { vkDestroyImageView(c->device, G.dp_view, NULL); G.dp_view = VK_NULL_HANDLE; }
    if (G.dp_img)  { vmaDestroyImage(c->vma, G.dp_img, G.dp_mem); G.dp_img = VK_NULL_HANDLE; G.dp_mem = NULL; }
    if (G.mv_view) { vkDestroyImageView(c->device, G.mv_view, NULL); G.mv_view = VK_NULL_HANDLE; }
    if (G.mv_img)  { vmaDestroyImage(c->vma, G.mv_img, G.mv_mem); G.mv_img = VK_NULL_HANDLE; G.mv_mem = NULL; }
    G.sc_w = G.sc_h = 0;
    G.dp_fmt = VK_FORMAT_UNDEFINED;
    G.sc_inited = 0;
}

static int ensure_scene_copies(uint32_t w, uint32_t h, VkFormat depth_fmt) {
    if (G.dp_img && G.mv_img && G.sc_w == w && G.sc_h == h && G.dp_fmt == depth_fmt) return 1;
    VkCtx *c = vk_ctx();
    if (!c || !c->vma) return 0;
    if (G.dp_img || G.mv_img) {
        vk_queue_lock();
        vk_dlssg_device_wait_idle(c->device);
        vk_queue_unlock();
        destroy_scene_copies();
    }
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};

    VkImageCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = depth_fmt,
        .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vmaCreateImage(c->vma, &dci, &ai, &G.dp_img, &G.dp_mem, NULL) != VK_SUCCESS) {
        destroy_scene_copies();
        return 0;
    }
    VkImageViewCreateInfo dvci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = G.dp_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = depth_fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(c->device, &dvci, NULL, &G.dp_view) != VK_SUCCESS) {
        destroy_scene_copies();
        return 0;
    }

    VkImageCreateInfo mci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R16G16_SFLOAT,
        .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vmaCreateImage(c->vma, &mci, &ai, &G.mv_img, &G.mv_mem, NULL) != VK_SUCCESS) {
        destroy_scene_copies();
        return 0;
    }
    VkImageViewCreateInfo mvci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = G.mv_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R16G16_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(c->device, &mvci, NULL, &G.mv_view) != VK_SUCCESS) {
        destroy_scene_copies();
        return 0;
    }

    G.sc_w = w; G.sc_h = h; G.dp_fmt = depth_fmt; G.sc_inited = 0;
    return 1;
}

extern "C" int vk_dlssg_wanted(void) {
    const char *v = cfg_value("TOTK_FRAME_GEN");
    return (v && !strcmp(v, "dlssg")) ? 1 : 0;
}

extern "C" int vk_dlssg_active(void) { return G.active; }

extern "C" int vk_dlssg_running(void) {
    if (!G.active) return 0;
    const char *v = cfg_value("TOTK_FRAME_GEN");
    if (!v || strcmp(v, "dlssg") != 0) return 0;
    return !__atomic_load_n(&G.menu, __ATOMIC_RELAXED);
}

extern "C" int vk_dlssg_presented_mult(void) {
    int m = __atomic_load_n(&G.presented_mult, __ATOMIC_RELAXED);
    return m > 1 ? m : 1;
}

extern "C" void vk_dlssg_menu(int open) {
    __atomic_store_n(&G.menu, open, __ATOMIC_RELAXED);
}

extern "C" int vk_dlssg_init_pre_instance(void) {
    const char *no_sl = cfg_get("TOTK_NO_STREAMLINE");
    if ((no_sl && !strcmp(no_sl, "1")) || G.sl_loaded) return G.sl_inited;
    G.sl_loaded = 1;

    wchar_t wdir[PLAT_PATH_MAX];
    if (!plat_exe_dir_wide(wdir, PLAT_PATH_MAX)) {
        rt_log("dlssg: cannot resolve executable directory");
        return 0;
    }
    wchar_t dll_path[PLAT_PATH_MAX + 64];
    swprintf(dll_path, PLAT_PATH_MAX + 64, L"%ls\\sl.interposer.dll", wdir);
    G.mod = LoadLibraryW(dll_path);
    if (!G.mod) {
        rt_log("dlssg: failed to load %ls (err=%lu); DLSS-G off", dll_path, (unsigned long)GetLastError());
        return 0;
    }

#define LOAD_SYM(dst, name) G.dst = (decltype(G.dst))GetProcAddress(G.mod, name)
    LOAD_SYM(slInit, "slInit");
    LOAD_SYM(slShutdown, "slShutdown");
    LOAD_SYM(slIsFeatureSupported, "slIsFeatureSupported");
    LOAD_SYM(slGetFeatureFunction, "slGetFeatureFunction");
    LOAD_SYM(slGetNewFrameToken, "slGetNewFrameToken");
    LOAD_SYM(slSetConstants, "slSetConstants");
    LOAD_SYM(slSetTagForFrame, "slSetTagForFrame");
    LOAD_SYM(slFreeResources, "slFreeResources");

    LOAD_SYM(p_vkCreateInstance, "vkCreateInstance");
    LOAD_SYM(p_vkDestroyInstance, "vkDestroyInstance");
    LOAD_SYM(p_vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
    LOAD_SYM(p_vkCreateWin32SurfaceKHR, "vkCreateWin32SurfaceKHR");
    LOAD_SYM(p_vkDestroySurfaceKHR, "vkDestroySurfaceKHR");
    LOAD_SYM(p_vkCreateDevice, "vkCreateDevice");
    LOAD_SYM(p_vkDestroyDevice, "vkDestroyDevice");
    LOAD_SYM(p_vkDeviceWaitIdle, "vkDeviceWaitIdle");
    LOAD_SYM(p_vkGetDeviceQueue, "vkGetDeviceQueue");
    LOAD_SYM(p_vkCreateSwapchainKHR, "vkCreateSwapchainKHR");
    LOAD_SYM(p_vkDestroySwapchainKHR, "vkDestroySwapchainKHR");
    LOAD_SYM(p_vkGetSwapchainImagesKHR, "vkGetSwapchainImagesKHR");
    LOAD_SYM(p_vkAcquireNextImageKHR, "vkAcquireNextImageKHR");
    LOAD_SYM(p_vkQueuePresentKHR, "vkQueuePresentKHR");
    LOAD_SYM(p_vkQueueSubmit, "vkQueueSubmit");
    LOAD_SYM(p_vkQueueSubmit2, "vkQueueSubmit2");
#undef LOAD_SYM

    if (!G.slInit || !G.slShutdown || !G.slIsFeatureSupported || !G.slGetFeatureFunction ||
        !G.slGetNewFrameToken || !G.slSetConstants || !G.slSetTagForFrame || !G.slFreeResources ||
        !G.p_vkCreateInstance || !G.p_vkEnumeratePhysicalDevices || !G.p_vkCreateDevice ||
        !G.p_vkCreateSwapchainKHR || !G.p_vkQueuePresentKHR) {
        rt_log("dlssg: sl.interposer.dll missing required exports; DLSS-G off");
        FreeLibrary(G.mod); G.mod = NULL;
        return 0;
    }

    const wchar_t *plugin_paths[] = {wdir};
    const sl::Feature feats[] = {sl::kFeatureReflex, sl::kFeaturePCL, sl::kFeatureDLSS_G};
    sl::Preferences pref{};
    const char *sl_v = cfg_get("TOTK_SL_VERBOSE");
    pref.showConsole = false;
    pref.logLevel = (sl_v && !strcmp(sl_v, "1")) ? sl::LogLevel::eVerbose : sl::LogLevel::eDefault;
    pref.pathsToPlugins = plugin_paths;
    pref.numPathsToPlugins = 1;
    pref.pathToLogsAndData = wdir;
    pref.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    pref.featuresToLoad = feats;
    pref.numFeaturesToLoad = 3;
    pref.applicationId = 231313132;
    pref.renderAPI = sl::RenderAPI::eVulkan;

    sl::Result r = G.slInit(pref, sl::kSDKVersion);
    if (r != sl::Result::eOk) {
        rt_log("dlssg: slInit failed (%d); DLSS-G off", (int)r);
        FreeLibrary(G.mod); G.mod = NULL;
        return 0;
    }
    G.sl_inited = 1;
    rt_log("dlssg: Streamline SDK v%u.%u.%u initialized (Vulkan interposer active)",
           (unsigned)SL_VERSION_MAJOR, (unsigned)SL_VERSION_MINOR, (unsigned)SL_VERSION_PATCH);
    return 1;
}

extern "C" void vk_dlssg_post_device(VkPhysicalDevice phys, VkDevice dev) {
    (void)dev;
    if (!G.sl_inited) return;

    sl::AdapterInfo adapter{};
    adapter.vkPhysicalDevice = (void *)phys;
    sl::Result r_fg = G.slIsFeatureSupported(sl::kFeatureDLSS_G, adapter);
    sl::Result r_rf = G.slIsFeatureSupported(sl::kFeatureReflex, adapter);
    if (r_fg != sl::Result::eOk) {
        rt_log("dlssg: DLSS-G not supported on this GPU/OS (res=%d; HAGS required on Windows)", (int)r_fg);
        return;
    }

    void *fn = NULL;
    if (G.slGetFeatureFunction(sl::kFeatureDLSS_G, "slDLSSGSetOptions", fn) == sl::Result::eOk)
        G.slDLSSGSetOptions = (PFun_slDLSSGSetOptions *)fn;
    fn = NULL;
    if (G.slGetFeatureFunction(sl::kFeatureDLSS_G, "slDLSSGGetState", fn) == sl::Result::eOk)
        G.slDLSSGGetState = (PFun_slDLSSGGetState *)fn;
    fn = NULL;
    if (G.slGetFeatureFunction(sl::kFeatureReflex, "slReflexSetOptions", fn) == sl::Result::eOk)
        G.slReflexSetOptions = (PFun_slReflexSetOptions *)fn;
    fn = NULL;
    if (G.slGetFeatureFunction(sl::kFeatureReflex, "slReflexSleep", fn) == sl::Result::eOk)
        G.slReflexSleep = (PFun_slReflexSleep *)fn;
    fn = NULL;
    if (G.slGetFeatureFunction(sl::kFeaturePCL, "slPCLSetMarker", fn) == sl::Result::eOk)
        G.slPCLSetMarker = (PFun_slPCLSetMarker *)fn;

    if (!G.slDLSSGSetOptions || !G.slDLSSGGetState) {
        rt_log("dlssg: failed to resolve slDLSSGSetOptions/slDLSSGGetState");
        return;
    }

    G.reflex_on = 0;
    G.active = 1;
    rt_log("dlssg: native 2x DLSS-G ready (Reflex=%d, live toggle enabled)", (int)(r_rf == sl::Result::eOk));
}

extern "C" void vk_dlssg_release_device(void) {
    if (!G.sl_inited) return;
    plat_mutex_lock(&G.lk);
    int was_active = G.active;
    G.active = 0;
    G.rec_token = nullptr;
    G.ready_token = nullptr;
    plat_mutex_unlock(&G.lk);
    destroy_hudless();
    destroy_scene_copies();
    if (was_active && G.slFreeResources) {
        sl::ViewportHandle vp(0);
        G.slFreeResources(sl::kFeatureDLSS_G, vp);
    }
}

extern "C" void vk_dlssg_shutdown(void) {
    if (!G.sl_inited) return;
    vk_dlssg_release_device();
    if (G.slShutdown) G.slShutdown();
    G.sl_inited = 0;
}

// ---- Vulkan interposer wrappers ----
extern "C" VkResult vk_dlssg_create_instance(const VkInstanceCreateInfo *ci, VkInstance *out) {
    return (G.sl_inited && G.p_vkCreateInstance) ? G.p_vkCreateInstance(ci, NULL, out) : vkCreateInstance(ci, NULL, out);
}
extern "C" void vk_dlssg_destroy_instance(VkInstance inst) {
    if (G.sl_inited && G.p_vkDestroyInstance) G.p_vkDestroyInstance(inst, NULL);
    else vkDestroyInstance(inst, NULL);
}
extern "C" VkResult vk_dlssg_enumerate_physical_devices(VkInstance inst, uint32_t *count, VkPhysicalDevice *devs) {
    return (G.sl_inited && G.p_vkEnumeratePhysicalDevices) ? G.p_vkEnumeratePhysicalDevices(inst, count, devs)
                                                           : vkEnumeratePhysicalDevices(inst, count, devs);
}
extern "C" VkResult vk_dlssg_create_win32_surface(VkInstance inst, void *hwnd, VkSurfaceKHR *out) {
    if (G.sl_inited && G.p_vkCreateWin32SurfaceKHR && hwnd) {
        VkWin32SurfaceCreateInfoKHR ci = {VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
        ci.hinstance = GetModuleHandleW(NULL);
        ci.hwnd = (HWND)hwnd;
        return G.p_vkCreateWin32SurfaceKHR(inst, &ci, NULL, out);
    }
    return VK_ERROR_EXTENSION_NOT_PRESENT;
}
extern "C" void vk_dlssg_destroy_surface(VkInstance inst, VkSurfaceKHR surf) {
    if (G.sl_inited && G.p_vkDestroySurfaceKHR) G.p_vkDestroySurfaceKHR(inst, surf, NULL);
    else vkDestroySurfaceKHR(inst, surf, NULL);
}
extern "C" VkResult vk_dlssg_create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci, VkDevice *out) {
    return (G.sl_inited && G.p_vkCreateDevice) ? G.p_vkCreateDevice(phys, ci, NULL, out) : vkCreateDevice(phys, ci, NULL, out);
}
extern "C" void vk_dlssg_destroy_device(VkDevice dev) {
    if (G.sl_inited && G.p_vkDestroyDevice) G.p_vkDestroyDevice(dev, NULL);
    else vkDestroyDevice(dev, NULL);
}
extern "C" VkResult vk_dlssg_device_wait_idle(VkDevice dev) {
    return (G.sl_inited && G.p_vkDeviceWaitIdle) ? G.p_vkDeviceWaitIdle(dev) : vkDeviceWaitIdle(dev);
}
extern "C" void vk_dlssg_get_device_queue(VkDevice dev, uint32_t fam, uint32_t idx, VkQueue *out) {
    if (G.sl_inited && G.p_vkGetDeviceQueue) G.p_vkGetDeviceQueue(dev, fam, idx, out);
    else vkGetDeviceQueue(dev, fam, idx, out);
}
extern "C" VkResult vk_dlssg_create_swapchain(VkDevice dev, const VkSwapchainCreateInfoKHR *ci, VkSwapchainKHR *out) {
    return (G.sl_inited && G.p_vkCreateSwapchainKHR) ? G.p_vkCreateSwapchainKHR(dev, ci, NULL, out)
                                                     : vkCreateSwapchainKHR(dev, ci, NULL, out);
}
extern "C" void vk_dlssg_destroy_swapchain(VkDevice dev, VkSwapchainKHR sc) {
    if (G.active && G.slFreeResources) {
        sl::ViewportHandle vp(0);
        G.slFreeResources(sl::kFeatureDLSS_G, vp);
    }
    G.last_mode = -1;
    G.present_cnt = 0;
    __atomic_store_n(&G.presented_mult, 1, __ATOMIC_RELAXED);
    if (G.sl_inited && G.p_vkDestroySwapchainKHR) G.p_vkDestroySwapchainKHR(dev, sc, NULL);
    else vkDestroySwapchainKHR(dev, sc, NULL);
}
extern "C" VkResult vk_dlssg_get_swapchain_images(VkDevice dev, VkSwapchainKHR sc, uint32_t *n, VkImage *imgs) {
    return (G.sl_inited && G.p_vkGetSwapchainImagesKHR) ? G.p_vkGetSwapchainImagesKHR(dev, sc, n, imgs)
                                                        : vkGetSwapchainImagesKHR(dev, sc, n, imgs);
}
extern "C" VkResult vk_dlssg_acquire_next_image(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout,
                                                VkSemaphore sem, VkFence fence, uint32_t *idx) {
    return (G.sl_inited && G.p_vkAcquireNextImageKHR) ? G.p_vkAcquireNextImageKHR(dev, sc, timeout, sem, fence, idx)
                                                      : vkAcquireNextImageKHR(dev, sc, timeout, sem, fence, idx);
}
static void on_api_error(const sl::APIError &e) {
    if (!G.err_logged) {
        G.err_logged = 1;
        rt_log("dlssg: API error vkRes=%d", (int)e.vkRes);
    }
}

extern "C" VkResult vk_dlssg_queue_present(VkQueue q, const VkPresentInfoKHR *pi) {
    if (!(G.sl_inited && G.p_vkQueuePresentKHR)) return vkQueuePresentKHR(q, pi);

    if (G.active) {
        int want_on = vk_dlssg_running();
        if (want_on != G.last_mode) {
            if (G.slReflexSetOptions && want_on != G.reflex_on) {
                sl::ReflexOptions ro{};
                ro.mode = want_on ? sl::ReflexMode::eLowLatencyWithBoost : sl::ReflexMode::eOff;
                G.slReflexSetOptions(ro);
                G.reflex_on = want_on;
            }
            sl::ViewportHandle vp(0);
            sl::DLSSGOptions opt{};
            opt.mode = want_on ? sl::DLSSGMode::eOn : sl::DLSSGMode::eOff;
            opt.numFramesToGenerate = 1;
            opt.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
            opt.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockNoClientQueues;
            opt.onErrorCallback = on_api_error;
            sl::Result sr = G.slDLSSGSetOptions(vp, opt);
            G.last_mode = want_on;
            G.present_cnt = 0;
            if (!want_on) __atomic_store_n(&G.presented_mult, 1, __ATOMIC_RELAXED);
            rt_log("dlssg: mode=%s (res=%d)", want_on ? "ON (2x)" : "OFF", (int)sr);
        }
    }

    VkResult r = G.p_vkQueuePresentKHR(q, pi);

    if (G.active && G.last_mode == 1 && G.slDLSSGGetState) {
        uint32_t pc = ++G.present_cnt;
        if (pc == 1 || pc == 5 || pc == 30 || (pc % 120) == 0) {
            sl::ViewportHandle vp(0);
            sl::DLSSGOptions opt{};
            opt.mode = sl::DLSSGMode::eOn;
            opt.numFramesToGenerate = 1;
            opt.flags = sl::DLSSGFlags::eRetainResourcesWhenOff;
            opt.queueParallelismMode = sl::DLSSGQueueParallelismMode::eBlockNoClientQueues;
            opt.onErrorCallback = on_api_error;
            sl::DLSSGState st{};
            G.slDLSSGGetState(vp, st, &opt);
            int mult = (st.numFramesActuallyPresented >= 2) ? (int)st.numFramesActuallyPresented : 1;
            __atomic_store_n(&G.presented_mult, mult, __ATOMIC_RELAXED);
            if (!G.status_logged || pc == 5 || (uint32_t)st.status != G.last_status ||
                st.numFramesActuallyPresented != G.last_presented) {
                G.status_logged = 1;
                G.last_status = (uint32_t)st.status;
                G.last_presented = st.numFramesActuallyPresented;
                rt_log("dlssg: state status=0x%x presented=%u maxGen=%u vram=%.1f MiB",
                       (unsigned)st.status, st.numFramesActuallyPresented,
                       st.numFramesToGenerateMax, (double)st.estimatedVRAMUsageInBytes / (1024.0 * 1024.0));
            }
        }
    }
    return r;
}
extern "C" VkResult vk_dlssg_queue_submit(VkQueue q, uint32_t count, const VkSubmitInfo *si, VkFence fence) {
    return (G.sl_inited && G.p_vkQueueSubmit) ? G.p_vkQueueSubmit(q, count, si, fence) : vkQueueSubmit(q, count, si, fence);
}
extern "C" VkResult vk_dlssg_queue_submit2(VkQueue q, uint32_t count, const VkSubmitInfo2 *si, VkFence fence) {
    return (G.sl_inited && G.p_vkQueueSubmit2) ? G.p_vkQueueSubmit2(q, count, si, fence) : vkQueueSubmit2(q, count, si, fence);
}

// ---- Per-frame hooks ----
extern "C" void vk_dlssg_frame_begin(void) {
    if (!G.active) return;
    plat_mutex_lock(&G.lk);
    uint32_t idx = ++G.frame_idx;
    sl::FrameToken *tok = NULL;
    if (G.slGetNewFrameToken(tok, &idx) == sl::Result::eOk && tok) {
        G.rec_token = tok;
    }
    plat_mutex_unlock(&G.lk);
}

extern "C" void vk_dlssg_reflex_sleep(void) {
    if (!G.active || !G.slReflexSleep) return;
    plat_mutex_lock(&G.lk);
    sl::FrameToken *tok = G.rec_token;
    plat_mutex_unlock(&G.lk);
    if (tok) G.slReflexSleep(*tok);
}

extern "C" void vk_dlssg_reflex_marker(int marker) {
    if (!G.active || !G.slPCLSetMarker) return;
    if (marker < 0 || marker > 5) return;
    plat_mutex_lock(&G.lk);
    sl::FrameToken *tok = (marker == 4 || marker == 5)
                              ? (G.ready_token ? G.ready_token : G.rec_token)
                              : G.rec_token;
    plat_mutex_unlock(&G.lk);
    if (tok) G.slPCLSetMarker((sl::PCLMarker)marker, *tok);
}

extern "C" void vk_dlssg_tag_scene(VkCommandBuffer cb,
                                   VkImage depth_img, VkImageView depth_view, VkFormat depth_fmt,
                                   VkImage mv_img, VkImageView mv_view,
                                   uint32_t w, uint32_t h, uint32_t ow, uint32_t oh,
                                   float jx, float jy, int reset, const float *cam_rows, int depth_inverted) {
    (void)ow; (void)oh;
    if (!G.active || !cam_rows) return;
    plat_mutex_lock(&G.lk);
    sl::FrameToken *tok = G.rec_token;
    plat_mutex_unlock(&G.lk);
    if (!tok) return;

    // TotK c4 camera block:
    // rows 0..2: view (right, up, back; .w = translation)
    // rows 3..6: view-projection (row-major for column vectors)
    // rows 7..10: projection (row-major for column vectors)
    double cur_vp[16], cur_p[16], inv_vp[16], inv_p[16];
    for (int i = 0; i < 16; i++) {
        cur_vp[i] = (double)cam_rows[12 + i];
        cur_p[i]  = (double)cam_rows[28 + i];
    }
    int size_changed = (G.last_w != w || G.last_h != h);
    if (size_changed) {
        G.last_w = w;
        G.last_h = h;
        G.prev_vp_ok = 0;
    }

    double clip_to_prev[16], prev_to_clip[16];
    bool ok_p = invert4x4_d(cur_p, inv_p);
    bool ok_vp = invert4x4_d(cur_vp, inv_vp);
    bool ok_prev = false;
    if (ok_vp && G.prev_vp_ok && !reset && !size_changed) {
        mul4x4_d(G.prev_vp, inv_vp, clip_to_prev);
        ok_prev = invert4x4_d(clip_to_prev, prev_to_clip);
    }
    if (!ok_prev) {
        memset(clip_to_prev, 0, sizeof clip_to_prev);
        memset(prev_to_clip, 0, sizeof prev_to_clip);
        for (int i = 0; i < 4; i++) clip_to_prev[i * 4 + i] = prev_to_clip[i * 4 + i] = 1.0;
    }
    memcpy(G.prev_vp, cur_vp, sizeof G.prev_vp);
    G.prev_vp_ok = 1;

    // Camera basis & world position from view matrix rows 0..2
    float rx = cam_rows[0], ry = cam_rows[1], rz = cam_rows[2], tx = cam_rows[3];
    float ux = cam_rows[4], uy = cam_rows[5], uz = cam_rows[6], ty = cam_rows[7];
    float bx = cam_rows[8], by = cam_rows[9], bz = cam_rows[10], tz = cam_rows[11];
    float px = -(rx * tx + ux * ty + bx * tz);
    float py = -(ry * tx + uy * ty + by * tz);
    float pz = -(rz * tx + uz * ty + bz * tz);

    float proj_y = fabsf(cam_rows[33]);
    float fov_y = (proj_y > 1e-4f) ? (2.0f * atanf(1.0f / proj_y)) : 0.8727f;

    sl::Constants c{};
    c.cameraViewToClip = to_sl_mat_transposed(cur_p);
    if (ok_p) c.clipToCameraView = to_sl_mat_transposed(inv_p);
    c.clipToPrevClip = to_sl_mat_transposed(clip_to_prev);
    c.prevClipToClip = to_sl_mat_transposed(prev_to_clip);
    c.jitterOffset = sl::float2(jx, jy);
    c.mvecScale = sl::float2(w ? (1.0f / (float)w) : 1.0f, h ? (1.0f / (float)h) : 1.0f);
    c.cameraPinholeOffset = sl::float2(0.0f, 0.0f);
    c.cameraPos = sl::float3(px, py, pz);
    c.cameraRight = sl::float3(rx, ry, rz);
    c.cameraUp = sl::float3(ux, uy, uz);
    c.cameraFwd = sl::float3(-bx, -by, -bz);
    c.cameraNear = 0.1f;
    c.cameraFar = 25000.0f;
    c.cameraFOV = fov_y;
    c.cameraAspectRatio = (h > 0) ? ((float)w / (float)h) : (16.0f / 9.0f);
    c.depthInverted = depth_inverted ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.cameraMotionIncluded = sl::Boolean::eTrue;
    c.motionVectors3D = sl::Boolean::eFalse;
    c.reset = (reset || !ok_prev || size_changed) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
    c.orthographicProjection = sl::Boolean::eFalse;
    c.motionVectorsDilated = sl::Boolean::eFalse;
    c.motionVectorsJittered = sl::Boolean::eFalse;

    if (!ensure_scene_copies(w, h, depth_fmt)) return;

    if (!G.sc_inited) {
        VkImageMemoryBarrier2 ib[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = G.dp_img,
                .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = G.mv_img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            },
        };
        VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = ib};
        vkCmdPipelineBarrier2(cb, &dep);
        G.sc_inited = 1;
    }

    VkImageCopy ic_d = {
        .srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
        .dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
        .extent = {w, h, 1},
    };
    vkCmdCopyImage(cb, depth_img, VK_IMAGE_LAYOUT_GENERAL, G.dp_img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic_d);

    VkImageCopy ic_m = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .extent = {w, h, 1},
    };
    vkCmdCopyImage(cb, mv_img, VK_IMAGE_LAYOUT_GENERAL, G.mv_img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic_m);

    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
    };
    VkDependencyInfo dep_after = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep_after);

    sl::ViewportHandle vp(0);
    sl::Result rc = G.slSetConstants(c, *tok, vp);

    sl::Resource r_depth(sl::ResourceType::eTex2d, (void *)G.dp_img, nullptr, (void *)G.dp_view, (uint32_t)VK_IMAGE_LAYOUT_GENERAL);
    r_depth.width = w; r_depth.height = h; r_depth.nativeFormat = (uint32_t)depth_fmt;
    r_depth.mipLevels = 1; r_depth.arrayLayers = 1;
    r_depth.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;

    sl::Resource r_mv(sl::ResourceType::eTex2d, (void *)G.mv_img, nullptr, (void *)G.mv_view, (uint32_t)VK_IMAGE_LAYOUT_GENERAL);
    r_mv.width = w; r_mv.height = h; r_mv.nativeFormat = (uint32_t)VK_FORMAT_R16G16_SFLOAT;
    r_mv.mipLevels = 1; r_mv.arrayLayers = 1;
    r_mv.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    sl::Extent ext{0, 0, w, h};
    sl::ResourceTag tags[2] = {
        sl::ResourceTag(&r_depth, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, &ext),
        sl::ResourceTag(&r_mv, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, &ext),
    };
    sl::Result rt = G.slSetTagForFrame(*tok, vp, tags, 2, (sl::CommandBuffer *)cb);

    plat_mutex_lock(&G.lk);
    G.ready_token = tok;
    plat_mutex_unlock(&G.lk);

    if (!G.tag_logged || ((rc != sl::Result::eOk || rt != sl::Result::eOk) && G.tag_errs < 5)) {
        G.tag_logged = 1;
        if (rc != sl::Result::eOk || rt != sl::Result::eOk) G.tag_errs++;
        rt_log("dlssg: tag_scene %ux%u setConsts=%d setTags=%d depthFmt=%d inv=%d",
               w, h, (int)rc, (int)rt, (int)depth_fmt, depth_inverted);
    }
}

extern "C" void vk_dlssg_tag_hudless(VkCommandBuffer cb, VkImage src, VkImageView src_view, VkFormat fmt,
                                     uint32_t level, uint32_t layer, uint32_t w, uint32_t h) {
    if (!G.active || !src || !w || !h) return;
    plat_mutex_lock(&G.lk);
    sl::FrameToken *tok = G.rec_token;
    plat_mutex_unlock(&G.lk);
    if (!tok) return;

    int hdr = vk_hdr_active();
    VkFormat dst_fmt = hdr ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    if (hdr && !src_view) return;
    if (!ensure_hudless(w, h, dst_fmt, hdr)) return;

    if (!G.hl_inited) {
        VkImageMemoryBarrier2 ib[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = G.hl_img,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = G.hl_tmp,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            },
        };
        VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                .imageMemoryBarrierCount = (hdr && G.hl_tmp) ? 2u : 1u,
                                .pImageMemoryBarriers = ib};
        vkCmdPipelineBarrier2(cb, &dep);
        G.hl_inited = 1;
    }

    if (hdr) {
        int decode = (fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_UNORM);
        if (!vk_hdr_encode_to(cb, src_view, G.hl_tmp_view, w, h, decode)) return;
        VkMemoryBarrier2 mb_enc = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
        };
        VkDependencyInfo dep_enc = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb_enc};
        vkCmdPipelineBarrier2(cb, &dep_enc);
        VkImageBlit bl = {
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
        };
        vkCmdBlitImage(cb, G.hl_tmp, VK_IMAGE_LAYOUT_GENERAL, G.hl_img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    } else if (fmt == dst_fmt) {
        VkImageCopy ic = {
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .extent = {w, h, 1},
        };
        vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, G.hl_img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
    } else {
        VkImageBlit bl = {
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1},
            .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
        };
        vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, G.hl_img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    }

    VkMemoryBarrier2 mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
    };
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep);

    sl::ViewportHandle vp(0);
    sl::Resource r_hl(sl::ResourceType::eTex2d, (void *)G.hl_img, nullptr, (void *)G.hl_view, (uint32_t)VK_IMAGE_LAYOUT_GENERAL);
    r_hl.width = w; r_hl.height = h; r_hl.nativeFormat = (uint32_t)dst_fmt;
    r_hl.mipLevels = 1; r_hl.arrayLayers = 1;
    r_hl.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    sl::Extent ext{0, 0, w, h};
    sl::ResourceTag tag(&r_hl, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, &ext);
    sl::Result hr = G.slSetTagForFrame(*tok, vp, &tag, 1, (sl::CommandBuffer *)cb);
    if (!G.hl_logged) {
        G.hl_logged = 1;
        rt_log("dlssg: tag_hudless %ux%u fmt=%d hdr=%d res=%d", w, h, (int)dst_fmt, hdr, (int)hr);
    }
}

#else
extern "C" int vk_dlssg_wanted(void) { return 0; }
extern "C" int vk_dlssg_active(void) { return 0; }
extern "C" int vk_dlssg_running(void) { return 0; }
extern "C" int vk_dlssg_presented_mult(void) { return 1; }
extern "C" void vk_dlssg_menu(int open) { (void)open; }
extern "C" int vk_dlssg_init_pre_instance(void) { return 0; }
extern "C" void vk_dlssg_post_device(VkPhysicalDevice phys, VkDevice dev) { (void)phys; (void)dev; }
extern "C" void vk_dlssg_release_device(void) {}
extern "C" void vk_dlssg_shutdown(void) {}
extern "C" VkResult vk_dlssg_create_instance(const VkInstanceCreateInfo *ci, VkInstance *out) { return vkCreateInstance(ci, NULL, out); }
extern "C" void vk_dlssg_destroy_instance(VkInstance inst) { vkDestroyInstance(inst, NULL); }
extern "C" VkResult vk_dlssg_enumerate_physical_devices(VkInstance inst, uint32_t *count, VkPhysicalDevice *devs) { return vkEnumeratePhysicalDevices(inst, count, devs); }
extern "C" VkResult vk_dlssg_create_win32_surface(VkInstance inst, void *hwnd, VkSurfaceKHR *out) { (void)inst; (void)hwnd; (void)out; return VK_ERROR_EXTENSION_NOT_PRESENT; }
extern "C" void vk_dlssg_destroy_surface(VkInstance inst, VkSurfaceKHR surf) { vkDestroySurfaceKHR(inst, surf, NULL); }
extern "C" VkResult vk_dlssg_create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci, VkDevice *out) { return vkCreateDevice(phys, ci, NULL, out); }
extern "C" void vk_dlssg_destroy_device(VkDevice dev) { vkDestroyDevice(dev, NULL); }
extern "C" VkResult vk_dlssg_device_wait_idle(VkDevice dev) { return vkDeviceWaitIdle(dev); }
extern "C" void vk_dlssg_get_device_queue(VkDevice dev, uint32_t fam, uint32_t idx, VkQueue *out) { vkGetDeviceQueue(dev, fam, idx, out); }
extern "C" VkResult vk_dlssg_create_swapchain(VkDevice dev, const VkSwapchainCreateInfoKHR *ci, VkSwapchainKHR *out) { return vkCreateSwapchainKHR(dev, ci, NULL, out); }
extern "C" void vk_dlssg_destroy_swapchain(VkDevice dev, VkSwapchainKHR sc) { vkDestroySwapchainKHR(dev, sc, NULL); }
extern "C" VkResult vk_dlssg_get_swapchain_images(VkDevice dev, VkSwapchainKHR sc, uint32_t *n, VkImage *imgs) { return vkGetSwapchainImagesKHR(dev, sc, n, imgs); }
extern "C" VkResult vk_dlssg_acquire_next_image(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t *idx) { return vkAcquireNextImageKHR(dev, sc, timeout, sem, fence, idx); }
extern "C" VkResult vk_dlssg_queue_present(VkQueue q, const VkPresentInfoKHR *pi) { return vkQueuePresentKHR(q, pi); }
extern "C" VkResult vk_dlssg_queue_submit(VkQueue q, uint32_t count, const VkSubmitInfo *si, VkFence fence) { return vkQueueSubmit(q, count, si, fence); }
extern "C" VkResult vk_dlssg_queue_submit2(VkQueue q, uint32_t count, const VkSubmitInfo2 *si, VkFence fence) { return vkQueueSubmit2(q, count, si, fence); }
extern "C" void vk_dlssg_frame_begin(void) {}
extern "C" void vk_dlssg_reflex_sleep(void) {}
extern "C" void vk_dlssg_reflex_marker(int marker) { (void)marker; }
extern "C" void vk_dlssg_tag_scene(VkCommandBuffer cb, VkImage depth_img, VkImageView depth_view, VkFormat depth_fmt, VkImage mv_img, VkImageView mv_view, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, float jx, float jy, int reset, const float *cam_rows, int depth_inverted) { (void)cb;(void)depth_img;(void)depth_view;(void)depth_fmt;(void)mv_img;(void)mv_view;(void)w;(void)h;(void)ow;(void)oh;(void)jx;(void)jy;(void)reset;(void)cam_rows;(void)depth_inverted; }
extern "C" void vk_dlssg_tag_hudless(VkCommandBuffer cb, VkImage src, VkImageView src_view, VkFormat fmt, uint32_t level, uint32_t layer, uint32_t w, uint32_t h) { (void)cb;(void)src;(void)src_view;(void)fmt;(void)level;(void)layer;(void)w;(void)h; }
#endif
