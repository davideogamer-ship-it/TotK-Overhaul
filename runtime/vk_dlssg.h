// Native 2x NVIDIA DLSS-G (Frame Generation) via NVIDIA Streamline (runtime/vk_dlssg.h).
// Strictly opt-in at startup via frame_gen = dlssg (TOTK_FRAME_GEN=dlssg).
// When frame_gen != dlssg at startup, sl.interposer.dll is never loaded and all
// Vulkan proxy wrappers fall straight through to standard -lvulkan-1.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

int  vk_dlssg_wanted(void);
int  vk_dlssg_active(void);
int  vk_dlssg_running(void);
int  vk_dlssg_presented_mult(void);
void vk_dlssg_menu(int open);

int  vk_dlssg_init_pre_instance(void);
void vk_dlssg_post_device(VkPhysicalDevice phys, VkDevice dev);
void vk_dlssg_release_device(void);
void vk_dlssg_shutdown(void);

// Vulkan interposer wrappers (1-line passthrough when !vk_dlssg_wanted())
VkResult vk_dlssg_create_instance(const VkInstanceCreateInfo *ci, VkInstance *out);
void     vk_dlssg_destroy_instance(VkInstance inst);
VkResult vk_dlssg_enumerate_physical_devices(VkInstance inst, uint32_t *count, VkPhysicalDevice *devs);
VkResult vk_dlssg_create_win32_surface(VkInstance inst, void *hwnd, VkSurfaceKHR *out);
void     vk_dlssg_destroy_surface(VkInstance inst, VkSurfaceKHR surf);
VkResult vk_dlssg_create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci, VkDevice *out);
void     vk_dlssg_destroy_device(VkDevice dev);
VkResult vk_dlssg_device_wait_idle(VkDevice dev);
void     vk_dlssg_get_device_queue(VkDevice dev, uint32_t fam, uint32_t idx, VkQueue *out);
VkResult vk_dlssg_create_swapchain(VkDevice dev, const VkSwapchainCreateInfoKHR *ci, VkSwapchainKHR *out);
void     vk_dlssg_destroy_swapchain(VkDevice dev, VkSwapchainKHR sc);
VkResult vk_dlssg_get_swapchain_images(VkDevice dev, VkSwapchainKHR sc, uint32_t *n, VkImage *imgs);
VkResult vk_dlssg_acquire_next_image(VkDevice dev, VkSwapchainKHR sc, uint64_t timeout,
                                     VkSemaphore sem, VkFence fence, uint32_t *idx);
VkResult vk_dlssg_queue_present(VkQueue q, const VkPresentInfoKHR *pi);
VkResult vk_dlssg_queue_submit(VkQueue q, uint32_t count, const VkSubmitInfo *si, VkFence fence);
VkResult vk_dlssg_queue_submit2(VkQueue q, uint32_t count, const VkSubmitInfo2 *si, VkFence fence);

// Per-frame Streamline Reflex + DLSS-G hooks
void vk_dlssg_frame_begin(void);
void vk_dlssg_reflex_sleep(void);
void vk_dlssg_reflex_marker(int marker);
void vk_dlssg_tag_scene(VkCommandBuffer cb,
                        VkImage depth_img, VkImageView depth_view, VkFormat depth_fmt,
                        VkImage mv_img, VkImageView mv_view,
                        uint32_t w, uint32_t h, uint32_t ow, uint32_t oh,
                        float jx, float jy, int reset, const float *cam_rows, int depth_inverted);
void vk_dlssg_tag_hudless(VkCommandBuffer cb, VkImage src, VkImageView src_view, VkFormat fmt,
                          uint32_t level, uint32_t layer, uint32_t w, uint32_t h);

#ifdef __cplusplus
}
#endif
