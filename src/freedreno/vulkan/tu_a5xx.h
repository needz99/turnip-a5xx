/*
 * Copyright © 2026 turnip-a5xx contributors (AI-assisted bring-up)
 * SPDX-License-Identifier: MIT
 */

#ifndef TU_A5XX_H
#define TU_A5XX_H

#include "tu_common.h"

struct tu_cmd_buffer;
struct tu_device;
struct tu_image;
struct tu_image_view;
struct tu_physical_device;
struct vk_device_dispatch_table;
struct vk_device_extension_table;
struct vk_features;
struct vk_properties;
struct u_trace;

void tu_a5xx_physical_device_init(struct tu_physical_device *device);

void tu_a5xx_get_device_extensions(const struct tu_physical_device *device,
                                   struct vk_device_extension_table *ext);

void tu_a5xx_get_features(struct tu_physical_device *pdevice,
                          struct vk_features *features);

void tu_a5xx_get_properties(struct tu_physical_device *pdevice,
                            struct vk_properties *props);

bool tu_a5xx_trace_record_ts(struct u_trace *ut,
                             void *cs,
                             void *timestamps,
                             uint64_t offset_B,
                             uint32_t);

void tu_a5xx_install_device_entrypoints(struct vk_device_dispatch_table *dt);
void tu_a5xx_install_pipeline_entrypoints(struct vk_device_dispatch_table *dt);

void tu_a5xx_cmd_reset_pipeline_state(struct tu_cmd_buffer *cmd);
void tu_a5xx_cmd_invalidate_draw_cache(struct tu_cmd_buffer *cmd);
void tu_a5xx_device_finish_pipeline(struct tu_device *device);

bool tu_a5xx_rp_begin(struct tu_cmd_buffer *cmd);
void tu_a5xx_rp_flush_fallback(struct tu_cmd_buffer *cmd);
void tu_a5xx_rp_end(struct tu_cmd_buffer *cmd);
void tu_a5xx_emit_rp_clears_bypass(struct tu_cmd_buffer *cmd, uint32_t subpass_idx);
bool tu_a5xx_alloc_scratch(struct tu_cmd_buffer *cmd,
                           uint32_t size,
                           uint32_t align_bytes,
                           void **cpu_out,
                           uint64_t *iova_out);

VkResult tu_a5xx_image_init(struct tu_device *device,
                            struct tu_image *image,
                            const VkImageCreateInfo *pCreateInfo,
                            uint64_t modifier,
                            const VkSubresourceLayout *plane_layouts,
                            int id_mode);

bool tu_a5xx_emit_scaled_blit(struct tu_cmd_buffer *cmd,
                              const struct tu_image *src,
                              uint32_t slevel, uint32_t slayer, uint64_t saddr_off,
                              const struct tu_image *dst,
                              uint32_t dlevel, uint32_t dlayer, uint64_t daddr_off,
                              int32_t sx0, int32_t sy0, int32_t sx1, int32_t sy1,
                              int32_t dx0, int32_t dy0, int32_t dx1, int32_t dy1,
                              VkFilter filter);

void tu_a5xx_image_view_init(struct tu_device *device,
                             struct tu_image_view *iview,
                             const VkImageViewCreateInfo *pCreateInfo);

#endif /* TU_A5XX_H */
