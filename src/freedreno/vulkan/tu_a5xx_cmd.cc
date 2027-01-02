/*
 * Copyright © 2026 turnip-a5xx contributors (AI-assisted bring-up)
 * SPDX-License-Identifier: MIT
 */

#include "tu_a5xx.h"
#include "tu_a5xx_hw.h"

#include <stddef.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/u_math.h"
#include "vk_command_buffer.h"
#include "vk_format.h"
#include "vk_image.h"

#include "tu_buffer.h"
#include "tu_buffer_view.h"
#include "tu_query_pool.h"
#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_device.h"
#include "tu_image.h"
#include "tu_pass.h"

static inline uint64_t
a5xx_ts_iova(struct tu_device *device)
{
   return device->global_bo->iova + offsetof(struct tu6_global, zero_64b);
}

static inline uint64_t
a5xx_image_offset(const struct tu_image *image,
                  uint32_t plane,
                  uint32_t level,
                  uint32_t layer)
{
   return fdl_surface_offset(&image->layout[plane], level, layer);
}

static void
a5xx_emit_restore(struct tu_device *device, struct tu_cs *cs)
{
   tu_cs_reserve(cs, A5XX_MAX_RESTORE_DWORDS);
   uint32_t n = tu_a5xx_hw_emit_restore(cs->cur,
                                        device->physical_device->dev_id.gpu_id,
                                        device->physical_device->info->num_sp_cores,
                                        a5xx_ts_iova(device));
   cs->cur += n;
}

static void
a5xx_flush_all(struct tu_cmd_buffer *cmd)
{
   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve(cs, A5XX_MAX_FLUSH_DWORDS);
   uint32_t n = tu_a5xx_hw_emit_flush_all(cs->cur, a5xx_ts_iova(cmd->device));
   cs->cur += n;
   tu_a5xx_cmd_invalidate_draw_cache(cmd);
}

static void
a5xx_clear_color_rect(struct tu_cmd_buffer *cmd,
                      const struct tu_image *image,
                      VkFormat vk_format,
                      uint32_t level,
                      uint32_t layer,
                      const VkRect2D *rect,
                      const VkClearColorValue *color)
{
   if (rect->extent.width == 0 || rect->extent.height == 0)
      return;

   const enum pipe_format pfmt = vk_format_to_pipe_format(vk_format);
   const struct fdl_layout *layout = &image->layout[0];
   const uint32_t tile_mode = fdl_tile_mode(layout, level);
   const uint32_t stride = fdl_pitch(layout, level);
   const uint32_t layer_stride = layout->slices[level].size0;
   const uint64_t addr = image->iova + a5xx_image_offset(image, 0, level, layer);

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve(cs, A5XX_MAX_CLEAR_COLOR_DWORDS);
   uint32_t n = tu_a5xx_hw_clear_color_rect(
      cs->cur, pfmt, tile_mode, addr, stride, layer_stride,
      rect->offset.x, rect->offset.y,
      rect->offset.x + rect->extent.width - 1,
      rect->offset.y + rect->extent.height - 1,
      color->uint32, a5xx_ts_iova(cmd->device));
   if (!n) {
      mesa_loge("tu-a5xx: unsupported clear color format %s",
                util_format_name(pfmt));
      return;
   }
   cs->cur += n;
}

static void
a5xx_clear_ds_rect(struct tu_cmd_buffer *cmd,
                   const struct tu_image *image,
                   VkFormat vk_format,
                   uint32_t level,
                   uint32_t layer,
                   VkImageAspectFlags aspects,
                   const VkRect2D *rect,
                   const VkClearDepthStencilValue *ds)
{
   if (rect->extent.width == 0 || rect->extent.height == 0)
      return;

   const enum pipe_format pfmt = vk_format_to_pipe_format(vk_format);
   const struct fdl_layout *layout = &image->layout[0];
   const uint32_t stride = fdl_pitch(layout, level);
   const uint32_t layer_stride = layout->slices[level].size0;
   const uint64_t addr = image->iova + a5xx_image_offset(image, 0, level, layer);

   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve(cs, A5XX_MAX_CLEAR_DS_DWORDS);
   uint32_t n = tu_a5xx_hw_clear_ds_rect(
      cs->cur, pfmt, addr, stride, layer_stride,
      rect->offset.x, rect->offset.y,
      rect->offset.x + rect->extent.width - 1,
      rect->offset.y + rect->extent.height - 1,
      (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0,
      (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0,
      ds->depth, (uint8_t)ds->stencil,
      a5xx_ts_iova(cmd->device));
   if (!n) {
      mesa_loge("tu-a5xx: unsupported clear depth/stencil format %s",
                util_format_name(pfmt));
      return;
   }
   cs->cur += n;
}

static void
a5xx_emit_blit2d_setup(struct tu_cs *cs)
{
   tu_cs_reserve(cs, A5XX_MAX_BLIT2D_SETUP_DWORDS);
   cs->cur += tu_a5xx_hw_blit2d_setup(cs->cur);
}

static void
a5xx_emit_mem_to_mem(struct tu_cs *cs, uint64_t dst, uint64_t src, uint32_t dwords)
{
   uint32_t off = 0;
   while (off < dwords) {
      const uint32_t chunk = MIN2(dwords - off, 32u);
      tu_cs_reserve(cs, chunk * A5XX_MEM2MEM_DWORDS_PER_WORD);
      cs->cur += tu_a5xx_hw_mem_to_mem(cs->cur,
                                       dst + (uint64_t)off * 4,
                                       src + (uint64_t)off * 4,
                                       chunk);
      off += chunk;
   }
}


static void
a5xx_emit_byte_copy_range(struct tu_cs *cs, uint64_t dst_raw, uint64_t src_raw, uint64_t size)
{
   for (uint64_t off = 0; off < size; off += (0x4000 - 0x40)) {
      const uint64_t sraw = src_raw + off;
      const uint64_t draw = dst_raw + off;
      const uint64_t sa = sraw & ~UINT64_C(0x3f);
      const uint64_t da = draw & ~UINT64_C(0x3f);
      const uint32_t sshift = (uint32_t)(sraw - sa);
      const uint32_t dshift = (uint32_t)(draw - da);
      const uint32_t w = (uint32_t)MIN2(size - off, (uint64_t)(0x4000 - 0x40));
      const uint32_t pitch = align(w + MAX2(sshift, dshift), 64);

      /* Adreno 5xx BLIT2D requires ARRAY_PITCH=128 for 1D buffer copies to
       * avoid hardware overfetch IOMMU faults (matches fd5_blitter.c).
       */
      tu_cs_reserve(cs, A5XX_MAX_BLIT2D_COPY_DWORDS);
      cs->cur += tu_a5xx_hw_blit2d_copy_raw(
         cs->cur, 1,
         sa, pitch, 128u, sshift, 0, sshift + w - 1, 0,
         da, pitch, 128u, dshift, 0, dshift + w - 1, 0);
   }
}

static void
a5xx_copy_linear_buf_img(struct tu_cmd_buffer *cmd,
                         struct tu_cs *cs,
                         uint64_t buf_iova, uint32_t buf_row_texels,
                         const struct tu_image *img,
                         const VkBufferImageCopy2 *region,
                         bool buf_to_img)
{
   const struct fdl_layout *layout = &img->layout[0];
   const enum pipe_format pfmt = vk_format_to_pipe_format(img->vk.format);
   const bool is_compressed = util_format_is_compressed(pfmt);
   const uint32_t bw = util_format_get_blockwidth(pfmt);
   const uint32_t bh = util_format_get_blockheight(pfmt);
   const uint32_t cpp = layout->cpp;
   const uint32_t level = region->imageSubresource.mipLevel;
   const uint32_t tile_mode = fdl_tile_mode(layout, level);
   const uint32_t img_pitch = fdl_pitch(layout, level);
   const uint32_t img_array_pitch = layout->slices[level].size0;
   const uint32_t width = util_format_get_nblocksx(pfmt, region->imageExtent.width);
   const uint32_t height = util_format_get_nblocksy(pfmt, region->imageExtent.height);
   const uint32_t depth = region->imageExtent.depth;
   const uint32_t layer_count = region->imageSubresource.layerCount;
   const uint32_t copy_bytes = width * cpp;
   const uint32_t row_bytes = buf_row_texels
      ? util_format_get_nblocksx(pfmt, buf_row_texels) * cpp
      : copy_bytes;
   const uint32_t buf_img_h = region->bufferImageHeight
      ? util_format_get_nblocksy(pfmt, region->bufferImageHeight)
      : height;
   const uint32_t slice_bytes = buf_img_h * row_bytes;
   const uint32_t ix_blk = (uint32_t)region->imageOffset.x / bw;
   const uint32_t iy_blk = (uint32_t)region->imageOffset.y / bh;

   if (width == 0 || height == 0)
      return;

   const uint64_t buf_base_raw = buf_iova + region->bufferOffset;
   const uint64_t buf_base = buf_base_raw & ~UINT64_C(0x3f);
   const uint32_t buf_shift_bytes = (uint32_t)(buf_base_raw - buf_base);
   const bool can_blit2d =
      !is_compressed &&
      tu_a5xx_hw_can_blit2d_cpp(cpp) &&
      (tile_mode == 0 || tu_a5xx_hw_can_copy_format(pfmt)) &&
      (row_bytes % 64 == 0) &&
      (img_pitch % 64 == 0) &&
      (buf_shift_bytes % cpp == 0) &&
      (slice_bytes % 64 == 0);

   if (can_blit2d) {
      a5xx_emit_blit2d_setup(cs);
      const uint32_t bx1 = buf_shift_bytes / cpp;
      const uint32_t bx2 = bx1 + width - 1;
      const uint32_t ix1 = region->imageOffset.x;
      const uint32_t iy1 = region->imageOffset.y;
      const uint32_t ix2 = ix1 + width - 1;
      const uint32_t iy2 = iy1 + height - 1;
      const uint32_t slices = MAX2(depth, layer_count);

      for (uint32_t z = 0; z < slices; z++) {
         const uint32_t layer =
            region->imageSubresource.baseArrayLayer + (depth > 1 ? 0 : z);
         const uint64_t baddr = buf_base + (uint64_t)z * slice_bytes;
         const uint64_t iaddr =
            img->iova + a5xx_image_offset(img, 0, level, layer) +
            (uint64_t)(depth > 1 ? region->imageOffset.z + z : 0) * img_array_pitch;
         const uint32_t barray = MAX2(slice_bytes, height * row_bytes);

         tu_cs_reserve(cs, A5XX_MAX_BLIT2D_COPY_DWORDS);
         if (tile_mode == 0) {
            if (buf_to_img) {
               cs->cur += tu_a5xx_hw_blit2d_copy_raw(
                  cs->cur, cpp,
                  baddr, row_bytes, barray, bx1, 0, bx2, height - 1,
                  iaddr, img_pitch, img_array_pitch, ix1, iy1, ix2, iy2);
            } else {
               cs->cur += tu_a5xx_hw_blit2d_copy_raw(
                  cs->cur, cpp,
                  iaddr, img_pitch, img_array_pitch, ix1, iy1, ix2, iy2,
                  baddr, row_bytes, barray, bx1, 0, bx2, height - 1);
            }
         } else if (buf_to_img) {
            cs->cur += tu_a5xx_hw_blit2d_copy_fmt(
               cs->cur, pfmt, 0, baddr, row_bytes, barray, bx1, 0, bx2, height - 1,
               pfmt, tile_mode, iaddr, img_pitch, img_array_pitch, ix1, iy1, ix2, iy2);
         } else {
            cs->cur += tu_a5xx_hw_blit2d_copy_fmt(
               cs->cur, pfmt, tile_mode, iaddr, img_pitch, img_array_pitch, ix1, iy1, ix2, iy2,
               pfmt, 0, baddr, row_bytes, barray, bx1, 0, bx2, height - 1);
         }
      }
      return;
   }

   /* Tiled image with unaligned buffer pitch/offset: bounce via 64B-aligned linear scratch. */
   if (tile_mode != 0 && tu_a5xx_hw_can_copy_format(pfmt)) {
      const uint32_t temp_pitch = align(copy_bytes, 64);
      const uint32_t temp_arr = align(height, 32) * temp_pitch;
      const uint32_t slices = MAX2(depth, layer_count);
      const uint32_t ix1 = region->imageOffset.x;
      const uint32_t iy1 = region->imageOffset.y;
      const uint32_t ix2 = ix1 + width - 1;
      const uint32_t iy2 = iy1 + height - 1;
      void *scpu = NULL;
      uint64_t siova = 0;

      if (tu_a5xx_alloc_scratch(cmd, temp_arr, 64, &scpu, &siova)) {
         a5xx_emit_blit2d_setup(cs);
         for (uint32_t z = 0; z < slices; z++) {
            const uint32_t layer =
               region->imageSubresource.baseArrayLayer + (depth > 1 ? 0 : z);
            const uint64_t iaddr =
               img->iova + a5xx_image_offset(img, 0, level, layer) +
               (uint64_t)(depth > 1 ? region->imageOffset.z + z : 0) * img_array_pitch;
            if (buf_to_img) {
               for (uint32_t y = 0; y < height; y++) {
                  const uint64_t b_row =
                     buf_base_raw + (uint64_t)z * slice_bytes + (uint64_t)y * row_bytes;
                  a5xx_emit_byte_copy_range(cs, siova + (uint64_t)y * temp_pitch, b_row, copy_bytes);
               }
               tu_cs_reserve(cs, A5XX_MAX_BLIT2D_COPY_DWORDS);
               cs->cur += tu_a5xx_hw_blit2d_copy_fmt(
                  cs->cur, pfmt, 0, siova, temp_pitch, temp_arr, 0, 0, width - 1, height - 1,
                  pfmt, tile_mode, iaddr, img_pitch, img_array_pitch, ix1, iy1, ix2, iy2);
            } else {
               tu_cs_reserve(cs, A5XX_MAX_BLIT2D_COPY_DWORDS);
               cs->cur += tu_a5xx_hw_blit2d_copy_fmt(
                  cs->cur, pfmt, tile_mode, iaddr, img_pitch, img_array_pitch, ix1, iy1, ix2, iy2,
                  pfmt, 0, siova, temp_pitch, temp_arr, 0, 0, width - 1, height - 1);
               for (uint32_t y = 0; y < height; y++) {
                  const uint64_t b_row =
                     buf_base_raw + (uint64_t)z * slice_bytes + (uint64_t)y * row_bytes;
                  a5xx_emit_byte_copy_range(cs, b_row, siova + (uint64_t)y * temp_pitch, copy_bytes);
               }
            }
         }
         return;
      }
   }

   if ((copy_bytes % 4 == 0) && (region->bufferOffset % 4 == 0) &&
       (row_bytes % 4 == 0) && ((ix_blk * cpp) % 4 == 0)) {
      const uint32_t slices = MAX2(depth, layer_count);
      for (uint32_t z = 0; z < slices; z++) {
         const uint32_t layer =
            region->imageSubresource.baseArrayLayer + (depth > 1 ? 0 : z);
         const uint64_t iaddr =
            img->iova + a5xx_image_offset(img, 0, level, layer) +
            (uint64_t)(depth > 1 ? region->imageOffset.z + z : 0) * img_array_pitch;
         for (uint32_t y = 0; y < height; y++) {
            const uint64_t b_row =
               buf_base_raw + (uint64_t)z * slice_bytes + (uint64_t)y * row_bytes;
            const uint64_t i_row =
               iaddr + (uint64_t)(iy_blk + y) * img_pitch +
               (uint64_t)ix_blk * cpp;
            if (buf_to_img)
               a5xx_emit_mem_to_mem(cs, i_row, b_row, copy_bytes / 4);
            else
               a5xx_emit_mem_to_mem(cs, b_row, i_row, copy_bytes / 4);
         }
      }
      tu_cs_reserve(cs, 1);
      cs->cur += tu_a5xx_hw_wfi(cs->cur);
      return;
   }

   /* Byte-exact fallback via BLIT2D R8 (cpp=1) row-by-row. */
   a5xx_emit_blit2d_setup(cs);
   const uint32_t slices = MAX2(depth, layer_count);
   for (uint32_t z = 0; z < slices; z++) {
      const uint32_t layer =
         region->imageSubresource.baseArrayLayer + (depth > 1 ? 0 : z);
      const uint64_t iaddr =
         img->iova + a5xx_image_offset(img, 0, level, layer) +
         (uint64_t)(depth > 1 ? region->imageOffset.z + z : 0) * img_array_pitch;
      for (uint32_t y = 0; y < height; y++) {
         const uint64_t b_row =
            buf_base_raw + (uint64_t)z * slice_bytes + (uint64_t)y * row_bytes;
         const uint64_t i_row =
            iaddr + (uint64_t)(iy_blk + y) * img_pitch +
            (uint64_t)ix_blk * cpp;
         if (buf_to_img)
            a5xx_emit_byte_copy_range(cs, i_row, b_row, copy_bytes);
         else
            a5xx_emit_byte_copy_range(cs, b_row, i_row, copy_bytes);
      }
   }
}

static void
a5xx_emit_rp_clears(struct tu_cmd_buffer *cmd, uint32_t subpass_idx)
{
   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_subpass *subpass = &pass->subpasses[subpass_idx];
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const VkRect2D *ra = &cmd->state.render_areas[0];

   bool cleared = false;
   for (uint32_t i = 0; i < subpass->color_count; i++) {
      const uint32_t att_idx = subpass->color_attachments[i].attachment;
      if (att_idx == VK_ATTACHMENT_UNUSED)
         continue;
      const struct tu_render_pass_attachment *att = &pass->attachments[att_idx];
      if (att->first_subpass_idx != subpass_idx)
         continue;
      if (!(att->clear_mask & VK_IMAGE_ASPECT_COLOR_BIT))
         continue;
      const struct tu_image_view *iview = fb->attachments[att_idx];
      a5xx_clear_color_rect(cmd, iview->image, iview->vk.format,
                            iview->vk.base_mip_level,
                            iview->vk.base_array_layer,
                            ra, &cmd->state.clear_values[att_idx].color);
      cleared = true;
   }

   if (subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED) {
      const uint32_t att_idx = subpass->depth_stencil_attachment.attachment;
      const struct tu_render_pass_attachment *att = &pass->attachments[att_idx];
      if (att->first_subpass_idx == subpass_idx && att->clear_mask) {
         const struct tu_image_view *iview = fb->attachments[att_idx];
         VkImageAspectFlags aspects = 0;
         if (iview->vk.format == VK_FORMAT_S8_UINT) {
            aspects = VK_IMAGE_ASPECT_STENCIL_BIT;
         } else if (att->clear_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
            aspects = att->clear_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
         } else if (att->clear_mask & VK_IMAGE_ASPECT_COLOR_BIT) {
            /* Turnip encodes depth-only attachment clear as COLOR_BIT in tu_pass.cc. */
            aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
         }
         if (aspects) {
            a5xx_clear_ds_rect(cmd, iview->image, iview->vk.format,
                               iview->vk.base_mip_level,
                               iview->vk.base_array_layer,
                               aspects, ra,
                               &cmd->state.clear_values[att_idx].depthStencil);
            cleared = true;
         }
      }
   }

   if (cleared)
      a5xx_flush_all(cmd);
}

/* ---- Image & View init ---- */

VkResult
tu_a5xx_image_init(struct tu_device *device,
                   struct tu_image *image,
                   const VkImageCreateInfo *pCreateInfo,
                   uint64_t modifier,
                   const VkSubresourceLayout *plane_layouts,
                   int id_mode)
{
   switch (id_mode) {
   case TU_IMAGE_ID_ASSIGN:
      image->id = p_atomic_inc_return(&device->next_image_id);
      break;
   case TU_IMAGE_ID_INTERNAL:
      image->id = TU_IMAGE_ID_INTERNAL_ID;
      break;
   case TU_IMAGE_ID_NONE:
      break;
   }

#if DETECT_OS_LINUX || DETECT_OS_BSD
   image->vk.drm_format_mod =
      (modifier == DRM_FORMAT_MOD_INVALID) ? DRM_FORMAT_MOD_LINEAR : modifier;
#endif

   static int no_tile5 = -1;
   if (no_tile5 < 0) {
      const char *v = getenv("TU_A5XX_NO_TILE5");
      no_tile5 = (v && v[0] != '\0' && v[0] != '0') ? 1 : 0;
   }

   const enum pipe_format pfmt = vk_format_to_pipe_format(image->vk.format);
   const bool external_or_wsi =
      (modifier != DRM_FORMAT_MOD_INVALID) ||
      (plane_layouts != NULL) ||
      (vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO) != NULL) ||
      (vk_find_struct_const(pCreateInfo->pNext, IMAGE_SWAPCHAIN_CREATE_INFO_KHR) != NULL);
   const uint32_t tile_mode =
      (!no_tile5 &&
       !external_or_wsi &&
       image->vk.tiling == VK_IMAGE_TILING_OPTIMAL &&
       image->vk.image_type == VK_IMAGE_TYPE_2D &&
       image->vk.samples == 1 &&
       !(image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       !(pCreateInfo->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
       tu_a5xx_hw_can_tile_format(pfmt))
      ? 3 /* TILE5_3 */ : 0;

   struct fdl_layout *layout = &image->layout[0];
   struct fdl_image_params params = {
      .format = pfmt,
      .nr_samples = image->vk.samples,
      .width0 = image->vk.extent.width,
      .height0 = image->vk.extent.height,
      .depth0 = image->vk.extent.depth,
      .mip_levels = image->vk.mip_levels,
      .array_size = image->vk.array_layers,
      .tile_mode = tile_mode,
      .ubwc = false,
      .force_ubwc = false,
      .is_3d = image->vk.image_type == VK_IMAGE_TYPE_3D,
   };

   fdl5_layout_image(layout, &params);
   layout->base_align = 4096;

   if (plane_layouts) {
      if (image->vk.mip_levels != 1 || image->vk.extent.depth != 1)
         return vk_error(device, VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      layout->slices[0].offset = plane_layouts[0].offset;
      if (plane_layouts[0].rowPitch) {
         layout->pitch0 = plane_layouts[0].rowPitch;
         const uint32_t nblocksy =
            align(util_format_get_nblocksy(pfmt, layout->height0), 32);
         layout->slices[0].size0 = nblocksy * layout->pitch0;
         layout->layer_size = align64(layout->slices[0].size0, 4096);
         layout->size =
            plane_layouts[0].offset + layout->layer_size * image->vk.array_layers;
      }
   }

   image->total_size = align64(layout->size, layout->base_align);
   return VK_SUCCESS;
}

void
tu_a5xx_image_view_init(struct tu_device *device,
                        struct tu_image_view *iview,
                        const VkImageViewCreateInfo *pCreateInfo)
{
   VK_FROM_HANDLE(tu_image, image, pCreateInfo->image);
   iview->image = image;
   iview->view_depth = NULL;
   iview->view_stencil = NULL;
   iview->swizzle[0] = pCreateInfo->components.r;
   iview->swizzle[1] = pCreateInfo->components.g;
   iview->swizzle[2] = pCreateInfo->components.b;
   iview->swizzle[3] = pCreateInfo->components.a;
}

/* ---- Vulkan device entrypoints ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                           const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   memset(&cmd->state, 0, sizeof(cmd->state));
   tu_a5xx_cmd_reset_pipeline_state(cmd);
   cmd->usage_flags = pBeginInfo->flags;

   tu_cs_begin(&cmd->cs);
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      a5xx_emit_restore(cmd->device, &cmd->cs);

   VkResult result = tu_cs_get_status(&cmd->cs);
   if (result != VK_SUCCESS)
      return vk_command_buffer_set_error(&cmd->vk, result);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   a5xx_flush_all(cmd);
   tu_cs_end(&cmd->cs);

   VkResult result = tu_cs_get_status(&cmd->cs);
   if (result != VK_SUCCESS)
      vk_command_buffer_set_error(&cmd->vk, result);

   return vk_command_buffer_end(&cmd->vk);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                            const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   a5xx_flush_all(cmd);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdPipelineBarrier(VkCommandBuffer commandBuffer,
                           VkPipelineStageFlags srcStageMask,
                           VkPipelineStageFlags dstStageMask,
                           VkDependencyFlags dependencyFlags,
                           uint32_t memoryBarrierCount,
                           const VkMemoryBarrier *pMemoryBarriers,
                           uint32_t bufferMemoryBarrierCount,
                           const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                           uint32_t imageMemoryBarrierCount,
                           const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   a5xx_flush_all(cmd);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdClearColorImage(VkCommandBuffer commandBuffer,
                           VkImage _image,
                           VkImageLayout imageLayout,
                           const VkClearColorValue *pColor,
                           uint32_t rangeCount,
                           const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_image, image, _image);

   for (uint32_t r = 0; r < rangeCount; r++) {
      const VkImageSubresourceRange *range = &pRanges[r];
      const uint32_t level_count =
         vk_image_subresource_level_count(&image->vk, range);
      const uint32_t layer_count =
         vk_image_subresource_layer_count(&image->vk, range);

      for (uint32_t l = 0; l < level_count; l++) {
         const uint32_t level = range->baseMipLevel + l;
         const VkRect2D rect = {
            .offset = { 0, 0 },
            .extent = {
               u_minify(image->vk.extent.width, level),
               u_minify(image->vk.extent.height, level),
            },
         };
         for (uint32_t a = 0; a < layer_count; a++) {
            a5xx_clear_color_rect(cmd, image, image->vk.format,
                                  level, range->baseArrayLayer + a,
                                  &rect, pColor);
         }
      }
   }
   a5xx_flush_all(cmd);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdClearDepthStencilImage(VkCommandBuffer commandBuffer,
                                  VkImage _image,
                                  VkImageLayout imageLayout,
                                  const VkClearDepthStencilValue *pDepthStencil,
                                  uint32_t rangeCount,
                                  const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_image, image, _image);

   for (uint32_t r = 0; r < rangeCount; r++) {
      const VkImageSubresourceRange *range = &pRanges[r];
      const uint32_t level_count =
         vk_image_subresource_level_count(&image->vk, range);
      const uint32_t layer_count =
         vk_image_subresource_layer_count(&image->vk, range);

      for (uint32_t l = 0; l < level_count; l++) {
         const uint32_t level = range->baseMipLevel + l;
         const VkRect2D rect = {
            .offset = { 0, 0 },
            .extent = {
               u_minify(image->vk.extent.width, level),
               u_minify(image->vk.extent.height, level),
            },
         };
         for (uint32_t a = 0; a < layer_count; a++) {
            a5xx_clear_ds_rect(cmd, image, image->vk.format,
                               level, range->baseArrayLayer + a,
                               range->aspectMask, &rect, pDepthStencil);
         }
      }
   }
   a5xx_flush_all(cmd);
}

void
tu_a5xx_emit_rp_clears_bypass(struct tu_cmd_buffer *cmd, uint32_t subpass_idx)
{
   a5xx_emit_rp_clears(cmd, subpass_idx);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                            const VkRenderPassBeginInfo *pRenderPassBegin,
                            const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_render_pass, pass, pRenderPassBegin->renderPass);
   VK_FROM_HANDLE(tu_framebuffer, fb, pRenderPassBegin->framebuffer);

   cmd->state.pass = pass;
   cmd->state.subpass = &pass->subpasses[0];
   cmd->state.framebuffer = fb;
   cmd->state.render_areas[0] = pRenderPassBegin->renderArea;

   if (pRenderPassBegin->clearValueCount > 0) {
      cmd->state.clear_values = static_cast<VkClearValue *>(
         vk_zalloc(&cmd->vk.pool->alloc,
                   sizeof(VkClearValue) * pass->attachment_count, 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
      if (cmd->state.clear_values) {
         const uint32_t n =
            MIN2(pRenderPassBegin->clearValueCount, pass->attachment_count);
         memcpy(cmd->state.clear_values, pRenderPassBegin->pClearValues,
                sizeof(VkClearValue) * n);
      }
   } else {
      cmd->state.clear_values = NULL;
   }

   if (!tu_a5xx_rp_begin(cmd) && cmd->state.clear_values)
      a5xx_emit_rp_clears(cmd, 0);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBeginRenderPass(VkCommandBuffer commandBuffer,
                           const VkRenderPassBeginInfo *pRenderPassBegin,
                           VkSubpassContents contents)
{
   VkSubpassBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = contents,
   };
   tu_a5xx_CmdBeginRenderPass2(commandBuffer, pRenderPassBegin, &info);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyImage2(VkCommandBuffer commandBuffer,
                      const VkCopyImageInfo2 *pInfo);

static void
a5xx_emit_subpass_ds_resolve(struct tu_cmd_buffer *cmd,
                             const struct tu_subpass *subpass,
                             const struct tu_framebuffer *fb)
{
   if (!subpass || !fb || !subpass->resolve_depth_stencil || !subpass->resolve_count)
      return;
   const uint32_t src_idx = subpass->depth_stencil_attachment.attachment;
   const uint32_t dst_idx = subpass->resolve_attachments[subpass->resolve_count - 1].attachment;
   if (src_idx == VK_ATTACHMENT_UNUSED || dst_idx == VK_ATTACHMENT_UNUSED ||
       src_idx >= fb->attachment_count || dst_idx >= fb->attachment_count)
      return;
   const struct tu_image_view *siv = fb->attachments[src_idx];
   const struct tu_image_view *div = fb->attachments[dst_idx];
   if (!siv || !div || !siv->image || !div->image)
      return;
   if (siv->image == div->image &&
       siv->vk.base_mip_level == div->vk.base_mip_level &&
       siv->vk.base_array_layer == div->vk.base_array_layer)
      return;

   const uint32_t w = MIN2(fb->width,
                           MIN2(u_minify(siv->image->vk.extent.width, siv->vk.base_mip_level),
                                u_minify(div->image->vk.extent.width, div->vk.base_mip_level)));
   const uint32_t h = MIN2(fb->height,
                           MIN2(u_minify(siv->image->vk.extent.height, siv->vk.base_mip_level),
                                u_minify(div->image->vk.extent.height, div->vk.base_mip_level)));
   if (!w || !h)
      return;

   tu_cs_reserve(&cmd->cs, A5XX_MAX_FLUSH_DWORDS);
   cmd->cs.cur += tu_a5xx_hw_emit_flush_all(cmd->cs.cur, a5xx_ts_iova(cmd->device));

   const uint32_t layers = MIN2(siv->vk.layer_count, div->vk.layer_count);
   const VkImageCopy2 reg = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {
         .aspectMask = siv->vk.aspects,
         .mipLevel = siv->vk.base_mip_level,
         .baseArrayLayer = siv->vk.base_array_layer,
         .layerCount = layers,
      },
      .dstSubresource = {
         .aspectMask = div->vk.aspects,
         .mipLevel = div->vk.base_mip_level,
         .baseArrayLayer = div->vk.base_array_layer,
         .layerCount = layers,
      },
      .extent = { w, h, 1 },
   };
   const VkCopyImageInfo2 info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = tu_image_to_handle(siv->image),
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage = tu_image_to_handle(div->image),
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount = 1,
      .pRegions = &reg,
   };
   tu_a5xx_CmdCopyImage2(tu_cmd_buffer_to_handle(cmd), &info);

   tu_cs_reserve(&cmd->cs, A5XX_MAX_FLUSH_DWORDS);
   cmd->cs.cur += tu_a5xx_hw_emit_flush_all(cmd->cs.cur, a5xx_ts_iova(cmd->device));
   tu_a5xx_cmd_invalidate_draw_cache(cmd);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdNextSubpass2(VkCommandBuffer commandBuffer,
                        const VkSubpassBeginInfo *pSubpassBeginInfo,
                        const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_a5xx_rp_flush_fallback(cmd);
   a5xx_emit_subpass_ds_resolve(cmd, cmd->state.subpass, cmd->state.framebuffer);
   const struct tu_render_pass *pass = cmd->state.pass;
   const uint32_t next_idx = (uint32_t)(cmd->state.subpass - pass->subpasses) + 1;
   if (next_idx < pass->subpass_count) {
      cmd->state.subpass = &pass->subpasses[next_idx];
      if (cmd->state.clear_values)
         a5xx_emit_rp_clears(cmd, next_idx);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdNextSubpass(VkCommandBuffer commandBuffer,
                       VkSubpassContents contents)
{
   VkSubpassBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = contents,
   };
   VkSubpassEndInfo end_info = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO,
   };
   tu_a5xx_CmdNextSubpass2(commandBuffer, &begin_info, &end_info);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdEndRenderPass2(VkCommandBuffer commandBuffer,
                          const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   tu_a5xx_rp_end(cmd);
   a5xx_emit_subpass_ds_resolve(cmd, cmd->state.subpass, cmd->state.framebuffer);

   if (cmd->state.clear_values) {
      vk_free(&cmd->vk.pool->alloc, cmd->state.clear_values);
      cmd->state.clear_values = NULL;
   }
   cmd->state.pass = NULL;
   cmd->state.subpass = NULL;
   cmd->state.framebuffer = NULL;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdEndRenderPass(VkCommandBuffer commandBuffer)
{
   VkSubpassEndInfo info = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO,
   };
   tu_a5xx_CmdEndRenderPass2(commandBuffer, &info);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdClearAttachments(VkCommandBuffer commandBuffer,
                            uint32_t attachmentCount,
                            const VkClearAttachment *pAttachments,
                            uint32_t rectCount,
                            const VkClearRect *pRects)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_a5xx_rp_flush_fallback(cmd);
   const struct tu_subpass *subpass = cmd->state.subpass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   if (!subpass || !fb)
      return;

   for (uint32_t a = 0; a < attachmentCount; a++) {
      const VkClearAttachment *ca = &pAttachments[a];
      uint32_t att_idx = VK_ATTACHMENT_UNUSED;
      if (ca->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
         if (ca->colorAttachment < subpass->color_count)
            att_idx = subpass->color_attachments[ca->colorAttachment].attachment;
      } else {
         att_idx = subpass->depth_stencil_attachment.attachment;
      }
      if (att_idx == VK_ATTACHMENT_UNUSED)
         continue;

      const struct tu_image_view *iview = fb->attachments[att_idx];
      for (uint32_t r = 0; r < rectCount; r++) {
         const VkClearRect *cr = &pRects[r];
         for (uint32_t l = 0; l < cr->layerCount; l++) {
            const uint32_t layer = iview->vk.base_array_layer + cr->baseArrayLayer + l;
            if (ca->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
               a5xx_clear_color_rect(cmd, iview->image, iview->vk.format,
                                     iview->vk.base_mip_level, layer,
                                     &cr->rect, &ca->clearValue.color);
            } else {
               a5xx_clear_ds_rect(cmd, iview->image, iview->vk.format,
                                  iview->vk.base_mip_level, layer,
                                  ca->aspectMask, &cr->rect,
                                  &ca->clearValue.depthStencil);
            }
         }
      }
   }
   if (attachmentCount > 0 && rectCount > 0)
      a5xx_flush_all(cmd);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                       const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, pCopyBufferInfo->dstBuffer);
   struct tu_cs *cs = &cmd->cs;

   a5xx_emit_blit2d_setup(cs);
   for (uint32_t r = 0; r < pCopyBufferInfo->regionCount; r++) {
      const VkBufferCopy2 *reg = &pCopyBufferInfo->pRegions[r];
      const uint64_t sbase = src->vk.device_address + reg->srcOffset;
      const uint64_t dbase = dst->vk.device_address + reg->dstOffset;

      a5xx_emit_byte_copy_range(cs, dbase, sbase, reg->size);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyBuffer(VkCommandBuffer commandBuffer,
                      VkBuffer srcBuffer,
                      VkBuffer dstBuffer,
                      uint32_t regionCount,
                      const VkBufferCopy *pRegions)
{
   for (uint32_t r = 0; r < regionCount; r++) {
      VkBufferCopy2 reg2 = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
         .srcOffset = pRegions[r].srcOffset,
         .dstOffset = pRegions[r].dstOffset,
         .size = pRegions[r].size,
      };
      VkCopyBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
         .srcBuffer = srcBuffer,
         .dstBuffer = dstBuffer,
         .regionCount = 1,
         .pRegions = &reg2,
      };
      tu_a5xx_CmdCopyBuffer2(commandBuffer, &info);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                              const VkCopyImageToBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(tu_buffer, dst, pInfo->dstBuffer);

   for (uint32_t r = 0; r < pInfo->regionCount; r++) {
      const VkBufferImageCopy2 *reg = &pInfo->pRegions[r];
      a5xx_copy_linear_buf_img(cmd, &cmd->cs, dst->vk.device_address,
                               reg->bufferRowLength,
                               src, reg, false);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyImageToBuffer(VkCommandBuffer commandBuffer,
                             VkImage srcImage,
                             VkImageLayout srcImageLayout,
                             VkBuffer dstBuffer,
                             uint32_t regionCount,
                             const VkBufferImageCopy *pRegions)
{
   for (uint32_t r = 0; r < regionCount; r++) {
      VkBufferImageCopy2 reg2 = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = pRegions[r].bufferOffset,
         .bufferRowLength = pRegions[r].bufferRowLength,
         .bufferImageHeight = pRegions[r].bufferImageHeight,
         .imageSubresource = pRegions[r].imageSubresource,
         .imageOffset = pRegions[r].imageOffset,
         .imageExtent = pRegions[r].imageExtent,
      };
      VkCopyImageToBufferInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
         .srcImage = srcImage,
         .srcImageLayout = srcImageLayout,
         .dstBuffer = dstBuffer,
         .regionCount = 1,
         .pRegions = &reg2,
      };
      tu_a5xx_CmdCopyImageToBuffer2(commandBuffer, &info);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                              const VkCopyBufferToImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, src, pInfo->srcBuffer);
   VK_FROM_HANDLE(tu_image, dst, pInfo->dstImage);

   for (uint32_t r = 0; r < pInfo->regionCount; r++) {
      const VkBufferImageCopy2 *reg = &pInfo->pRegions[r];
      a5xx_copy_linear_buf_img(cmd, &cmd->cs, src->vk.device_address,
                               reg->bufferRowLength,
                               dst, reg, true);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyBufferToImage(VkCommandBuffer commandBuffer,
                             VkBuffer srcBuffer,
                             VkImage dstImage,
                             VkImageLayout dstImageLayout,
                             uint32_t regionCount,
                             const VkBufferImageCopy *pRegions)
{
   for (uint32_t r = 0; r < regionCount; r++) {
      VkBufferImageCopy2 reg2 = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
         .bufferOffset = pRegions[r].bufferOffset,
         .bufferRowLength = pRegions[r].bufferRowLength,
         .bufferImageHeight = pRegions[r].bufferImageHeight,
         .imageSubresource = pRegions[r].imageSubresource,
         .imageOffset = pRegions[r].imageOffset,
         .imageExtent = pRegions[r].imageExtent,
      };
      VkCopyBufferToImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
         .srcBuffer = srcBuffer,
         .dstImage = dstImage,
         .dstImageLayout = dstImageLayout,
         .regionCount = 1,
         .pRegions = &reg2,
      };
      tu_a5xx_CmdCopyBufferToImage2(commandBuffer, &info);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyImage2(VkCommandBuffer commandBuffer,
                      const VkCopyImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(tu_image, dst, pInfo->dstImage);
   struct tu_cs *cs = &cmd->cs;

   const enum pipe_format spfmt = vk_format_to_pipe_format(src->vk.format);
   const enum pipe_format dpfmt = vk_format_to_pipe_format(dst->vk.format);
   const bool raw_same_lin =
      !util_format_is_compressed(spfmt) && !util_format_is_compressed(dpfmt) &&
      !util_format_is_depth_or_stencil(spfmt) &&
      (!tu_a5xx_hw_can_copy_format(spfmt) || !tu_a5xx_hw_can_copy_format(dpfmt)) &&
      spfmt == dpfmt &&
      src->layout[0].tile_mode == 0 && dst->layout[0].tile_mode == 0;
   if (util_format_is_compressed(spfmt) || util_format_is_compressed(dpfmt) ||
       raw_same_lin) {
      a5xx_emit_blit2d_setup(cs);
      const uint32_t scpp = src->layout[0].cpp;
      const uint32_t dcpp = dst->layout[0].cpp;
      const uint32_t sbw = util_format_get_blockwidth(spfmt);
      const uint32_t sbh = util_format_get_blockheight(spfmt);
      const uint32_t dbw = util_format_get_blockwidth(dpfmt);
      const uint32_t dbh = util_format_get_blockheight(dpfmt);
      for (uint32_t r = 0; r < pInfo->regionCount; r++) {
         const VkImageCopy2 *reg = &pInfo->pRegions[r];
         const uint32_t slevel = reg->srcSubresource.mipLevel;
         const uint32_t dlevel = reg->dstSubresource.mipLevel;
         const struct fdl_layout *sl = &src->layout[0];
         const struct fdl_layout *dl = &dst->layout[0];
         const uint32_t spitch = fdl_pitch(sl, slevel);
         const uint32_t dpitch = fdl_pitch(dl, dlevel);
         const uint32_t sarr = sl->slices[slevel].size0;
         const uint32_t darr = dl->slices[dlevel].size0;
         const uint32_t nx = util_format_get_nblocksx(spfmt, reg->extent.width);
         const uint32_t copy_bytes = nx * scpp;
         const uint32_t nby = util_format_get_nblocksy(spfmt, reg->extent.height);
         const uint32_t slices = MAX2(reg->extent.depth, reg->srcSubresource.layerCount);
         if (raw_same_lin && tu_a5xx_hw_can_blit2d_cpp(scpp) &&
             (spitch % 64 == 0) && (dpitch % 64 == 0) &&
             nx > 0 && nby > 0) {
            for (uint32_t z = 0; z < slices; z++) {
               const uint32_t slayer =
                  reg->srcSubresource.baseArrayLayer + (reg->extent.depth > 1 ? 0 : z);
               const uint32_t dlayer =
                  reg->dstSubresource.baseArrayLayer + (reg->extent.depth > 1 ? 0 : z);
               const uint64_t saddr =
                  src->iova + a5xx_image_offset(src, 0, slevel, slayer) +
                  (uint64_t)(reg->extent.depth > 1 ? reg->srcOffset.z + z : 0) * sarr;
               const uint64_t daddr =
                  dst->iova + a5xx_image_offset(dst, 0, dlevel, dlayer) +
                  (uint64_t)(reg->extent.depth > 1 ? reg->dstOffset.z + z : 0) * darr;
               tu_cs_reserve(cs, A5XX_MAX_BLIT2D_COPY_DWORDS);
               cs->cur += tu_a5xx_hw_blit2d_copy_raw(
                  cs->cur, scpp,
                  saddr, spitch, sarr,
                  reg->srcOffset.x, reg->srcOffset.y,
                  reg->srcOffset.x + nx - 1, reg->srcOffset.y + nby - 1,
                  daddr, dpitch, darr,
                  reg->dstOffset.x, reg->dstOffset.y,
                  reg->dstOffset.x + nx - 1, reg->dstOffset.y + nby - 1);
            }
            continue;
         }
         for (uint32_t z = 0; z < slices; z++) {
            const uint32_t slayer =
               reg->srcSubresource.baseArrayLayer + (reg->extent.depth > 1 ? 0 : z);
            const uint32_t dlayer =
               reg->dstSubresource.baseArrayLayer + (reg->extent.depth > 1 ? 0 : z);
            const uint64_t sbase =
               src->iova + a5xx_image_offset(src, 0, slevel, slayer) +
               (uint64_t)(reg->extent.depth > 1 ? reg->srcOffset.z + z : 0) * sarr;
            const uint64_t dbase =
               dst->iova + a5xx_image_offset(dst, 0, dlevel, dlayer) +
               (uint64_t)(reg->extent.depth > 1 ? reg->dstOffset.z + z : 0) * darr;
            for (uint32_t y = 0; y < nby; y++) {
               const uint64_t srow = sbase +
                  (uint64_t)((uint32_t)reg->srcOffset.y / sbh + y) * spitch +
                  (uint64_t)((uint32_t)reg->srcOffset.x / sbw) * scpp;
               const uint64_t drow = dbase +
                  (uint64_t)((uint32_t)reg->dstOffset.y / dbh + y) * dpitch +
                  (uint64_t)((uint32_t)reg->dstOffset.x / dbw) * dcpp;
               if ((copy_bytes % 4 == 0) && (srow % 4 == 0) && (drow % 4 == 0))
                  a5xx_emit_mem_to_mem(cs, drow, srow, copy_bytes / 4);
               else
                  a5xx_emit_byte_copy_range(cs, drow, srow, copy_bytes);
            }
         }
      }
      tu_cs_reserve(cs, 1);
      cs->cur += tu_a5xx_hw_wfi(cs->cur);
      return;
   }
   if (!tu_a5xx_hw_can_copy_format(spfmt) ||
       !tu_a5xx_hw_can_copy_format(dpfmt)) {
      mesa_loge("tu-a5xx: unsupported CmdCopyImage format %s (tile=%u) -> %s (tile=%u)",
                util_format_name(spfmt), src->layout[0].tile_mode,
                util_format_name(dpfmt), dst->layout[0].tile_mode);
      return;
   }

   a5xx_emit_blit2d_setup(cs);
   for (uint32_t r = 0; r < pInfo->regionCount; r++) {
      const VkImageCopy2 *reg = &pInfo->pRegions[r];
      const uint32_t slevel = reg->srcSubresource.mipLevel;
      const uint32_t dlevel = reg->dstSubresource.mipLevel;
      const struct fdl_layout *sl = &src->layout[0];
      const struct fdl_layout *dl = &dst->layout[0];
      const uint32_t stile = fdl_tile_mode(sl, slevel);
      const uint32_t dtile = fdl_tile_mode(dl, dlevel);
      const uint32_t spitch = fdl_pitch(sl, slevel);
      const uint32_t dpitch = fdl_pitch(dl, dlevel);
      const uint32_t sarr = sl->slices[slevel].size0;
      const uint32_t darr = dl->slices[dlevel].size0;
      const uint32_t slices =
         MAX2(reg->extent.depth, reg->srcSubresource.layerCount);

      for (uint32_t z = 0; z < slices; z++) {
         const uint32_t slayer =
            reg->srcSubresource.baseArrayLayer + (reg->extent.depth > 1 ? 0 : z);
         const uint32_t dlayer =
            reg->dstSubresource.baseArrayLayer + (reg->extent.depth > 1 ? 0 : z);
         const uint64_t saddr =
            src->iova + a5xx_image_offset(src, 0, slevel, slayer) +
            (uint64_t)(reg->extent.depth > 1 ? reg->srcOffset.z + z : 0) * sarr;
         const uint64_t daddr =
            dst->iova + a5xx_image_offset(dst, 0, dlevel, dlayer) +
            (uint64_t)(reg->extent.depth > 1 ? reg->dstOffset.z + z : 0) * darr;

         tu_cs_reserve(cs, A5XX_MAX_BLIT2D_COPY_DWORDS);
         cs->cur += tu_a5xx_hw_blit2d_copy_fmt(
            cs->cur,
            spfmt, stile, saddr, spitch, sarr,
            reg->srcOffset.x, reg->srcOffset.y,
            reg->srcOffset.x + reg->extent.width - 1,
            reg->srcOffset.y + reg->extent.height - 1,
            dpfmt, dtile, daddr, dpitch, darr,
            reg->dstOffset.x, reg->dstOffset.y,
            reg->dstOffset.x + reg->extent.width - 1,
            reg->dstOffset.y + reg->extent.height - 1);
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdCopyImage(VkCommandBuffer commandBuffer,
                     VkImage srcImage,
                     VkImageLayout srcImageLayout,
                     VkImage dstImage,
                     VkImageLayout dstImageLayout,
                     uint32_t regionCount,
                     const VkImageCopy *pRegions)
{
   for (uint32_t r = 0; r < regionCount; r++) {
      VkImageCopy2 reg2 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = pRegions[r].srcSubresource,
         .srcOffset = pRegions[r].srcOffset,
         .dstSubresource = pRegions[r].dstSubresource,
         .dstOffset = pRegions[r].dstOffset,
         .extent = pRegions[r].extent,
      };
      VkCopyImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
         .srcImage = srcImage,
         .srcImageLayout = srcImageLayout,
         .dstImage = dstImage,
         .dstImageLayout = dstImageLayout,
         .regionCount = 1,
         .pRegions = &reg2,
      };
      tu_a5xx_CmdCopyImage2(commandBuffer, &info);
   }
}


static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdFillBuffer(VkCommandBuffer commandBuffer,
                      VkBuffer dstBuffer,
                      VkDeviceSize dstOffset,
                      VkDeviceSize size,
                      uint32_t data)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);
   struct tu_cs *cs = &cmd->cs;
   const uint64_t fill_bytes =
      (size == VK_WHOLE_SIZE) ? (dst->vk.size - dstOffset) : size;
   uint32_t remaining = (uint32_t)(fill_bytes / 4);
   uint64_t addr = dst->vk.device_address + dstOffset;

   while (remaining > 0) {
      const uint32_t chunk = MIN2(remaining, 256u);
      tu_cs_reserve(cs, 4 + chunk);
      cs->cur += tu_a5xx_hw_fill_mem(cs->cur, addr, data, chunk);
      addr += (uint64_t)chunk * 4;
      remaining -= chunk;
   }
   tu_cs_reserve(cs, 4);
   cs->cur += tu_a5xx_hw_wait_mem_writes(cs->cur);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdUpdateBuffer(VkCommandBuffer commandBuffer,
                        VkBuffer dstBuffer,
                        VkDeviceSize dstOffset,
                        VkDeviceSize dataSize,
                        const void *pData)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, dst, dstBuffer);
   struct tu_cs *cs = &cmd->cs;
   const uint32_t *words = static_cast<const uint32_t *>(pData);
   uint32_t remaining = (uint32_t)(dataSize / 4);
   uint64_t addr = dst->vk.device_address + dstOffset;

   while (remaining > 0) {
      const uint32_t chunk = MIN2(remaining, 256u);
      tu_cs_reserve(cs, 4 + chunk);
      cs->cur += tu_a5xx_hw_write_mem(cs->cur, addr, words, chunk);
      addr += (uint64_t)chunk * 4;
      words += chunk;
      remaining -= chunk;
   }
   tu_cs_reserve(cs, 4);
   cs->cur += tu_a5xx_hw_wait_mem_writes(cs->cur);
}

static bool
a5xx_ok_blit_format_pair(enum pipe_format src, enum pipe_format dst)
{
   if (src == dst)
      return true;
   const struct util_format_description *sd = util_format_description(src);
   const struct util_format_description *dd = util_format_description(dst);
   if (util_format_get_blocksize(src) > 4 || util_format_get_blocksize(dst) > 4)
      return false;
   if (sd->layout != UTIL_FORMAT_LAYOUT_PLAIN || dd->layout != UTIL_FORMAT_LAYOUT_PLAIN)
      return false;
   if (sd->colorspace != dd->colorspace)
      return false;
   if (util_format_has_alpha(dst) && !util_format_has_alpha(src))
      return false;
   for (unsigned i = 0; i < 4; i++) {
      const struct util_format_channel_description *sc = &sd->channel[i];
      const struct util_format_channel_description *dc = &dd->channel[i];
      if (!sc->size || !dc->size)
         continue;
      if (sc->size != dc->size || sc->type != dc->type ||
          sc->normalized != dc->normalized || sc->pure_integer != dc->pure_integer)
         return false;
      if (sd->swizzle[i] != dd->swizzle[i])
         return false;
   }
   return true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBlitImage2(VkCommandBuffer commandBuffer,
                      const VkBlitImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_image, src, pInfo->srcImage);
   VK_FROM_HANDLE(tu_image, dst, pInfo->dstImage);
   struct tu_cs *cs = &cmd->cs;
   const enum pipe_format spfmt = vk_format_to_pipe_format(src->vk.format);
   const enum pipe_format dpfmt = vk_format_to_pipe_format(dst->vk.format);

   const bool can_fast_pair =
      tu_a5xx_hw_can_copy_format(spfmt) &&
      tu_a5xx_hw_can_copy_format(dpfmt) &&
      a5xx_ok_blit_format_pair(spfmt, dpfmt);
   bool did_setup = false;

   for (uint32_t r = 0; r < pInfo->regionCount; r++) {
      const VkImageBlit2 *reg = &pInfo->pRegions[r];
      const int32_t sx0 = reg->srcOffsets[0].x, sy0 = reg->srcOffsets[0].y, sz0 = reg->srcOffsets[0].z;
      const int32_t sx1 = reg->srcOffsets[1].x, sy1 = reg->srcOffsets[1].y, sz1 = reg->srcOffsets[1].z;
      const int32_t dx0 = reg->dstOffsets[0].x, dy0 = reg->dstOffsets[0].y, dz0 = reg->dstOffsets[0].z;
      const int32_t dx1 = reg->dstOffsets[1].x, dy1 = reg->dstOffsets[1].y, dz1 = reg->dstOffsets[1].z;
      const int32_t sw = sx1 - sx0, sh = sy1 - sy0, sd = sz1 - sz0;
      const int32_t dw = dx1 - dx0, dh = dy1 - dy0, dd = dz1 - dz0;

      const uint32_t slevel = reg->srcSubresource.mipLevel;
      const uint32_t dlevel = reg->dstSubresource.mipLevel;
      const struct fdl_layout *sl = &src->layout[0];
      const struct fdl_layout *dl = &dst->layout[0];
      const uint32_t sarr = sl->slices[slevel].size0;
      const uint32_t darr = dl->slices[dlevel].size0;

      if (can_fast_pair && sw > 0 && sh > 0 && sd > 0 &&
          sw == dw && sh == dh && sd == dd) {
         if (!did_setup) {
            a5xx_emit_blit2d_setup(cs);
            did_setup = true;
         }
         const uint32_t stile = fdl_tile_mode(sl, slevel);
         const uint32_t dtile = fdl_tile_mode(dl, dlevel);
         const uint32_t spitch = fdl_pitch(sl, slevel);
         const uint32_t dpitch = fdl_pitch(dl, dlevel);
         const uint32_t slices = MAX2((uint32_t)sd, reg->srcSubresource.layerCount);

         for (uint32_t z = 0; z < slices; z++) {
            const uint32_t slayer = reg->srcSubresource.baseArrayLayer + (sd > 1 ? 0 : z);
            const uint32_t dlayer = reg->dstSubresource.baseArrayLayer + (dd > 1 ? 0 : z);
            const uint64_t saddr = src->iova + a5xx_image_offset(src, 0, slevel, slayer) +
               (uint64_t)(sd > 1 ? sz0 + (int32_t)z : 0) * sarr;
            const uint64_t daddr = dst->iova + a5xx_image_offset(dst, 0, dlevel, dlayer) +
               (uint64_t)(dd > 1 ? dz0 + (int32_t)z : 0) * darr;

            tu_cs_reserve(cs, A5XX_MAX_BLIT2D_COPY_DWORDS);
            cs->cur += tu_a5xx_hw_blit2d_copy_fmt(
               cs->cur, spfmt, stile, saddr, spitch, sarr,
               (uint32_t)sx0, (uint32_t)sy0, (uint32_t)(sx1 - 1), (uint32_t)(sy1 - 1),
               dpfmt, dtile, daddr, dpitch, darr,
               (uint32_t)dx0, (uint32_t)dy0, (uint32_t)(dx1 - 1), (uint32_t)(dy1 - 1));
         }
         continue;
      }

      /* Scaled, flipped, or cross-format color blit via internal shader pass. */
      const int32_t abs_sd = sd < 0 ? -sd : sd;
      const int32_t abs_dd = dd < 0 ? -dd : dd;
      if (abs_sd == abs_dd && abs_sd > 0 &&
          (reg->srcSubresource.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)) {
         did_setup = false;
         const uint32_t slices = MAX2((uint32_t)abs_sd, reg->srcSubresource.layerCount);
         for (uint32_t z = 0; z < slices; z++) {
            const uint32_t slayer = reg->srcSubresource.baseArrayLayer + (abs_sd > 1 ? 0 : z);
            const uint32_t dlayer = reg->dstSubresource.baseArrayLayer + (abs_dd > 1 ? 0 : z);
            const int32_t sz = (sd >= 0 ? sz0 + (int32_t)z : sz0 - 1 - (int32_t)z);
            const int32_t dz = (dd >= 0 ? dz0 + (int32_t)z : dz0 - 1 - (int32_t)z);
            const uint64_t soff = (uint64_t)(abs_sd > 1 ? sz : 0) * sarr;
            const uint64_t doff = (uint64_t)(abs_dd > 1 ? dz : 0) * darr;
            if (!tu_a5xx_emit_scaled_blit(cmd, src, slevel, slayer, soff,
                                          dst, dlevel, dlayer, doff,
                                          sx0, sy0, sx1, sy1,
                                          dx0, dy0, dx1, dy1, pInfo->filter)) {
               mesa_loge("tu-a5xx: unsupported scaled CmdBlitImage %s -> %s",
                         util_format_name(spfmt), util_format_name(dpfmt));
               break;
            }
         }
         continue;
      }

      mesa_loge("tu-a5xx: unsupported CmdBlitImage (%s -> %s, %dx%dx%d -> %dx%dx%d)",
                util_format_name(spfmt), util_format_name(dpfmt),
                sw, sh, sd, dw, dh, dd);
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBlitImage(VkCommandBuffer commandBuffer,
                     VkImage srcImage,
                     VkImageLayout srcImageLayout,
                     VkImage dstImage,
                     VkImageLayout dstImageLayout,
                     uint32_t regionCount,
                     const VkImageBlit *pRegions,
                     VkFilter filter)
{
   for (uint32_t r = 0; r < regionCount; r++) {
      VkImageBlit2 reg2 = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = pRegions[r].srcSubresource,
         .srcOffsets = { pRegions[r].srcOffsets[0], pRegions[r].srcOffsets[1] },
         .dstSubresource = pRegions[r].dstSubresource,
         .dstOffsets = { pRegions[r].dstOffsets[0], pRegions[r].dstOffsets[1] },
      };
      VkBlitImageInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = srcImage,
         .srcImageLayout = srcImageLayout,
         .dstImage = dstImage,
         .dstImageLayout = dstImageLayout,
         .regionCount = 1,
         .pRegions = &reg2,
         .filter = filter,
      };
      tu_a5xx_CmdBlitImage2(commandBuffer, &info);
   }
}


static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_CreateBufferView(VkDevice _device,
                         const VkBufferViewCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkBufferView *pView)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_buffer, buffer, pCreateInfo->buffer);
   struct tu_buffer_view *view = static_cast<struct tu_buffer_view *>(
      vk_buffer_view_create(&device->vk, pCreateInfo, pAllocator, sizeof(*view)));
   if (!view)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   view->buffer = buffer;
   *pView = tu_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdResetQueryPool(VkCommandBuffer commandBuffer,
                          VkQueryPool queryPool,
                          uint32_t firstQuery,
                          uint32_t queryCount)
{
   (void)commandBuffer;
   (void)queryPool;
   (void)firstQuery;
   (void)queryCount;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_GetQueryPoolResults(VkDevice _device,
                            VkQueryPool queryPool,
                            uint32_t firstQuery,
                            uint32_t queryCount,
                            size_t dataSize,
                            void *pData,
                            VkDeviceSize stride,
                            VkQueryResultFlags flags)
{
   (void)_device;
   (void)queryPool;
   (void)firstQuery;
   if (pData && dataSize > 0) {
      memset(pData, 0, dataSize);
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         uint8_t *dst = static_cast<uint8_t *>(pData);
         const size_t val_sz = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
         for (uint32_t i = 0; i < queryCount; i++) {
            size_t off = (size_t)i * stride + val_sz;
            if (off + val_sz <= dataSize) {
               if (val_sz == 8) {
                  uint64_t one = 1;
                  memcpy(dst + off, &one, 8);
               } else {
                  uint32_t one = 1;
                  memcpy(dst + off, &one, 4);
               }
            }
         }
      }
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   if (device)
      tu_a5xx_device_finish_pipeline(device);
   tu_DestroyDevice(_device, pAllocator);
}

void
tu_a5xx_install_device_entrypoints(struct vk_device_dispatch_table *dt)
{
   dt->DestroyDevice = tu_a5xx_DestroyDevice;
   dt->BeginCommandBuffer = tu_a5xx_BeginCommandBuffer;
   dt->EndCommandBuffer = tu_a5xx_EndCommandBuffer;
   dt->CmdPipelineBarrier = tu_a5xx_CmdPipelineBarrier;
   dt->CmdPipelineBarrier2 = tu_a5xx_CmdPipelineBarrier2;
   dt->CmdPipelineBarrier2KHR = tu_a5xx_CmdPipelineBarrier2;
   dt->CmdClearColorImage = tu_a5xx_CmdClearColorImage;
   dt->CmdClearDepthStencilImage = tu_a5xx_CmdClearDepthStencilImage;
   dt->CmdClearAttachments = tu_a5xx_CmdClearAttachments;
   dt->CmdBeginRenderPass = tu_a5xx_CmdBeginRenderPass;
   dt->CmdBeginRenderPass2 = tu_a5xx_CmdBeginRenderPass2;
   dt->CmdBeginRenderPass2KHR = tu_a5xx_CmdBeginRenderPass2;
   dt->CmdNextSubpass = tu_a5xx_CmdNextSubpass;
   dt->CmdNextSubpass2 = tu_a5xx_CmdNextSubpass2;
   dt->CmdNextSubpass2KHR = tu_a5xx_CmdNextSubpass2;
   dt->CmdEndRenderPass = tu_a5xx_CmdEndRenderPass;
   dt->CmdEndRenderPass2 = tu_a5xx_CmdEndRenderPass2;
   dt->CmdEndRenderPass2KHR = tu_a5xx_CmdEndRenderPass2;
   dt->CmdCopyBuffer = tu_a5xx_CmdCopyBuffer;
   dt->CmdCopyBuffer2 = tu_a5xx_CmdCopyBuffer2;
   dt->CmdCopyBuffer2KHR = tu_a5xx_CmdCopyBuffer2;
   dt->CmdCopyImage = tu_a5xx_CmdCopyImage;
   dt->CmdCopyImage2 = tu_a5xx_CmdCopyImage2;
   dt->CmdCopyImage2KHR = tu_a5xx_CmdCopyImage2;
   dt->CmdCopyImageToBuffer = tu_a5xx_CmdCopyImageToBuffer;
   dt->CmdCopyImageToBuffer2 = tu_a5xx_CmdCopyImageToBuffer2;
   dt->CmdCopyImageToBuffer2KHR = tu_a5xx_CmdCopyImageToBuffer2;
   dt->CmdCopyBufferToImage = tu_a5xx_CmdCopyBufferToImage;
   dt->CmdCopyBufferToImage2 = tu_a5xx_CmdCopyBufferToImage2;
   dt->CmdCopyBufferToImage2KHR = tu_a5xx_CmdCopyBufferToImage2;
   dt->CmdFillBuffer = tu_a5xx_CmdFillBuffer;
   dt->CmdUpdateBuffer = tu_a5xx_CmdUpdateBuffer;
   dt->CmdBlitImage = tu_a5xx_CmdBlitImage;
   dt->CmdBlitImage2 = tu_a5xx_CmdBlitImage2;
   dt->CmdBlitImage2KHR = tu_a5xx_CmdBlitImage2;
   dt->CreateBufferView = tu_a5xx_CreateBufferView;
   dt->CmdResetQueryPool = tu_a5xx_CmdResetQueryPool;
   dt->GetQueryPoolResults = tu_a5xx_GetQueryPoolResults;
   tu_a5xx_install_pipeline_entrypoints(dt);
}
