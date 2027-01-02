/*
 * Copyright © 2026 turnip-a5xx contributors (AI-assisted bring-up)
 * SPDX-License-Identifier: MIT
 *
 * Non-bindless A5xx graphics pipeline, descriptor sets, ir3 gen5 compilation,
 * and draw state emission (referencing src/gallium/drivers/freedreno/a5xx/).
 */

#include "tu_a5xx.h"
#include "tu_a5xx_hw.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "ir3/ir3_shader.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/u_math.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_object.h"
#include "vk_pipeline.h"

#include "tu_buffer.h"
#include "tu_buffer_view.h"
#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_device.h"
#include "tu_image.h"
#include "tu_pass.h"
#include "tu_suballoc.h"

#define A5XX_MAX_SETS         4
#define A5XX_MAX_UBO_SLOTS   16
#define A5XX_MAX_TEX_SLOTS   16
#define A5XX_MAX_SAMP_SLOTS  16
#define A5XX_MAX_DYN_OFFSETS 16
#define A5XX_MAX_SSBO_SLOTS  16
#define A5XX_MAX_IMG_SLOTS    8
#define A5XX_UPLOAD_BO_SIZE  (256 * 1024)

/* ---- Object structs (opaque to common Turnip code) ---- */

struct tu_a5xx_sampler {
   struct vk_object_base base;
   struct tu_a5xx_hw_sampler hw;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_a5xx_sampler, base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

struct tu_a5xx_desc_binding {
   uint32_t binding;
   VkDescriptorType type;
   uint32_t count;
   uint32_t ubo_base;
   uint32_t ubo_count;
   uint32_t dyn_base;
   uint32_t dyn_count;
   uint32_t tex_base;
   uint32_t tex_count;
   uint32_t samp_base;
   uint32_t samp_count;
   uint32_t ssbo_base;
   uint32_t ssbo_count;
   uint32_t img_base;
   uint32_t img_count;
   struct tu_a5xx_hw_sampler *immutable_samplers;
};

struct tu_a5xx_desc_set_layout {
   struct vk_object_base base;
   uint32_t binding_count;
   uint32_t ubo_count;
   uint32_t dyn_count;
   uint32_t tex_count;
   uint32_t samp_count;
   uint32_t ssbo_count;
   uint32_t img_count;
   struct tu_a5xx_desc_binding *bindings;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_a5xx_desc_set_layout, base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

struct tu_a5xx_pipeline_layout {
   struct vk_object_base base;
   uint32_t set_count;
   struct tu_a5xx_desc_set_layout *set_layouts[A5XX_MAX_SETS];
   uint32_t set_ubo_base[A5XX_MAX_SETS];
   uint32_t set_tex_base[A5XX_MAX_SETS];
   uint32_t set_samp_base[A5XX_MAX_SETS];
   uint32_t set_ssbo_base[A5XX_MAX_SETS];
   uint32_t set_img_base[A5XX_MAX_SETS];
   uint32_t total_ubos;
   uint32_t total_tex;
   uint32_t total_samp;
   uint32_t total_ssbos;
   uint32_t total_imgs;
   uint32_t push_constant_size;
   int32_t push_ubo_slot; /* -1 if unused */
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_a5xx_pipeline_layout, base, VkPipelineLayout,
                               VK_OBJECT_TYPE_PIPELINE_LAYOUT)

struct tu_a5xx_ubo_desc {
   struct tu_buffer *buffer;
   VkDeviceSize offset;
   VkDeviceSize range;
};

struct tu_a5xx_desc_set {
   struct vk_object_base base;
   struct list_head pool_link;
   const struct tu_a5xx_desc_set_layout *layout;
   uint32_t gen;
   struct tu_a5xx_ubo_desc ubos[A5XX_MAX_UBO_SLOTS];
   struct tu_a5xx_hw_tex_view tex[A5XX_MAX_TEX_SLOTS];
   bool tex_valid[A5XX_MAX_TEX_SLOTS];
   struct tu_a5xx_hw_sampler samp[A5XX_MAX_SAMP_SLOTS];
   bool samp_valid[A5XX_MAX_SAMP_SLOTS];
   struct tu_a5xx_ubo_desc ssbos[A5XX_MAX_SSBO_SLOTS];
   struct tu_a5xx_hw_image_desc imgs[A5XX_MAX_IMG_SLOTS];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_a5xx_desc_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

struct tu_a5xx_desc_pool {
   struct vk_object_base base;
   struct list_head sets;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_a5xx_desc_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

struct tu_a5xx_shader_stage {
   struct ir3_shader_variant *variant;
   struct tu_suballoc_bo bin_bo;
   struct tu_bo *pvtmem_bo;
   uint32_t pvtmem_per_fiber;
   uint32_t pvtmem_per_sp;
   uint32_t const_data_offset;
   uint32_t const_data_size;
   uint32_t *const_data_copy;
   struct ir3_const_state const_state;
   uint32_t imm_count;
   uint32_t *imm_values;
   uint32_t constlen_vec4; /* in units of 4 scalars = 1 vec4 */
   uint32_t instrlen;
};

struct tu_a5xx_vtx_binding {
   uint32_t binding;
   uint32_t stride;
   uint32_t divisor; /* 0 = per-vertex, 1 = per-instance */
};

struct tu_a5xx_vtx_attr {
   uint32_t location;
   uint32_t binding;
   uint32_t offset;
   enum pipe_format format;
};

enum {
   A5XX_DYN_VIEWPORT             = 1u << 0,
   A5XX_DYN_SCISSOR              = 1u << 1,
   A5XX_DYN_LINE_WIDTH           = 1u << 2,
   A5XX_DYN_DEPTH_BIAS           = 1u << 3,
   A5XX_DYN_BLEND_CONSTANTS      = 1u << 4,
   A5XX_DYN_STENCIL_COMPARE_MASK = 1u << 5,
   A5XX_DYN_STENCIL_WRITE_MASK   = 1u << 6,
   A5XX_DYN_STENCIL_REFERENCE    = 1u << 7,
   A5XX_DYN_CULL_MODE            = 1u << 8,
   A5XX_DYN_FRONT_FACE           = 1u << 9,
   A5XX_DYN_PRIMITIVE_TOPOLOGY   = 1u << 10,
   A5XX_DYN_DEPTH_TEST_ENABLE    = 1u << 11,
   A5XX_DYN_DEPTH_WRITE_ENABLE   = 1u << 12,
   A5XX_DYN_DEPTH_COMPARE_OP     = 1u << 13,
   A5XX_DYN_STENCIL_TEST_ENABLE  = 1u << 14,
   A5XX_DYN_STENCIL_OP           = 1u << 15,
   A5XX_DYN_VERTEX_STRIDE        = 1u << 16,
};

struct tu_a5xx_pipeline {
   struct vk_object_base base;
   bool is_compute;
   struct tu_a5xx_pipeline_layout layout_copy;
   struct tu_a5xx_shader_stage vs;
   struct tu_a5xx_shader_stage fs;
   struct tu_a5xx_shader_stage cs;
   struct tu_a5xx_hw_prog hw_prog;
   struct tu_a5xx_hw_stage_cs hw_cs;
   uint32_t local_size[3];

   uint32_t vtx_binding_count;
   struct tu_a5xx_vtx_binding vtx_bindings[A5XX_MAX_VTX_ATTRS];
   uint32_t vtx_attr_count;
   struct tu_a5xx_vtx_attr vtx_attrs[A5XX_MAX_VTX_ATTRS];

   uint32_t topology;
   bool prim_restart;
   struct tu_a5xx_hw_rast rast;
   struct tu_a5xx_hw_blend blend;
   float blend_color[4];
   struct tu_a5xx_hw_zsa zsa;
   VkViewport viewport;
   VkRect2D scissor;
   uint32_t dynamic_mask;
   enum pipe_format rt_fmts[8];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(tu_a5xx_pipeline, base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

/* ---- Per-device upload ring & per-cmdbuffer state maps ---- */

struct tu_a5xx_upload_chunk {
   struct list_head link;
   struct tu_bo *bo;
   uint32_t size;
   uint32_t used;
};

struct tu_a5xx_dev_ctx {
   mtx_t lock;
   struct list_head uploads;
   struct list_head free_uploads;
   uint32_t free_upload_count;
   uint64_t cs_ts_iova;
   uint64_t blit_vb_iova;
   struct tu_a5xx_pipeline *blit_pipe[3]; /* 0=float, 1=uint, 2=sint */
   struct tu_bo *vsc_size_bo;
   struct tu_bo *vsc_pipe_bo;
   struct tu_bo *lrz_bo;
};

struct a5xx_draw_cache {
   bool valid;
   const struct tu_a5xx_pipeline *pipeline;
   const struct tu_framebuffer *fb;
   const struct tu_subpass *subpass;
   bool dual_src_blend;
   uint32_t nr_cbufs;
   enum pipe_format rt_fmts[8];
   struct tu_a5xx_hw_rast rast;
   uint32_t max_loc;
   bool prim_restart;
   float blend_color[4];
   struct tu_a5xx_hw_zsa zsa;
   bool zsa_is_int;
   uint32_t lrz_cntl;
   VkViewport vp;
   VkRect2D sc;
   uint32_t hw_attr_count;
   struct tu_a5xx_hw_vtx_attr hw_attrs[A5XX_MAX_VTX_ATTRS];
   const struct tu_a5xx_desc_set *sets[A5XX_MAX_SETS];
   uint32_t set_gen[A5XX_MAX_SETS];
   uint32_t dyn_offsets[A5XX_MAX_SETS][A5XX_MAX_DYN_OFFSETS];
   uint32_t dyn_offset_counts[A5XX_MAX_SETS];
   uint64_t push_const_gen;
   bool indexed;
   int32_t vtxid_base;
   uint32_t first_instance;
};

struct tu_a5xx_rp_cs_node {
   struct list_head link;
   struct tu_cs draw_cs;
   struct tu_cs bin_cs;
   bool has_bin_cs;
};

struct tu_a5xx_cmd_state {
   const struct tu_a5xx_pipeline *pipeline;
   const struct tu_a5xx_desc_set *sets[A5XX_MAX_SETS];
   uint32_t dyn_offsets[A5XX_MAX_SETS][A5XX_MAX_DYN_OFFSETS];
   uint32_t dyn_offset_counts[A5XX_MAX_SETS];
   const struct tu_a5xx_pipeline *cs_pipeline;
   const struct tu_a5xx_desc_set *cs_sets[A5XX_MAX_SETS];
   uint32_t cs_dyn_offsets[A5XX_MAX_SETS][A5XX_MAX_DYN_OFFSETS];
   uint32_t cs_dyn_offset_counts[A5XX_MAX_SETS];

   struct tu_buffer *vb[A5XX_MAX_VTX_ATTRS];
   VkDeviceSize vb_offset[A5XX_MAX_VTX_ATTRS];
   VkDeviceSize vb_size[A5XX_MAX_VTX_ATTRS];
   bool has_vb_size[A5XX_MAX_VTX_ATTRS];
   uint32_t vb_stride[A5XX_MAX_VTX_ATTRS];
   bool has_vb_stride[A5XX_MAX_VTX_ATTRS];

   struct tu_buffer *ib;
   VkDeviceSize ib_offset;
   uint32_t ib_size; /* 1, 2 or 4 */

   uint8_t push_constants[256];
   uint64_t push_const_gen;
   VkViewport viewport;
   VkRect2D scissor;
   float line_width;
   float depth_bias_constant;
   float depth_bias_clamp;
   float depth_bias_slope;
   float blend_color[4];
   uint32_t stencil_cmp_mask[2];
   uint32_t stencil_wr_mask[2];
   uint32_t stencil_ref[2];
   VkCullModeFlags cull_mode;
   VkFrontFace front_face;
   uint32_t topology;
   bool depth_test_enable;
   bool depth_write_enable;
   VkCompareOp depth_compare_op;
   bool stencil_test_enable;
   struct {
      uint32_t fail_op;
      uint32_t pass_op;
      uint32_t zfail_op;
      uint32_t func;
   } stencil_op[2];
   bool has_viewport, has_scissor, has_line_width, has_depth_bias;
   bool has_blend_color, has_stencil_cmp[2], has_stencil_wr[2], has_stencil_ref[2];
   bool has_cull_mode, has_front_face, has_topology;
   bool has_depth_test, has_depth_write, has_depth_cmp;
   bool has_stencil_test, has_stencil_op[2];

   /* Milestone 10: active GMEM render pass tracking. */
   struct list_head rp_cs_list;
   struct list_head cmd_uploads;
   struct a5xx_draw_cache draw_cache;
   struct a5xx_draw_cache bin_cache;
   struct tu_a5xx_rp_cs_node *cur_rp_cs;
   bool rp_active;
   bool rp_use_binning;
   bool rp_has_draws;
   uint32_t rp_draw_count;
   uint32_t rp_total_verts;
   bool rp_has_blend;
   bool rp_has_depth_rw;
   struct tu_a5xx_hw_gmem_layout rp_gmem;
   uint32_t rp_nr_cbufs;
   struct tu_a5xx_hw_mrt rp_mrts[8];
   enum pipe_format rp_rt_fmts[8];
   struct tu_a5xx_hw_zs rp_zs;
   uint32_t rp_load_color_mask;
   uint32_t rp_store_color_mask;
   uint32_t rp_clear_color_mask;
   uint32_t rp_clear_color_vals[8][4];
   bool rp_load_zs;
   bool rp_store_zs;
   bool rp_clear_depth;
   bool rp_clear_stencil;
   double rp_clear_depth_val;
   uint8_t rp_clear_stencil_val;
   uint32_t **rp_vis_dwords;
   uint32_t rp_vis_count;
   uint32_t rp_vis_cap;
   bool rp_lrz_enabled;
   bool rp_lrz_valid;
   int rp_lrz_dir;
   uint32_t rp_lrz_pitch;
   uint32_t rp_lrz_height;
   uint32_t rp_lrz_size;
   uint32_t **rp_lrz_dwords;
   uint32_t rp_lrz_count;
   uint32_t rp_lrz_cap;
   uint32_t **rp_bin_lrz_dwords;
   uint32_t rp_bin_lrz_count;
   uint32_t rp_bin_lrz_cap;
};

static pthread_mutex_t g_a5xx_map_lock = PTHREAD_MUTEX_INITIALIZER;
static struct hash_table *g_a5xx_dev_map = NULL;
static struct hash_table *g_a5xx_cmd_map = NULL;
static void a5xx_stage_finish(struct tu_device *dev, struct tu_a5xx_shader_stage *st);

static struct tu_a5xx_dev_ctx *
a5xx_get_dev_ctx(struct tu_device *dev)
{
   pthread_mutex_lock(&g_a5xx_map_lock);
   if (!g_a5xx_dev_map)
      g_a5xx_dev_map = _mesa_pointer_hash_table_create(NULL);
   struct hash_entry *e = _mesa_hash_table_search(g_a5xx_dev_map, dev);
   struct tu_a5xx_dev_ctx *ctx;
   if (e) {
      ctx = static_cast<struct tu_a5xx_dev_ctx *>(e->data);
   } else {
      ctx = static_cast<struct tu_a5xx_dev_ctx *>(calloc(1, sizeof(*ctx)));
      mtx_init(&ctx->lock, mtx_plain);
      list_inithead(&ctx->uploads);
      list_inithead(&ctx->free_uploads);
      _mesa_hash_table_insert(g_a5xx_dev_map, dev, ctx);
   }
   pthread_mutex_unlock(&g_a5xx_map_lock);
   return ctx;
}

void
tu_a5xx_device_finish_pipeline(struct tu_device *dev)
{
   pthread_mutex_lock(&g_a5xx_map_lock);
   struct hash_entry *e = g_a5xx_dev_map ? _mesa_hash_table_search(g_a5xx_dev_map, dev) : NULL;
   struct tu_a5xx_dev_ctx *ctx = e ? static_cast<struct tu_a5xx_dev_ctx *>(e->data) : NULL;
   if (e)
      _mesa_hash_table_remove(g_a5xx_dev_map, e);
   pthread_mutex_unlock(&g_a5xx_map_lock);

   if (!ctx)
      return;
   for (int i = 0; i < 3; i++) {
      if (ctx->blit_pipe[i]) {
         a5xx_stage_finish(dev, &ctx->blit_pipe[i]->vs);
         a5xx_stage_finish(dev, &ctx->blit_pipe[i]->fs);
         free(ctx->blit_pipe[i]);
         ctx->blit_pipe[i] = NULL;
      }
   }
   if (ctx->vsc_size_bo)
      tu_bo_finish(dev, ctx->vsc_size_bo);
   if (ctx->vsc_pipe_bo)
      tu_bo_finish(dev, ctx->vsc_pipe_bo);
   if (ctx->lrz_bo)
      tu_bo_finish(dev, ctx->lrz_bo);
   list_for_each_entry_safe(struct tu_a5xx_upload_chunk, ch, &ctx->uploads, link) {
      list_del(&ch->link);
      tu_bo_finish(dev, ch->bo);
      free(ch);
   }
   list_for_each_entry_safe(struct tu_a5xx_upload_chunk, ch, &ctx->free_uploads, link) {
      list_del(&ch->link);
      tu_bo_finish(dev, ch->bo);
      free(ch);
   }
   mtx_destroy(&ctx->lock);
   free(ctx);
}

static bool
a5xx_ensure_vsc_bos(struct tu_device *dev,
                    uint64_t *size_iova_out,
                    uint64_t *pipe_iova_out)
{
   struct tu_a5xx_dev_ctx *ctx = a5xx_get_dev_ctx(dev);
   mtx_lock(&ctx->lock);
   if (!ctx->vsc_size_bo) {
      VkResult r = tu_bo_init_new(dev, NULL, &ctx->vsc_size_bo, 4096,
                                  TU_BO_ALLOC_INTERNAL_RESOURCE, "a5xx_vsc_size");
      if (r != VK_SUCCESS) {
         mtx_unlock(&ctx->lock);
         return false;
      }
      if (tu_bo_map(dev, ctx->vsc_size_bo, NULL) == VK_SUCCESS)
         memset(ctx->vsc_size_bo->map, 0, 4096);
   }
   if (!ctx->vsc_pipe_bo) {
      VkResult r = tu_bo_init_new(dev, NULL, &ctx->vsc_pipe_bo,
                                  A5XX_VSC_NUM_PIPES * A5XX_VSC_PIPE_SIZE,
                                  TU_BO_ALLOC_INTERNAL_RESOURCE, "a5xx_vsc_pipe");
      if (r != VK_SUCCESS) {
         mtx_unlock(&ctx->lock);
         return false;
      }
   }
   *size_iova_out = ctx->vsc_size_bo->iova;
   *pipe_iova_out = ctx->vsc_pipe_bo->iova;
   mtx_unlock(&ctx->lock);
   return true;
}

static bool
a5xx_ensure_lrz_bo(struct tu_device *dev, uint32_t needed, uint64_t *iova_out)
{
   struct tu_a5xx_dev_ctx *ctx = a5xx_get_dev_ctx(dev);
   mtx_lock(&ctx->lock);
   if (!ctx->lrz_bo || ctx->lrz_bo->size < needed) {
      struct tu_bo *new_bo = NULL;
      const uint32_t alloc_sz = MAX2(align(needed, 4096u), 128u * 1024u);
      VkResult r = tu_bo_init_new(dev, NULL, &new_bo, alloc_sz,
                                  TU_BO_ALLOC_INTERNAL_RESOURCE, "a5xx_lrz");
      if (r != VK_SUCCESS) {
         mtx_unlock(&ctx->lock);
         return false;
      }
      if (ctx->lrz_bo) {
         /* Keep old BO alive until device finish so in-flight GPU work stays valid. */
         struct tu_a5xx_upload_chunk *old =
            static_cast<struct tu_a5xx_upload_chunk *>(calloc(1, sizeof(*old)));
         if (old) {
            old->bo = ctx->lrz_bo;
            old->size = ctx->lrz_bo->size;
            old->used = old->size;
            list_addtail(&old->link, &ctx->uploads);
         } else {
            tu_bo_finish(dev, new_bo);
            mtx_unlock(&ctx->lock);
            return false;
         }
      }
      ctx->lrz_bo = new_bo;
   }
   *iova_out = ctx->lrz_bo->iova;
   mtx_unlock(&ctx->lock);
   return true;
}

static bool
a5xx_upload_alloc(struct tu_device *dev,
                  uint32_t size,
                  uint32_t align_bytes,
                  void **cpu_out,
                  uint64_t *iova_out)
{
   struct tu_a5xx_dev_ctx *ctx = a5xx_get_dev_ctx(dev);
   mtx_lock(&ctx->lock);

   struct tu_a5xx_upload_chunk *ch = NULL;
   if (!list_is_empty(&ctx->uploads)) {
      struct tu_a5xx_upload_chunk *tail =
         list_last_entry(&ctx->uploads, struct tu_a5xx_upload_chunk, link);
      uint32_t off = align(tail->used, align_bytes);
      if (off + size <= tail->size)
         ch = tail;
   }

   if (!ch) {
      const uint32_t alloc_sz = MAX2((uint32_t)A5XX_UPLOAD_BO_SIZE, align(size, 4096));
      ch = static_cast<struct tu_a5xx_upload_chunk *>(calloc(1, sizeof(*ch)));
      if (!ch) {
         mtx_unlock(&ctx->lock);
         return false;
      }
      VkResult res = tu_bo_init_new(dev, NULL, &ch->bo, alloc_sz,
                                    TU_BO_ALLOC_INTERNAL_RESOURCE, "a5xx_upload");
      if (res != VK_SUCCESS || tu_bo_map(dev, ch->bo, NULL) != VK_SUCCESS) {
         if (ch->bo)
            tu_bo_finish(dev, ch->bo);
         free(ch);
         mtx_unlock(&ctx->lock);
         return false;
      }
      ch->size = alloc_sz;
      ch->used = 0;
      list_addtail(&ch->link, &ctx->uploads);
   }

   uint32_t off = align(ch->used, align_bytes);
   ch->used = off + size;
   *cpu_out = static_cast<uint8_t *>(ch->bo->map) + off;
   *iova_out = ch->bo->iova + off;
   mtx_unlock(&ctx->lock);
   return true;
}

static struct tu_a5xx_cmd_state *a5xx_get_cmd_state(struct tu_cmd_buffer *cmd, bool create);

static bool
a5xx_cmd_upload_alloc(struct tu_cmd_buffer *cmd,
                      uint32_t size,
                      uint32_t align_bytes,
                      void **cpu_out,
                      uint64_t *iova_out)
{
   struct tu_device *dev = cmd->device;
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);

   struct tu_a5xx_upload_chunk *ch = NULL;
   if (!list_is_empty(&st->cmd_uploads)) {
      struct tu_a5xx_upload_chunk *tail =
         list_last_entry(&st->cmd_uploads, struct tu_a5xx_upload_chunk, link);
      uint32_t off = align(tail->used, align_bytes);
      if (off + size <= tail->size)
         ch = tail;
   }

   if (!ch) {
      const uint32_t need = align(size, 4096);
      struct tu_a5xx_dev_ctx *ctx = a5xx_get_dev_ctx(dev);
      mtx_lock(&ctx->lock);
      list_for_each_entry_safe(struct tu_a5xx_upload_chunk, fc, &ctx->free_uploads, link) {
         if (fc->size >= need) {
            list_del(&fc->link);
            ctx->free_upload_count--;
            fc->used = 0;
            ch = fc;
            break;
         }
      }
      mtx_unlock(&ctx->lock);
   }

   if (!ch) {
      const uint32_t alloc_sz = MAX2((uint32_t)A5XX_UPLOAD_BO_SIZE, align(size, 4096));
      ch = static_cast<struct tu_a5xx_upload_chunk *>(calloc(1, sizeof(*ch)));
      if (!ch)
         return false;
      VkResult res = tu_bo_init_new(dev, NULL, &ch->bo, alloc_sz,
                                    TU_BO_ALLOC_INTERNAL_RESOURCE, "a5xx_cmd_upload");
      if (res != VK_SUCCESS || tu_bo_map(dev, ch->bo, NULL) != VK_SUCCESS) {
         if (ch->bo)
            tu_bo_finish(dev, ch->bo);
         free(ch);
         return false;
      }
      ch->size = alloc_sz;
      ch->used = 0;
   }

   if (list_is_empty(&st->cmd_uploads) ||
       list_last_entry(&st->cmd_uploads, struct tu_a5xx_upload_chunk, link) != ch) {
      list_addtail(&ch->link, &st->cmd_uploads);
   }

   uint32_t off = align(ch->used, align_bytes);
   ch->used = off + size;
   *cpu_out = static_cast<uint8_t *>(ch->bo->map) + off;
   *iova_out = ch->bo->iova + off;
   return true;
}

bool
tu_a5xx_alloc_scratch(struct tu_cmd_buffer *cmd,
                      uint32_t size,
                      uint32_t align_bytes,
                      void **cpu_out,
                      uint64_t *iova_out)
{
   return a5xx_cmd_upload_alloc(cmd, size, align_bytes, cpu_out, iova_out);
}

static void
a5xx_cmd_release_rp_resources(struct tu_cmd_buffer *cmd, struct tu_a5xx_cmd_state *st)
{
   if (st->rp_cs_list.next) {
      list_for_each_entry_safe(struct tu_a5xx_rp_cs_node, node, &st->rp_cs_list, link) {
         list_del(&node->link);
         tu_cs_finish(&node->draw_cs);
         if (node->has_bin_cs)
            tu_cs_finish(&node->bin_cs);
         free(node);
      }
   }
   if (st->cmd_uploads.next && !list_is_empty(&st->cmd_uploads)) {
      struct tu_device *dev = cmd->device;
      struct tu_a5xx_dev_ctx *ctx = a5xx_get_dev_ctx(dev);
      mtx_lock(&ctx->lock);
      list_for_each_entry_safe(struct tu_a5xx_upload_chunk, ch, &st->cmd_uploads, link) {
         list_del(&ch->link);
         ch->used = 0;
         if (ctx->free_upload_count < 32 && ch->size <= A5XX_UPLOAD_BO_SIZE * 4) {
            list_addtail(&ch->link, &ctx->free_uploads);
            ctx->free_upload_count++;
         } else {
            tu_bo_finish(dev, ch->bo);
            free(ch);
         }
      }
      mtx_unlock(&ctx->lock);
   }
   free(st->rp_vis_dwords);
   st->rp_vis_dwords = NULL;
   st->rp_vis_count = 0;
   st->rp_vis_cap = 0;
   free(st->rp_lrz_dwords);
   st->rp_lrz_dwords = NULL;
   st->rp_lrz_count = 0;
   st->rp_lrz_cap = 0;
   free(st->rp_bin_lrz_dwords);
   st->rp_bin_lrz_dwords = NULL;
   st->rp_bin_lrz_count = 0;
   st->rp_bin_lrz_cap = 0;
   st->cur_rp_cs = NULL;
}

static struct tu_a5xx_cmd_state *
a5xx_get_cmd_state(struct tu_cmd_buffer *cmd, bool create)
{
   pthread_mutex_lock(&g_a5xx_map_lock);
   if (!g_a5xx_cmd_map && create)
      g_a5xx_cmd_map = _mesa_pointer_hash_table_create(NULL);
   struct hash_entry *e = g_a5xx_cmd_map ? _mesa_hash_table_search(g_a5xx_cmd_map, cmd) : NULL;
   struct tu_a5xx_cmd_state *st = e ? static_cast<struct tu_a5xx_cmd_state *>(e->data) : NULL;
   if (!st && create) {
      st = static_cast<struct tu_a5xx_cmd_state *>(calloc(1, sizeof(*st)));
      list_inithead(&st->rp_cs_list);
      list_inithead(&st->cmd_uploads);
      _mesa_hash_table_insert(g_a5xx_cmd_map, cmd, st);
   }
   pthread_mutex_unlock(&g_a5xx_map_lock);
   return st;
}

void
tu_a5xx_cmd_invalidate_draw_cache(struct tu_cmd_buffer *cmd)
{
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, false);
   if (st) {
      st->draw_cache.valid = false;
      st->bin_cache.valid = false;
   }
}

void
tu_a5xx_cmd_reset_pipeline_state(struct tu_cmd_buffer *cmd)
{
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, false);
   if (st) {
      a5xx_cmd_release_rp_resources(cmd, st);
      memset(st, 0, sizeof(*st));
      list_inithead(&st->rp_cs_list);
      list_inithead(&st->cmd_uploads);
   }
}

static void
a5xx_cmd_free_pipeline_state(struct tu_cmd_buffer *cmd)
{
   struct tu_a5xx_cmd_state *st = NULL;
   pthread_mutex_lock(&g_a5xx_map_lock);
   struct hash_entry *e = g_a5xx_cmd_map ? _mesa_hash_table_search(g_a5xx_cmd_map, cmd) : NULL;
   if (e) {
      st = static_cast<struct tu_a5xx_cmd_state *>(e->data);
      _mesa_hash_table_remove(g_a5xx_cmd_map, e);
   }
   pthread_mutex_unlock(&g_a5xx_map_lock);
   if (st) {
      a5xx_cmd_release_rp_resources(cmd, st);
      free(st);
   }
}

/* ---- Descriptor layout lookup helpers ---- */

static const struct tu_a5xx_desc_binding *
find_binding(const struct tu_a5xx_desc_set_layout *layout, uint32_t binding)
{
   if (!layout)
      return NULL;
   for (uint32_t i = 0; i < layout->binding_count; i++) {
      if (layout->bindings[i].binding == binding)
         return &layout->bindings[i];
   }
   return NULL;
}

/* ---- NIR lowering for non-bindless A5xx ---- */

static const struct spirv_to_nir_options a5xx_spirv_options = {
   .mediump_16bit_alu = false,
   .ubo_addr_format = nir_address_format_32bit_index_offset,
   .ssbo_addr_format = nir_address_format_32bit_index_offset,
   .phys_ssbo_addr_format = nir_address_format_64bit_global,
   .push_const_addr_format = nir_address_format_logical,
   .shared_addr_format = nir_address_format_32bit_offset,
   .global_addr_format = nir_address_format_64bit_global,
   .min_ubo_alignment = 64,
   .min_ssbo_alignment = 4,
};

struct a5xx_lower_desc_ctx {
   const struct tu_a5xx_pipeline_layout *layout;
};

static bool
a5xx_lower_desc_intr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct a5xx_lower_desc_ctx *ctx =
      static_cast<const struct a5xx_lower_desc_ctx *>(data);
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      const uint32_t set = nir_intrinsic_desc_set(intr);
      const uint32_t binding = nir_intrinsic_binding(intr);
      const nir_descriptor_type dtype = nir_intrinsic_desc_type(intr);
      const bool is_ssbo = (dtype == nir_descriptor_type_storage_buffer);
      uint32_t base = 0;
      if (set < ctx->layout->set_count && ctx->layout->set_layouts[set]) {
         const struct tu_a5xx_desc_binding *bl =
            find_binding(ctx->layout->set_layouts[set], binding);
         if (bl) {
            base = is_ssbo
               ? (ctx->layout->set_ssbo_base[set] + bl->ssbo_base)
               : (ctx->layout->set_ubo_base[set] + bl->ubo_base);
         }
      }
      nir_def *idx = nir_iadd_imm(b, intr->src[0].ssa, base);
      nir_def_replace(&intr->def, nir_vec2(b, idx, nir_imm_int(b, 0)));
      return true;
   }
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      nir_deref_instr *deref = nir_def_as_deref(intr->src[0].ssa);
      uint32_t const_idx = 0;
      while (deref && deref->deref_type != nir_deref_type_var) {
         if (deref->deref_type == nir_deref_type_array &&
             nir_src_is_const(deref->arr.index))
            const_idx += nir_src_as_uint(deref->arr.index);
         deref = nir_deref_instr_parent(deref);
      }
      if (!deref)
         return false;
      const uint32_t set = deref->var->data.descriptor_set;
      const uint32_t binding = deref->var->data.binding;
      uint32_t slot = const_idx;
      if (set < ctx->layout->set_count && ctx->layout->set_layouts[set]) {
         const struct tu_a5xx_desc_binding *bl =
            find_binding(ctx->layout->set_layouts[set], binding);
         if (bl)
            slot += ctx->layout->set_img_base[set] + bl->img_base;
      }
      nir_rewrite_image_intrinsic(intr, nir_imm_int(b, slot),
                                  nir_image_intrinsic_type_default);
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex: {
      nir_def *old = intr->src[0].ssa;
      nir_def *delta = intr->src[1].ssa;
      nir_def_replace(&intr->def,
                      nir_vec2(b, nir_iadd(b, nir_channel(b, old, 0), delta),
                               nir_channel(b, old, 1)));
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor: {
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   }
   case nir_intrinsic_load_push_constant: {
      if (ctx->layout->push_ubo_slot < 0)
         return false;
      nir_def *off = nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr));
      nir_def *val = nir_load_ubo(
         b, intr->def.num_components, intr->def.bit_size,
         nir_imm_int(b, (uint32_t)ctx->layout->push_ubo_slot),
         off,
         .align_mul = 4,
         .align_offset = 0,
         .range_base = nir_intrinsic_base(intr),
         .range = nir_intrinsic_range(intr));
      nir_def_replace(&intr->def, val);
      return true;
   }
   default:
      return false;
   }
}

static bool
a5xx_resolve_tex_deref(nir_builder *b,
                       nir_tex_instr *tex,
                       unsigned src_idx,
                       const struct tu_a5xx_pipeline_layout *layout,
                       bool is_sampler)
{
   nir_deref_instr *deref = nir_def_as_deref(tex->src[src_idx].src.ssa);
   nir_def *dyn_idx = NULL;
   uint32_t const_idx = 0;

   while (deref && deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type == nir_deref_type_array) {
         if (nir_src_is_const(deref->arr.index)) {
            const_idx += nir_src_as_uint(deref->arr.index);
         } else {
            dyn_idx = dyn_idx ? nir_iadd(b, dyn_idx, deref->arr.index.ssa)
                              : deref->arr.index.ssa;
         }
      }
      deref = nir_deref_instr_parent(deref);
   }

   if (!deref)
      return false;

   nir_variable *var = deref->var;
   const uint32_t set = var->data.descriptor_set;
   const uint32_t binding = var->data.binding;
   uint32_t slot = const_idx;
   if (set < layout->set_count && layout->set_layouts[set]) {
      const struct tu_a5xx_desc_binding *bl =
         find_binding(layout->set_layouts[set], binding);
      if (bl) {
         slot += is_sampler ? (layout->set_samp_base[set] + bl->samp_base)
                            : (layout->set_tex_base[set] + bl->tex_base);
      }
   }

   nir_tex_instr_remove_src(tex, src_idx);
   if (is_sampler) {
      tex->sampler_index = slot;
      if (dyn_idx) {
         nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset,
                               nir_iadd_imm(b, dyn_idx, slot));
         tex->sampler_index = 0;
      }
   } else {
      tex->texture_index = slot;
      if (dyn_idx) {
         nir_tex_instr_add_src(tex, nir_tex_src_texture_offset,
                               nir_iadd_imm(b, dyn_idx, slot));
         tex->texture_index = 0;
      }
   }
   return true;
}

static bool
a5xx_lower_tex_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   const struct a5xx_lower_desc_ctx *ctx =
      static_cast<const struct a5xx_lower_desc_ctx *>(data);
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   b->cursor = nir_before_instr(instr);

   bool progress = false;
   int t_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (t_idx >= 0)
      progress |= a5xx_resolve_tex_deref(b, tex, t_idx, ctx->layout, false);
   int s_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (s_idx >= 0)
      progress |= a5xx_resolve_tex_deref(b, tex, s_idx, ctx->layout, true);
   return progress;
}

static bool
a5xx_compile_stage(struct tu_device *dev,
                   VkPipelineCreateFlags2KHR pipeline_flags,
                   const VkPipelineShaderStageCreateInfo *stage_info,
                   const struct tu_a5xx_pipeline_layout *layout,
                   struct tu_a5xx_shader_stage *out)
{
   void *mem_ctx = ralloc_context(NULL);
   const nir_shader_compiler_options *nir_opts =
      ir3_get_compiler_options(dev->compiler);
   nir_shader *nir = NULL;

   VkResult res = vk_pipeline_shader_stage_to_nir(
      &dev->vk, pipeline_flags, stage_info,
      &a5xx_spirv_options, nir_opts, mem_ctx, &nir);
   if (res != VK_SUCCESS || !nir) {
      mesa_loge("tu-a5xx: failed to translate SPIR-V to NIR (res=%d)", res);
      ralloc_free(mem_ctx);
      return false;
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_lower_terminate_to_demote);
      if (progress) {
         NIR_PASS(_, nir, nir_lower_halt_to_return);
         NIR_PASS(_, nir, nir_lower_returns);
      }
   }

   nir->info.num_ubos = layout->total_ubos + (layout->push_ubo_slot >= 0 ? 1 : 0);
   nir->info.num_ssbos = layout->total_ssbos;
   nir->info.num_images = layout->total_imgs;

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);
   NIR_PASS(_, nir, nir_lower_system_values);
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      const nir_lower_compute_system_values_options cs_opts = {
         .has_base_global_invocation_id = false,
         .has_base_workgroup_id = false,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_opts);
   }
   NIR_PASS(_, nir, nir_lower_is_helper_invocation);

   struct ir3_optimize_options opt_opts = {};
   ir3_optimize_loop(dev->compiler, &opt_opts, nir);

   ir3_nir_lower_io_vars_to_temporaries(nir);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      auto shared_info = [](const struct glsl_type *type, unsigned *size, unsigned *align) {
         unsigned comp_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
         unsigned length = glsl_get_vector_elements(type);
         *size = comp_size * length;
         *align = comp_size;
      };
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_mem_shared, shared_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
   }

   struct a5xx_lower_desc_ctx dctx = { .layout = layout };
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, a5xx_lower_desc_intr,
            nir_metadata_control_flow, &dctx);
   NIR_PASS(_, nir, nir_shader_instructions_pass, a5xx_lower_tex_instr,
            nir_metadata_control_flow, &dctx);

   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);

   nir_lower_mem_access_bit_sizes_options bit_opts = {
      .callback = ir3_mem_access_size_align,
      .modes = (nir_variable_mode)(nir_var_mem_ubo | nir_var_mem_ssbo),
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &bit_opts);

   ir3_nir_lower_io(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct ir3_shader_nir_options ir3_nir_opts = {};
   ir3_finalize_nir(dev->compiler, &ir3_nir_opts, nir);

   struct ir3_shader_options sh_opts = {
      .api_wavesize = IR3_SINGLE_ONLY,
      .real_wavesize = IR3_SINGLE_ONLY,
      .push_consts_type = IR3_PUSH_CONSTS_NONE,
      .nir_options = ir3_nir_opts,
   };

   /* ir3_shader_from_nir takes ownership of nir and frees it on destroy. */
   ralloc_steal(NULL, nir);
   struct ir3_shader *ir3_sh = ir3_shader_from_nir(dev->compiler, nir, &sh_opts);
   if (!ir3_sh) {
      mesa_loge("tu-a5xx: ir3_shader_from_nir failed");
      ralloc_free(nir);
      ralloc_free(mem_ctx);
      return false;
   }

   struct ir3_shader_key ir3_key = {};
   struct ir3_shader_variant *v = ir3_shader_create_variant(ir3_sh, &ir3_key, false);
   if (!v || !v->bin) {
      mesa_loge("tu-a5xx: ir3_shader_create_variant failed");
      ir3_shader_destroy(ir3_sh);
      ralloc_free(mem_ctx);
      return false;
   }

   const uint32_t bin_bytes = v->info.size;
   mtx_lock(&dev->pipeline_mutex);
   res = tu_suballoc_bo_alloc(&out->bin_bo, &dev->pipeline_suballoc,
                              align(bin_bytes, 128), 128);
   mtx_unlock(&dev->pipeline_mutex);
   if (res != VK_SUCCESS) {
      mesa_loge("tu-a5xx: failed to suballoc shader BO (%u bytes)", bin_bytes);
      ir3_shader_destroy(ir3_sh);
      ralloc_free(mem_ctx);
      return false;
   }
   void *dst = tu_suballoc_bo_map(&out->bin_bo);
   if (!dst) {
      mesa_loge("tu-a5xx: tu_suballoc_bo_map returned NULL (%u bytes)", bin_bytes);
      mtx_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &out->bin_bo);
      mtx_unlock(&dev->pipeline_mutex);
      ir3_shader_destroy(ir3_sh);
      ralloc_free(mem_ctx);
      return false;
   }
   memcpy(dst, v->bin, bin_bytes);

   if (v->pvtmem_size > 0) {
      const uint32_t per_fiber = align(v->pvtmem_size, 512);
      const uint32_t fibers = dev->physical_device->info->fibers_per_sp;
      const uint32_t per_sp = align(per_fiber * fibers, 1 << 12);
      const uint32_t total = per_sp * dev->physical_device->info->num_sp_cores;
      res = tu_bo_init_new(dev, NULL, &out->pvtmem_bo, total,
                           TU_BO_ALLOC_INTERNAL_RESOURCE, "a5xx_pvtmem");
      if (res != VK_SUCCESS) {
         mtx_lock(&dev->pipeline_mutex);
         tu_suballoc_bo_free(&dev->pipeline_suballoc, &out->bin_bo);
         mtx_unlock(&dev->pipeline_mutex);
         ir3_shader_destroy(ir3_sh);
         ralloc_free(mem_ctx);
         return false;
      }
      out->pvtmem_per_fiber = per_fiber;
      out->pvtmem_per_sp = per_sp;
   }

   out->const_data_offset = v->info.constant_data_offset;
   out->const_data_size = v->constant_data_size;
   if (out->const_data_size > 0) {
      out->const_data_copy = static_cast<uint32_t *>(malloc(out->const_data_size));
      memcpy(out->const_data_copy,
             reinterpret_cast<const uint8_t *>(v->bin) + out->const_data_offset,
             out->const_data_size);
   }

   out->const_state = *ir3_const_state(v);
   out->imm_count = v->imm_state.count;
   if (out->imm_count > 0) {
      out->imm_values = static_cast<uint32_t *>(malloc(out->imm_count * sizeof(uint32_t)));
      memcpy(out->imm_values, v->imm_state.values, out->imm_count * sizeof(uint32_t));
   }
   out->constlen_vec4 = v->constlen;
   out->instrlen = v->instrlen;

   /* Keep ir3_sh alive via v->shader or copy fields? Wait: ir3_shader_destroy
    * frees variants too! So keep v->shader alive until DestroyPipeline.
    */
   out->variant = v;
   ralloc_free(mem_ctx);
   return true;
}

static void
a5xx_stage_finish(struct tu_device *dev, struct tu_a5xx_shader_stage *st)
{
   if (st->bin_bo.bo) {
      mtx_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &st->bin_bo);
      mtx_unlock(&dev->pipeline_mutex);
   }
   if (st->pvtmem_bo)
      tu_bo_finish(dev, st->pvtmem_bo);
   free(st->const_data_copy);
   free(st->imm_values);
   if (st->variant && st->variant->shader)
      ir3_shader_destroy(st->variant->shader);
   memset(st, 0, sizeof(*st));
}

static void
fill_hw_prog(struct tu_a5xx_pipeline *p)
{
   const struct ir3_shader_variant *vs = p->vs.variant;
   const struct ir3_shader_variant *fs = p->fs.variant;
   struct tu_a5xx_hw_prog *hp = &p->hw_prog;
   memset(hp, 0, sizeof(*hp));

   hp->vs.iova = p->vs.bin_bo.iova;
   hp->vs.pvtmem_iova = p->vs.pvtmem_bo ? p->vs.pvtmem_bo->iova : 0;
   hp->vs.pvtmem_per_fiber = p->vs.pvtmem_per_fiber;
   hp->vs.pvtmem_per_sp = p->vs.pvtmem_per_sp;
   hp->vs.instrlen = vs->instrlen;
   hp->vs.constlen = DIV_ROUND_UP(vs->constlen, 4);
   hp->vs.max_reg = vs->info.max_reg;
   hp->vs.max_half_reg = vs->info.max_half_reg;
   hp->vs.branchstack = ir3_shader_branchstack_hw(vs);
   hp->vs.need_pixlod = vs->need_pixlod;
   hp->vs.has_ssbo = vs->has_ssbo;
   hp->vs.writes_psize = vs->writes_psize;
   hp->vs.clip_mask = vs->clip_mask;
   hp->vs.cull_mask = vs->cull_mask;
   hp->vs.vertex_regid = ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   hp->vs.instance_regid = ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);

   hp->fs.iova = p->fs.bin_bo.iova;
   hp->fs.pvtmem_iova = p->fs.pvtmem_bo ? p->fs.pvtmem_bo->iova : 0;
   hp->fs.pvtmem_per_fiber = p->fs.pvtmem_per_fiber;
   hp->fs.pvtmem_per_sp = p->fs.pvtmem_per_sp;
   hp->fs.instrlen = fs->instrlen;
   hp->fs.constlen = DIV_ROUND_UP(fs->constlen, 4);
   hp->fs.max_reg = fs->info.max_reg;
   hp->fs.max_half_reg = fs->info.max_half_reg;
   hp->fs.branchstack = ir3_shader_branchstack_hw(fs);
   hp->fs.double_threadsize = fs->info.double_threadsize;
   hp->fs.need_pixlod = fs->need_pixlod;
   hp->fs.has_ssbo = fs->has_ssbo || p->layout_copy.total_ssbos > 0 ||
                     p->layout_copy.total_imgs > 0;
   hp->fs.total_in_gt0 = fs->total_in > 0;
   hp->fs.writes_pos = fs->writes_pos;
   hp->fs.writes_smask = fs->writes_smask;
   hp->fs.no_earlyz = fs->no_earlyz;
   hp->fs.has_kill = fs->has_kill;
   hp->fs.frag_face = fs->frag_face;
   hp->fs.sample_shading = fs->sample_shading;
   hp->fs.dual_src_blend = fs->dual_src_blend;
   hp->fs.fragcoord_compmask = fs->fragcoord_compmask;

   if (fs->color0_mrt) {
      uint32_t c0 = ir3_find_output_regid(fs, FRAG_RESULT_COLOR);
      for (int i = 0; i < 8; i++)
         hp->fs.color_regid[i] = c0;
   } else {
      for (int i = 0; i < 8; i++)
         hp->fs.color_regid[i] = ir3_find_output_regid(fs, FRAG_RESULT_DATA0 + i);
   }

   hp->fs.posz_regid = ir3_find_output_regid(fs, FRAG_RESULT_DEPTH);
   hp->fs.smask_regid = ir3_find_output_regid(fs, FRAG_RESULT_SAMPLE_MASK);
   hp->fs.face_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   hp->fs.coord_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
   hp->fs.samp_id_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   hp->fs.samp_mask_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
   for (unsigned i = 0; i < 7; i++) {
      hp->fs.ij_regid[i] =
         ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);
   }

   for (int j = -1; (j = ir3_next_varying(fs, j)) < (int)fs->inputs_count;) {
      if (fs->inputs[j].flat) {
         uint32_t loc = fs->inputs[j].inloc;
         for (int c = 0; c < 4; c++) {
            if (fs->inputs[j].compmask & (1u << c)) {
               hp->fs.vinterp[loc / 16] |= 1u << ((loc % 16) * 2);
               loc++;
            }
         }
      }
   }

   struct ir3_shader_linkage l = {};
   ir3_link_shaders(&l, vs, fs, true);

   uint32_t pos_regid = ir3_find_output_regid(vs, VARYING_SLOT_POS);
   uint32_t psize_regid = ir3_find_output_regid(vs, VARYING_SLOT_PSIZ);
   uint32_t clip0_regid = ir3_find_output_regid(vs, VARYING_SLOT_CLIP_DIST0);
   uint32_t clip1_regid = ir3_find_output_regid(vs, VARYING_SLOT_CLIP_DIST1);
   uint8_t clip_cull = vs->clip_mask | vs->cull_mask;

   hp->varmask[0] = l.varmask[0];
   hp->varmask[1] = l.varmask[1];
   hp->varmask[2] = l.varmask[2];
   hp->varmask[3] = l.varmask[3];
   hp->clip0_loc = l.clip0_loc;
   hp->clip1_loc = l.clip1_loc;
   hp->pos_loc = l.max_loc;
   hp->psize_loc = 0xff;

   if (VALIDREG(pos_regid))
      ir3_link_add(&l, VARYING_SLOT_POS, pos_regid, 0xf, l.max_loc);
   if (VALIDREG(psize_regid)) {
      hp->psize_loc = l.max_loc;
      ir3_link_add(&l, VARYING_SLOT_PSIZ, psize_regid, 0x1, l.max_loc);
   }
   if (hp->clip0_loc == 0xff && VALIDREG(clip0_regid) && (clip_cull & 0xf)) {
      hp->clip0_loc = l.max_loc;
      ir3_link_add(&l, VARYING_SLOT_CLIP_DIST0, clip0_regid, clip_cull & 0xf, l.max_loc);
   }
   if (hp->clip1_loc == 0xff && VALIDREG(clip1_regid) && (clip_cull >> 4)) {
      hp->clip1_loc = l.max_loc;
      ir3_link_add(&l, VARYING_SLOT_CLIP_DIST1, clip1_regid, clip_cull >> 4, l.max_loc);
   }

   hp->max_loc = l.max_loc;
   hp->var_cnt = l.cnt;
   for (uint32_t i = 0; i < l.cnt; i++) {
      hp->var[i].slot = l.var[i].slot;
      hp->var[i].regid = l.var[i].regid;
      hp->var[i].compmask = l.var[i].compmask;
      hp->var[i].loc = l.var[i].loc;
   }
   hp->rasterizer_discard = p->rast.rasterizer_discard;
   hp->provoking_last = p->rast.provoking_last;
}

/* ---- Stage constants & textures emission ---- */


static void
a5xx_emit_image_dims_consts(struct tu_cs *cs,
                            const struct tu_a5xx_pipeline_layout *layout,
                            const struct tu_a5xx_desc_set *const *sets,
                            const struct tu_a5xx_shader_stage *st,
                            bool is_cs,
                            bool is_fs)
{
   const struct ir3_const_state *cs_state = &st->const_state;
   if (cs_state->image_dims.count == 0 ||
       !ir3_const_can_upload(&cs_state->allocs, IR3_CONST_ALLOC_IMAGE_DIMS,
                             st->constlen_vec4))
      return;

   uint32_t off_vec4 = cs_state->allocs.consts[IR3_CONST_ALLOC_IMAGE_DIMS].offset_vec4;
   uint32_t dwords = align(cs_state->image_dims.count, 4);
   if (off_vec4 * 4 + dwords > st->constlen_vec4 * 4)
      return;

   struct tu_a5xx_hw_image_desc flat[A5XX_MAX_IMG_SLOTS] = {};
   for (uint32_t s = 0; s < layout->set_count; s++) {
      const struct tu_a5xx_desc_set_layout *dl = layout->set_layouts[s];
      const struct tu_a5xx_desc_set *ds = sets[s];
      if (!dl || !ds)
         continue;
      for (uint32_t bi = 0; bi < dl->binding_count; bi++) {
         const struct tu_a5xx_desc_binding *bl = &dl->bindings[bi];
         if (!bl->img_count)
            continue;
         for (uint32_t k = 0; k < bl->img_count; k++) {
            uint32_t src_slot = bl->img_base + k;
            uint32_t dst_slot = layout->set_img_base[s] + src_slot;
            if (src_slot < A5XX_MAX_IMG_SLOTS && dst_slot < A5XX_MAX_IMG_SLOTS)
               flat[dst_slot] = ds->imgs[src_slot];
         }
      }
   }

   uint32_t tmp[64];
   uint32_t *dims = dwords <= 64 ? tmp : static_cast<uint32_t *>(calloc(dwords, 4));
   if (dwords <= 64)
      memset(dims, 0, dwords * 4);

   unsigned mask = cs_state->image_dims.mask;
   while (mask) {
      unsigned idx = u_bit_scan(&mask);
      unsigned off = cs_state->image_dims.off[idx];
      if (idx < A5XX_MAX_IMG_SLOTS && flat[idx].valid && off + 3 <= dwords) {
         dims[off + 0] = util_format_get_blocksize(flat[idx].format);
         dims[off + 1] = flat[idx].pitch;
         dims[off + 2] = flat[idx].array_pitch;
      }
   }

   tu_cs_reserve(cs, 8 + dwords);
   if (is_cs)
      cs->cur += tu_a5xx_hw_emit_cs_const_direct(cs->cur, off_vec4 * 4, dwords, dims);
   else
      cs->cur += tu_a5xx_hw_emit_const_direct(cs->cur, is_fs, off_vec4 * 4, dwords, dims);

   if (dims != tmp)
      free(dims);
}

static void
a5xx_emit_stage_consts(struct tu_cmd_buffer *cmd,
                       struct tu_cs *cs,
                       const struct tu_a5xx_shader_stage *st,
                       bool is_fs,
                       const struct tu_a5xx_pipeline_layout *layout,
                       const struct tu_a5xx_cmd_state *cst,
                       bool indexed,
                       int32_t vtxid_base,
                       uint32_t instid_base,
                       uint64_t pc_iova_in,
                       const uint8_t *pc_cpu_in)
{
   struct tu_device *dev = cmd->device;
   const struct ir3_const_state *cs_state = &st->const_state;
   const uint32_t max_dwords = st->constlen_vec4 * 4;
   if (!max_dwords)
      return;

   /* Collect flat UBO buffer pointers + host pointers for this draw. */
   uint64_t ubo_iovas[A5XX_MAX_UBO_SLOTS] = {};
   const uint8_t *ubo_maps[A5XX_MAX_UBO_SLOTS] = {};
   uint32_t ubo_sizes[A5XX_MAX_UBO_SLOTS] = {};

   for (uint32_t s = 0; s < layout->set_count; s++) {
      const struct tu_a5xx_desc_set *ds = cst->sets[s];
      if (!ds || !ds->layout)
         continue;
      const uint32_t base = layout->set_ubo_base[s];
      for (uint32_t bi = 0; bi < ds->layout->binding_count; bi++) {
         const struct tu_a5xx_desc_binding *bl = &ds->layout->bindings[bi];
         for (uint32_t k = 0; k < bl->ubo_count; k++) {
            uint32_t slot = base + bl->ubo_base + k;
            if (slot >= A5XX_MAX_UBO_SLOTS)
               continue;
            const struct tu_a5xx_ubo_desc *ud = &ds->ubos[bl->ubo_base + k];
            if (!ud->buffer || !ud->buffer->bo)
               continue;
            uint64_t off = ud->offset;
            if (bl->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
               uint32_t di = bl->dyn_base + k;
               if (di < cst->dyn_offset_counts[s])
                  off += cst->dyn_offsets[s][di];
            }
            ubo_iovas[slot] = ud->buffer->vk.device_address + off;
            if (tu_bo_map(dev, ud->buffer->bo, NULL) == VK_SUCCESS) {
               ubo_maps[slot] = static_cast<const uint8_t *>(ud->buffer->bo->map) +
                                (ubo_iovas[slot] - ud->buffer->bo->iova);
               ubo_sizes[slot] = (ud->range == VK_WHOLE_SIZE)
                  ? (uint32_t)(ud->buffer->vk.size - off)
                  : (uint32_t)ud->range;
            }
         }
      }
   }

   /* Upload push constants once if the layout uses them. */
   if (layout->push_ubo_slot >= 0 && layout->push_constant_size > 0) {
      const uint32_t pc_sz = align(layout->push_constant_size, 16);
      if (pc_iova_in && pc_cpu_in) {
         ubo_iovas[layout->push_ubo_slot] = pc_iova_in;
         ubo_maps[layout->push_ubo_slot] = pc_cpu_in;
         ubo_sizes[layout->push_ubo_slot] = pc_sz;
      } else {
         void *pc_cpu = NULL;
         uint64_t pc_iova = 0;
         if (a5xx_cmd_upload_alloc(cmd, pc_sz, 64, &pc_cpu, &pc_iova)) {
            memset(pc_cpu, 0, pc_sz);
            memcpy(pc_cpu, cst->push_constants, layout->push_constant_size);
            ubo_iovas[layout->push_ubo_slot] = pc_iova;
            ubo_maps[layout->push_ubo_slot] = static_cast<const uint8_t *>(pc_cpu);
            ubo_sizes[layout->push_ubo_slot] = pc_sz;
         }
      }
   }

   /* 1. Pushed UBO ranges + NIR constant_data ranges. */
   const struct ir3_ubo_analysis_state *us = &cs_state->ubo_state;
   for (unsigned i = 0; i < us->num_enabled; i++) {
      const struct ir3_ubo_range *r = &us->range[i];
      if (r->offset >= max_dwords * 4)
         continue;
      uint32_t size = MIN2(r->end - r->start, max_dwords * 4 - r->offset);
      size = align(size, 16);
      if (!size)
         continue;

      const uint32_t dwords = size / 4;
      uint32_t tmp[256];
      uint32_t *buf = dwords <= 256 ? tmp : static_cast<uint32_t *>(calloc(dwords, 4));
      if (dwords <= 256)
         memset(buf, 0, size);

      if (r->ubo.block == cs_state->consts_ubo.idx && st->const_data_copy) {
         if (r->start < st->const_data_size) {
            memcpy(buf,
                   reinterpret_cast<const uint8_t *>(st->const_data_copy) + r->start,
                   MIN2(size, st->const_data_size - r->start));
         }
      } else if (r->ubo.block < A5XX_MAX_UBO_SLOTS && ubo_maps[r->ubo.block]) {
         if (r->start < ubo_sizes[r->ubo.block]) {
            memcpy(buf, ubo_maps[r->ubo.block] + r->start,
                   MIN2(size, ubo_sizes[r->ubo.block] - r->start));
         }
      }

      tu_cs_reserve(cs, 8 + dwords);
      cs->cur += tu_a5xx_hw_emit_const_direct(cs->cur, is_fs, r->offset / 4, dwords, buf);
      if (buf != tmp)
         free(buf);
   }

   /* 1b. VS driver params (draw_id, vtxid_base, instid_base, is_indexed_draw, ...). */
   if (!is_fs && st->variant && st->variant->need_driver_params &&
       ir3_const_can_upload(&cs_state->allocs, IR3_CONST_ALLOC_DRIVER_PARAMS,
                            st->constlen_vec4)) {
      uint32_t off_vec4 = cs_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      uint32_t dp_dwords = MIN2(cs_state->num_driver_params,
                                (st->constlen_vec4 - off_vec4) * 4);
      dp_dwords = align(dp_dwords, 4);
      struct ir3_driver_params_vs dp = {};
      dp.draw_id = 0;
      dp.vtxid_base = (uint32_t)vtxid_base;
      dp.instid_base = instid_base;
      dp.vtxcnt_max = 0;
      dp.is_indexed_draw = indexed ? ~0u : 0u;
      dp.view_index = 0;
      dp_dwords = MIN2(dp_dwords, (uint32_t)(sizeof(dp) / 4));
      if (dp_dwords > 0) {
         tu_cs_reserve(cs, 8 + dp_dwords);
         cs->cur += tu_a5xx_hw_emit_const_direct(
            cs->cur, false, off_vec4 * 4, dp_dwords,
            reinterpret_cast<const uint32_t *>(&dp));
      }
   }

   /* 2. UBO base pointers (for non-pushed dynamic UBO accesses). */
   if (ir3_const_can_upload(&cs_state->allocs, IR3_CONST_ALLOC_UBO_PTRS, st->constlen_vec4)) {
      uint32_t off_vec4 = cs_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4;
      uint32_t num = cs_state->num_ubos;
      if (num > 0 && off_vec4 * 4 + num <= max_dwords) {
         uint64_t ptrs[A5XX_MAX_UBO_SLOTS + 1] = {};
         uint32_t n = MIN2(num, A5XX_MAX_UBO_SLOTS);
         for (uint32_t i = 0; i < n; i++) {
            if (i == cs_state->consts_ubo.idx)
               ptrs[i] = st->bin_bo.iova + st->const_data_offset;
            else
               ptrs[i] = ubo_iovas[i];
         }
         tu_cs_reserve(cs, 8 + 2 * align(n, 2));
         cs->cur += tu_a5xx_hw_emit_const_ptrs(cs->cur, is_fs, off_vec4 * 4, n, ptrs);
      }
   }

   /* 3. Immediates. */
   if (st->imm_count > 0) {
      uint32_t base_vec4 = cs_state->allocs.max_const_offset_vec4;
      uint32_t imm_vec4 = DIV_ROUND_UP(st->imm_count, 4);
      if (base_vec4 < st->constlen_vec4) {
         uint32_t emit_vec4 = MIN2(imm_vec4, st->constlen_vec4 - base_vec4);
         uint32_t dwords = emit_vec4 * 4;
         uint32_t tmp[256];
         uint32_t *buf = dwords <= 256 ? tmp : static_cast<uint32_t *>(calloc(dwords, 4));
         if (dwords <= 256)
            memset(buf, 0, dwords * 4);
         memcpy(buf, st->imm_values, MIN2(dwords, st->imm_count) * 4);
         tu_cs_reserve(cs, 8 + dwords);
         cs->cur += tu_a5xx_hw_emit_const_direct(cs->cur, is_fs, base_vec4 * 4, dwords, buf);
         if (buf != tmp)
            free(buf);
      }
   }
   a5xx_emit_image_dims_consts(cs, layout, cst->sets, st, false, is_fs);
}

/* ---- Milestone 10: Tiled GMEM render pass lifecycle ---- */

static inline uint64_t
a5xx_pipe_ts_iova(struct tu_device *device)
{
   return device->global_bo->iova + offsetof(struct tu6_global, zero_64b);
}

static bool
a5xx_env_flag(const char *name)
{
   const char *v = getenv(name);
   return v && v[0] != '\0' && v[0] != '0';
}

static void
a5xx_emit_bypass_fb_setup(struct tu_cmd_buffer *cmd,
                          const struct tu_framebuffer *fb,
                          const struct tu_subpass *subpass,
                          bool dual_src_blend)
{
   struct tu_cs *cs = &cmd->cs;
   tu_cs_reserve(cs, A5XX_MAX_WINDOW_DWORDS);
   cs->cur += tu_a5xx_hw_emit_window(cs->cur, 0, 0,
                                     fb->width ? fb->width - 1 : 0,
                                     fb->height ? fb->height - 1 : 0,
                                     true);

   struct tu_a5xx_hw_mrt mrts[8] = {};
   for (uint32_t i = 0; i < subpass->color_count && i < 8; i++) {
      uint32_t att_idx = subpass->color_attachments[i].attachment;
      if (att_idx == VK_ATTACHMENT_UNUSED)
         continue;
      const struct tu_image_view *iview = fb->attachments[att_idx];
      const struct tu_image *img = iview->image;
      const struct fdl_layout *lay = &img->layout[0];
      const uint32_t lvl = iview->vk.base_mip_level;
      const uint32_t layer = iview->vk.base_array_layer;
      mrts[i].valid = true;
      mrts[i].format = vk_format_to_pipe_format(iview->vk.format);
      mrts[i].tile_mode = fdl_tile_mode(lay, lvl);
      mrts[i].stride = fdl_pitch(lay, lvl);
      mrts[i].layer_stride = lay->slices[lvl].size0;
      mrts[i].iova = img->iova + fdl_surface_offset(lay, lvl, layer);
   }
   tu_cs_reserve(cs, A5XX_MAX_MRT_DWORDS);
   cs->cur += tu_a5xx_hw_emit_mrt(cs->cur, subpass->color_count, mrts, dual_src_blend);

   struct tu_a5xx_hw_zs zs = {};
   if (subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED) {
      uint32_t att_idx = subpass->depth_stencil_attachment.attachment;
      const struct tu_image_view *iview = fb->attachments[att_idx];
      const struct tu_image *img = iview->image;
      const struct fdl_layout *lay = &img->layout[0];
      const uint32_t lvl = iview->vk.base_mip_level;
      const uint32_t layer = iview->vk.base_array_layer;
      zs.valid = true;
      zs.format = vk_format_to_pipe_format(iview->vk.format);
      zs.stride = fdl_pitch(lay, lvl);
      zs.layer_stride = lay->slices[lvl].size0;
      zs.iova = img->iova + fdl_surface_offset(lay, lvl, layer);
   }
   tu_cs_reserve(cs, A5XX_MAX_ZS_DWORDS);
   cs->cur += tu_a5xx_hw_emit_zs(cs->cur, &zs);
}

static void
a5xx_rp_record_vis_dword(struct tu_a5xx_cmd_state *cst, uint32_t *dw)
{
   if (!dw)
      return;
   if (cst->rp_vis_count == cst->rp_vis_cap) {
      uint32_t new_cap = cst->rp_vis_cap ? cst->rp_vis_cap * 2 : 32;
      uint32_t **tmp = static_cast<uint32_t **>(
         realloc(cst->rp_vis_dwords, new_cap * sizeof(*tmp)));
      if (!tmp)
         return;
      cst->rp_vis_dwords = tmp;
      cst->rp_vis_cap = new_cap;
   }
   cst->rp_vis_dwords[cst->rp_vis_count++] = dw;
}

static void
a5xx_rp_record_lrz_dword(uint32_t ***arr, uint32_t *cnt, uint32_t *cap, uint32_t *dw)
{
   if (!dw)
      return;
   if (*cnt == *cap) {
      uint32_t new_cap = *cap ? *cap * 2 : 32;
      uint32_t **tmp = static_cast<uint32_t **>(realloc(*arr, new_cap * sizeof(*tmp)));
      if (!tmp)
         return;
      *arr = tmp;
      *cap = new_cap;
   }
   (*arr)[(*cnt)++] = dw;
}

static void
a5xx_rp_disable_lrz(struct tu_a5xx_cmd_state *cst)
{
   for (uint32_t i = 0; i < cst->rp_lrz_count; i++)
      *cst->rp_lrz_dwords[i] = 0;
   for (uint32_t i = 0; i < cst->rp_bin_lrz_count; i++)
      *cst->rp_bin_lrz_dwords[i] = 0;
   cst->rp_lrz_count = 0;
   cst->rp_bin_lrz_count = 0;
   cst->rp_lrz_valid = false;
   cst->draw_cache.lrz_cntl = 0;
   cst->bin_cache.lrz_cntl = 0;
}

bool
tu_a5xx_rp_begin(struct tu_cmd_buffer *cmd)
{
   static int no_gmem = -1;
   static int no_binning = -1;
   static int no_lrz = -1;
   if (no_gmem < 0)
      no_gmem = a5xx_env_flag("TU_A5XX_NO_GMEM");
   if (no_binning < 0)
      no_binning = a5xx_env_flag("TU_A5XX_NO_BINNING");
   if (no_lrz < 0)
      no_lrz = a5xx_env_flag("TU_A5XX_NO_LRZ");

   if (no_gmem)
      return false;

   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_subpass *subpass = cmd->state.subpass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const VkRect2D *ra = &cmd->state.render_areas[0];

   if (!pass || !subpass || !fb)
      return false;
   if (pass->subpass_count != 1 || fb->layers != 1)
      return false;
   if (fb->width == 0 || fb->height == 0)
      return false;
   if (ra->offset.x != 0 || ra->offset.y != 0 ||
       ra->extent.width != fb->width || ra->extent.height != fb->height)
      return false;
   if (subpass->color_count > 4 || subpass->samples > 1 ||
       subpass->resolve_count > 0 || subpass->input_count > 0)
      return false;

   uint32_t cbuf_cpp[8] = {};
   struct tu_a5xx_hw_mrt mrts[8] = {};
   enum pipe_format rt_fmts[8] = {};
   uint32_t load_cmask = 0, store_cmask = 0, clear_cmask = 0;
   uint32_t clear_cvals[8][4] = {};

   for (uint32_t i = 0; i < subpass->color_count; i++) {
      const uint32_t att_idx = subpass->color_attachments[i].attachment;
      if (att_idx == VK_ATTACHMENT_UNUSED)
         continue;
      const struct tu_render_pass_attachment *att = &pass->attachments[att_idx];
      const struct tu_image_view *iview = fb->attachments[att_idx];
      const struct tu_image *img = iview->image;
      const struct fdl_layout *lay = &img->layout[0];
      const uint32_t lvl = iview->vk.base_mip_level;
      const uint32_t layer = iview->vk.base_array_layer;
      const enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
      if (img->vk.samples != 1 ||
          !tu_a5xx_hw_gmem_color_fmt_ok(pfmt))
         return false;
      cbuf_cpp[i] = util_format_get_blocksize(pfmt);
      mrts[i].valid = true;
      mrts[i].format = pfmt;
      mrts[i].tile_mode = fdl_tile_mode(lay, lvl);
      mrts[i].stride = fdl_pitch(lay, lvl);
      mrts[i].layer_stride = lay->slices[lvl].size0;
      mrts[i].iova = img->iova + fdl_surface_offset(lay, lvl, layer);
      rt_fmts[i] = pfmt;

      if (cmd->state.clear_values && (att->clear_mask & VK_IMAGE_ASPECT_COLOR_BIT)) {
         clear_cmask |= (1u << i);
         memcpy(clear_cvals[i], cmd->state.clear_values[att_idx].color.uint32, 16);
      } else if (att->load) {
         load_cmask |= (1u << i);
      }
      if (att->store)
         store_cmask |= (1u << i);
   }

   struct tu_a5xx_hw_zs zs = {};
   uint32_t zsbuf_cpp = 0;
   bool load_zs = false, store_zs = false, clear_d = false, clear_s = false;
   double clear_dval = 1.0;
   uint8_t clear_sval = 0;
   uint32_t zs_lvl = 0, zs_layer = 0;

   if (subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED) {
      const uint32_t att_idx = subpass->depth_stencil_attachment.attachment;
      const struct tu_render_pass_attachment *att = &pass->attachments[att_idx];
      const struct tu_image_view *iview = fb->attachments[att_idx];
      const struct tu_image *img = iview->image;
      const struct fdl_layout *lay = &img->layout[0];
      const uint32_t lvl = iview->vk.base_mip_level;
      const uint32_t layer = iview->vk.base_array_layer;
      zs_lvl = lvl;
      zs_layer = layer;
      const enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);
      if (img->vk.samples != 1 || fdl_tile_mode(lay, lvl) != 0 ||
          !tu_a5xx_hw_gmem_zs_fmt_ok(pfmt))
         return false;
      zsbuf_cpp = util_format_get_blocksize(pfmt);
      zs.valid = true;
      zs.format = pfmt;
      zs.stride = fdl_pitch(lay, lvl);
      zs.layer_stride = lay->slices[lvl].size0;
      zs.iova = img->iova + fdl_surface_offset(lay, lvl, layer);

      if (cmd->state.clear_values && att->clear_mask) {
         const bool has_stencil = (pfmt == PIPE_FORMAT_Z24_UNORM_S8_UINT);
         clear_d = (att->clear_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_COLOR_BIT)) != 0;
         clear_s = has_stencil && ((att->clear_mask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0);
         clear_dval = cmd->state.clear_values[att_idx].depthStencil.depth;
         clear_sval = (uint8_t)cmd->state.clear_values[att_idx].depthStencil.stencil;
      }
      if (att->load || att->load_stencil)
         load_zs = true;
      if (att->store || att->store_stencil)
         store_zs = true;
   }

   struct tu_a5xx_hw_gmem_layout gmem;
   if (!tu_a5xx_hw_compute_gmem_layout(
          &gmem, cmd->device->physical_device->usable_gmem_size_gmem,
          cmd->device->physical_device->info->num_sp_cores,
          fb->width, fb->height, subpass->color_count, cbuf_cpp, zsbuf_cpp))
      return false;

   struct tu_a5xx_cmd_state *cst = a5xx_get_cmd_state(cmd, true);
   struct tu_a5xx_rp_cs_node *node =
      static_cast<struct tu_a5xx_rp_cs_node *>(calloc(1, sizeof(*node)));
   if (!node)
      return false;

   bool use_binning = !no_binning && tu_a5xx_hw_use_hw_binning(&gmem);
   uint64_t vsc_size_iova = 0, vsc_pipe_iova = 0;
   if (use_binning && !a5xx_ensure_vsc_bos(cmd->device, &vsc_size_iova, &vsc_pipe_iova))
      use_binning = false;

   tu_cs_init(&node->draw_cs, cmd->device, TU_CS_MODE_GROW, 4096, "a5xx_rp_draw");
   tu_cs_begin(&node->draw_cs);
   if (use_binning) {
      tu_cs_init(&node->bin_cs, cmd->device, TU_CS_MODE_GROW, 2048, "a5xx_rp_bin");
      tu_cs_begin(&node->bin_cs);
      node->has_bin_cs = true;
   }
   list_addtail(&node->link, &cst->rp_cs_list);

   cst->cur_rp_cs = node;
   cst->rp_active = true;
   cst->rp_use_binning = use_binning;
   cst->rp_has_draws = false;
   cst->rp_draw_count = 0;
   cst->rp_total_verts = 0;
   cst->rp_has_blend = false;
   cst->rp_has_depth_rw = false;
   cst->rp_gmem = gmem;
   cst->rp_nr_cbufs = subpass->color_count;
   memcpy(cst->rp_mrts, mrts, sizeof(mrts));
   memcpy(cst->rp_rt_fmts, rt_fmts, sizeof(rt_fmts));
   cst->rp_zs = zs;
   cst->rp_load_color_mask = load_cmask;
   cst->rp_store_color_mask = store_cmask;
   cst->rp_clear_color_mask = clear_cmask;
   memcpy(cst->rp_clear_color_vals, clear_cvals, sizeof(clear_cvals));
   cst->rp_load_zs = load_zs;
   cst->rp_store_zs = store_zs;
   cst->rp_clear_depth = clear_d;
   cst->rp_clear_stencil = clear_s;
   cst->rp_clear_depth_val = clear_dval;
   cst->rp_clear_stencil_val = clear_sval;
   cst->rp_vis_count = 0;
   cst->rp_lrz_count = 0;
   cst->rp_bin_lrz_count = 0;
   cst->rp_lrz_dir = 0;
   cst->rp_lrz_enabled = !no_lrz && use_binning && zs.valid && clear_d &&
                         zs_lvl == 0 && zs_layer == 0 &&
                         (zs.format == PIPE_FORMAT_Z16_UNORM ||
                          zs.format == PIPE_FORMAT_Z24_UNORM_S8_UINT);
   cst->rp_lrz_valid = cst->rp_lrz_enabled;
   if (cst->rp_lrz_enabled) {
      cst->rp_lrz_size = tu_a5xx_hw_lrz_calc(fb->width, fb->height,
                                             &cst->rp_lrz_pitch,
                                             &cst->rp_lrz_height);
   } else {
      cst->rp_lrz_size = 0;
      cst->rp_lrz_pitch = 0;
      cst->rp_lrz_height = 0;
   }
   cst->draw_cache.valid = false;
   cst->bin_cache.valid = false;
   return true;
}

void
tu_a5xx_rp_flush_fallback(struct tu_cmd_buffer *cmd)
{
   struct tu_a5xx_cmd_state *cst = a5xx_get_cmd_state(cmd, false);
   if (!cst || !cst->rp_active)
      return;

   struct tu_a5xx_rp_cs_node *node = cst->cur_rp_cs;
   cst->rp_active = false;
   cst->cur_rp_cs = NULL;

   tu_cs_end(&node->draw_cs);
   if (node->has_bin_cs)
      tu_cs_end(&node->bin_cs);

   if (cmd->state.clear_values)
      tu_a5xx_emit_rp_clears_bypass(cmd, 0);

   if (cst->rp_has_draws && cmd->state.framebuffer && cmd->state.subpass) {
      /* Patch recorded USE_VISIBILITY draw packets back to IGNORE_VISIBILITY
       * synchronously at record time before replaying draw_cs in BYPASS mode.
       */
      for (uint32_t i = 0; i < cst->rp_vis_count; i++)
         *cst->rp_vis_dwords[i] &= ~1u;
      a5xx_rp_disable_lrz(cst);

      a5xx_emit_bypass_fb_setup(cmd, cmd->state.framebuffer, cmd->state.subpass, false);
      tu_cs_reserve(&cmd->cs, 4 + 4 * node->draw_cs.entry_count);
      cmd->cs.cur += tu_a5xx_hw_emit_vis_override(cmd->cs.cur, 1u);
      tu_cs_emit_call(&cmd->cs, &node->draw_cs);
   }
   cst->rp_vis_count = 0;
   cst->rp_lrz_count = 0;
   cst->rp_bin_lrz_count = 0;
   cst->rp_lrz_enabled = false;
   cst->rp_lrz_valid = false;
   cst->rp_has_draws = false;
   cst->rp_draw_count = 0;
   cst->rp_total_verts = 0;
   cst->rp_has_blend = false;
   cst->rp_has_depth_rw = false;
   cst->draw_cache.valid = false;
   cst->bin_cache.valid = false;
}

void
tu_a5xx_rp_end(struct tu_cmd_buffer *cmd)
{
   static int force_gmem = -1;
   if (force_gmem < 0)
      force_gmem = a5xx_env_flag("TU_A5XX_FORCE_GMEM");

   struct tu_a5xx_cmd_state *cst = a5xx_get_cmd_state(cmd, false);
   if (!cst || !cst->rp_active) {
      struct tu_cs *cs = &cmd->cs;
      tu_cs_reserve(cs, A5XX_MAX_FLUSH_DWORDS);
      cs->cur += tu_a5xx_hw_emit_flush_all(cs->cur, a5xx_pipe_ts_iova(cmd->device));
      return;
   }

   const uint32_t num_tiles = cst->rp_gmem.nbins_x * cst->rp_gmem.nbins_y;
   /* Auto-bypass light or high-draw-count non-depth multi-tile passes where
    * tile replay/setup overhead exceeds GMEM bandwidth savings. Keep depth R/W
    * passes (including 3D meshes like vkmark [texture]) in GMEM.
    */
   const bool auto_sysmem = !force_gmem && num_tiles > 2 &&
      (!cst->rp_has_draws ||
       (!cst->rp_has_depth_rw &&
        ((cst->rp_draw_count <= 8 && (!cst->rp_has_blend || cst->rp_total_verts <= 48)) ||
         cst->rp_draw_count >= 32)));
   if (auto_sysmem) {
      tu_a5xx_rp_flush_fallback(cmd);
      struct tu_cs *cs = &cmd->cs;
      tu_cs_reserve(cs, A5XX_MAX_FLUSH_DWORDS);
      cs->cur += tu_a5xx_hw_emit_flush_all(cs->cur, a5xx_pipe_ts_iova(cmd->device));
      return;
   }

   struct tu_a5xx_rp_cs_node *node = cst->cur_rp_cs;
   cst->rp_active = false;
   cst->cur_rp_cs = NULL;

   tu_cs_end(&node->draw_cs);
   if (node->has_bin_cs)
      tu_cs_end(&node->bin_cs);

   const struct tu_a5xx_hw_gmem_layout *gmem = &cst->rp_gmem;
   struct tu_a5xx_hw_gmem_tile stack_tiles[64];
   struct tu_a5xx_hw_gmem_tile *tiles =
      num_tiles <= 64 ? stack_tiles :
      static_cast<struct tu_a5xx_hw_gmem_tile *>(calloc(num_tiles, sizeof(*tiles)));
   tu_a5xx_hw_gmem_tiles(gmem, tiles);

   uint64_t vsc_size_iova = 0, vsc_pipe_iova = 0;
   /* Skip HW binning for a single quad since it touches tiles anyway. */
   bool use_binning = cst->rp_use_binning && cst->rp_has_draws && node->has_bin_cs &&
                      !(cst->rp_draw_count == 1 && cst->rp_total_verts <= 6);
   if (use_binning)
      use_binning = a5xx_ensure_vsc_bos(cmd->device, &vsc_size_iova, &vsc_pipe_iova);
   if (!use_binning) {
      for (uint32_t i = 0; i < cst->rp_vis_count; i++)
         *cst->rp_vis_dwords[i] &= ~1u;
   }

   uint64_t lrz_iova = 0;
   bool use_lrz = use_binning && cst->rp_lrz_enabled && cst->rp_lrz_valid &&
                  cst->rp_has_draws && cst->rp_lrz_size > 0;
   if (use_lrz)
      use_lrz = a5xx_ensure_lrz_bo(cmd->device, cst->rp_lrz_size, &lrz_iova);
   if (!use_lrz) {
      a5xx_rp_disable_lrz(cst);
      cst->rp_zs.lrz_iova = 0;
      cst->rp_zs.lrz_pitch = 0;
      cst->rp_zs.lrz_height = 0;
   } else {
      cst->rp_zs.lrz_iova = lrz_iova;
      cst->rp_zs.lrz_pitch = cst->rp_lrz_pitch;
      cst->rp_zs.lrz_height = cst->rp_lrz_height;
   }

   const uint64_t ts = a5xx_pipe_ts_iova(cmd->device);
   struct tu_cs *cs = &cmd->cs;

   /* Flush any prior writes (e.g. BLIT2D uploads or previous RP) before tile pass. */
   tu_cs_reserve(cs, A5XX_MAX_FLUSH_DWORDS);
   cs->cur += tu_a5xx_hw_emit_flush_all(cs->cur, ts);

   /* 0. Optional LRZ clear (before tile_init restores RB_CCU_CNTL & ZS base). */
   if (use_lrz) {
      tu_cs_reserve(cs, A5XX_MAX_LRZ_CLEAR_DWORDS);
      cs->cur += tu_a5xx_hw_emit_lrz_clear(cs->cur, lrz_iova,
                                           cst->rp_lrz_pitch,
                                           cst->rp_lrz_height,
                                           cst->rp_clear_depth_val, ts);
   }

   /* 1. Tile init */
   tu_cs_reserve(cs, A5XX_MAX_TILE_INIT_DWORDS);
   cs->cur += tu_a5xx_hw_emit_tile_init(
      cs->cur, cst->rp_nr_cbufs, cst->rp_mrts, &cst->rp_zs, gmem,
      cmd->device->physical_device->info->num_sp_cores, ts);

   /* 2. Optional hardware VSC binning pass */
   if (use_binning) {
      tu_cs_reserve(cs, A5XX_MAX_BIN_PROLOGUE_DWORDS);
      cs->cur += tu_a5xx_hw_emit_binning_prologue(cs->cur, gmem,
                                                  vsc_size_iova, vsc_pipe_iova);
      tu_cs_reserve(cs, 4 * node->bin_cs.entry_count);
      tu_cs_emit_call(cs, &node->bin_cs);
      tu_cs_reserve(cs, A5XX_MAX_BIN_EPILOGUE_DWORDS);
      cs->cur += tu_a5xx_hw_emit_binning_epilogue(cs->cur, ts);
   }

   /* 3. Enter GMEM render mode */
   tu_cs_reserve(cs, 8);
   cs->cur += tu_a5xx_hw_emit_set_render_mode_gmem(cs->cur);

   const bool need_restore = (cst->rp_load_color_mask != 0) || cst->rp_load_zs;
   const bool need_clear = (cst->rp_clear_color_mask != 0) ||
                           cst->rp_clear_depth || cst->rp_clear_stencil;
   const bool need_store = (cst->rp_store_color_mask != 0) || cst->rp_store_zs;

   /* 4. Per-tile loop ('S' order) */
   for (uint32_t t = 0; t < num_tiles; t++) {
      tu_cs_reserve(cs, A5XX_MAX_TILE_PREP_DWORDS);
      cs->cur += tu_a5xx_hw_emit_tile_prep(cs->cur, &tiles[t], use_binning,
                                           gmem, vsc_size_iova, vsc_pipe_iova);

      if (need_restore) {
         tu_cs_reserve(cs, A5XX_MAX_MEM2GMEM_DWORDS + A5XX_MAX_RENDERPREP_DWORDS);
         cs->cur += tu_a5xx_hw_emit_mem2gmem(cs->cur, gmem,
                                             cst->rp_nr_cbufs, cst->rp_mrts,
                                             cst->rp_load_color_mask,
                                             &cst->rp_zs, cst->rp_load_zs, ts);
         cs->cur += tu_a5xx_hw_emit_tile_renderprep(cs->cur, gmem,
                                                   cst->rp_nr_cbufs, cst->rp_mrts,
                                                   &cst->rp_zs);
      } else if (t == 0) {
         tu_cs_reserve(cs, A5XX_MAX_RENDERPREP_DWORDS);
         cs->cur += tu_a5xx_hw_emit_tile_renderprep(cs->cur, gmem,
                                                   cst->rp_nr_cbufs, cst->rp_mrts,
                                                   &cst->rp_zs);
      }

      if (need_clear) {
         tu_cs_reserve(cs, 8);
         cs->cur += tu_a5xx_hw_emit_render_cntl(cs->cur, true, false);
         for (uint32_t i = 0; i < cst->rp_nr_cbufs && i < 8; i++) {
            if (!(cst->rp_clear_color_mask & (1u << i)))
               continue;
            tu_cs_reserve(cs, A5XX_MAX_GMEM_CLEAR_DWORDS);
            cs->cur += tu_a5xx_hw_emit_gmem_clear_color(
               cs->cur, i, cst->rp_rt_fmts[i],
               cst->rp_clear_color_vals[i], ts);
         }
         if (cst->rp_zs.valid && (cst->rp_clear_depth || cst->rp_clear_stencil)) {
            tu_cs_reserve(cs, A5XX_MAX_GMEM_CLEAR_DWORDS + 32);
            cs->cur += tu_a5xx_hw_emit_gmem_clear_ds(
               cs->cur, gmem, cst->rp_nr_cbufs ? &cst->rp_mrts[0] : NULL,
               cst->rp_zs.format, cst->rp_clear_depth,
               cst->rp_clear_stencil, cst->rp_clear_depth_val,
               cst->rp_clear_stencil_val, ts);
         }
         tu_cs_reserve(cs, 8);
         cs->cur += tu_a5xx_hw_emit_gmem_clear_end(cs->cur);
      }

      if (cst->rp_has_draws && node->draw_cs.entry_count > 0) {
         tu_cs_reserve(cs, 4 * node->draw_cs.entry_count);
         tu_cs_emit_call(cs, &node->draw_cs);
      }

      if (need_store) {
         tu_cs_reserve(cs, A5XX_MAX_GMEM2MEM_DWORDS);
         cs->cur += tu_a5xx_hw_emit_gmem2mem(cs->cur, gmem,
                                             cst->rp_nr_cbufs, cst->rp_mrts,
                                             cst->rp_store_color_mask,
                                             &cst->rp_zs, cst->rp_store_zs, ts);
      }
   }

   /* 5. Tile fini -> BYPASS */
   tu_cs_reserve(cs, A5XX_MAX_TILE_FINI_DWORDS);
   cs->cur += tu_a5xx_hw_emit_tile_fini(cs->cur, ts);

   if (tiles != stack_tiles)
      free(tiles);
   cst->rp_vis_count = 0;
   cst->rp_lrz_count = 0;
   cst->rp_bin_lrz_count = 0;
   cst->rp_lrz_enabled = false;
   cst->rp_lrz_valid = false;
   cst->rp_has_draws = false;
   cst->rp_draw_count = 0;
   cst->rp_total_verts = 0;
   cst->rp_has_blend = false;
   cst->rp_has_depth_rw = false;
   cst->draw_cache.valid = false;
   cst->bin_cache.valid = false;
}

static void
a5xx_emit_ssbo_and_images(struct tu_cmd_buffer *cmd,
                          const struct tu_a5xx_pipeline *p,
                          const struct tu_a5xx_cmd_state *cst,
                          bool is_cs);

static void
a5xx_emit_draw_common(struct tu_cmd_buffer *cmd,
                      bool indexed,
                      uint32_t count,
                      uint32_t instance_count,
                      uint32_t first_vertex_or_index,
                      int32_t vertex_offset,
                      uint32_t first_instance,
                      bool indirect = false,
                      uint64_t indirect_iova = 0,
                      uint32_t draw_count = 1,
                      uint32_t stride = 0)
{
   struct tu_a5xx_cmd_state *cst = a5xx_get_cmd_state(cmd, false);
   if (!cst || !cst->pipeline || !cmd->state.subpass || !cmd->state.framebuffer)
      return;

   const struct tu_a5xx_pipeline *p = cst->pipeline;
   const struct tu_subpass *subpass = cmd->state.subpass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;

   /* Fall back to bypass if this draw uses features unsupported in GMEM path. */
   if (cst->rp_active &&
       (indirect || p->hw_prog.fs.dual_src_blend || p->rast.rasterizer_discard ||
        p->hw_prog.vs.has_ssbo || p->hw_prog.fs.has_ssbo ||
        p->layout_copy.total_ssbos > 0 || p->layout_copy.total_imgs > 0)) {
      tu_a5xx_rp_flush_fallback(cmd);
   }

   const bool gmem_mode = cst->rp_active;
   struct tu_cs *cs = gmem_mode ? &cst->cur_rp_cs->draw_cs : &cmd->cs;
   struct tu_cs *bcs = (gmem_mode && cst->rp_use_binning && cst->cur_rp_cs->has_bin_cs)
      ? &cst->cur_rp_cs->bin_cs : NULL;

   struct a5xx_draw_cache *dc = &cst->draw_cache;
   struct a5xx_draw_cache *bc = bcs ? &cst->bin_cache : NULL;

   enum pipe_format rt_fmts[8] = {};
   if (gmem_mode) {
      memcpy(rt_fmts, cst->rp_rt_fmts, sizeof(rt_fmts));
      cst->rp_has_draws = true;
      cst->rp_draw_count++;
      uint64_t verts = (uint64_t)count * MAX2(1u, instance_count);
      if (verts > UINT32_MAX - cst->rp_total_verts)
         cst->rp_total_verts = UINT32_MAX;
      else
         cst->rp_total_verts += (uint32_t)verts;
      for (uint32_t i = 0; i < p->blend.rt_count && i < 8; i++) {
         if (p->blend.rt[i].blend_enable)
            cst->rp_has_blend = true;
      }
      if (p->blend.logic_op_enable)
         cst->rp_has_blend = true;
      const bool eff_dt = ((p->dynamic_mask & A5XX_DYN_DEPTH_TEST_ENABLE) && cst->has_depth_test)
         ? cst->depth_test_enable : p->zsa.depth_test;
      const bool eff_dw = ((p->dynamic_mask & A5XX_DYN_DEPTH_WRITE_ENABLE) && cst->has_depth_write)
         ? cst->depth_write_enable : p->zsa.depth_write;
      const bool eff_st = ((p->dynamic_mask & A5XX_DYN_STENCIL_TEST_ENABLE) && cst->has_stencil_test)
         ? cst->stencil_test_enable : p->zsa.stencil_test;
      if (eff_dt || eff_dw || eff_st)
         cst->rp_has_depth_rw = true;
      if (!dc->valid) {
         tu_cs_reserve(cs, 8);
         cs->cur += tu_a5xx_hw_emit_render_cntl(cs->cur, false, false);
      }
      if (bcs && !bc->valid) {
         tu_cs_reserve(bcs, 8);
         bcs->cur += tu_a5xx_hw_emit_render_cntl(bcs->cur, false, true);
      }
   } else {
      if (!dc->valid || dc->fb != fb || dc->subpass != subpass ||
          dc->dual_src_blend != p->hw_prog.fs.dual_src_blend) {
         a5xx_emit_bypass_fb_setup(cmd, fb, subpass, p->hw_prog.fs.dual_src_blend);
         dc->fb = fb;
         dc->subpass = subpass;
         dc->dual_src_blend = p->hw_prog.fs.dual_src_blend;
      }
      for (uint32_t i = 0; i < subpass->color_count && i < 8; i++) {
         uint32_t att_idx = subpass->color_attachments[i].attachment;
         if (att_idx != VK_ATTACHMENT_UNUSED)
            rt_fmts[i] = vk_format_to_pipe_format(fb->attachments[att_idx]->vk.format);
      }
   }

   /* 3. Program */
   struct tu_a5xx_hw_prog prog = p->hw_prog;
   prog.nr_cbufs = subpass->color_count;
   const bool draw_prog_chg = !dc->valid || dc->pipeline != p ||
                              dc->nr_cbufs != prog.nr_cbufs;
   const bool bin_prog_chg = bcs && (!bc->valid || bc->pipeline != p ||
                                     bc->nr_cbufs != prog.nr_cbufs);
   if (draw_prog_chg) {
      tu_cs_reserve(cs, A5XX_MAX_PROGRAM_DWORDS);
      cs->cur += tu_a5xx_hw_emit_program_ex(cs->cur, &prog, false);
   }
   if (bin_prog_chg) {
      tu_cs_reserve(bcs, A5XX_MAX_PROGRAM_DWORDS);
      bcs->cur += tu_a5xx_hw_emit_program_ex(bcs->cur, &prog, true);
   }

   /* 4. Dynamic + static state */
   struct tu_a5xx_hw_rast rast = p->rast;
   if ((p->dynamic_mask & A5XX_DYN_CULL_MODE) && cst->has_cull_mode) {
      rast.cull_front = (cst->cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
      rast.cull_back = (cst->cull_mode & VK_CULL_MODE_BACK_BIT) != 0;
   }
   if ((p->dynamic_mask & A5XX_DYN_FRONT_FACE) && cst->has_front_face)
      rast.front_ccw = (cst->front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE);
   if ((p->dynamic_mask & A5XX_DYN_LINE_WIDTH) && cst->has_line_width)
      rast.line_width = cst->line_width;
   if ((p->dynamic_mask & A5XX_DYN_DEPTH_BIAS) && cst->has_depth_bias) {
      rast.depth_bias_constant = cst->depth_bias_constant;
      rast.depth_bias_clamp = cst->depth_bias_clamp;
      rast.depth_bias_slope = cst->depth_bias_slope;
   }
   const bool prim_restart = indexed && p->prim_restart;
   if (draw_prog_chg || dc->max_loc != prog.max_loc ||
       dc->prim_restart != prim_restart ||
       memcmp(&dc->rast, &rast, sizeof(rast)) != 0) {
      tu_cs_reserve(cs, A5XX_MAX_RAST_DWORDS);
      cs->cur += tu_a5xx_hw_emit_rast(cs->cur, &rast, prog.max_loc, prim_restart);
      dc->rast = rast;
      dc->max_loc = prog.max_loc;
      dc->prim_restart = prim_restart;
   }
   if (bcs && (bin_prog_chg || bc->max_loc != prog.max_loc ||
               bc->prim_restart != prim_restart ||
               memcmp(&bc->rast, &rast, sizeof(rast)) != 0)) {
      tu_cs_reserve(bcs, A5XX_MAX_RAST_DWORDS);
      bcs->cur += tu_a5xx_hw_emit_rast(bcs->cur, &rast, prog.max_loc, prim_restart);
      bc->rast = rast;
      bc->max_loc = prog.max_loc;
      bc->prim_restart = prim_restart;
   }

   if (draw_prog_chg || memcmp(dc->rt_fmts, rt_fmts, sizeof(rt_fmts)) != 0) {
      tu_cs_reserve(cs, A5XX_MAX_BLEND_DWORDS);
      cs->cur += tu_a5xx_hw_emit_blend(cs->cur, &p->blend, rt_fmts);
      memcpy(dc->rt_fmts, rt_fmts, sizeof(rt_fmts));
   }
   const float *bcol = ((p->dynamic_mask & A5XX_DYN_BLEND_CONSTANTS) && cst->has_blend_color)
      ? cst->blend_color : p->blend_color;
   if (!dc->valid || memcmp(dc->blend_color, bcol, sizeof(dc->blend_color)) != 0) {
      tu_cs_reserve(cs, 16);
      cs->cur += tu_a5xx_hw_emit_blend_color(cs->cur, bcol);
      memcpy(dc->blend_color, bcol, sizeof(dc->blend_color));
   }

   struct tu_a5xx_hw_zsa zsa = p->zsa;
   if ((p->dynamic_mask & A5XX_DYN_DEPTH_TEST_ENABLE) && cst->has_depth_test)
      zsa.depth_test = cst->depth_test_enable;
   if ((p->dynamic_mask & A5XX_DYN_DEPTH_WRITE_ENABLE) && cst->has_depth_write)
      zsa.depth_write = cst->depth_write_enable;
   if ((p->dynamic_mask & A5XX_DYN_DEPTH_COMPARE_OP) && cst->has_depth_cmp)
      zsa.depth_func = cst->depth_compare_op;
   if ((p->dynamic_mask & A5XX_DYN_STENCIL_TEST_ENABLE) && cst->has_stencil_test)
      zsa.stencil_test = cst->stencil_test_enable;
   if (p->dynamic_mask & A5XX_DYN_STENCIL_OP) {
      if (cst->has_stencil_op[0]) {
         zsa.front.fail_op = cst->stencil_op[0].fail_op;
         zsa.front.pass_op = cst->stencil_op[0].pass_op;
         zsa.front.zfail_op = cst->stencil_op[0].zfail_op;
         zsa.front.func = cst->stencil_op[0].func;
      }
      if (cst->has_stencil_op[1]) {
         zsa.back.fail_op = cst->stencil_op[1].fail_op;
         zsa.back.pass_op = cst->stencil_op[1].pass_op;
         zsa.back.zfail_op = cst->stencil_op[1].zfail_op;
         zsa.back.func = cst->stencil_op[1].func;
      }
   }
   if (p->dynamic_mask & A5XX_DYN_STENCIL_COMPARE_MASK) {
      if (cst->has_stencil_cmp[0]) zsa.front.compare_mask = cst->stencil_cmp_mask[0];
      if (cst->has_stencil_cmp[1]) zsa.back.compare_mask = cst->stencil_cmp_mask[1];
   }
   if (p->dynamic_mask & A5XX_DYN_STENCIL_WRITE_MASK) {
      if (cst->has_stencil_wr[0]) zsa.front.write_mask = cst->stencil_wr_mask[0];
      if (cst->has_stencil_wr[1]) zsa.back.write_mask = cst->stencil_wr_mask[1];
   }
   if (p->dynamic_mask & A5XX_DYN_STENCIL_REFERENCE) {
      if (cst->has_stencil_ref[0]) zsa.front.ref = cst->stencil_ref[0];
      if (cst->has_stencil_ref[1]) zsa.back.ref = cst->stencil_ref[1];
   }
   const bool zsa_is_int = rt_fmts[0] != PIPE_FORMAT_NONE &&
                           util_format_is_pure_integer(rt_fmts[0]);
   const bool zsa_emitted = !dc->valid || dc->zsa_is_int != zsa_is_int ||
                            memcmp(&dc->zsa, &zsa, sizeof(zsa)) != 0;
   if (zsa_emitted) {
      tu_cs_reserve(cs, A5XX_MAX_ZSA_DWORDS);
      cs->cur += tu_a5xx_hw_emit_zsa(cs->cur, &zsa, zsa_is_int);
      dc->zsa = zsa;
      dc->zsa_is_int = zsa_is_int;
   }

   uint32_t draw_lrz_cntl = 0, bin_lrz_cntl = 0;
   if (gmem_mode && cst->rp_lrz_enabled && cst->rp_lrz_valid) {
      const bool prev_valid = cst->rp_lrz_valid;
      tu_a5xx_hw_calc_lrz_cntl(&zsa, &p->blend, &p->hw_prog.fs,
                               &cst->rp_lrz_dir, &cst->rp_lrz_valid,
                               &draw_lrz_cntl, &bin_lrz_cntl);
      if (prev_valid && !cst->rp_lrz_valid)
         a5xx_rp_disable_lrz(cst);
   }
   if ((zsa_emitted && draw_lrz_cntl != 0) ||
       (!zsa_emitted && (!dc->valid || dc->lrz_cntl != draw_lrz_cntl))) {
      uint32_t *lrz_dw = NULL;
      tu_cs_reserve(cs, 4);
      cs->cur += tu_a5xx_hw_emit_lrz_cntl(cs->cur, draw_lrz_cntl, &lrz_dw);
      if (draw_lrz_cntl != 0)
         a5xx_rp_record_lrz_dword(&cst->rp_lrz_dwords, &cst->rp_lrz_count,
                                  &cst->rp_lrz_cap, lrz_dw);
   }
   dc->lrz_cntl = draw_lrz_cntl;
   if (bcs && (!bc->valid || bc->lrz_cntl != bin_lrz_cntl)) {
      uint32_t *bin_lrz_dw = NULL;
      tu_cs_reserve(bcs, 4);
      bcs->cur += tu_a5xx_hw_emit_lrz_cntl(bcs->cur, bin_lrz_cntl, &bin_lrz_dw);
      if (bin_lrz_cntl != 0)
         a5xx_rp_record_lrz_dword(&cst->rp_bin_lrz_dwords, &cst->rp_bin_lrz_count,
                                  &cst->rp_bin_lrz_cap, bin_lrz_dw);
      bc->lrz_cntl = bin_lrz_cntl;
   }

   const VkViewport vp = ((p->dynamic_mask & A5XX_DYN_VIEWPORT) && cst->has_viewport)
      ? cst->viewport : p->viewport;
   if (!dc->valid || memcmp(&dc->vp, &vp, sizeof(vp)) != 0 || draw_prog_chg) {
      tu_cs_reserve(cs, A5XX_MAX_VPORT_DWORDS);
      cs->cur += tu_a5xx_hw_emit_viewport(cs->cur, vp.x, vp.y, vp.width, vp.height,
                                          vp.minDepth, vp.maxDepth, rast.depth_clamp);
      dc->vp = vp;
   }
   if (bcs && (!bc->valid || memcmp(&bc->vp, &vp, sizeof(vp)) != 0 || bin_prog_chg)) {
      tu_cs_reserve(bcs, A5XX_MAX_VPORT_DWORDS);
      bcs->cur += tu_a5xx_hw_emit_viewport(bcs->cur, vp.x, vp.y, vp.width, vp.height,
                                           vp.minDepth, vp.maxDepth, rast.depth_clamp);
      bc->vp = vp;
   }

   const VkRect2D sc = ((p->dynamic_mask & A5XX_DYN_SCISSOR) && cst->has_scissor)
      ? cst->scissor : p->scissor;
   if (!dc->valid || memcmp(&dc->sc, &sc, sizeof(sc)) != 0) {
      tu_cs_reserve(cs, A5XX_MAX_SCISSOR_DWORDS);
      cs->cur += tu_a5xx_hw_emit_scissor(cs->cur, sc.offset.x, sc.offset.y,
                                         sc.extent.width, sc.extent.height);
      dc->sc = sc;
   }
   if (bcs && (!bc->valid || memcmp(&bc->sc, &sc, sizeof(sc)) != 0)) {
      tu_cs_reserve(bcs, A5XX_MAX_SCISSOR_DWORDS);
      bcs->cur += tu_a5xx_hw_emit_scissor(bcs->cur, sc.offset.x, sc.offset.y,
                                          sc.extent.width, sc.extent.height);
      bc->sc = sc;
   }

   /* 5. Vertex buffers matched by shader input slot -> VkVertexInputAttributeDescription.location */
   struct tu_a5xx_hw_vtx_attr hw_attrs[A5XX_MAX_VTX_ATTRS] = {};
   uint32_t hw_attr_count = 0;
   const struct ir3_shader_variant *vs = p->vs.variant;
   for (unsigned i = 0; i < vs->inputs_count && hw_attr_count < A5XX_MAX_VTX_ATTRS; i++) {
      if (vs->inputs[i].sysval || !vs->inputs[i].compmask)
         continue;
      if (vs->inputs[i].slot < VERT_ATTRIB_GENERIC0)
         continue;
      const uint32_t loc = vs->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      const struct tu_a5xx_vtx_attr *attr = NULL;
      for (uint32_t a = 0; a < p->vtx_attr_count; a++) {
         if (p->vtx_attrs[a].location == loc) {
            attr = &p->vtx_attrs[a];
            break;
         }
      }
      if (!attr)
         continue;
      const struct tu_a5xx_vtx_binding *bind = NULL;
      for (uint32_t b = 0; b < p->vtx_binding_count; b++) {
         if (p->vtx_bindings[b].binding == attr->binding) {
            bind = &p->vtx_bindings[b];
            break;
         }
      }
      if (!bind || attr->binding >= A5XX_MAX_VTX_ATTRS || !cst->vb[attr->binding])
         continue;
      struct tu_buffer *vb = cst->vb[attr->binding];
      uint64_t off = cst->vb_offset[attr->binding] + attr->offset;
      uint64_t rem = vb->vk.size > off ? (vb->vk.size - off) : 0;
      if (cst->has_vb_size[attr->binding]) {
         uint64_t bound = cst->vb_size[attr->binding] > attr->offset
            ? (cst->vb_size[attr->binding] - attr->offset) : 0;
         rem = MIN2(rem, bound);
      }
      const uint32_t vb_stride =
         ((p->dynamic_mask & A5XX_DYN_VERTEX_STRIDE) && cst->has_vb_stride[attr->binding])
            ? cst->vb_stride[attr->binding] : bind->stride;
      hw_attrs[hw_attr_count].iova = vb->vk.device_address + off;
      hw_attrs[hw_attr_count].size = (uint32_t)MIN2(rem, (uint64_t)UINT32_MAX);
      hw_attrs[hw_attr_count].stride = vb_stride;
      hw_attrs[hw_attr_count].format = attr->format;
      hw_attrs[hw_attr_count].divisor = bind->divisor;
      hw_attrs[hw_attr_count].compmask = vs->inputs[i].compmask;
      hw_attrs[hw_attr_count].regid = vs->inputs[i].regid;
      hw_attr_count++;
   }
   if (draw_prog_chg || dc->hw_attr_count != hw_attr_count ||
       memcmp(dc->hw_attrs, hw_attrs, hw_attr_count * sizeof(hw_attrs[0])) != 0) {
      tu_cs_reserve(cs, 16 + hw_attr_count * 10);
      cs->cur += tu_a5xx_hw_emit_vtx_bufs(cs->cur, hw_attr_count, hw_attrs);
      dc->hw_attr_count = hw_attr_count;
      memcpy(dc->hw_attrs, hw_attrs, hw_attr_count * sizeof(hw_attrs[0]));
   }
   if (bcs && (bin_prog_chg || bc->hw_attr_count != hw_attr_count ||
               memcmp(bc->hw_attrs, hw_attrs, hw_attr_count * sizeof(hw_attrs[0])) != 0)) {
      tu_cs_reserve(bcs, 16 + hw_attr_count * 10);
      bcs->cur += tu_a5xx_hw_emit_vtx_bufs(bcs->cur, hw_attr_count, hw_attrs);
      bc->hw_attr_count = hw_attr_count;
      memcpy(bc->hw_attrs, hw_attrs, hw_attr_count * sizeof(hw_attrs[0]));
   }

   /* Track descriptor set / dynamic offset / push constant changes. */
   bool draw_sets_chg = false;
   bool bin_sets_chg = false;
   for (uint32_t s = 0; s < p->layout_copy.set_count; s++) {
      const struct tu_a5xx_desc_set *ds = cst->sets[s];
      const uint32_t gen = ds ? ds->gen : 0;
      const uint32_t dcnt = cst->dyn_offset_counts[s];
      if (dc->sets[s] != ds || dc->set_gen[s] != gen ||
          dc->dyn_offset_counts[s] != dcnt ||
          (dcnt && memcmp(dc->dyn_offsets[s], cst->dyn_offsets[s], dcnt * sizeof(uint32_t)) != 0)) {
         draw_sets_chg = true;
      }
      if (bcs && (bc->sets[s] != ds || bc->set_gen[s] != gen ||
                  bc->dyn_offset_counts[s] != dcnt ||
                  (dcnt && memcmp(bc->dyn_offsets[s], cst->dyn_offsets[s], dcnt * sizeof(uint32_t)) != 0))) {
         bin_sets_chg = true;
      }
   }
   const bool uses_pc = (p->layout_copy.push_ubo_slot >= 0 && p->layout_copy.push_constant_size > 0);
   const int32_t vtxid_base = indexed ? vertex_offset : (int32_t)first_vertex_or_index;
   const bool vs_dp = (p->vs.variant && p->vs.variant->need_driver_params);
   const bool draw_dp_chg = vs_dp && (dc->indexed != indexed || dc->vtxid_base != vtxid_base ||
                                      dc->first_instance != first_instance);
   const bool bin_dp_chg = bcs && vs_dp && (bc->indexed != indexed || bc->vtxid_base != vtxid_base ||
                                            bc->first_instance != first_instance);
   const bool draw_consts_chg = draw_prog_chg || draw_sets_chg ||
                                (uses_pc && dc->push_const_gen != cst->push_const_gen) ||
                                draw_dp_chg;
   const bool bin_consts_chg = bcs && (bin_prog_chg || bin_sets_chg ||
                                       (uses_pc && bc->push_const_gen != cst->push_const_gen) ||
                                       bin_dp_chg);

   /* 6. Constants (after program emit, since HLSQ_UPDATE_CNTL invalidates state). */
   void *pc_cpu = NULL;
   uint64_t pc_iova = 0;
   if (uses_pc && (draw_consts_chg || bin_consts_chg)) {
      const uint32_t pc_sz = align(p->layout_copy.push_constant_size, 16);
      if (a5xx_cmd_upload_alloc(cmd, pc_sz, 64, &pc_cpu, &pc_iova)) {
         memset(pc_cpu, 0, pc_sz);
         memcpy(pc_cpu, cst->push_constants, p->layout_copy.push_constant_size);
      }
   }
   if (draw_consts_chg) {
      a5xx_emit_stage_consts(cmd, cs, &p->vs, false, &p->layout_copy, cst,
                             indexed, vtxid_base, first_instance,
                             pc_iova, static_cast<const uint8_t *>(pc_cpu));
      a5xx_emit_stage_consts(cmd, cs, &p->fs, true, &p->layout_copy, cst,
                             indexed, vtxid_base, first_instance,
                             pc_iova, static_cast<const uint8_t *>(pc_cpu));
   }
   if (bin_consts_chg) {
      a5xx_emit_stage_consts(cmd, bcs, &p->vs, false, &p->layout_copy, cst,
                             indexed, vtxid_base, first_instance,
                             pc_iova, static_cast<const uint8_t *>(pc_cpu));
   }

   /* 7. Textures & samplers (flattened across bound descriptor sets). */
   const bool draw_tex_chg = draw_prog_chg || draw_sets_chg;
   const bool bin_tex_chg = bcs && (bin_prog_chg || bin_sets_chg);
   if (draw_tex_chg || bin_tex_chg) {
      struct tu_a5xx_hw_tex_view texs[A5XX_MAX_TEX_SLOTS] = {};
      struct tu_a5xx_hw_sampler samps[A5XX_MAX_SAMP_SLOTS] = {};
      uint32_t num_tex = MIN2(p->layout_copy.total_tex, (uint32_t)A5XX_MAX_TEX_SLOTS);
      uint32_t num_samp = MIN2(p->layout_copy.total_samp, (uint32_t)A5XX_MAX_SAMP_SLOTS);
      bool needs_border = false;

      for (uint32_t s = 0; s < p->layout_copy.set_count; s++) {
         const struct tu_a5xx_desc_set *ds = cst->sets[s];
         if (!ds || !ds->layout)
            continue;
         const uint32_t tb = p->layout_copy.set_tex_base[s];
         const uint32_t sb = p->layout_copy.set_samp_base[s];
         for (uint32_t k = 0; k < ds->layout->tex_count && tb + k < A5XX_MAX_TEX_SLOTS; k++) {
            if (ds->tex_valid[k])
               texs[tb + k] = ds->tex[k];
         }
         for (uint32_t k = 0; k < ds->layout->samp_count && sb + k < A5XX_MAX_SAMP_SLOTS; k++) {
            if (ds->samp_valid[k]) {
               samps[sb + k] = ds->samp[k];
               needs_border |= samps[sb + k].needs_border;
            }
         }
      }

      uint64_t bc_iova = 0;
      if ((num_tex > 0 || num_samp > 0) && needs_border && num_samp > 0) {
         void *bc_cpu = NULL;
         if (a5xx_cmd_upload_alloc(cmd, num_samp * A5XX_BORDER_COLOR_ENTRY_BYTES,
                                   128, &bc_cpu, &bc_iova)) {
            uint8_t *dst = static_cast<uint8_t *>(bc_cpu);
            for (uint32_t i = 0; i < num_samp; i++)
               tu_a5xx_hw_pack_border_color(dst + i * A5XX_BORDER_COLOR_ENTRY_BYTES, &samps[i]);
         }
      }
      if (draw_tex_chg) {
         if (num_tex > 0 || num_samp > 0) {
            tu_cs_reserve(cs, 16 + num_samp * 4 + num_tex * 12);
            cs->cur += tu_a5xx_hw_emit_tex_state(cs->cur, false, num_samp, samps, 0, num_tex, texs);
            tu_cs_reserve(cs, 16 + num_samp * 4 + num_tex * 12);
            cs->cur += tu_a5xx_hw_emit_tex_state(cs->cur, true, num_samp, samps, 0, num_tex, texs);
            if (bc_iova) {
               tu_cs_reserve(cs, 8);
               cs->cur += tu_a5xx_hw_emit_border_color_base(cs->cur, bc_iova);
            }
         }
         tu_cs_reserve(cs, 8);
         cs->cur += tu_a5xx_hw_emit_tex_counts(
            cs->cur, num_tex,
            p->layout_copy.total_imgs > 0 ? ~0u : num_tex);
         if (!gmem_mode && (p->layout_copy.total_ssbos > 0 || p->layout_copy.total_imgs > 0))
            a5xx_emit_ssbo_and_images(cmd, p, cst, false);
      }
      if (bin_tex_chg) {
         if (num_tex > 0 || num_samp > 0) {
            tu_cs_reserve(bcs, 16 + num_samp * 4 + num_tex * 12);
            bcs->cur += tu_a5xx_hw_emit_tex_state(bcs->cur, false, num_samp, samps, 0, num_tex, texs);
            if (bc_iova) {
               tu_cs_reserve(bcs, 8);
               bcs->cur += tu_a5xx_hw_emit_border_color_base(bcs->cur, bc_iova);
            }
         }
         tu_cs_reserve(bcs, 8);
         bcs->cur += tu_a5xx_hw_emit_tex_counts(bcs->cur, num_tex, 0);
      }
   }

   dc->valid = true;
   dc->pipeline = p;
   dc->nr_cbufs = prog.nr_cbufs;
   dc->push_const_gen = cst->push_const_gen;
   dc->indexed = indexed;
   dc->vtxid_base = vtxid_base;
   dc->first_instance = first_instance;
   for (uint32_t s = 0; s < p->layout_copy.set_count; s++) {
      dc->sets[s] = cst->sets[s];
      dc->set_gen[s] = cst->sets[s] ? cst->sets[s]->gen : 0;
      dc->dyn_offset_counts[s] = cst->dyn_offset_counts[s];
      if (cst->dyn_offset_counts[s])
         memcpy(dc->dyn_offsets[s], cst->dyn_offsets[s],
                cst->dyn_offset_counts[s] * sizeof(uint32_t));
   }
   if (bcs) {
      bc->valid = true;
      bc->pipeline = p;
      bc->nr_cbufs = prog.nr_cbufs;
      bc->push_const_gen = cst->push_const_gen;
      bc->indexed = indexed;
      bc->vtxid_base = vtxid_base;
      bc->first_instance = first_instance;
      for (uint32_t s = 0; s < p->layout_copy.set_count; s++) {
         bc->sets[s] = cst->sets[s];
         bc->set_gen[s] = cst->sets[s] ? cst->sets[s]->gen : 0;
         bc->dyn_offset_counts[s] = cst->dyn_offset_counts[s];
         if (cst->dyn_offset_counts[s])
            memcpy(bc->dyn_offsets[s], cst->dyn_offsets[s],
                   cst->dyn_offset_counts[s] * sizeof(uint32_t));
      }
   }

   /* 8. Draw packet */
   const uint32_t topo = ((p->dynamic_mask & A5XX_DYN_PRIMITIVE_TOPOLOGY) && cst->has_topology)
      ? cst->topology : p->topology;
   const uint32_t restart_index = prim_restart
      ? (cst->ib_size == 1 ? 0xffu : (cst->ib_size == 2 ? 0xffffu : 0xffffffffu))
      : 0xffffffffu;

   static int diag_mode = -1;
   if (diag_mode < 0)
      diag_mode = a5xx_env_flag("TU_A5XX_DIAG");
   if (diag_mode) {
      static uint64_t seen_hashes[128];
      static uint32_t seen_count = 0;
      const struct tu_a5xx_hw_rt_blend *rt0 = p->blend.rt_count ? &p->blend.rt[0] : NULL;
      uint64_t h = 14695981039346656037ull;
      auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
      mix(gmem_mode);
      mix(rt_fmts[0]);
      mix(subpass->color_count);
      mix(subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED);
      mix(topo);
      mix(indexed);
      mix(cst->ib_size);
      mix(prim_restart);
      mix(p->hw_prog.fs.dual_src_blend);
      mix(rt0 ? rt0->blend_enable : 0);
      mix(rt0 ? rt0->rgb_src : 0);
      mix(rt0 ? rt0->rgb_dst : 0);
      mix(rt0 ? rt0->alpha_src : 0);
      mix(rt0 ? rt0->alpha_dst : 0);
      mix(p->blend.logic_op_enable);
      mix(p->blend.logic_op);
      mix(zsa.depth_test);
      mix(zsa.depth_write);
      mix(zsa.depth_func);
      mix(zsa.stencil_test);
      mix(p->dynamic_mask);
      mix(p->layout_copy.total_tex);
      mix(p->layout_copy.total_ubos);
      mix(p->layout_copy.total_ssbos);
      mix(p->layout_copy.total_imgs);
      mix(hw_attr_count);
      bool found = false;
      for (uint32_t i = 0; i < seen_count; i++) {
         if (seen_hashes[i] == h) { found = true; break; }
      }
      if (!found && seen_count < 128) {
         seen_hashes[seen_count++] = h;
         mesa_logi("tu-a5xx-diag[%u]: gmem=%d rt0=%s nr=%u topo=%u idx=%d ib=%u pr=%d "
                   "dual=%d bl=%d(%u,%u/%u,%u) lop=%d:%u z=%d/%d/%u st=%d "
                   "dyn=0x%x tex=%u ubo=%u ssbo=%u img=%u vtx=%u",
                   seen_count - 1, gmem_mode, util_format_name(rt_fmts[0]),
                   subpass->color_count, topo, indexed, cst->ib_size, prim_restart,
                   p->hw_prog.fs.dual_src_blend,
                   rt0 ? rt0->blend_enable : 0,
                   rt0 ? rt0->rgb_src : 0, rt0 ? rt0->rgb_dst : 0,
                   rt0 ? rt0->alpha_src : 0, rt0 ? rt0->alpha_dst : 0,
                   p->blend.logic_op_enable, p->blend.logic_op,
                   zsa.depth_test, zsa.depth_write, zsa.depth_func, zsa.stencil_test,
                   p->dynamic_mask, p->layout_copy.total_tex,
                   p->layout_copy.total_ubos, p->layout_copy.total_ssbos,
                   p->layout_copy.total_imgs, hw_attr_count);
      }
   }

   uint64_t idx_iova = 0;
   uint32_t max_indices = 0;
   if (indexed && cst->ib) {
      uint64_t off = cst->ib_offset + (indirect ? 0 : (uint64_t)first_vertex_or_index * cst->ib_size);
      idx_iova = cst->ib->vk.device_address + off;
      max_indices = cst->ib->vk.size > off
         ? (uint32_t)((cst->ib->vk.size - off) / cst->ib_size)
         : 0;
   }
   if (indirect) {
      for (uint32_t i = 0; i < draw_count; i++) {
         tu_cs_reserve(cs, A5XX_MAX_DRAW_DWORDS + 8);
         cs->cur += tu_a5xx_hw_emit_draw_indirect(
            cs->cur, topo, indexed, cst->ib_size, idx_iova, max_indices,
            indirect_iova + (uint64_t)i * stride);
      }
   } else if (gmem_mode) {
      uint32_t *vis_dw = NULL;
      tu_cs_reserve(cs, A5XX_MAX_DRAW_DWORDS);
      cs->cur += tu_a5xx_hw_emit_draw_ex(cs->cur, topo, indexed, cst->ib_size,
                                         idx_iova, max_indices, count, instance_count,
                                         indexed ? vertex_offset : (int32_t)first_vertex_or_index,
                                         first_instance, restart_index,
                                         false, cst->rp_use_binning, &vis_dw);
      if (cst->rp_use_binning && vis_dw)
         a5xx_rp_record_vis_dword(cst, vis_dw);
      if (bcs) {
         tu_cs_reserve(bcs, A5XX_MAX_DRAW_DWORDS);
         bcs->cur += tu_a5xx_hw_emit_draw_ex(bcs->cur, topo, indexed, cst->ib_size,
                                             idx_iova, max_indices, count, instance_count,
                                             indexed ? vertex_offset : (int32_t)first_vertex_or_index,
                                             first_instance, restart_index,
                                             false, false, NULL);
      }
   } else {
      tu_cs_reserve(cs, A5XX_MAX_DRAW_DWORDS);
      cs->cur += tu_a5xx_hw_emit_draw(cs->cur, topo, indexed, cst->ib_size,
                                      idx_iova, max_indices, count, instance_count,
                                      indexed ? vertex_offset : (int32_t)first_vertex_or_index,
                                      first_instance, restart_index);
   }
}

/* ---- Vulkan entrypoints ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_CreateSampler(VkDevice _dev,
                      const VkSamplerCreateInfo *info,
                      const VkAllocationCallbacks *alloc,
                      VkSampler *out)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   struct tu_a5xx_sampler *s = static_cast<struct tu_a5xx_sampler *>(
      vk_object_zalloc(&dev->vk, alloc, sizeof(*s), VK_OBJECT_TYPE_SAMPLER));
   if (!s)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct tu_a5xx_hw_sampler_desc d = {
      .mag_filter = info->magFilter,
      .min_filter = info->minFilter,
      .mip_mode = info->mipmapMode,
      .addr_u = info->addressModeU,
      .addr_v = info->addressModeV,
      .addr_w = info->addressModeW,
      .mip_lod_bias = info->mipLodBias,
      .min_lod = info->minLod,
      .max_lod = info->maxLod,
      .aniso_enable = info->anisotropyEnable != 0,
      .max_aniso = info->maxAnisotropy,
      .compare_enable = info->compareEnable != 0,
      .compare_op = info->compareOp,
      .unnorm_coords = info->unnormalizedCoordinates != 0,
      .border_color = info->borderColor,
   };
   const VkSamplerCustomBorderColorCreateInfoEXT *cbc =
      vk_find_struct_const(info->pNext, SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT);
   if (cbc) {
      memcpy(d.custom_border_f, cbc->customBorderColor.float32, sizeof(d.custom_border_f));
      memcpy(d.custom_border_u, cbc->customBorderColor.uint32, sizeof(d.custom_border_u));
   }
   tu_a5xx_hw_pack_sampler(&s->hw, &d);
   *out = tu_a5xx_sampler_to_handle(s);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_DestroySampler(VkDevice _dev, VkSampler _s, const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VK_FROM_HANDLE(tu_a5xx_sampler, s, _s);
   if (s)
      vk_object_free(&dev->vk, alloc, s);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_CreateDescriptorSetLayout(VkDevice _dev,
                                  const VkDescriptorSetLayoutCreateInfo *info,
                                  const VkAllocationCallbacks *alloc,
                                  VkDescriptorSetLayout *out)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   struct tu_a5xx_desc_set_layout *l = static_cast<struct tu_a5xx_desc_set_layout *>(
      vk_object_zalloc(&dev->vk, alloc, sizeof(*l),
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT));
   if (!l)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   l->binding_count = info->bindingCount;
   if (l->binding_count > 0) {
      l->bindings = static_cast<struct tu_a5xx_desc_binding *>(
         vk_zalloc(&dev->vk.alloc, l->binding_count * sizeof(*l->bindings), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
      if (!l->bindings) {
         vk_object_free(&dev->vk, alloc, l);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   for (uint32_t i = 0; i < info->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &info->pBindings[i];
      struct tu_a5xx_desc_binding *dl = &l->bindings[i];
      dl->binding = b->binding;
      dl->type = b->descriptorType;
      dl->count = b->descriptorCount;

      switch (b->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         dl->ubo_base = l->ubo_count;
         dl->ubo_count = b->descriptorCount;
         l->ubo_count += b->descriptorCount;
         if (b->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
            dl->dyn_base = l->dyn_count;
            dl->dyn_count = b->descriptorCount;
            l->dyn_count += b->descriptorCount;
         }
         break;
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         dl->tex_base = l->tex_count;
         dl->tex_count = b->descriptorCount;
         l->tex_count += b->descriptorCount;
         dl->samp_base = l->samp_count;
         dl->samp_count = b->descriptorCount;
         l->samp_count += b->descriptorCount;
         break;
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         dl->tex_base = l->tex_count;
         dl->tex_count = b->descriptorCount;
         l->tex_count += b->descriptorCount;
         break;
      case VK_DESCRIPTOR_TYPE_SAMPLER:
         dl->samp_base = l->samp_count;
         dl->samp_count = b->descriptorCount;
         l->samp_count += b->descriptorCount;
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         dl->ssbo_base = l->ssbo_count;
         dl->ssbo_count = b->descriptorCount;
         l->ssbo_count += b->descriptorCount;
         if (b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
            dl->dyn_base = l->dyn_count;
            dl->dyn_count = b->descriptorCount;
            l->dyn_count += b->descriptorCount;
         }
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         dl->img_base = l->img_count;
         dl->img_count = b->descriptorCount;
         l->img_count += b->descriptorCount;
         break;
      default:
         break;
      }

      if (b->pImmutableSamplers && dl->samp_count > 0) {
         dl->immutable_samplers = static_cast<struct tu_a5xx_hw_sampler *>(
            vk_zalloc(&dev->vk.alloc,
                      dl->samp_count * sizeof(*dl->immutable_samplers), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));
         for (uint32_t k = 0; k < dl->samp_count; k++) {
            VK_FROM_HANDLE(tu_a5xx_sampler, s, b->pImmutableSamplers[k]);
            if (s)
               dl->immutable_samplers[k] = s->hw;
         }
      }
   }

   *out = tu_a5xx_desc_set_layout_to_handle(l);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_DestroyDescriptorSetLayout(VkDevice _dev,
                                   VkDescriptorSetLayout _l,
                                   const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VK_FROM_HANDLE(tu_a5xx_desc_set_layout, l, _l);
   if (!l)
      return;
   for (uint32_t i = 0; i < l->binding_count; i++)
      vk_free(&dev->vk.alloc, l->bindings[i].immutable_samplers);
   vk_free(&dev->vk.alloc, l->bindings);
   vk_object_free(&dev->vk, alloc, l);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_CreatePipelineLayout(VkDevice _dev,
                             const VkPipelineLayoutCreateInfo *info,
                             const VkAllocationCallbacks *alloc,
                             VkPipelineLayout *out)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   struct tu_a5xx_pipeline_layout *pl = static_cast<struct tu_a5xx_pipeline_layout *>(
      vk_object_zalloc(&dev->vk, alloc, sizeof(*pl),
                       VK_OBJECT_TYPE_PIPELINE_LAYOUT));
   if (!pl)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pl->set_count = MIN2(info->setLayoutCount, (uint32_t)A5XX_MAX_SETS);
   for (uint32_t i = 0; i < pl->set_count; i++) {
      VK_FROM_HANDLE(tu_a5xx_desc_set_layout, dl, info->pSetLayouts[i]);
      pl->set_layouts[i] = dl;
      pl->set_ubo_base[i] = pl->total_ubos;
      pl->set_tex_base[i] = pl->total_tex;
      pl->set_samp_base[i] = pl->total_samp;
      pl->set_ssbo_base[i] = pl->total_ssbos;
      pl->set_img_base[i] = pl->total_imgs;
      if (dl) {
         pl->total_ubos += dl->ubo_count;
         pl->total_tex += dl->tex_count;
         pl->total_samp += dl->samp_count;
         pl->total_ssbos += dl->ssbo_count;
         pl->total_imgs += dl->img_count;
      }
   }

   for (uint32_t i = 0; i < info->pushConstantRangeCount; i++) {
      uint32_t end = info->pPushConstantRanges[i].offset +
                     info->pPushConstantRanges[i].size;
      pl->push_constant_size = MAX2(pl->push_constant_size, end);
   }
   if (pl->push_constant_size > 0 && pl->total_ubos < A5XX_MAX_UBO_SLOTS)
      pl->push_ubo_slot = (int32_t)pl->total_ubos;
   else
      pl->push_ubo_slot = -1;

   *out = tu_a5xx_pipeline_layout_to_handle(pl);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_DestroyPipelineLayout(VkDevice _dev,
                              VkPipelineLayout _pl,
                              const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VK_FROM_HANDLE(tu_a5xx_pipeline_layout, pl, _pl);
   if (pl)
      vk_object_free(&dev->vk, alloc, pl);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_CreateDescriptorPool(VkDevice _dev,
                             const VkDescriptorPoolCreateInfo *info,
                             const VkAllocationCallbacks *alloc,
                             VkDescriptorPool *out)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   struct tu_a5xx_desc_pool *pool = static_cast<struct tu_a5xx_desc_pool *>(
      vk_object_zalloc(&dev->vk, alloc, sizeof(*pool),
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   list_inithead(&pool->sets);
   *out = tu_a5xx_desc_pool_to_handle(pool);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_ResetDescriptorPool(VkDevice _dev,
                            VkDescriptorPool _pool,
                            VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VK_FROM_HANDLE(tu_a5xx_desc_pool, pool, _pool);
   list_for_each_entry_safe(struct tu_a5xx_desc_set, ds, &pool->sets, pool_link) {
      list_del(&ds->pool_link);
      vk_object_free(&dev->vk, NULL, ds);
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_DestroyDescriptorPool(VkDevice _dev,
                              VkDescriptorPool _pool,
                              const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VK_FROM_HANDLE(tu_a5xx_desc_pool, pool, _pool);
   if (!pool)
      return;
   tu_a5xx_ResetDescriptorPool(_dev, _pool, 0);
   vk_object_free(&dev->vk, alloc, pool);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_AllocateDescriptorSets(VkDevice _dev,
                               const VkDescriptorSetAllocateInfo *info,
                               VkDescriptorSet *out)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VK_FROM_HANDLE(tu_a5xx_desc_pool, pool, info->descriptorPool);

   for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
      VK_FROM_HANDLE(tu_a5xx_desc_set_layout, dl, info->pSetLayouts[i]);
      struct tu_a5xx_desc_set *ds = static_cast<struct tu_a5xx_desc_set *>(
         vk_object_zalloc(&dev->vk, NULL, sizeof(*ds),
                          VK_OBJECT_TYPE_DESCRIPTOR_SET));
      if (!ds)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      ds->layout = dl;
      if (dl) {
         for (uint32_t b = 0; b < dl->binding_count; b++) {
            const struct tu_a5xx_desc_binding *bl = &dl->bindings[b];
            if (bl->immutable_samplers) {
               for (uint32_t k = 0; k < bl->samp_count && bl->samp_base + k < A5XX_MAX_SAMP_SLOTS; k++) {
                  ds->samp[bl->samp_base + k] = bl->immutable_samplers[k];
                  ds->samp_valid[bl->samp_base + k] = true;
               }
            }
         }
      }
      list_addtail(&ds->pool_link, &pool->sets);
      out[i] = tu_a5xx_desc_set_to_handle(ds);
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_FreeDescriptorSets(VkDevice _dev,
                           VkDescriptorPool _pool,
                           uint32_t count,
                           const VkDescriptorSet *sets)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(tu_a5xx_desc_set, ds, sets[i]);
      if (!ds)
         continue;
      list_del(&ds->pool_link);
      vk_object_free(&dev->vk, NULL, ds);
   }
   return VK_SUCCESS;
}

static void
a5xx_pack_image_view_desc(const struct tu_image_view *iview,
                          struct tu_a5xx_hw_tex_view *out)
{
   const struct tu_image *img = iview->image;
   const struct fdl_layout *lay = &img->layout[0];
   const uint32_t lvl = iview->vk.base_mip_level;
   const uint32_t layer = iview->vk.base_array_layer;
   const enum pipe_format pfmt = vk_format_to_pipe_format(iview->vk.format);

   uint32_t tex_type = 1; /* 2D */
   uint32_t depth_or_layers = iview->vk.layer_count;
   switch (iview->vk.view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      tex_type = 0;
      break;
   case VK_IMAGE_VIEW_TYPE_3D:
      tex_type = 2;
      depth_or_layers = u_minify(img->vk.extent.depth, lvl);
      break;
   case VK_IMAGE_VIEW_TYPE_CUBE:
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      tex_type = 3;
      depth_or_layers = iview->vk.layer_count / 6;
      break;
   default:
      tex_type = 1;
      break;
   }

   unsigned char swiz[4] = {
      PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W
   };
   for (int c = 0; c < 4; c++) {
      switch (iview->swizzle[c]) {
      case VK_COMPONENT_SWIZZLE_IDENTITY: swiz[c] = PIPE_SWIZZLE_X + c; break;
      case VK_COMPONENT_SWIZZLE_ZERO:     swiz[c] = PIPE_SWIZZLE_0; break;
      case VK_COMPONENT_SWIZZLE_ONE:      swiz[c] = PIPE_SWIZZLE_1; break;
      case VK_COMPONENT_SWIZZLE_R:        swiz[c] = PIPE_SWIZZLE_X; break;
      case VK_COMPONENT_SWIZZLE_G:        swiz[c] = PIPE_SWIZZLE_Y; break;
      case VK_COMPONENT_SWIZZLE_B:        swiz[c] = PIPE_SWIZZLE_Z; break;
      case VK_COMPONENT_SWIZZLE_A:        swiz[c] = PIPE_SWIZZLE_W; break;
      default:                            swiz[c] = PIPE_SWIZZLE_X + c; break;
      }
   }

   uint32_t min_layer_sz =
      img->vk.mip_levels > 0 ? lay->slices[img->vk.mip_levels - 1].size0 : 0;
   uint32_t layer_sz =
      (tex_type == 2) ? lay->slices[lvl].size0 : (uint32_t)lay->layer_size;

   tu_a5xx_hw_pack_tex_view(out, pfmt, fdl_tile_mode(lay, lvl), tex_type,
                            u_minify(img->vk.extent.width, lvl),
                            u_minify(img->vk.extent.height, lvl),
                            depth_or_layers,
                            fdl_pitch(lay, lvl), lay->pitchalign,
                            layer_sz, min_layer_sz,
                            iview->vk.level_count,
                            img->iova + fdl_surface_offset(lay, lvl, layer),
                            swiz);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_UpdateDescriptorSets(VkDevice _dev,
                             uint32_t writeCount,
                             const VkWriteDescriptorSet *writes,
                             uint32_t copyCount,
                             const VkCopyDescriptorSet *copies)
{
   for (uint32_t i = 0; i < writeCount; i++) {
      const VkWriteDescriptorSet *w = &writes[i];
      VK_FROM_HANDLE(tu_a5xx_desc_set, ds, w->dstSet);
      if (!ds || !ds->layout)
         continue;
      ds->gen++;
      const struct tu_a5xx_desc_binding *bl = find_binding(ds->layout, w->dstBinding);
      if (!bl)
         continue;

      for (uint32_t k = 0; k < w->descriptorCount; k++) {
         uint32_t elem = w->dstArrayElement + k;
         switch (w->descriptorType) {
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {
            uint32_t slot = bl->ubo_base + elem;
            if (slot < A5XX_MAX_UBO_SLOTS && w->pBufferInfo) {
               VK_FROM_HANDLE(tu_buffer, buf, w->pBufferInfo[k].buffer);
               ds->ubos[slot].buffer = buf;
               ds->ubos[slot].offset = w->pBufferInfo[k].offset;
               ds->ubos[slot].range = w->pBufferInfo[k].range;
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
            uint32_t tslot = bl->tex_base + elem;
            if (tslot < A5XX_MAX_TEX_SLOTS && w->pImageInfo && w->pImageInfo[k].imageView) {
               VK_FROM_HANDLE(tu_image_view, iv, w->pImageInfo[k].imageView);
               a5xx_pack_image_view_desc(iv, &ds->tex[tslot]);
               ds->tex_valid[tslot] = true;
            }
            if (w->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                !bl->immutable_samplers) {
               uint32_t sslot = bl->samp_base + elem;
               if (sslot < A5XX_MAX_SAMP_SLOTS && w->pImageInfo && w->pImageInfo[k].sampler) {
                  VK_FROM_HANDLE(tu_a5xx_sampler, s, w->pImageInfo[k].sampler);
                  ds->samp[sslot] = s->hw;
                  ds->samp_valid[sslot] = true;
               }
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {
            uint32_t tslot = bl->tex_base + elem;
            if (tslot < A5XX_MAX_TEX_SLOTS && w->pTexelBufferView && w->pTexelBufferView[k]) {
               VK_FROM_HANDLE(tu_buffer_view, bv, w->pTexelBufferView[k]);
               if (bv->buffer) {
                  const enum pipe_format pfmt = vk_format_to_pipe_format(bv->vk.format);
                  uint64_t range = bv->vk.range;
                  if (range == VK_WHOLE_SIZE && bv->buffer->vk.size > bv->vk.offset)
                     range = bv->buffer->vk.size - bv->vk.offset;
                  if (tu_a5xx_hw_pack_buffer_view(&ds->tex[tslot], pfmt,
                                                  bv->buffer->vk.device_address + bv->vk.offset,
                                                  range)) {
                     ds->tex_valid[tslot] = true;
                  } else {
                     mesa_loge("tu-a5xx: unsupported texel buffer format %s",
                               util_format_name(pfmt));
                  }
               }
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_SAMPLER: {
            uint32_t sslot = bl->samp_base + elem;
            if (sslot < A5XX_MAX_SAMP_SLOTS && w->pImageInfo &&
                w->pImageInfo[k].sampler && !bl->immutable_samplers) {
               VK_FROM_HANDLE(tu_a5xx_sampler, s, w->pImageInfo[k].sampler);
               ds->samp[sslot] = s->hw;
               ds->samp_valid[sslot] = true;
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            uint32_t slot = bl->ssbo_base + elem;
            if (slot < A5XX_MAX_SSBO_SLOTS && w->pBufferInfo) {
               VK_FROM_HANDLE(tu_buffer, buf, w->pBufferInfo[k].buffer);
               ds->ssbos[slot].buffer = buf;
               ds->ssbos[slot].offset = w->pBufferInfo[k].offset;
               ds->ssbos[slot].range = w->pBufferInfo[k].range;
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
            uint32_t islot = bl->img_base + elem;
            if (islot < A5XX_MAX_IMG_SLOTS && w->pImageInfo && w->pImageInfo[k].imageView) {
               VK_FROM_HANDLE(tu_image_view, iv, w->pImageInfo[k].imageView);
               const struct tu_image *img = iv->image;
               const struct fdl_layout *lay = &img->layout[0];
               const uint32_t lvl = iv->vk.base_mip_level;
               const uint32_t layer = iv->vk.base_array_layer;
               const enum pipe_format pfmt = vk_format_to_pipe_format(iv->vk.format);
               struct tu_a5xx_hw_image_desc *d = &ds->imgs[islot];
               memset(d, 0, sizeof(*d));
               d->valid = true;
               d->format = pfmt;
               d->tile_mode = fdl_tile_mode(lay, lvl);
               d->tex_type = (iv->vk.view_type == VK_IMAGE_VIEW_TYPE_1D ||
                              iv->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY) ? 0 :
                             (iv->vk.view_type == VK_IMAGE_VIEW_TYPE_3D) ? 2 :
                             (iv->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                              iv->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ? 3 : 1;
               d->width = u_minify(img->vk.extent.width, lvl);
               d->height = u_minify(img->vk.extent.height, lvl);
               d->depth = (d->tex_type == 2) ? u_minify(img->vk.extent.depth, lvl)
                                             : iv->vk.layer_count;
               d->pitch = fdl_pitch(lay, lvl);
               d->pitchalign = lay->pitchalign;
               d->array_pitch = lay->layer_size;
               d->iova = img->iova + fdl_surface_offset(lay, lvl, layer);
            }
            break;
         }
         default:
            break;
         }
      }
   }

   for (uint32_t i = 0; i < copyCount; i++) {
      const VkCopyDescriptorSet *c = &copies[i];
      VK_FROM_HANDLE(tu_a5xx_desc_set, src, c->srcSet);
      VK_FROM_HANDLE(tu_a5xx_desc_set, dst, c->dstSet);
      if (!src || !dst || !src->layout || !dst->layout)
         continue;
      dst->gen++;
      const struct tu_a5xx_desc_binding *sbl = find_binding(src->layout, c->srcBinding);
      const struct tu_a5xx_desc_binding *dbl = find_binding(dst->layout, c->dstBinding);
      if (!sbl || !dbl)
         continue;
      for (uint32_t k = 0; k < c->descriptorCount; k++) {
         if (sbl->ubo_count && dbl->ubo_count) {
            uint32_t si = sbl->ubo_base + c->srcArrayElement + k;
            uint32_t di = dbl->ubo_base + c->dstArrayElement + k;
            if (si < A5XX_MAX_UBO_SLOTS && di < A5XX_MAX_UBO_SLOTS)
               dst->ubos[di] = src->ubos[si];
         }
         if (sbl->tex_count && dbl->tex_count) {
            uint32_t si = sbl->tex_base + c->srcArrayElement + k;
            uint32_t di = dbl->tex_base + c->dstArrayElement + k;
            if (si < A5XX_MAX_TEX_SLOTS && di < A5XX_MAX_TEX_SLOTS) {
               dst->tex[di] = src->tex[si];
               dst->tex_valid[di] = src->tex_valid[si];
            }
         }
         if (sbl->samp_count && dbl->samp_count) {
            uint32_t si = sbl->samp_base + c->srcArrayElement + k;
            uint32_t di = dbl->samp_base + c->dstArrayElement + k;
            if (si < A5XX_MAX_SAMP_SLOTS && di < A5XX_MAX_SAMP_SLOTS) {
               dst->samp[di] = src->samp[si];
               dst->samp_valid[di] = src->samp_valid[si];
            }
         }
         if (sbl->ssbo_count && dbl->ssbo_count) {
            uint32_t si = sbl->ssbo_base + c->srcArrayElement + k;
            uint32_t di = dbl->ssbo_base + c->dstArrayElement + k;
            if (si < A5XX_MAX_SSBO_SLOTS && di < A5XX_MAX_SSBO_SLOTS)
               dst->ssbos[di] = src->ssbos[si];
         }
         if (sbl->img_count && dbl->img_count) {
            uint32_t si = sbl->img_base + c->srcArrayElement + k;
            uint32_t di = dbl->img_base + c->dstArrayElement + k;
            if (si < A5XX_MAX_IMG_SLOTS && di < A5XX_MAX_IMG_SLOTS)
               dst->imgs[di] = src->imgs[si];
         }
      }
   }
}

static VkResult
a5xx_create_graphics_pipeline(struct tu_device *dev,
                              const VkGraphicsPipelineCreateInfo *ci,
                              const VkAllocationCallbacks *alloc,
                              VkPipeline *out)
{
   VK_FROM_HANDLE(tu_a5xx_pipeline_layout, pl, ci->layout);
   struct tu_a5xx_pipeline *p = static_cast<struct tu_a5xx_pipeline *>(
      vk_object_zalloc(&dev->vk, alloc, sizeof(*p), VK_OBJECT_TYPE_PIPELINE));
   if (!p)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (pl)
      p->layout_copy = *pl;

   const VkPipelineShaderStageCreateInfo *vs_ci = NULL, *fs_ci = NULL;
   for (uint32_t i = 0; i < ci->stageCount; i++) {
      if (ci->pStages[i].stage == VK_SHADER_STAGE_VERTEX_BIT)
         vs_ci = &ci->pStages[i];
      else if (ci->pStages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
         fs_ci = &ci->pStages[i];
   }
   if (!vs_ci || !fs_ci) {
      vk_object_free(&dev->vk, alloc, p);
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }

   if (!a5xx_compile_stage(dev, ci->flags, vs_ci, &p->layout_copy, &p->vs) ||
       !a5xx_compile_stage(dev, ci->flags, fs_ci, &p->layout_copy, &p->fs)) {
      a5xx_stage_finish(dev, &p->vs);
      a5xx_stage_finish(dev, &p->fs);
      vk_object_free(&dev->vk, alloc, p);
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }

   /* Vertex input */
   if (ci->pVertexInputState) {
      const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;
      p->vtx_binding_count = MIN2(vi->vertexBindingDescriptionCount, (uint32_t)A5XX_MAX_VTX_ATTRS);
      for (uint32_t i = 0; i < p->vtx_binding_count; i++) {
         p->vtx_bindings[i].binding = vi->pVertexBindingDescriptions[i].binding;
         p->vtx_bindings[i].stride = vi->pVertexBindingDescriptions[i].stride;
         p->vtx_bindings[i].divisor =
            (vi->pVertexBindingDescriptions[i].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) ? 1 : 0;
      }
      p->vtx_attr_count = MIN2(vi->vertexAttributeDescriptionCount, (uint32_t)A5XX_MAX_VTX_ATTRS);
      for (uint32_t i = 0; i < p->vtx_attr_count; i++) {
         p->vtx_attrs[i].location = vi->pVertexAttributeDescriptions[i].location;
         p->vtx_attrs[i].binding = vi->pVertexAttributeDescriptions[i].binding;
         p->vtx_attrs[i].offset = vi->pVertexAttributeDescriptions[i].offset;
         p->vtx_attrs[i].format = vk_format_to_pipe_format(vi->pVertexAttributeDescriptions[i].format);
      }
   }

   if (ci->pInputAssemblyState) {
      p->topology = ci->pInputAssemblyState->topology;
      p->prim_restart = ci->pInputAssemblyState->primitiveRestartEnable != 0;
   }

   /* Rasterizer */
   p->rast.line_width = 1.0f;
   p->rast.front_ccw = true;
   p->rast.clip_halfz = true; /* Vulkan clip Z is [0, 1] */
   if (ci->pRasterizationState) {
      const VkPipelineRasterizationStateCreateInfo *rs = ci->pRasterizationState;
      p->rast.fill_front = rs->polygonMode;
      p->rast.fill_back = rs->polygonMode;
      p->rast.cull_front = (rs->cullMode & VK_CULL_MODE_FRONT_BIT) != 0;
      p->rast.cull_back = (rs->cullMode & VK_CULL_MODE_BACK_BIT) != 0;
      p->rast.front_ccw = (rs->frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE);
      p->rast.depth_clamp = rs->depthClampEnable != 0;
      p->rast.depth_bias_enable = rs->depthBiasEnable != 0;
      p->rast.depth_bias_constant = rs->depthBiasConstantFactor;
      p->rast.depth_bias_clamp = rs->depthBiasClamp;
      p->rast.depth_bias_slope = rs->depthBiasSlopeFactor;
      p->rast.line_width = rs->lineWidth;
      p->rast.rasterizer_discard = rs->rasterizerDiscardEnable != 0;
   }

   /* Depth/stencil */
   p->zsa.front.func = VK_COMPARE_OP_ALWAYS;
   p->zsa.back.func = VK_COMPARE_OP_ALWAYS;
   p->zsa.depth_func = VK_COMPARE_OP_LESS;
   if (ci->pDepthStencilState) {
      const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
      p->zsa.depth_test = ds->depthTestEnable != 0;
      p->zsa.depth_write = ds->depthWriteEnable != 0;
      p->zsa.depth_func = ds->depthCompareOp;
      p->zsa.depth_clamp = p->rast.depth_clamp;
      p->zsa.stencil_test = ds->stencilTestEnable != 0;
      p->zsa.front = (struct tu_a5xx_hw_stencil_op){
         ds->front.compareOp, ds->front.failOp, ds->front.passOp,
         ds->front.depthFailOp, ds->front.compareMask,
         ds->front.writeMask, ds->front.reference
      };
      p->zsa.back = (struct tu_a5xx_hw_stencil_op){
         ds->back.compareOp, ds->back.failOp, ds->back.passOp,
         ds->back.depthFailOp, ds->back.compareMask,
         ds->back.writeMask, ds->back.reference
      };
   }

   /* Blend */
   p->blend.sample_mask = 0xffffffff;
   if (ci->pMultisampleState) {
      p->blend.alpha_to_coverage = ci->pMultisampleState->alphaToCoverageEnable != 0;
      p->blend.alpha_to_one = ci->pMultisampleState->alphaToOneEnable != 0;
      if (ci->pMultisampleState->pSampleMask)
         p->blend.sample_mask = ci->pMultisampleState->pSampleMask[0];
   }
   if (ci->pColorBlendState) {
      const VkPipelineColorBlendStateCreateInfo *cb = ci->pColorBlendState;
      p->blend.logic_op_enable = cb->logicOpEnable != 0;
      p->blend.logic_op = cb->logicOp;
      p->blend.rt_count = MIN2(cb->attachmentCount, 8u);
      for (uint32_t i = 0; i < p->blend.rt_count; i++) {
         const VkPipelineColorBlendAttachmentState *a = &cb->pAttachments[i];
         p->blend.rt[i] = (struct tu_a5xx_hw_rt_blend){
            .blend_enable = a->blendEnable != 0,
            .rgb_src = a->srcColorBlendFactor,
            .rgb_dst = a->dstColorBlendFactor,
            .rgb_op = a->colorBlendOp,
            .alpha_src = a->srcAlphaBlendFactor,
            .alpha_dst = a->dstAlphaBlendFactor,
            .alpha_op = a->alphaBlendOp,
            .write_mask = a->colorWriteMask,
         };
      }
      memcpy(p->blend_color, cb->blendConstants, sizeof(p->blend_color));
   }

   if (ci->pViewportState) {
      if (ci->pViewportState->pViewports && ci->pViewportState->viewportCount > 0)
         p->viewport = ci->pViewportState->pViewports[0];
      if (ci->pViewportState->pScissors && ci->pViewportState->scissorCount > 0)
         p->scissor = ci->pViewportState->pScissors[0];
   }

   if (ci->pDynamicState) {
      for (uint32_t i = 0; i < ci->pDynamicState->dynamicStateCount; i++) {
         switch (ci->pDynamicState->pDynamicStates[i]) {
         case VK_DYNAMIC_STATE_VIEWPORT:
         case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:
            p->dynamic_mask |= A5XX_DYN_VIEWPORT;
            break;
         case VK_DYNAMIC_STATE_SCISSOR:
         case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:
            p->dynamic_mask |= A5XX_DYN_SCISSOR;
            break;
         case VK_DYNAMIC_STATE_LINE_WIDTH:           p->dynamic_mask |= A5XX_DYN_LINE_WIDTH; break;
         case VK_DYNAMIC_STATE_DEPTH_BIAS:           p->dynamic_mask |= A5XX_DYN_DEPTH_BIAS; break;
         case VK_DYNAMIC_STATE_BLEND_CONSTANTS:      p->dynamic_mask |= A5XX_DYN_BLEND_CONSTANTS; break;
         case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK: p->dynamic_mask |= A5XX_DYN_STENCIL_COMPARE_MASK; break;
         case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:   p->dynamic_mask |= A5XX_DYN_STENCIL_WRITE_MASK; break;
         case VK_DYNAMIC_STATE_STENCIL_REFERENCE:    p->dynamic_mask |= A5XX_DYN_STENCIL_REFERENCE; break;
         case VK_DYNAMIC_STATE_CULL_MODE:            p->dynamic_mask |= A5XX_DYN_CULL_MODE; break;
         case VK_DYNAMIC_STATE_FRONT_FACE:           p->dynamic_mask |= A5XX_DYN_FRONT_FACE; break;
         case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:   p->dynamic_mask |= A5XX_DYN_PRIMITIVE_TOPOLOGY; break;
         case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:
            p->dynamic_mask |= A5XX_DYN_VERTEX_STRIDE;
            break;
         case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:    p->dynamic_mask |= A5XX_DYN_DEPTH_TEST_ENABLE; break;
         case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:   p->dynamic_mask |= A5XX_DYN_DEPTH_WRITE_ENABLE; break;
         case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:     p->dynamic_mask |= A5XX_DYN_DEPTH_COMPARE_OP; break;
         case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:  p->dynamic_mask |= A5XX_DYN_STENCIL_TEST_ENABLE; break;
         case VK_DYNAMIC_STATE_STENCIL_OP:           p->dynamic_mask |= A5XX_DYN_STENCIL_OP; break;
         default: break;
         }
      }
   }

   fill_hw_prog(p);
   *out = tu_a5xx_pipeline_to_handle(p);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_CreateGraphicsPipelines(VkDevice _dev,
                                VkPipelineCache cache,
                                uint32_t createInfoCount,
                                const VkGraphicsPipelineCreateInfo *pCreateInfos,
                                const VkAllocationCallbacks *alloc,
                                VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VkResult ret = VK_SUCCESS;
   bool compile_required = false;
   for (uint32_t i = 0; i < createInfoCount; i++) {
      if (pCreateInfos[i].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         pPipelines[i] = VK_NULL_HANDLE;
         compile_required = true;
         continue;
      }
      VkResult r = a5xx_create_graphics_pipeline(dev, &pCreateInfos[i], alloc, &pPipelines[i]);
      if (r != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;
         ret = r;
      }
   }
   return (ret == VK_SUCCESS && compile_required) ? VK_PIPELINE_COMPILE_REQUIRED : ret;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_DestroyPipeline(VkDevice _dev,
                        VkPipeline _p,
                        const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VK_FROM_HANDLE(tu_a5xx_pipeline, p, _p);
   if (!p)
      return;
   a5xx_stage_finish(dev, &p->vs);
   a5xx_stage_finish(dev, &p->fs);
   a5xx_stage_finish(dev, &p->cs);
   vk_object_free(&dev->vk, alloc, p);
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_ResetCommandBuffer(VkCommandBuffer _cmd, VkCommandBufferResetFlags flags)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   tu_a5xx_cmd_reset_pipeline_state(cmd);
   return vk_common_ResetCommandBuffer(_cmd, flags);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_FreeCommandBuffers(VkDevice _dev,
                           VkCommandPool _pool,
                           uint32_t count,
                           const VkCommandBuffer *cmds)
{
   for (uint32_t i = 0; i < count; i++) {
      if (cmds[i]) {
         VK_FROM_HANDLE(tu_cmd_buffer, cmd, cmds[i]);
         a5xx_cmd_free_pipeline_state(cmd);
      }
   }
   vk_common_FreeCommandBuffers(_dev, _pool, count, cmds);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_DestroyCommandPool(VkDevice _dev,
                           VkCommandPool _pool,
                           const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(vk_command_pool, pool, _pool);
   if (pool) {
      list_for_each_entry(struct vk_command_buffer, vk_cmd, &pool->command_buffers, pool_link) {
         struct tu_cmd_buffer *cmd = container_of(vk_cmd, struct tu_cmd_buffer, vk);
         a5xx_cmd_free_pipeline_state(cmd);
      }
   }
   vk_common_DestroyCommandPool(_dev, _pool, alloc);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBindPipeline(VkCommandBuffer _cmd,
                        VkPipelineBindPoint bindPoint,
                        VkPipeline _p)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   VK_FROM_HANDLE(tu_a5xx_pipeline, p, _p);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   if (bindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      st->pipeline = p;
   else if (bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      st->cs_pipeline = p;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBindDescriptorSets(VkCommandBuffer _cmd,
                              VkPipelineBindPoint bindPoint,
                              VkPipelineLayout layout,
                              uint32_t firstSet,
                              uint32_t descriptorSetCount,
                              const VkDescriptorSet *pDescriptorSets,
                              uint32_t dynamicOffsetCount,
                              const uint32_t *pDynamicOffsets)
{
   const bool is_cs = (bindPoint == VK_PIPELINE_BIND_POINT_COMPUTE);
   if (!is_cs && bindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS)
      return;
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   const struct tu_a5xx_desc_set **sets = is_cs ? st->cs_sets : st->sets;
   uint32_t (*dyn_off)[A5XX_MAX_DYN_OFFSETS] = is_cs ? st->cs_dyn_offsets : st->dyn_offsets;
   uint32_t *dyn_cnt = is_cs ? st->cs_dyn_offset_counts : st->dyn_offset_counts;
   uint32_t dyn_cursor = 0;

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      uint32_t idx = firstSet + i;
      if (idx >= A5XX_MAX_SETS)
         break;
      VK_FROM_HANDLE(tu_a5xx_desc_set, ds, pDescriptorSets[i]);
      sets[idx] = ds;
      dyn_cnt[idx] = 0;
      if (ds && ds->layout) {
         uint32_t n = MIN2(ds->layout->dyn_count, (uint32_t)A5XX_MAX_DYN_OFFSETS);
         for (uint32_t d = 0; d < n && dyn_cursor < dynamicOffsetCount; d++)
            dyn_off[idx][d] = pDynamicOffsets[dyn_cursor++];
         dyn_cnt[idx] = n;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBindVertexBuffers2(VkCommandBuffer _cmd,
                              uint32_t firstBinding,
                              uint32_t bindingCount,
                              const VkBuffer *pBuffers,
                              const VkDeviceSize *pOffsets,
                              const VkDeviceSize *pSizes,
                              const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   for (uint32_t i = 0; i < bindingCount; i++) {
      uint32_t b = firstBinding + i;
      if (b >= A5XX_MAX_VTX_ATTRS)
         break;
      VK_FROM_HANDLE(tu_buffer, buf, pBuffers[i]);
      st->vb[b] = buf;
      st->vb_offset[b] = pOffsets[i];
      if (pSizes && pSizes[i] != VK_WHOLE_SIZE) {
         st->vb_size[b] = pSizes[i];
         st->has_vb_size[b] = true;
      } else {
         st->has_vb_size[b] = false;
      }
      if (pStrides) {
         st->vb_stride[b] = (uint32_t)pStrides[i];
         st->has_vb_stride[b] = true;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBindVertexBuffers(VkCommandBuffer _cmd,
                             uint32_t firstBinding,
                             uint32_t bindingCount,
                             const VkBuffer *pBuffers,
                             const VkDeviceSize *pOffsets)
{
   tu_a5xx_CmdBindVertexBuffers2(_cmd, firstBinding, bindingCount,
                                 pBuffers, pOffsets, NULL, NULL);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdBindIndexBuffer(VkCommandBuffer _cmd,
                           VkBuffer buffer,
                           VkDeviceSize offset,
                           VkIndexType indexType)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   VK_FROM_HANDLE(tu_buffer, buf, buffer);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->ib = buf;
   st->ib_offset = offset;
   st->ib_size = (indexType == VK_INDEX_TYPE_UINT8_EXT) ? 1 :
                 ((indexType == VK_INDEX_TYPE_UINT16) ? 2 : 4);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdPushConstants(VkCommandBuffer _cmd,
                         VkPipelineLayout layout,
                         VkShaderStageFlags stageFlags,
                         uint32_t offset,
                         uint32_t size,
                         const void *pValues)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   if (offset < sizeof(st->push_constants)) {
      uint32_t n = MIN2(size, (uint32_t)(sizeof(st->push_constants) - offset));
      memcpy(st->push_constants + offset, pValues, n);
      st->push_const_gen++;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetViewport(VkCommandBuffer _cmd, uint32_t first, uint32_t count, const VkViewport *vps)
{
   if (first == 0 && count > 0) {
      VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
      struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
      st->viewport = vps[0];
      st->has_viewport = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetScissor(VkCommandBuffer _cmd, uint32_t first, uint32_t count, const VkRect2D *scs)
{
   if (first == 0 && count > 0) {
      VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
      struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
      st->scissor = scs[0];
      st->has_scissor = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetLineWidth(VkCommandBuffer _cmd, float lineWidth)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->line_width = lineWidth;
   st->has_line_width = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetDepthBias(VkCommandBuffer _cmd, float constant, float clamp, float slope)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->depth_bias_constant = constant;
   st->depth_bias_clamp = clamp;
   st->depth_bias_slope = slope;
   st->has_depth_bias = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetBlendConstants(VkCommandBuffer _cmd, const float blendConstants[4])
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   memcpy(st->blend_color, blendConstants, sizeof(st->blend_color));
   st->has_blend_color = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetDepthBounds(VkCommandBuffer _cmd, float minDepthBounds, float maxDepthBounds)
{
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetStencilCompareMask(VkCommandBuffer _cmd, VkStencilFaceFlags face, uint32_t mask)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   if (face & VK_STENCIL_FACE_FRONT_BIT) {
      st->stencil_cmp_mask[0] = mask;
      st->has_stencil_cmp[0] = true;
   }
   if (face & VK_STENCIL_FACE_BACK_BIT) {
      st->stencil_cmp_mask[1] = mask;
      st->has_stencil_cmp[1] = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetStencilWriteMask(VkCommandBuffer _cmd, VkStencilFaceFlags face, uint32_t mask)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   if (face & VK_STENCIL_FACE_FRONT_BIT) {
      st->stencil_wr_mask[0] = mask;
      st->has_stencil_wr[0] = true;
   }
   if (face & VK_STENCIL_FACE_BACK_BIT) {
      st->stencil_wr_mask[1] = mask;
      st->has_stencil_wr[1] = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetStencilReference(VkCommandBuffer _cmd, VkStencilFaceFlags face, uint32_t ref)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   if (face & VK_STENCIL_FACE_FRONT_BIT) {
      st->stencil_ref[0] = ref;
      st->has_stencil_ref[0] = true;
   }
   if (face & VK_STENCIL_FACE_BACK_BIT) {
      st->stencil_ref[1] = ref;
      st->has_stencil_ref[1] = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetCullMode(VkCommandBuffer _cmd, VkCullModeFlags cullMode)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->cull_mode = cullMode;
   st->has_cull_mode = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetFrontFace(VkCommandBuffer _cmd, VkFrontFace frontFace)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->front_face = frontFace;
   st->has_front_face = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetPrimitiveTopology(VkCommandBuffer _cmd, VkPrimitiveTopology primitiveTopology)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->topology = primitiveTopology;
   st->has_topology = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetViewportWithCount(VkCommandBuffer _cmd, uint32_t viewportCount, const VkViewport *pViewports)
{
   tu_a5xx_CmdSetViewport(_cmd, 0, viewportCount, pViewports);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetScissorWithCount(VkCommandBuffer _cmd, uint32_t scissorCount, const VkRect2D *pScissors)
{
   tu_a5xx_CmdSetScissor(_cmd, 0, scissorCount, pScissors);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetDepthTestEnable(VkCommandBuffer _cmd, VkBool32 depthTestEnable)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->depth_test_enable = depthTestEnable != 0;
   st->has_depth_test = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetDepthWriteEnable(VkCommandBuffer _cmd, VkBool32 depthWriteEnable)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->depth_write_enable = depthWriteEnable != 0;
   st->has_depth_write = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetDepthCompareOp(VkCommandBuffer _cmd, VkCompareOp depthCompareOp)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->depth_compare_op = depthCompareOp;
   st->has_depth_cmp = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetDepthBoundsTestEnable(VkCommandBuffer _cmd, VkBool32 depthBoundsTestEnable)
{
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetStencilTestEnable(VkCommandBuffer _cmd, VkBool32 stencilTestEnable)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   st->stencil_test_enable = stencilTestEnable != 0;
   st->has_stencil_test = true;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdSetStencilOp(VkCommandBuffer _cmd,
                        VkStencilFaceFlags faceMask,
                        VkStencilOp failOp,
                        VkStencilOp passOp,
                        VkStencilOp depthFailOp,
                        VkCompareOp compareOp)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   struct tu_a5xx_cmd_state *st = a5xx_get_cmd_state(cmd, true);
   if (faceMask & VK_STENCIL_FACE_FRONT_BIT) {
      st->stencil_op[0].fail_op = failOp;
      st->stencil_op[0].pass_op = passOp;
      st->stencil_op[0].zfail_op = depthFailOp;
      st->stencil_op[0].func = compareOp;
      st->has_stencil_op[0] = true;
   }
   if (faceMask & VK_STENCIL_FACE_BACK_BIT) {
      st->stencil_op[1].fail_op = failOp;
      st->stencil_op[1].pass_op = passOp;
      st->stencil_op[1].zfail_op = depthFailOp;
      st->stencil_op[1].func = compareOp;
      st->has_stencil_op[1] = true;
   }
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdDraw(VkCommandBuffer _cmd,
                uint32_t vertexCount,
                uint32_t instanceCount,
                uint32_t firstVertex,
                uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   a5xx_emit_draw_common(cmd, false, vertexCount, instanceCount,
                         firstVertex, 0, firstInstance);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdDrawIndexed(VkCommandBuffer _cmd,
                       uint32_t indexCount,
                       uint32_t instanceCount,
                       uint32_t firstIndex,
                       int32_t vertexOffset,
                       uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   a5xx_emit_draw_common(cmd, true, indexCount, instanceCount,
                         firstIndex, vertexOffset, firstInstance);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdDrawIndirect(VkCommandBuffer _cmd,
                        VkBuffer _buffer,
                        VkDeviceSize offset,
                        uint32_t drawCount,
                        uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   if (!drawCount || !buf)
      return;
   a5xx_emit_draw_common(cmd, false, 0, 1, 0, 0, 0,
                         true, buf->vk.device_address + offset, drawCount, stride);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdDrawIndexedIndirect(VkCommandBuffer _cmd,
                               VkBuffer _buffer,
                               VkDeviceSize offset,
                               uint32_t drawCount,
                               uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   if (!drawCount || !buf)
      return;
   a5xx_emit_draw_common(cmd, true, 0, 1, 0, 0, 0,
                         true, buf->vk.device_address + offset, drawCount, stride);
}


/* ---- Milestone 4: Compute pipeline & dispatch ---- */

static uint64_t
a5xx_cs_ts_iova(struct tu_device *dev)
{
   struct tu_a5xx_dev_ctx *ctx = a5xx_get_dev_ctx(dev);
   if (!ctx->cs_ts_iova) {
      void *cpu = NULL;
      uint64_t iova = 0;
      if (a5xx_upload_alloc(dev, 64, 64, &cpu, &iova)) {
         memset(cpu, 0, 64);
         mtx_lock(&ctx->lock);
         if (!ctx->cs_ts_iova)
            ctx->cs_ts_iova = iova;
         mtx_unlock(&ctx->lock);
      }
   }
   return ctx->cs_ts_iova;
}

static VkResult
a5xx_create_compute_pipeline(struct tu_device *dev,
                             const VkComputePipelineCreateInfo *ci,
                             const VkAllocationCallbacks *alloc,
                             VkPipeline *out)
{
   VK_FROM_HANDLE(tu_a5xx_pipeline_layout, pl, ci->layout);
   struct tu_a5xx_pipeline *p = static_cast<struct tu_a5xx_pipeline *>(
      vk_object_zalloc(&dev->vk, alloc, sizeof(*p), VK_OBJECT_TYPE_PIPELINE));
   if (!p)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   p->is_compute = true;
   if (pl)
      p->layout_copy = *pl;
   else
      p->layout_copy.push_ubo_slot = -1;

   if (!a5xx_compile_stage(dev, ci->flags, &ci->stage, &p->layout_copy, &p->cs)) {
      vk_object_free(&dev->vk, alloc, p);
      return vk_error(dev, VK_ERROR_UNKNOWN);
   }

   const struct ir3_shader_variant *v = p->cs.variant;
   const struct ir3_info *info = &v->info;
   p->local_size[0] = v->local_size[0] ? v->local_size[0] : 1;
   p->local_size[1] = v->local_size[1] ? v->local_size[1] : 1;
   p->local_size[2] = v->local_size[2] ? v->local_size[2] : 1;

   p->hw_cs.iova = p->cs.bin_bo.iova;
   p->hw_cs.instrlen = p->cs.instrlen;
   p->hw_cs.constlen = p->cs.constlen_vec4;
   p->hw_cs.max_reg = info->max_reg;
   p->hw_cs.max_half_reg = info->max_half_reg;
   p->hw_cs.branchstack = ir3_shader_branchstack_hw(v);
   p->hw_cs.double_threadsize = info->double_threadsize;
   p->hw_cs.has_ssbo = v->has_ssbo || p->layout_copy.total_ssbos > 0 || p->layout_copy.total_imgs > 0;
   p->hw_cs.local_id_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   p->hw_cs.wgid_regid = ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);
   p->hw_cs.local_size[0] = p->local_size[0];
   p->hw_cs.local_size[1] = p->local_size[1];
   p->hw_cs.local_size[2] = p->local_size[2];

   *out = tu_a5xx_pipeline_to_handle(p);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
tu_a5xx_CreateComputePipelines(VkDevice _dev,
                               VkPipelineCache cache,
                               uint32_t createInfoCount,
                               const VkComputePipelineCreateInfo *pCreateInfos,
                               const VkAllocationCallbacks *alloc,
                               VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(tu_device, dev, _dev);
   VkResult ret = VK_SUCCESS;
   bool compile_required = false;
   for (uint32_t i = 0; i < createInfoCount; i++) {
      if (pCreateInfos[i].flags & VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
         pPipelines[i] = VK_NULL_HANDLE;
         compile_required = true;
         continue;
      }
      VkResult r = a5xx_create_compute_pipeline(dev, &pCreateInfos[i], alloc, &pPipelines[i]);
      if (r != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;
         ret = r;
      }
   }
   return (ret == VK_SUCCESS && compile_required) ? VK_PIPELINE_COMPILE_REQUIRED : ret;
}

static void
a5xx_emit_cs_consts(struct tu_cmd_buffer *cmd,
                    const struct tu_a5xx_pipeline *p,
                    const struct tu_a5xx_cmd_state *cst,
                    const uint32_t num_groups[3])
{
   struct tu_device *dev = cmd->device;
   struct tu_cs *cs = &cmd->cs;
   const struct tu_a5xx_shader_stage *st = &p->cs;
   const struct tu_a5xx_pipeline_layout *layout = &p->layout_copy;
   const struct ir3_const_state *cs_state = &st->const_state;
   const uint32_t max_dwords = st->constlen_vec4 * 4;
   if (!max_dwords)
      return;

   uint64_t ubo_iovas[A5XX_MAX_UBO_SLOTS] = {};
   const uint8_t *ubo_maps[A5XX_MAX_UBO_SLOTS] = {};
   uint32_t ubo_sizes[A5XX_MAX_UBO_SLOTS] = {};

   for (uint32_t s = 0; s < layout->set_count; s++) {
      const struct tu_a5xx_desc_set_layout *dl = layout->set_layouts[s];
      const struct tu_a5xx_desc_set *ds = cst->cs_sets[s];
      if (!dl || !ds)
         continue;
      for (uint32_t bi = 0; bi < dl->binding_count; bi++) {
         const struct tu_a5xx_desc_binding *bl = &dl->bindings[bi];
         if (!bl->ubo_count)
            continue;
         for (uint32_t k = 0; k < bl->ubo_count; k++) {
            uint32_t src_slot = bl->ubo_base + k;
            uint32_t dst_slot = layout->set_ubo_base[s] + src_slot;
            if (src_slot >= A5XX_MAX_UBO_SLOTS || dst_slot >= A5XX_MAX_UBO_SLOTS)
               continue;
            const struct tu_a5xx_ubo_desc *u = &ds->ubos[src_slot];
            if (!u->buffer || !u->buffer->bo)
               continue;
            uint64_t off = u->offset;
            if (bl->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
                (bl->dyn_base + k) < cst->cs_dyn_offset_counts[s]) {
               off += cst->cs_dyn_offsets[s][bl->dyn_base + k];
            }
            ubo_iovas[dst_slot] = u->buffer->vk.device_address + off;
            uint64_t rem = u->buffer->vk.size > off ? (u->buffer->vk.size - off) : 0;
            uint64_t rng = (u->range == VK_WHOLE_SIZE) ? rem : MIN2(u->range, rem);
            ubo_sizes[dst_slot] = (uint32_t)MIN2(rng, (uint64_t)UINT32_MAX);
            if (tu_bo_map(dev, u->buffer->bo, NULL) == VK_SUCCESS)
               ubo_maps[dst_slot] = static_cast<const uint8_t *>(u->buffer->bo->map) +
                                    (ubo_iovas[dst_slot] - u->buffer->bo->iova);
         }
      }
   }

   if (layout->push_ubo_slot >= 0 && layout->push_ubo_slot < A5XX_MAX_UBO_SLOTS &&
       layout->push_constant_size > 0) {
      void *pc_cpu = NULL;
      uint64_t pc_iova = 0;
      const uint32_t pc_sz = align(layout->push_constant_size, 16);
      if (a5xx_upload_alloc(dev, pc_sz, 64, &pc_cpu, &pc_iova)) {
         memset(pc_cpu, 0, pc_sz);
         memcpy(pc_cpu, cst->push_constants, layout->push_constant_size);
         ubo_iovas[layout->push_ubo_slot] = pc_iova;
         ubo_maps[layout->push_ubo_slot] = static_cast<const uint8_t *>(pc_cpu);
         ubo_sizes[layout->push_ubo_slot] = pc_sz;
      }
   }

   /* 1. Pushed UBO ranges + constant data */
   const struct ir3_ubo_analysis_state *us = &cs_state->ubo_state;
   for (unsigned i = 0; i < us->num_enabled; i++) {
      const struct ir3_ubo_range *r = &us->range[i];
      if (r->offset >= max_dwords * 4)
         continue;
      uint32_t size = MIN2(r->end - r->start, max_dwords * 4 - r->offset);
      size = align(size, 16);
      if (!size)
         continue;
      const uint32_t dwords = size / 4;
      uint32_t tmp[256];
      uint32_t *buf = dwords <= 256 ? tmp : static_cast<uint32_t *>(calloc(dwords, 4));
      if (dwords <= 256)
         memset(buf, 0, size);

      if (r->ubo.block == cs_state->consts_ubo.idx && st->const_data_copy) {
         if (r->start < st->const_data_size) {
            memcpy(buf, reinterpret_cast<const uint8_t *>(st->const_data_copy) + r->start,
                   MIN2(size, st->const_data_size - r->start));
         }
      } else if (r->ubo.block < A5XX_MAX_UBO_SLOTS && ubo_maps[r->ubo.block]) {
         if (r->start < ubo_sizes[r->ubo.block]) {
            memcpy(buf, ubo_maps[r->ubo.block] + r->start,
                   MIN2(size, ubo_sizes[r->ubo.block] - r->start));
         }
      }
      tu_cs_reserve(cs, 8 + dwords);
      cs->cur += tu_a5xx_hw_emit_cs_const_direct(cs->cur, r->offset / 4, dwords, buf);
      if (buf != tmp)
         free(buf);
   }

   /* 2. CS driver params (num_work_groups, local_group_size, work_dim, ...) */
   if (st->variant && st->variant->need_driver_params &&
       ir3_const_can_upload(&cs_state->allocs, IR3_CONST_ALLOC_DRIVER_PARAMS,
                            st->constlen_vec4)) {
      uint32_t off_vec4 = cs_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      struct ir3_driver_params_cs dp = {};
      dp.num_work_groups_x = num_groups[0];
      dp.num_work_groups_y = num_groups[1];
      dp.num_work_groups_z = num_groups[2];
      dp.work_dim = 3;
      dp.local_group_size_x = p->local_size[0];
      dp.local_group_size_y = p->local_size[1];
      dp.local_group_size_z = p->local_size[2];
      dp.subgroup_size = st->variant->info.subgroup_size ? st->variant->info.subgroup_size : 32;
      dp.subgroup_id_shift = util_logbase2(dp.subgroup_size);
      uint32_t dp_dwords = align(MIN2(cs_state->num_driver_params,
                                      (uint32_t)(sizeof(dp) / 4)), 4);
      if (dp_dwords > 0 && off_vec4 * 4 + dp_dwords <= max_dwords) {
         tu_cs_reserve(cs, 8 + dp_dwords);
         cs->cur += tu_a5xx_hw_emit_cs_const_direct(
            cs->cur, off_vec4 * 4, dp_dwords,
            reinterpret_cast<const uint32_t *>(&dp));
      }
   }

   /* 3. UBO base pointers */
   if (ir3_const_can_upload(&cs_state->allocs, IR3_CONST_ALLOC_UBO_PTRS, st->constlen_vec4)) {
      uint32_t off_vec4 = cs_state->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4;
      uint32_t num = cs_state->num_ubos;
      if (num > 0 && off_vec4 * 4 + num <= max_dwords) {
         uint64_t ptrs[A5XX_MAX_UBO_SLOTS + 1] = {};
         uint32_t n = MIN2(num, A5XX_MAX_UBO_SLOTS);
         for (uint32_t i = 0; i < n; i++) {
            if (i == cs_state->consts_ubo.idx)
               ptrs[i] = st->bin_bo.iova + st->const_data_offset;
            else
               ptrs[i] = ubo_iovas[i];
         }
         tu_cs_reserve(cs, 8 + 2 * align(n, 2));
         cs->cur += tu_a5xx_hw_emit_cs_const_ptrs(cs->cur, off_vec4 * 4, n, ptrs);
      }
   }

   /* 3b. Image dimensions (cpp, pitch, array_pitch) for imageLoad/imageStore */
   a5xx_emit_image_dims_consts(cs, layout, cst->cs_sets, st, true, false);

   /* 4. Immediates */
   if (st->imm_count > 0) {
      uint32_t base_vec4 = cs_state->allocs.max_const_offset_vec4;
      uint32_t imm_vec4 = DIV_ROUND_UP(st->imm_count, 4);
      if (base_vec4 < st->constlen_vec4) {
         uint32_t emit_vec4 = MIN2(imm_vec4, st->constlen_vec4 - base_vec4);
         uint32_t dwords = emit_vec4 * 4;
         uint32_t tmp[256];
         uint32_t *buf = dwords <= 256 ? tmp : static_cast<uint32_t *>(calloc(dwords, 4));
         if (dwords <= 256)
            memset(buf, 0, dwords * 4);
         memcpy(buf, st->imm_values, MIN2(dwords, st->imm_count) * 4);
         tu_cs_reserve(cs, 8 + dwords);
         cs->cur += tu_a5xx_hw_emit_cs_const_direct(cs->cur, base_vec4 * 4, dwords, buf);
         if (buf != tmp)
            free(buf);
      }
   }
}

static void
a5xx_emit_ssbo_and_images(struct tu_cmd_buffer *cmd,
                          const struct tu_a5xx_pipeline *p,
                          const struct tu_a5xx_cmd_state *cst,
                          bool is_cs)
{
   struct tu_cs *cs = &cmd->cs;
   const struct tu_a5xx_pipeline_layout *layout = &p->layout_copy;
   const struct tu_a5xx_desc_set *const *sets = is_cs ? cst->cs_sets : cst->sets;
   const uint32_t (*dyn_off)[A5XX_MAX_DYN_OFFSETS] = is_cs ? cst->cs_dyn_offsets : cst->dyn_offsets;
   const uint32_t *dyn_cnt = is_cs ? cst->cs_dyn_offset_counts : cst->dyn_offset_counts;
   const struct ir3_shader_variant *v = is_cs ? p->cs.variant : p->fs.variant;

   /* SSBOs */
   if (layout->total_ssbos > 0) {
      struct tu_a5xx_hw_ssbo_desc ssbos[A5XX_MAX_SSBO_SLOTS] = {};
      uint32_t n = MIN2(layout->total_ssbos, (uint32_t)A5XX_MAX_SSBO_SLOTS);
      for (uint32_t s = 0; s < layout->set_count; s++) {
         const struct tu_a5xx_desc_set_layout *dl = layout->set_layouts[s];
         const struct tu_a5xx_desc_set *ds = sets[s];
         if (!dl || !ds)
            continue;
         for (uint32_t bi = 0; bi < dl->binding_count; bi++) {
            const struct tu_a5xx_desc_binding *bl = &dl->bindings[bi];
            if (!bl->ssbo_count)
               continue;
            for (uint32_t k = 0; k < bl->ssbo_count; k++) {
               uint32_t src_slot = bl->ssbo_base + k;
               uint32_t dst_slot = layout->set_ssbo_base[s] + src_slot;
               if (src_slot >= A5XX_MAX_SSBO_SLOTS || dst_slot >= n)
                  continue;
               const struct tu_a5xx_ubo_desc *u = &ds->ssbos[src_slot];
               if (!u->buffer || !u->buffer->bo)
                  continue;
               uint64_t off = u->offset;
               if (bl->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC &&
                   (bl->dyn_base + k) < dyn_cnt[s]) {
                  off += dyn_off[s][bl->dyn_base + k];
               }
               ssbos[dst_slot].iova = u->buffer->vk.device_address + off;
               uint64_t rem = u->buffer->vk.size > off ? (u->buffer->vk.size - off) : 0;
               uint64_t rng = (u->range == VK_WHOLE_SIZE) ? rem : MIN2(u->range, rem);
               ssbos[dst_slot].size = (uint32_t)MIN2(rng, (uint64_t)UINT32_MAX);
            }
         }
      }
      tu_cs_reserve(cs, 16 + 4 * n);
      cs->cur += tu_a5xx_hw_emit_ssbos(cs->cur, is_cs, n, ssbos);
   }

   /* Storage images */
   if (layout->total_imgs > 0) {
      const uint32_t num_ssbos = v ? v->num_ssbos : layout->total_ssbos;
      for (uint32_t s = 0; s < layout->set_count; s++) {
         const struct tu_a5xx_desc_set_layout *dl = layout->set_layouts[s];
         const struct tu_a5xx_desc_set *ds = sets[s];
         if (!dl || !ds)
            continue;
         for (uint32_t bi = 0; bi < dl->binding_count; bi++) {
            const struct tu_a5xx_desc_binding *bl = &dl->bindings[bi];
            if (!bl->img_count)
               continue;
            for (uint32_t k = 0; k < bl->img_count; k++) {
               uint32_t src_slot = bl->img_base + k;
               uint32_t dst_slot = layout->set_img_base[s] + src_slot;
               if (src_slot >= A5XX_MAX_IMG_SLOTS || dst_slot >= A5XX_MAX_IMG_SLOTS)
                  continue;
               const struct tu_a5xx_hw_image_desc *img = &ds->imgs[src_slot];
               if (!img->valid)
                  continue;
               int32_t tex_slot = -1;
               if (v && v->image_mapping.image_to_tex[dst_slot] != UAV_INVALID)
                  tex_slot = (int32_t)(v->image_mapping.image_to_tex[dst_slot] +
                                       v->image_mapping.tex_base);
               tu_cs_reserve(cs, 32);
               cs->cur += tu_a5xx_hw_emit_image_slot(cs->cur, is_cs,
                                                     num_ssbos + dst_slot,
                                                     tex_slot, img);
            }
         }
      }
   }
}

static void
a5xx_emit_cs_textures(struct tu_cmd_buffer *cmd,
                      const struct tu_a5xx_pipeline *p,
                      const struct tu_a5xx_cmd_state *cst)
{
   struct tu_cs *cs = &cmd->cs;
   const struct tu_a5xx_pipeline_layout *layout = &p->layout_copy;
   const uint32_t ntex = MIN2(layout->total_tex, (uint32_t)A5XX_MAX_TEX_SLOTS);
   const uint32_t nsamp = MIN2(layout->total_samp, (uint32_t)A5XX_MAX_SAMP_SLOTS);
   if (ntex > 0 || nsamp > 0) {
      struct tu_a5xx_hw_tex_view tex[A5XX_MAX_TEX_SLOTS] = {};
      struct tu_a5xx_hw_sampler samp[A5XX_MAX_SAMP_SLOTS] = {};
      for (uint32_t s = 0; s < layout->set_count; s++) {
         const struct tu_a5xx_desc_set_layout *dl = layout->set_layouts[s];
         const struct tu_a5xx_desc_set *ds = cst->cs_sets[s];
         if (!dl || !ds)
            continue;
         for (uint32_t bi = 0; bi < dl->binding_count; bi++) {
            const struct tu_a5xx_desc_binding *bl = &dl->bindings[bi];
            for (uint32_t k = 0; k < bl->tex_count; k++) {
               uint32_t src = bl->tex_base + k;
               uint32_t dst = layout->set_tex_base[s] + src;
               if (src < A5XX_MAX_TEX_SLOTS && dst < ntex && ds->tex_valid[src])
                  tex[dst] = ds->tex[src];
            }
            for (uint32_t k = 0; k < bl->samp_count; k++) {
               uint32_t src = bl->samp_base + k;
               uint32_t dst = layout->set_samp_base[s] + src;
               if (src < A5XX_MAX_SAMP_SLOTS && dst < nsamp) {
                  if (bl->immutable_samplers)
                     samp[dst] = bl->immutable_samplers[k];
                  else if (ds->samp_valid[src])
                     samp[dst] = ds->samp[src];
               }
            }
         }
      }
      if (nsamp > 0) {
         void *bc_cpu = NULL;
         uint64_t bc_iova = 0;
         if (a5xx_cmd_upload_alloc(cmd, nsamp * A5XX_BORDER_COLOR_ENTRY_BYTES,
                                   128, &bc_cpu, &bc_iova)) {
            uint8_t *dst = static_cast<uint8_t *>(bc_cpu);
            for (uint32_t i = 0; i < nsamp; i++)
               tu_a5xx_hw_pack_border_color(dst + i * A5XX_BORDER_COLOR_ENTRY_BYTES, &samp[i]);
            tu_cs_reserve(cs, 8);
            cs->cur += tu_a5xx_hw_emit_border_color_base(cs->cur, bc_iova);
         }
      }
      tu_cs_reserve(cs, 16 + 4 * nsamp + 12 * ntex);
      cs->cur += tu_a5xx_hw_emit_cs_tex_state(cs->cur, nsamp, samp, 0, ntex, tex);
   }
   tu_cs_reserve(cs, 16);
   cs->cur += tu_a5xx_hw_emit_cs_tex_counts(cs->cur, ntex, layout->total_imgs > 0);
}

static void
a5xx_emit_dispatch_common(struct tu_cmd_buffer *cmd,
                          const uint32_t num_groups[3],
                          bool indirect,
                          uint64_t indirect_iova)
{
   struct tu_a5xx_cmd_state *cst = a5xx_get_cmd_state(cmd, false);
   if (!cst || !cst->cs_pipeline || !cst->cs_pipeline->is_compute)
      return;

   const struct tu_a5xx_pipeline *p = cst->cs_pipeline;
   struct tu_cs *cs = &cmd->cs;

   tu_cs_reserve(cs, A5XX_MAX_CS_PROGRAM_DWORDS);
   cs->cur += tu_a5xx_hw_emit_cs_prog(cs->cur, &p->hw_cs);

   a5xx_emit_cs_textures(cmd, p, cst);
   a5xx_emit_ssbo_and_images(cmd, p, cst, true);
   a5xx_emit_cs_consts(cmd, p, cst, num_groups);

   tu_cs_reserve(cs, A5XX_MAX_CS_DISPATCH_DWORDS + A5XX_MAX_FLUSH_DWORDS);
   cs->cur += tu_a5xx_hw_emit_cs_dispatch(cs->cur, p->local_size, num_groups,
                                          indirect, indirect_iova,
                                          a5xx_cs_ts_iova(cmd->device));
   cst->draw_cache.valid = false;
   cst->bin_cache.valid = false;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdDispatch(VkCommandBuffer _cmd,
                    uint32_t groupCountX,
                    uint32_t groupCountY,
                    uint32_t groupCountZ)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   const uint32_t groups[3] = { groupCountX, groupCountY, groupCountZ };
   a5xx_emit_dispatch_common(cmd, groups, false, 0);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdDispatchIndirect(VkCommandBuffer _cmd,
                            VkBuffer _buffer,
                            VkDeviceSize offset)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, _cmd);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   const uint32_t groups[3] = { 1, 1, 1 };
   a5xx_emit_dispatch_common(cmd, groups, true, buf->vk.device_address + offset);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_CmdDispatchBase(VkCommandBuffer _cmd,
                        uint32_t baseGroupX,
                        uint32_t baseGroupY,
                        uint32_t baseGroupZ,
                        uint32_t groupCountX,
                        uint32_t groupCountY,
                        uint32_t groupCountZ)
{
   if (baseGroupX || baseGroupY || baseGroupZ) {
      static bool warned = false;
      if (!warned) {
         mesa_loge("tu-a5xx: non-zero CmdDispatchBase (%u,%u,%u) unsupported",
                   baseGroupX, baseGroupY, baseGroupZ);
         warned = true;
      }
   }
   tu_a5xx_CmdDispatch(_cmd, groupCountX, groupCountY, groupCountZ);
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_GetDescriptorSetLayoutSupport(VkDevice _dev,
                                      const VkDescriptorSetLayoutCreateInfo *info,
                                      VkDescriptorSetLayoutSupport *pSupport)
{
   uint32_t ubos = 0, texs = 0, samps = 0, ssbos = 0, imgs = 0, dyn = 0;
   bool supported = true;

   for (uint32_t i = 0; i < info->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &info->pBindings[i];
      const uint32_t cnt = b->descriptorCount;
      switch (b->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         dyn += cnt;
         ubos += cnt;
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         ubos += cnt;
         break;
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         texs += cnt;
         samps += cnt;
         break;
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         texs += cnt;
         break;
      case VK_DESCRIPTOR_TYPE_SAMPLER:
         samps += cnt;
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         dyn += cnt;
         ssbos += cnt;
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         ssbos += cnt;
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         imgs += cnt;
         break;
      default:
         supported = false;
         break;
      }
   }

   if (ubos > A5XX_MAX_UBO_SLOTS || texs > A5XX_MAX_TEX_SLOTS ||
       samps > A5XX_MAX_SAMP_SLOTS || ssbos > A5XX_MAX_SSBO_SLOTS ||
       imgs > A5XX_MAX_IMG_SLOTS || dyn > A5XX_MAX_DYN_OFFSETS) {
      supported = false;
   }
   pSupport->supported = supported;
}

static VKAPI_ATTR void VKAPI_CALL
tu_a5xx_UpdateDescriptorSetWithTemplate(VkDevice _dev,
                                        VkDescriptorSet descriptorSet,
                                        VkDescriptorUpdateTemplate _template,
                                        const void *pData)
{
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, _template);
   if (!templ || !pData)
      return;

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *e = &templ->entries[i];
      for (uint32_t j = 0; j < e->array_count; j++) {
         const uint8_t *src = static_cast<const uint8_t *>(pData) + e->offset + j * e->stride;
         VkWriteDescriptorSet w = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = descriptorSet,
            .dstBinding = e->binding,
            .dstArrayElement = e->array_element + j,
            .descriptorCount = 1,
            .descriptorType = e->type,
         };
         switch (e->type) {
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            w.pImageInfo = reinterpret_cast<const VkDescriptorImageInfo *>(src);
            break;
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
            w.pBufferInfo = reinterpret_cast<const VkDescriptorBufferInfo *>(src);
            break;
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            w.pTexelBufferView = reinterpret_cast<const VkBufferView *>(src);
            break;
         default:
            continue;
         }
         tu_a5xx_UpdateDescriptorSets(_dev, 1, &w, 0, NULL);
      }
   }
}


/* ---- Internal NIR-built scaled/flipped color blit pipeline ---- */

static bool
a5xx_finish_nir_stage(struct tu_device *dev,
                      nir_shader *nir,
                      struct tu_a5xx_shader_stage *out)
{
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_system_values);

   struct ir3_optimize_options opt_opts = {};
   ir3_optimize_loop(dev->compiler, &opt_opts, nir);
   ir3_nir_lower_io_vars_to_temporaries(nir);
   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);
   ir3_nir_lower_io(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct ir3_shader_nir_options ir3_nir_opts = {};
   ir3_finalize_nir(dev->compiler, &ir3_nir_opts, nir);

   struct ir3_shader_options sh_opts = {
      .api_wavesize = IR3_SINGLE_ONLY,
      .real_wavesize = IR3_SINGLE_ONLY,
      .push_consts_type = IR3_PUSH_CONSTS_NONE,
      .nir_options = ir3_nir_opts,
   };

   ralloc_steal(NULL, nir);
   struct ir3_shader *ir3_sh = ir3_shader_from_nir(dev->compiler, nir, &sh_opts);
   if (!ir3_sh) {
      ralloc_free(nir);
      return false;
   }

   struct ir3_shader_key ir3_key = {};
   struct ir3_shader_variant *v = ir3_shader_create_variant(ir3_sh, &ir3_key, false);
   if (!v || !v->bin) {
      ir3_shader_destroy(ir3_sh);
      return false;
   }

   const uint32_t bin_bytes = v->info.size;
   mtx_lock(&dev->pipeline_mutex);
   VkResult res = tu_suballoc_bo_alloc(&out->bin_bo, &dev->pipeline_suballoc,
                                       align(bin_bytes, 128), 128);
   mtx_unlock(&dev->pipeline_mutex);
   if (res != VK_SUCCESS) {
      ir3_shader_destroy(ir3_sh);
      return false;
   }
   void *dst = tu_suballoc_bo_map(&out->bin_bo);
   if (!dst) {
      mtx_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &out->bin_bo);
      mtx_unlock(&dev->pipeline_mutex);
      ir3_shader_destroy(ir3_sh);
      return false;
   }
   memcpy(dst, v->bin, bin_bytes);

   out->const_data_offset = v->info.constant_data_offset;
   out->const_data_size = v->constant_data_size;
   if (out->const_data_size > 0) {
      out->const_data_copy = static_cast<uint32_t *>(malloc(out->const_data_size));
      memcpy(out->const_data_copy,
             reinterpret_cast<const uint8_t *>(v->bin) + out->const_data_offset,
             out->const_data_size);
   }
   out->const_state = *ir3_const_state(v);
   out->imm_count = v->imm_state.count;
   if (out->imm_count > 0) {
      out->imm_values = static_cast<uint32_t *>(malloc(out->imm_count * sizeof(uint32_t)));
      memcpy(out->imm_values, v->imm_state.values, out->imm_count * sizeof(uint32_t));
   }
   out->constlen_vec4 = v->constlen;
   out->instrlen = v->instrlen;
   out->variant = v;
   return true;
}

static struct tu_a5xx_pipeline *
a5xx_get_blit_pipeline(struct tu_device *dev, int kind, uint64_t *vb_iova_out)
{
   struct tu_a5xx_dev_ctx *ctx = a5xx_get_dev_ctx(dev);
   if (!ctx->blit_vb_iova) {
      void *cpu = NULL;
      uint64_t iova = 0;
      static const float verts[12] = {
         -1.0f, -1.0f, 0.0f, 0.0f,
          3.0f, -1.0f, 2.0f, 0.0f,
         -1.0f,  3.0f, 0.0f, 2.0f,
      };
      if (a5xx_upload_alloc(dev, sizeof(verts), 64, &cpu, &iova)) {
         memcpy(cpu, verts, sizeof(verts));
         mtx_lock(&ctx->lock);
         if (!ctx->blit_vb_iova)
            ctx->blit_vb_iova = iova;
         mtx_unlock(&ctx->lock);
      }
   }
   *vb_iova_out = ctx->blit_vb_iova;
   if (!ctx->blit_vb_iova)
      return NULL;

   mtx_lock(&ctx->lock);
   if (ctx->blit_pipe[kind]) {
      struct tu_a5xx_pipeline *existing = ctx->blit_pipe[kind];
      mtx_unlock(&ctx->lock);
      return existing;
   }
   mtx_unlock(&ctx->lock);

   const nir_shader_compiler_options *nir_opts =
      ir3_get_compiler_options(dev->compiler);

   /* Vertex shader: pass through vec2 pos & vec2 uv */
   nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, nir_opts, "a5xx_blit_vs");
   nir_variable *v_in_pos = nir_variable_create(vb.shader, nir_var_shader_in, glsl_vec2_type(), "in_pos");
   v_in_pos->data.location = VERT_ATTRIB_GENERIC0;
   nir_variable *v_in_uv = nir_variable_create(vb.shader, nir_var_shader_in, glsl_vec2_type(), "in_uv");
   v_in_uv->data.location = VERT_ATTRIB_GENERIC1;
   nir_variable *v_out_pos = nir_variable_create(vb.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   v_out_pos->data.location = VARYING_SLOT_POS;
   nir_variable *v_out_uv = nir_variable_create(vb.shader, nir_var_shader_out, glsl_vec2_type(), "out_uv");
   v_out_uv->data.location = VARYING_SLOT_VAR0;
   nir_def *p = nir_load_var(&vb, v_in_pos);
   nir_def *uv = nir_load_var(&vb, v_in_uv);
   nir_store_var(&vb, v_out_pos, nir_vec4(&vb, nir_channel(&vb, p, 0), nir_channel(&vb, p, 1),
                                          nir_imm_float(&vb, 0.0f), nir_imm_float(&vb, 1.0f)), 0xf);
   nir_store_var(&vb, v_out_uv, uv, 0x3);

   /* Fragment shader: uv = ubo0.xy + in_uv * ubo0.zw; out = tex2D(t0, s0, uv) */
   const nir_alu_type dtype = (kind == 1) ? nir_type_uint32 :
                              (kind == 2) ? nir_type_int32 : nir_type_float32;
   const struct glsl_type *out_type = (kind == 1) ? glsl_uvec4_type() :
                                      (kind == 2) ? glsl_ivec4_type() : glsl_vec4_type();
   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_opts, "a5xx_blit_fs");
   fb.shader->info.num_ubos = 1;
   nir_variable *f_in_uv = nir_variable_create(fb.shader, nir_var_shader_in, glsl_vec2_type(), "in_uv");
   f_in_uv->data.location = VARYING_SLOT_VAR0;
   f_in_uv->data.interpolation = INTERP_MODE_SMOOTH;
   nir_variable *f_out = nir_variable_create(fb.shader, nir_var_shader_out, out_type, "out_color");
   f_out->data.location = FRAG_RESULT_DATA0;
   nir_def *f_uv = nir_load_var(&fb, f_in_uv);
   nir_def *uv_rect = nir_load_ubo(&fb, 4, 32, nir_imm_int(&fb, 0), nir_imm_int(&fb, 0),
                                   .access = ACCESS_CAN_SPECULATE,
                                   .align_mul = 16, .align_offset = 0,
                                   .range_base = 0, .range = 16);
   nir_def *coord = nir_fadd(&fb, nir_fmul(&fb, f_uv, nir_channels(&fb, uv_rect, 0xc)),
                             nir_channels(&fb, uv_rect, 0x3));
   nir_tex_instr *tex = nir_tex_instr_create(fb.shader, 1);
   tex->op = nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = dtype;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&fb, &tex->instr);
   nir_store_var(&fb, f_out, &tex->def, 0xf);

   struct tu_a5xx_pipeline *bp =
      static_cast<struct tu_a5xx_pipeline *>(calloc(1, sizeof(*bp)));
   if (!bp) {
      ralloc_free(vb.shader);
      ralloc_free(fb.shader);
      return NULL;
   }
   bp->topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   bp->rast.line_width = 1.0f;
   bp->rast.clip_halfz = true;
   bp->blend.rt_count = 1;
   bp->blend.sample_mask = 0xf;
   bp->blend.rt[0].write_mask = 0xf;

   if (!a5xx_finish_nir_stage(dev, vb.shader, &bp->vs) ||
       !a5xx_finish_nir_stage(dev, fb.shader, &bp->fs)) {
      a5xx_stage_finish(dev, &bp->vs);
      a5xx_stage_finish(dev, &bp->fs);
      free(bp);
      return NULL;
   }
   fill_hw_prog(bp);
   bp->hw_prog.nr_cbufs = 1;

   mtx_lock(&ctx->lock);
   if (ctx->blit_pipe[kind]) {
      a5xx_stage_finish(dev, &bp->vs);
      a5xx_stage_finish(dev, &bp->fs);
      free(bp);
      bp = ctx->blit_pipe[kind];
   } else {
      ctx->blit_pipe[kind] = bp;
   }
   mtx_unlock(&ctx->lock);
   return bp;
}

bool
tu_a5xx_emit_scaled_blit(struct tu_cmd_buffer *cmd,
                         const struct tu_image *src,
                         uint32_t slevel, uint32_t slayer, uint64_t saddr_off,
                         const struct tu_image *dst,
                         uint32_t dlevel, uint32_t dlayer, uint64_t daddr_off,
                         int32_t sx0, int32_t sy0, int32_t sx1, int32_t sy1,
                         int32_t dx0, int32_t dy0, int32_t dx1, int32_t dy1,
                         VkFilter filter)
{
   const enum pipe_format spfmt = vk_format_to_pipe_format(src->vk.format);
   const enum pipe_format dpfmt = vk_format_to_pipe_format(dst->vk.format);
   if (!tu_a5xx_hw_can_tex_format(spfmt) || !tu_a5xx_hw_can_copy_format(dpfmt))
      return false;

   const bool src_uint = util_format_is_pure_uint(spfmt);
   const bool src_sint = util_format_is_pure_sint(spfmt);
   const bool dst_uint = util_format_is_pure_uint(dpfmt);
   const bool dst_sint = util_format_is_pure_sint(dpfmt);
   if ((src_uint != dst_uint) || (src_sint != dst_sint))
      return false;
   const int kind = src_uint ? 1 : (src_sint ? 2 : 0);

   if (dx0 == dx1 || dy0 == dy1 || sx0 == sx1 || sy0 == sy1)
      return true;
   if (dx1 < dx0) { int32_t t = dx0; dx0 = dx1; dx1 = t; t = sx0; sx0 = sx1; sx1 = t; }
   if (dy1 < dy0) { int32_t t = dy0; dy0 = dy1; dy1 = t; t = sy0; sy0 = sy1; sy1 = t; }

   uint64_t vb_iova = 0;
   struct tu_a5xx_pipeline *p = a5xx_get_blit_pipeline(cmd->device, kind, &vb_iova);
   if (!p || !vb_iova)
      return false;

   const struct fdl_layout *sl = &src->layout[0];
   const struct fdl_layout *dl = &dst->layout[0];
   const uint32_t sw = u_minify(src->vk.extent.width, slevel);
   const uint32_t sh = u_minify(src->vk.extent.height, slevel);
   const uint32_t dw_img = u_minify(dst->vk.extent.width, dlevel);
   const uint32_t dh_img = u_minify(dst->vk.extent.height, dlevel);

   const uint64_t ts = cmd->device->global_bo->iova + offsetof(struct tu6_global, zero_64b);
   struct tu_cs *cs = &cmd->cs;

   /* Flush previous writes before sampling src. */
   tu_cs_reserve(cs, A5XX_MAX_FLUSH_DWORDS);
   cs->cur += tu_a5xx_hw_emit_flush_all(cs->cur, ts);

   /* Window + MRT0 + empty ZS */
   tu_cs_reserve(cs, A5XX_MAX_WINDOW_DWORDS);
   cs->cur += tu_a5xx_hw_emit_window(cs->cur, 0, 0,
                                     dw_img ? dw_img - 1 : 0,
                                     dh_img ? dh_img - 1 : 0, true);

   struct tu_a5xx_hw_mrt mrts[8] = {};
   mrts[0].valid = true;
   mrts[0].format = dpfmt;
   mrts[0].tile_mode = fdl_tile_mode(dl, dlevel);
   mrts[0].stride = fdl_pitch(dl, dlevel);
   mrts[0].layer_stride = dl->slices[dlevel].size0;
   mrts[0].iova = dst->iova + fdl_surface_offset(dl, dlevel, dlayer) + daddr_off;
   enum pipe_format rt_fmts[8] = { dpfmt };
   tu_cs_reserve(cs, A5XX_MAX_MRT_DWORDS);
   cs->cur += tu_a5xx_hw_emit_mrt(cs->cur, 1, mrts, false);

   struct tu_a5xx_hw_zs zs = {};
   tu_cs_reserve(cs, A5XX_MAX_ZS_DWORDS);
   cs->cur += tu_a5xx_hw_emit_zs(cs->cur, &zs);

   /* Program + fixed raster/blend/zsa */
   tu_cs_reserve(cs, A5XX_MAX_PROGRAM_DWORDS);
   cs->cur += tu_a5xx_hw_emit_program(cs->cur, &p->hw_prog);
   tu_cs_reserve(cs, A5XX_MAX_RAST_DWORDS);
   cs->cur += tu_a5xx_hw_emit_rast(cs->cur, &p->rast, p->hw_prog.max_loc, false);
   tu_cs_reserve(cs, A5XX_MAX_BLEND_DWORDS);
   cs->cur += tu_a5xx_hw_emit_blend(cs->cur, &p->blend, rt_fmts);
   tu_cs_reserve(cs, A5XX_MAX_ZSA_DWORDS);
   cs->cur += tu_a5xx_hw_emit_zsa(cs->cur, &p->zsa, kind != 0);

   /* Viewport & scissor cover strictly the destination rect */
   const uint32_t dw = (uint32_t)(dx1 - dx0);
   const uint32_t dh = (uint32_t)(dy1 - dy0);
   tu_cs_reserve(cs, A5XX_MAX_VPORT_DWORDS);
   cs->cur += tu_a5xx_hw_emit_viewport(cs->cur, (float)dx0, (float)dy0,
                                       (float)dw, (float)dh, 0.0f, 1.0f, false);
   tu_cs_reserve(cs, A5XX_MAX_SCISSOR_DWORDS);
   cs->cur += tu_a5xx_hw_emit_scissor(cs->cur, dx0, dy0, dw, dh);

   /* Vertex attributes: in0=pos(vec2@0), in1=uv(vec2@8), stride=16 */
   struct tu_a5xx_hw_vtx_attr hw_attrs[2] = {};
   uint32_t hw_attr_count = 0;
   const struct ir3_shader_variant *vs = p->vs.variant;
   for (unsigned i = 0; i < vs->inputs_count && hw_attr_count < 2; i++) {
      if (vs->inputs[i].sysval || !vs->inputs[i].compmask)
         continue;
      if (vs->inputs[i].slot == VERT_ATTRIB_GENERIC0) {
         hw_attrs[hw_attr_count].iova = vb_iova;
      } else if (vs->inputs[i].slot == VERT_ATTRIB_GENERIC1) {
         hw_attrs[hw_attr_count].iova = vb_iova + 8;
      } else {
         continue;
      }
      hw_attrs[hw_attr_count].size = 48;
      hw_attrs[hw_attr_count].stride = 16;
      hw_attrs[hw_attr_count].format = PIPE_FORMAT_R32G32_FLOAT;
      hw_attrs[hw_attr_count].compmask = vs->inputs[i].compmask;
      hw_attrs[hw_attr_count].regid = vs->inputs[i].regid;
      hw_attr_count++;
   }
   tu_cs_reserve(cs, 16 + hw_attr_count * 10);
   cs->cur += tu_a5xx_hw_emit_vtx_bufs(cs->cur, hw_attr_count, hw_attrs);

   /* FS UV rect constant (u0, v0, du, dv) */
   const float uv_rect[4] = {
      (float)sx0 / (float)sw,
      (float)sy0 / (float)sh,
      (float)(sx1 - sx0) / (float)sw,
      (float)(sy1 - sy0) / (float)sh,
   };
   const struct ir3_const_state *fs_cs = &p->fs.const_state;
   if (fs_cs->ubo_state.num_enabled > 0) {
      uint32_t regid = fs_cs->ubo_state.range[0].offset / 4;
      uint32_t uv_u32[4];
      memcpy(uv_u32, uv_rect, sizeof(uv_u32));
      tu_cs_reserve(cs, 16);
      cs->cur += tu_a5xx_hw_emit_const_direct(cs->cur, true, regid, 4, uv_u32);
   } else if (ir3_const_can_upload(&fs_cs->allocs, IR3_CONST_ALLOC_UBO_PTRS, p->fs.constlen_vec4)) {
      void *ucpu = NULL; uint64_t uiova = 0;
      if (a5xx_cmd_upload_alloc(cmd, 16, 64, &ucpu, &uiova)) {
         memcpy(ucpu, uv_rect, sizeof(uv_rect));
         uint32_t off_vec4 = fs_cs->allocs.consts[IR3_CONST_ALLOC_UBO_PTRS].offset_vec4;
         tu_cs_reserve(cs, 16);
         cs->cur += tu_a5xx_hw_emit_const_ptrs(cs->cur, true, off_vec4 * 4, 1, &uiova);
      }
   }

   /* Texture & sampler slot 0 (sample strictly slevel!) */
   const unsigned char id_swiz[4] = {
      PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W
   };
   struct tu_a5xx_hw_tex_view tex = {};
   tu_a5xx_hw_pack_tex_view(&tex, spfmt, fdl_tile_mode(sl, slevel), 1 /* 2D */,
                            sw, sh, 1,
                            fdl_pitch(sl, slevel), sl->pitchalign,
                            sl->slices[slevel].size0, sl->slices[slevel].size0,
                            1 /* mip_levels */,
                            src->iova + fdl_surface_offset(sl, slevel, slayer) + saddr_off,
                            id_swiz);

   struct tu_a5xx_hw_sampler_desc sd = {};
   sd.mag_filter = (kind == 0 && filter == VK_FILTER_LINEAR) ? 1 : 0;
   sd.min_filter = sd.mag_filter;
   sd.addr_u = 2; /* CLAMP_TO_EDGE */
   sd.addr_v = 2;
   sd.addr_w = 2;
   struct tu_a5xx_hw_sampler samp = {};
   tu_a5xx_hw_pack_sampler(&samp, &sd);

   tu_cs_reserve(cs, 40);
   cs->cur += tu_a5xx_hw_emit_tex_state(cs->cur, true, 1, &samp, 0, 1, &tex);
   tu_cs_reserve(cs, 8);
   cs->cur += tu_a5xx_hw_emit_tex_counts(cs->cur, 0, 1);

   /* Draw fullscreen triangle & flush so next mip level sees updated pixels */
   tu_cs_reserve(cs, A5XX_MAX_DRAW_DWORDS + A5XX_MAX_FLUSH_DWORDS);
   cs->cur += tu_a5xx_hw_emit_draw(cs->cur, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                                   false, 0, 0, 0, 3, 1, 0, 0, 0xffffffff);
   cs->cur += tu_a5xx_hw_emit_flush_all(cs->cur, ts);
   tu_a5xx_cmd_invalidate_draw_cache(cmd);
   return true;
}

void
tu_a5xx_install_pipeline_entrypoints(struct vk_device_dispatch_table *dt)
{
   dt->CreateShaderModule = vk_common_CreateShaderModule;
   dt->DestroyShaderModule = vk_common_DestroyShaderModule;
   dt->CreateSampler = tu_a5xx_CreateSampler;
   dt->DestroySampler = tu_a5xx_DestroySampler;
   dt->CreateDescriptorSetLayout = tu_a5xx_CreateDescriptorSetLayout;
   dt->DestroyDescriptorSetLayout = tu_a5xx_DestroyDescriptorSetLayout;
   dt->CreatePipelineLayout = tu_a5xx_CreatePipelineLayout;
   dt->DestroyPipelineLayout = tu_a5xx_DestroyPipelineLayout;
   dt->CreateDescriptorPool = tu_a5xx_CreateDescriptorPool;
   dt->ResetDescriptorPool = tu_a5xx_ResetDescriptorPool;
   dt->DestroyDescriptorPool = tu_a5xx_DestroyDescriptorPool;
   dt->AllocateDescriptorSets = tu_a5xx_AllocateDescriptorSets;
   dt->FreeDescriptorSets = tu_a5xx_FreeDescriptorSets;
   dt->UpdateDescriptorSets = tu_a5xx_UpdateDescriptorSets;
   dt->GetDescriptorSetLayoutSupport = tu_a5xx_GetDescriptorSetLayoutSupport;
   dt->GetDescriptorSetLayoutSupportKHR = tu_a5xx_GetDescriptorSetLayoutSupport;
   dt->CreateDescriptorUpdateTemplate = vk_common_CreateDescriptorUpdateTemplate;
   dt->CreateDescriptorUpdateTemplateKHR = vk_common_CreateDescriptorUpdateTemplate;
   dt->DestroyDescriptorUpdateTemplate = vk_common_DestroyDescriptorUpdateTemplate;
   dt->DestroyDescriptorUpdateTemplateKHR = vk_common_DestroyDescriptorUpdateTemplate;
   dt->UpdateDescriptorSetWithTemplate = tu_a5xx_UpdateDescriptorSetWithTemplate;
   dt->UpdateDescriptorSetWithTemplateKHR = tu_a5xx_UpdateDescriptorSetWithTemplate;
   dt->CreateGraphicsPipelines = tu_a5xx_CreateGraphicsPipelines;
   dt->DestroyPipeline = tu_a5xx_DestroyPipeline;
   dt->ResetCommandBuffer = tu_a5xx_ResetCommandBuffer;
   dt->FreeCommandBuffers = tu_a5xx_FreeCommandBuffers;
   dt->DestroyCommandPool = tu_a5xx_DestroyCommandPool;
   dt->CmdBindPipeline = tu_a5xx_CmdBindPipeline;
   dt->CmdBindDescriptorSets = tu_a5xx_CmdBindDescriptorSets;
   dt->CmdBindVertexBuffers = tu_a5xx_CmdBindVertexBuffers;
   dt->CmdBindVertexBuffers2 = tu_a5xx_CmdBindVertexBuffers2;
   dt->CmdBindVertexBuffers2EXT = tu_a5xx_CmdBindVertexBuffers2;
   dt->CmdBindIndexBuffer = tu_a5xx_CmdBindIndexBuffer;
   dt->CmdPushConstants = tu_a5xx_CmdPushConstants;
   dt->CmdSetViewport = tu_a5xx_CmdSetViewport;
   dt->CmdSetViewportWithCount = tu_a5xx_CmdSetViewportWithCount;
   dt->CmdSetViewportWithCountEXT = tu_a5xx_CmdSetViewportWithCount;
   dt->CmdSetScissor = tu_a5xx_CmdSetScissor;
   dt->CmdSetScissorWithCount = tu_a5xx_CmdSetScissorWithCount;
   dt->CmdSetScissorWithCountEXT = tu_a5xx_CmdSetScissorWithCount;
   dt->CmdSetLineWidth = tu_a5xx_CmdSetLineWidth;
   dt->CmdSetDepthBias = tu_a5xx_CmdSetDepthBias;
   dt->CmdSetBlendConstants = tu_a5xx_CmdSetBlendConstants;
   dt->CmdSetDepthBounds = tu_a5xx_CmdSetDepthBounds;
   dt->CmdSetDepthBoundsTestEnable = tu_a5xx_CmdSetDepthBoundsTestEnable;
   dt->CmdSetDepthBoundsTestEnableEXT = tu_a5xx_CmdSetDepthBoundsTestEnable;
   dt->CmdSetDepthTestEnable = tu_a5xx_CmdSetDepthTestEnable;
   dt->CmdSetDepthTestEnableEXT = tu_a5xx_CmdSetDepthTestEnable;
   dt->CmdSetDepthWriteEnable = tu_a5xx_CmdSetDepthWriteEnable;
   dt->CmdSetDepthWriteEnableEXT = tu_a5xx_CmdSetDepthWriteEnable;
   dt->CmdSetDepthCompareOp = tu_a5xx_CmdSetDepthCompareOp;
   dt->CmdSetDepthCompareOpEXT = tu_a5xx_CmdSetDepthCompareOp;
   dt->CmdSetCullMode = tu_a5xx_CmdSetCullMode;
   dt->CmdSetCullModeEXT = tu_a5xx_CmdSetCullMode;
   dt->CmdSetFrontFace = tu_a5xx_CmdSetFrontFace;
   dt->CmdSetFrontFaceEXT = tu_a5xx_CmdSetFrontFace;
   dt->CmdSetPrimitiveTopology = tu_a5xx_CmdSetPrimitiveTopology;
   dt->CmdSetPrimitiveTopologyEXT = tu_a5xx_CmdSetPrimitiveTopology;
   dt->CmdSetStencilTestEnable = tu_a5xx_CmdSetStencilTestEnable;
   dt->CmdSetStencilTestEnableEXT = tu_a5xx_CmdSetStencilTestEnable;
   dt->CmdSetStencilOp = tu_a5xx_CmdSetStencilOp;
   dt->CmdSetStencilOpEXT = tu_a5xx_CmdSetStencilOp;
   dt->CmdSetStencilCompareMask = tu_a5xx_CmdSetStencilCompareMask;
   dt->CmdSetStencilWriteMask = tu_a5xx_CmdSetStencilWriteMask;
   dt->CmdSetStencilReference = tu_a5xx_CmdSetStencilReference;
   dt->CmdDraw = tu_a5xx_CmdDraw;
   dt->CmdDrawIndexed = tu_a5xx_CmdDrawIndexed;
   dt->CmdDrawIndirect = tu_a5xx_CmdDrawIndirect;
   dt->CmdDrawIndexedIndirect = tu_a5xx_CmdDrawIndexedIndirect;
   dt->CreateComputePipelines = tu_a5xx_CreateComputePipelines;
   dt->CmdDispatch = tu_a5xx_CmdDispatch;
   dt->CmdDispatchBase = tu_a5xx_CmdDispatchBase;
   dt->CmdDispatchBaseKHR = tu_a5xx_CmdDispatchBase;
   dt->CmdDispatchIndirect = tu_a5xx_CmdDispatchIndirect;
}
