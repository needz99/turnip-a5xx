/*
 * Copyright © 2026 turnip-a5xx contributors (AI-assisted bring-up)
 * SPDX-License-Identifier: MIT
 *
 * Pure A5xx PM4 emitter isolated from fd6_hw.h / a6xx.xml.h.
 */

#ifndef TU_A5XX_HW_H
#define TU_A5XX_HW_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define A5XX_MAX_RESTORE_DWORDS       256
#define A5XX_MAX_CLEAR_COLOR_DWORDS   128
#define A5XX_MAX_CLEAR_DS_DWORDS      128
#define A5XX_MAX_BLIT2D_SETUP_DWORDS   64
#define A5XX_MAX_BLIT2D_COPY_DWORDS    64
#define A5XX_MAX_FLUSH_DWORDS          32
#define A5XX_MEM2MEM_DWORDS_PER_WORD    6
#define A5XX_MAX_MRT_DWORDS           128
#define A5XX_MAX_ZS_DWORDS             64
#define A5XX_MAX_WINDOW_DWORDS         64
#define A5XX_MAX_PROGRAM_DWORDS       384
#define A5XX_MAX_RAST_DWORDS           64
#define A5XX_MAX_BLEND_DWORDS          64
#define A5XX_MAX_ZSA_DWORDS            64
#define A5XX_MAX_VPORT_DWORDS          32
#define A5XX_MAX_SCISSOR_DWORDS        32
#define A5XX_MAX_DRAW_DWORDS           32
#define A5XX_MAX_VTX_ATTRS             16
#define A5XX_BORDER_COLOR_ENTRY_BYTES 128

/* Must match enum a3xx_msaa_samples / adreno_compare_func / etc. via helpers. */
struct tu_a5xx_hw_mrt {
   bool valid;
   enum pipe_format format;
   uint32_t tile_mode;
   uint32_t stride;
   uint32_t layer_stride;
   uint64_t iova;
};

struct tu_a5xx_hw_zs {
   bool valid;
   enum pipe_format format;
   uint32_t stride;
   uint32_t layer_stride;
   uint64_t iova;
   uint64_t lrz_iova;
   uint32_t lrz_pitch;
   uint32_t lrz_height;
};

struct tu_a5xx_hw_var {
   uint8_t slot;
   uint8_t regid;
   uint8_t compmask;
   uint8_t loc;
};

struct tu_a5xx_hw_stage_vs {
   uint64_t iova;
   uint64_t pvtmem_iova;
   uint32_t pvtmem_per_fiber;
   uint32_t pvtmem_per_sp;
   uint32_t instrlen;
   uint32_t constlen; /* vec4 units (already /4 of ir3 constlen) */
   uint32_t max_reg;
   uint32_t max_half_reg;
   uint32_t branchstack;
   bool need_pixlod;
   bool has_ssbo;
   bool writes_psize;
   uint8_t clip_mask;
   uint8_t cull_mask;
   uint32_t vertex_regid;
   uint32_t instance_regid;
};

struct tu_a5xx_hw_stage_fs {
   uint64_t iova;
   uint64_t pvtmem_iova;
   uint32_t pvtmem_per_fiber;
   uint32_t pvtmem_per_sp;
   uint32_t instrlen;
   uint32_t constlen; /* vec4 units (already /4 of ir3 constlen) */
   uint32_t max_reg;
   uint32_t max_half_reg;
   uint32_t branchstack;
   bool double_threadsize;
   bool need_pixlod;
   bool has_ssbo;
   bool total_in_gt0;
   bool writes_pos;
   bool writes_smask;
   bool no_earlyz;
   bool has_kill;
   bool frag_face;
   bool sample_shading;
   bool dual_src_blend;
   uint32_t fragcoord_compmask;
   uint32_t color_regid[8];
   uint32_t posz_regid;
   uint32_t smask_regid;
   uint32_t face_regid;
   uint32_t coord_regid;
   uint32_t samp_id_regid;
   uint32_t samp_mask_regid;
   uint32_t ij_regid[7]; /* IJ_PERSP_PIXEL .. IJ_PERSP_CENTER_RHW */
   uint32_t vinterp[8];
   uint32_t vpsrepl[8];
};

struct tu_a5xx_hw_prog {
   struct tu_a5xx_hw_stage_vs vs;
   struct tu_a5xx_hw_stage_fs fs;
   uint32_t varmask[4];
   uint32_t max_loc;
   uint32_t pos_loc;
   uint32_t psize_loc;
   uint32_t clip0_loc;
   uint32_t clip1_loc;
   uint32_t var_cnt;
   struct tu_a5xx_hw_var var[32];
   uint32_t nr_cbufs;
   bool rasterizer_discard;
   bool provoking_last;
};

struct tu_a5xx_hw_vtx_attr {
   uint64_t iova;
   uint32_t size;
   uint32_t stride;
   enum pipe_format format;
   uint32_t divisor;
   uint32_t compmask;
   uint32_t regid;
};

struct tu_a5xx_hw_rast {
   uint32_t fill_front; /* 0=fill, 1=line, 2=point (VkPolygonMode) */
   uint32_t fill_back;
   bool cull_front;
   bool cull_back;
   bool front_ccw;
   bool depth_clamp;
   bool depth_bias_enable;
   float depth_bias_constant;
   float depth_bias_clamp;
   float depth_bias_slope;
   float line_width;
   bool clip_halfz;
   bool provoking_last;
   bool rasterizer_discard;
};

struct tu_a5xx_hw_rt_blend {
   bool blend_enable;
   uint32_t rgb_src;   /* VkBlendFactor */
   uint32_t rgb_dst;
   uint32_t rgb_op;    /* VkBlendOp */
   uint32_t alpha_src;
   uint32_t alpha_dst;
   uint32_t alpha_op;
   uint32_t write_mask; /* VkColorComponentFlags */
};

struct tu_a5xx_hw_blend {
   bool logic_op_enable;
   uint32_t logic_op; /* VkLogicOp */
   bool alpha_to_coverage;
   bool alpha_to_one;
   uint32_t sample_mask;
   uint32_t rt_count;
   struct tu_a5xx_hw_rt_blend rt[8];
};

struct tu_a5xx_hw_stencil_op {
   uint32_t func;     /* VkCompareOp */
   uint32_t fail_op;  /* VkStencilOp */
   uint32_t pass_op;
   uint32_t zfail_op;
   uint32_t compare_mask;
   uint32_t write_mask;
   uint32_t ref;
};

struct tu_a5xx_hw_zsa {
   bool depth_test;
   bool depth_write;
   uint32_t depth_func; /* VkCompareOp */
   bool depth_clamp;
   bool stencil_test;
   struct tu_a5xx_hw_stencil_op front;
   struct tu_a5xx_hw_stencil_op back;
   bool frag_writes_z;
   bool fragcoord_used;
};

struct tu_a5xx_hw_sampler_desc {
   uint32_t mag_filter; /* VkFilter */
   uint32_t min_filter;
   uint32_t mip_mode;   /* VkSamplerMipmapMode */
   uint32_t addr_u;     /* VkSamplerAddressMode */
   uint32_t addr_v;
   uint32_t addr_w;
   float mip_lod_bias;
   float min_lod;
   float max_lod;
   bool aniso_enable;
   float max_aniso;
   bool compare_enable;
   uint32_t compare_op; /* VkCompareOp */
   bool unnorm_coords;
   uint32_t border_color; /* VkBorderColor */
   float custom_border_f[4];
   uint32_t custom_border_u[4];
};

struct tu_a5xx_hw_sampler {
   uint32_t texsamp[4];
   bool needs_border;
   float border_f[4];
   uint32_t border_u[4];
   bool border_is_int;
};

struct tu_a5xx_hw_tex_view {
   uint32_t texconst[12];
   uint64_t iova;
};

uint32_t tu_a5xx_hw_emit_restore(uint32_t *out,
                                 uint32_t gpu_id,
                                 uint32_t num_sp_cores,
                                 uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_flush_all(uint32_t *out, uint64_t ts_iova);

uint32_t tu_a5xx_hw_clear_color_rect(uint32_t *out,
                                     enum pipe_format pfmt,
                                     uint32_t tile_mode,
                                     uint64_t addr,
                                     uint32_t stride,
                                     uint32_t layer_stride,
                                     uint32_t x1, uint32_t y1,
                                     uint32_t x2, uint32_t y2,
                                     const uint32_t color_u32[4],
                                     uint64_t ts_iova);

uint32_t tu_a5xx_hw_clear_ds_rect(uint32_t *out,
                                  enum pipe_format pfmt,
                                  uint64_t addr,
                                  uint32_t stride,
                                  uint32_t layer_stride,
                                  uint32_t x1, uint32_t y1,
                                  uint32_t x2, uint32_t y2,
                                  bool clear_depth,
                                  bool clear_stencil,
                                  double depth,
                                  uint8_t stencil,
                                  uint64_t ts_iova);

uint32_t tu_a5xx_hw_blit2d_setup(uint32_t *out);
bool tu_a5xx_hw_can_blit2d_cpp(uint32_t cpp);
bool tu_a5xx_hw_can_copy_format(enum pipe_format pfmt);
bool tu_a5xx_hw_can_tex_format(enum pipe_format pfmt);
bool tu_a5xx_hw_can_tile_format(enum pipe_format pfmt);

uint32_t tu_a5xx_hw_blit2d_copy_raw(uint32_t *out,
                                    uint32_t cpp,
                                    uint64_t saddr, uint32_t spitch, uint32_t sarr,
                                    uint32_t sx1, uint32_t sy1,
                                    uint32_t sx2, uint32_t sy2,
                                    uint64_t daddr, uint32_t dpitch, uint32_t darr,
                                    uint32_t dx1, uint32_t dy1,
                                    uint32_t dx2, uint32_t dy2);

uint32_t tu_a5xx_hw_blit2d_copy_fmt(uint32_t *out,
                                    enum pipe_format spfmt, uint32_t stile,
                                    uint64_t saddr, uint32_t spitch, uint32_t sarr,
                                    uint32_t sx1, uint32_t sy1,
                                    uint32_t sx2, uint32_t sy2,
                                    enum pipe_format dpfmt, uint32_t dtile,
                                    uint64_t daddr, uint32_t dpitch, uint32_t darr,
                                    uint32_t dx1, uint32_t dy1,
                                    uint32_t dx2, uint32_t dy2);

uint32_t tu_a5xx_hw_mem_to_mem(uint32_t *out,
                               uint64_t dst,
                               uint64_t src,
                               uint32_t dwords);

uint32_t tu_a5xx_hw_wfi(uint32_t *out);
uint32_t tu_a5xx_hw_fill_mem(uint32_t *out, uint64_t dst, uint32_t data, uint32_t dwords);
uint32_t tu_a5xx_hw_write_mem(uint32_t *out, uint64_t dst, const uint32_t *data, uint32_t dwords);
uint32_t tu_a5xx_hw_wait_mem_writes(uint32_t *out);

/* Graphics pipeline & draw emitters (Milestone 3). */
uint32_t tu_a5xx_hw_emit_window(uint32_t *out,
                                uint32_t x1, uint32_t y1,
                                uint32_t x2, uint32_t y2,
                                bool for_draw);

uint32_t tu_a5xx_hw_emit_mrt(uint32_t *out,
                             uint32_t nr_bufs,
                             const struct tu_a5xx_hw_mrt *bufs,
                             bool dual_src_blend);

uint32_t tu_a5xx_hw_emit_zs(uint32_t *out, const struct tu_a5xx_hw_zs *zs);

uint32_t tu_a5xx_hw_emit_program(uint32_t *out,
                                 const struct tu_a5xx_hw_prog *prog);

uint32_t tu_a5xx_hw_emit_vtx_bufs(uint32_t *out,
                                  uint32_t count,
                                  const struct tu_a5xx_hw_vtx_attr *attrs);

uint32_t tu_a5xx_hw_emit_rast(uint32_t *out,
                              const struct tu_a5xx_hw_rast *rast,
                              uint32_t max_loc,
                              bool prim_restart);

uint32_t tu_a5xx_hw_emit_blend(uint32_t *out,
                               const struct tu_a5xx_hw_blend *blend,
                               const enum pipe_format *rt_fmts);

uint32_t tu_a5xx_hw_emit_blend_color(uint32_t *out, const float color[4]);

uint32_t tu_a5xx_hw_emit_zsa(uint32_t *out,
                             const struct tu_a5xx_hw_zsa *zsa,
                             bool color0_is_int);

uint32_t tu_a5xx_hw_emit_stencil_ref(uint32_t *out,
                                     const struct tu_a5xx_hw_zsa *zsa);

uint32_t tu_a5xx_hw_emit_viewport(uint32_t *out,
                                  float x, float y, float w, float h,
                                  float min_depth, float max_depth,
                                  bool depth_clamp);

uint32_t tu_a5xx_hw_emit_scissor(uint32_t *out,
                                 int32_t x, int32_t y,
                                 uint32_t w, uint32_t h);

uint32_t tu_a5xx_hw_emit_const_direct(uint32_t *out,
                                      bool is_fs,
                                      uint32_t regid,
                                      uint32_t dwords,
                                      const uint32_t *data);

uint32_t tu_a5xx_hw_emit_const_ptrs(uint32_t *out,
                                    bool is_fs,
                                    uint32_t regid,
                                    uint32_t num,
                                    const uint64_t *iovas);

void tu_a5xx_hw_pack_sampler(struct tu_a5xx_hw_sampler *out,
                             const struct tu_a5xx_hw_sampler_desc *desc);

bool tu_a5xx_hw_pack_tex_view(struct tu_a5xx_hw_tex_view *out,
                              enum pipe_format pfmt,
                              uint32_t tile_mode,
                              uint32_t tex_type, /* 0=1d,1=2d,2=3d,3=cube */
                              uint32_t width,
                              uint32_t height,
                              uint32_t depth_or_layers,
                              uint32_t pitch,
                              uint32_t pitchalign,
                              uint32_t layer_size,
                              uint32_t min_layer_size,
                              uint32_t mip_levels,
                              uint64_t iova,
                              const unsigned char swiz[4]);

bool tu_a5xx_hw_pack_buffer_view(struct tu_a5xx_hw_tex_view *out,
                                 enum pipe_format pfmt,
                                 uint64_t iova,
                                 uint64_t size_bytes);

void tu_a5xx_hw_pack_border_color(void *dst128,
                                  const struct tu_a5xx_hw_sampler *samp);

uint32_t tu_a5xx_hw_emit_tex_state(uint32_t *out,
                                   bool is_fs,
                                   uint32_t num_samplers,
                                   const struct tu_a5xx_hw_sampler *samplers,
                                   uint32_t bcolor_offset,
                                   uint32_t num_textures,
                                   const struct tu_a5xx_hw_tex_view *textures);

uint32_t tu_a5xx_hw_emit_tex_counts(uint32_t *out,
                                    uint32_t vs_count,
                                    uint32_t fs_count);

uint32_t tu_a5xx_hw_emit_border_color_base(uint32_t *out, uint64_t iova);

uint32_t tu_a5xx_hw_emit_draw(uint32_t *out,
                              uint32_t vk_topology, /* VkPrimitiveTopology */
                              bool indexed,
                              uint32_t index_size, /* 2 or 4 */
                              uint64_t index_iova,
                              uint32_t max_indices,
                              uint32_t count,
                              uint32_t instance_count,
                              int32_t vertex_offset,
                              uint32_t first_instance,
                              uint32_t restart_index);


/* ---- Milestone 4: Compute, SSBO, Storage Images, & Full Barrier ---- */

#define A5XX_MAX_CS_PROGRAM_DWORDS 128
#define A5XX_MAX_CS_DISPATCH_DWORDS 32

/* ---- Milestone 10: Tiled GMEM & Hardware VSC Binning ---- */

#define A5XX_VSC_NUM_PIPES              16
#define A5XX_VSC_PIPE_SIZE         0x20000
#define A5XX_MAX_TILE_INIT_DWORDS      256
#define A5XX_MAX_BIN_PROLOGUE_DWORDS   160
#define A5XX_MAX_BIN_EPILOGUE_DWORDS    32
#define A5XX_MAX_TILE_PREP_DWORDS       32
#define A5XX_MAX_MEM2GMEM_DWORDS       320
#define A5XX_MAX_RENDERPREP_DWORDS     224
#define A5XX_MAX_GMEM_CLEAR_DWORDS      64
#define A5XX_MAX_GMEM2MEM_DWORDS       192
#define A5XX_MAX_TILE_FINI_DWORDS       64
#define A5XX_MAX_LRZ_CLEAR_DWORDS      128

struct tu_a5xx_hw_vsc_pipe {
   uint16_t x, y, w, h;
};

struct tu_a5xx_hw_gmem_tile {
   uint16_t xoff, yoff;
   uint16_t bin_w, bin_h;
   uint8_t p, n;
};

struct tu_a5xx_hw_gmem_layout {
   uint32_t width, height;
   uint32_t bin_w, bin_h;
   uint32_t nbins_x, nbins_y;
   uint32_t nr_cbufs;
   uint32_t cbuf_base[8];
   uint32_t cbuf_cpp[8];
   uint32_t zsbuf_base;
   uint32_t zsbuf_cpp;
   uint32_t maxpw, maxph;
   uint32_t num_vsc_pipes;
   struct tu_a5xx_hw_vsc_pipe vsc_pipe[A5XX_VSC_NUM_PIPES];
};

bool tu_a5xx_hw_gmem_color_fmt_ok(enum pipe_format pfmt);
bool tu_a5xx_hw_gmem_zs_fmt_ok(enum pipe_format pfmt);

bool tu_a5xx_hw_compute_gmem_layout(struct tu_a5xx_hw_gmem_layout *out,
                                    uint32_t gmem_size,
                                    uint32_t num_sp_cores,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t nr_cbufs,
                                    const uint32_t cbuf_cpp[8],
                                    uint32_t zsbuf_cpp);

bool tu_a5xx_hw_use_hw_binning(const struct tu_a5xx_hw_gmem_layout *gmem);

void tu_a5xx_hw_gmem_tiles(const struct tu_a5xx_hw_gmem_layout *gmem,
                           struct tu_a5xx_hw_gmem_tile *out_tiles);

uint32_t tu_a5xx_hw_emit_render_cntl(uint32_t *out, bool blit, bool binning);
uint32_t tu_a5xx_hw_emit_vis_override(uint32_t *out, uint32_t val);

uint32_t tu_a5xx_hw_emit_program_ex(uint32_t *out,
                                    const struct tu_a5xx_hw_prog *prog,
                                    bool binning);

uint32_t tu_a5xx_hw_emit_draw_ex(uint32_t *out,
                                 uint32_t vk_topology,
                                 bool indexed,
                                 uint32_t index_size,
                                 uint64_t index_iova,
                                 uint32_t max_indices,
                                 uint32_t count,
                                 uint32_t instance_count,
                                 int32_t vertex_offset,
                                 uint32_t first_instance,
                                 uint32_t restart_index,
                                 bool emit_vis_override,
                                 bool use_visibility,
                                 uint32_t **vis_dword_out);

uint32_t tu_a5xx_hw_emit_tile_init(uint32_t *out,
                                   uint32_t nr_cbufs,
                                   const struct tu_a5xx_hw_mrt *bufs,
                                   const struct tu_a5xx_hw_zs *zs,
                                   const struct tu_a5xx_hw_gmem_layout *gmem,
                                   uint32_t num_sp_cores,
                                   uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_binning_prologue(uint32_t *out,
                                          const struct tu_a5xx_hw_gmem_layout *gmem,
                                          uint64_t vsc_size_iova,
                                          uint64_t vsc_pipe_iova);

uint32_t tu_a5xx_hw_emit_binning_epilogue(uint32_t *out, uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_set_render_mode_gmem(uint32_t *out);

uint32_t tu_a5xx_hw_emit_tile_prep(uint32_t *out,
                                   const struct tu_a5xx_hw_gmem_tile *tile,
                                   bool use_binning,
                                   const struct tu_a5xx_hw_gmem_layout *gmem,
                                   uint64_t vsc_size_iova,
                                   uint64_t vsc_pipe_iova);

uint32_t tu_a5xx_hw_emit_mem2gmem(uint32_t *out,
                                  const struct tu_a5xx_hw_gmem_layout *gmem,
                                  uint32_t nr_cbufs,
                                  const struct tu_a5xx_hw_mrt *bufs,
                                  uint32_t restore_color_mask,
                                  const struct tu_a5xx_hw_zs *zs,
                                  bool restore_zs,
                                  uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_tile_renderprep(uint32_t *out,
                                         const struct tu_a5xx_hw_gmem_layout *gmem,
                                         uint32_t nr_cbufs,
                                         const struct tu_a5xx_hw_mrt *bufs,
                                         const struct tu_a5xx_hw_zs *zs);

uint32_t tu_a5xx_hw_emit_gmem_clear_color(uint32_t *out,
                                          uint32_t mrt_idx,
                                          enum pipe_format pfmt,
                                          const uint32_t color_u32[4],
                                          uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_gmem_clear_ds(uint32_t *out,
                                       const struct tu_a5xx_hw_gmem_layout *gmem,
                                       const struct tu_a5xx_hw_mrt *mrt0,
                                       enum pipe_format pfmt,
                                       bool clear_depth,
                                       bool clear_stencil,
                                       double depth,
                                       uint8_t stencil,
                                       uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_gmem_clear_end(uint32_t *out);

uint32_t tu_a5xx_hw_emit_gmem2mem(uint32_t *out,
                                  const struct tu_a5xx_hw_gmem_layout *gmem,
                                  uint32_t nr_cbufs,
                                  const struct tu_a5xx_hw_mrt *bufs,
                                  uint32_t store_color_mask,
                                  const struct tu_a5xx_hw_zs *zs,
                                  bool store_zs,
                                  uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_tile_fini(uint32_t *out, uint64_t ts_iova);

uint32_t tu_a5xx_hw_lrz_calc(uint32_t width,
                             uint32_t height,
                             uint32_t *pitch_out,
                             uint32_t *height_out);

uint32_t tu_a5xx_hw_emit_lrz_clear(uint32_t *out,
                                   uint64_t lrz_iova,
                                   uint32_t lrz_pitch,
                                   uint32_t lrz_height,
                                   double depth,
                                   uint64_t ts_iova);

uint32_t tu_a5xx_hw_emit_lrz_cntl(uint32_t *out,
                                  uint32_t lrz_cntl,
                                  uint32_t **cntl_dword_out);

void tu_a5xx_hw_calc_lrz_cntl(const struct tu_a5xx_hw_zsa *zsa,
                              const struct tu_a5xx_hw_blend *blend,
                              const struct tu_a5xx_hw_stage_fs *fs,
                              int *dir_inout,
                              bool *valid_inout,
                              uint32_t *draw_cntl_out,
                              uint32_t *bin_cntl_out);

uint32_t tu_a5xx_hw_emit_draw_indirect(uint32_t *out,
                                      uint32_t vk_topology,
                                      bool indexed,
                                      uint32_t index_size,
                                      uint64_t index_iova,
                                      uint32_t max_indices,
                                      uint64_t indirect_iova);

struct tu_a5xx_hw_stage_cs {
   uint64_t iova;
   uint32_t instrlen;
   uint32_t constlen; /* vec4 units (/4 of ir3 constlen) */
   uint32_t max_reg;
   uint32_t max_half_reg;
   uint32_t branchstack;
   bool double_threadsize;
   bool has_ssbo;
   uint32_t local_id_regid;
   uint32_t wgid_regid;
   uint32_t local_size[3];
};

struct tu_a5xx_hw_ssbo_desc {
   uint64_t iova;
   uint32_t size; /* bytes */
};

struct tu_a5xx_hw_image_desc {
   bool valid;
   enum pipe_format format;
   uint32_t tile_mode;
   uint32_t tex_type; /* 0=1d,1=2d,2=3d,3=cube */
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t pitch;
   uint32_t pitchalign;
   uint32_t array_pitch;
   uint64_t iova;
};

uint32_t tu_a5xx_hw_emit_cs_prog(uint32_t *out,
                                 const struct tu_a5xx_hw_stage_cs *cs);

uint32_t tu_a5xx_hw_emit_cs_const_direct(uint32_t *out,
                                         uint32_t regid,
                                         uint32_t dwords,
                                         const uint32_t *data);

uint32_t tu_a5xx_hw_emit_cs_const_ptrs(uint32_t *out,
                                       uint32_t regid,
                                       uint32_t num,
                                       const uint64_t *iovas);

uint32_t tu_a5xx_hw_emit_cs_tex_state(uint32_t *out,
                                      uint32_t num_samplers,
                                      const struct tu_a5xx_hw_sampler *samplers,
                                      uint32_t bcolor_offset,
                                      uint32_t num_textures,
                                      const struct tu_a5xx_hw_tex_view *textures);

uint32_t tu_a5xx_hw_emit_cs_tex_counts(uint32_t *out,
                                       uint32_t cs_count,
                                       bool has_storage_image);

uint32_t tu_a5xx_hw_emit_ssbos(uint32_t *out,
                               bool is_cs,
                               uint32_t count,
                               const struct tu_a5xx_hw_ssbo_desc *ssbos);

uint32_t tu_a5xx_hw_emit_image_slot(uint32_t *out,
                                    bool is_cs,
                                    uint32_t ssbo_slot,
                                    int32_t tex_slot, /* -1 if write-only / unused */
                                    const struct tu_a5xx_hw_image_desc *img);

uint32_t tu_a5xx_hw_emit_cs_dispatch(uint32_t *out,
                                     const uint32_t local_size[3],
                                     const uint32_t num_groups[3],
                                     bool indirect,
                                     uint64_t indirect_iova,
                                     uint64_t ts_iova);

#ifdef __cplusplus
}
#endif

#endif /* TU_A5XX_HW_H */
