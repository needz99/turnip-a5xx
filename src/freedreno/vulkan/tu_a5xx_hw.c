/*
 * Copyright © 2026 turnip-a5xx contributors (AI-assisted bring-up)
 * SPDX-License-Identifier: MIT
 *
 * Register sequences derived from src/gallium/drivers/freedreno/a5xx/
 * (fd5_emit.c, fd5_emit.h, fd5_gmem.c, fd5_draw.c, fd5_draw.h,
 *  fd5_blitter.c, fd5_format.c, fd5_program.c, fd5_rasterizer.c,
 *  fd5_blend.c, fd5_zsa.c, fd5_texture.c).
 */

#include "tu_a5xx_hw.h"

#include <string.h>

#include "common/freedreno_common.h"
#include "fd5_hw.h"
#include "freedreno_pm4.h"
#include "util/half_float.h"
#include "util/log.h"
#include "util/u_math.h"
#include "util/u_pack_color.h"

#define A5XX_REGID_EMPTY ((uint8_t)((63 << 2) | 0))
#define A5XX_VALIDREG(r) ((r) != A5XX_REGID_EMPTY)
#define A5XX_HALF_REG_ID 0x100

struct a5xx_buf {
   uint32_t *start;
   uint32_t *cur;
};

static inline void
emit(struct a5xx_buf *b, uint32_t v)
{
   *b->cur++ = v;
}

static inline void
emit_qw(struct a5xx_buf *b, uint64_t v)
{
   emit(b, (uint32_t)v);
   emit(b, (uint32_t)(v >> 32));
}

static inline void
emit_pkt4(struct a5xx_buf *b, uint16_t reg, uint16_t cnt)
{
   emit(b, pm4_pkt4_hdr(reg, cnt));
}

static inline void
emit_pkt7(struct a5xx_buf *b, uint8_t opcode, uint16_t cnt)
{
   emit(b, pm4_pkt7_hdr(opcode, cnt));
}

static inline void
emit_reg(struct a5xx_buf *b, uint16_t reg, uint32_t val)
{
   emit_pkt4(b, reg, 1);
   emit(b, val);
}

static inline void
emit_wfi(struct a5xx_buf *b)
{
   emit_pkt7(b, CP_WAIT_FOR_IDLE, 0);
}

static inline void
emit_event(struct a5xx_buf *b, enum vgt_event_type evt, uint64_t ts_iova, bool ts)
{
   emit_pkt7(b, CP_EVENT_WRITE, ts ? 4 : 1);
   emit(b, CP_EVENT_WRITE_0_EVENT(evt));
   if (ts) {
      emit_qw(b, ts_iova);
      emit(b, 0x00000000);
   }
}

static inline void
emit_cache_flush(struct a5xx_buf *b)
{
   emit_pkt4(b, REG_A5XX_UCHE_CACHE_INVALIDATE_MIN, 5);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, 0x00000012);
   emit_wfi(b);
}

static inline void
emit_lrz_flush(struct a5xx_buf *b, uint64_t ts_iova)
{
   emit_reg(b, REG_A5XX_GRAS_LRZ_CNTL, A5XX_GRAS_LRZ_CNTL_ENABLE);
   emit_event(b, LRZ_FLUSH_INVALIDATE, ts_iova, false);
   emit_reg(b, REG_A5XX_GRAS_LRZ_CNTL, 0x0);
}

static inline void
emit_render_mode(struct a5xx_buf *b, enum render_mode_cmd mode)
{
   emit_pkt7(b, CP_SET_RENDER_MODE, 5);
   emit(b, CP_SET_RENDER_MODE_0_MODE(mode));
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, COND(mode == GMEM, CP_SET_RENDER_MODE_3_GMEM_ENABLE) |
           COND(mode == BINNING, CP_SET_RENDER_MODE_3_VSC_ENABLE));
   emit(b, 0x0);
}

static enum a5xx_color_fmt
a5xx_pipe2color(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8_SRGB:
   case PIPE_FORMAT_S8_UINT:
      return RB5_R8_UNORM;
   case PIPE_FORMAT_R8_SNORM:
      return RB5_R8_SNORM;
   case PIPE_FORMAT_R8_UINT:
      return RB5_R8_UINT;
   case PIPE_FORMAT_R8_SINT:
      return RB5_R8_SINT;
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8_SRGB:
      return RB5_R8G8_UNORM;
   case PIPE_FORMAT_R8G8_SNORM:
      return RB5_R8G8_SNORM;
   case PIPE_FORMAT_R8G8_UINT:
      return RB5_R8G8_UINT;
   case PIPE_FORMAT_R8G8_SINT:
      return RB5_R8G8_SINT;
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_Z16_UNORM:
      return RB5_R16_UNORM;
   case PIPE_FORMAT_R16_SNORM:
      return RB5_R16_SNORM;
   case PIPE_FORMAT_R16_FLOAT:
      return RB5_R16_FLOAT;
   case PIPE_FORMAT_R16_UINT:
      return RB5_R16_UINT;
   case PIPE_FORMAT_R16_SINT:
      return RB5_R16_SINT;
   case PIPE_FORMAT_R16G16_UNORM:
      return RB5_R16G16_UNORM;
   case PIPE_FORMAT_R16G16_SNORM:
      return RB5_R16G16_SNORM;
   case PIPE_FORMAT_R16G16_FLOAT:
      return RB5_R16G16_FLOAT;
   case PIPE_FORMAT_R16G16_UINT:
      return RB5_R16G16_UINT;
   case PIPE_FORMAT_R16G16_SINT:
      return RB5_R16G16_SINT;
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT:
      return RB5_R32_FLOAT;
   case PIPE_FORMAT_R32_UINT:
      return RB5_R32_UINT;
   case PIPE_FORMAT_R32_SINT:
      return RB5_R32_SINT;
   case PIPE_FORMAT_R32G32_FLOAT:
      return RB5_R32G32_FLOAT;
   case PIPE_FORMAT_R32G32_UINT:
      return RB5_R32G32_UINT;
   case PIPE_FORMAT_R32G32_SINT:
      return RB5_R32G32_SINT;
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
      return RB5_R5G6B5_UNORM;
   case PIPE_FORMAT_R5G5B5A1_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_B5G5R5X1_UNORM:
   case PIPE_FORMAT_A1B5G5R5_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
      return RB5_R5G5B5A1_UNORM;
   case PIPE_FORMAT_R4G4B4A4_UNORM:
   case PIPE_FORMAT_B4G4R4A4_UNORM:
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_A4B4G4R4_UNORM:
      return RB5_R4G4B4A4_UNORM;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_A8B8G8R8_UNORM:
   case PIPE_FORMAT_X8B8G8R8_UNORM:
   case PIPE_FORMAT_A8B8G8R8_SRGB:
   case PIPE_FORMAT_X8B8G8R8_SRGB:
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_X8R8G8B8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_SRGB:
   case PIPE_FORMAT_X8R8G8B8_SRGB:
      return RB5_R8G8B8A8_UNORM;
   case PIPE_FORMAT_R8G8B8A8_SNORM:
      return RB5_R8G8B8A8_SNORM;
   case PIPE_FORMAT_R8G8B8A8_UINT:
      return RB5_R8G8B8A8_UINT;
   case PIPE_FORMAT_R8G8B8A8_SINT:
      return RB5_R8G8B8A8_SINT;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_B10G10R10X2_UNORM:
      return RB5_R10G10B10A2_UNORM;
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_B10G10R10A2_UINT:
      return RB5_R10G10B10A2_UINT;
   case PIPE_FORMAT_R11G11B10_FLOAT:
      return RB5_R11G11B10_FLOAT;
   case PIPE_FORMAT_R16G16B16A16_UNORM:
      return RB5_R16G16B16A16_UNORM;
   case PIPE_FORMAT_R16G16B16A16_SNORM:
      return RB5_R16G16B16A16_SNORM;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      return RB5_R16G16B16A16_FLOAT;
   case PIPE_FORMAT_R16G16B16A16_UINT:
      return RB5_R16G16B16A16_UINT;
   case PIPE_FORMAT_R16G16B16A16_SINT:
      return RB5_R16G16B16A16_SINT;
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      return RB5_R32G32B32A32_FLOAT;
   case PIPE_FORMAT_R32G32B32A32_UINT:
      return RB5_R32G32B32A32_UINT;
   case PIPE_FORMAT_R32G32B32A32_SINT:
      return RB5_R32G32B32A32_SINT;
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:
      return RB5_R8G8B8A8_UNORM;
   default:
      return RB5_NONE;
   }
}

static enum a5xx_vtx_fmt
a5xx_pipe2vtx(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8_UNORM: return VFMT5_8_UNORM;
   case PIPE_FORMAT_R8_SNORM: return VFMT5_8_SNORM;
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_USCALED:
      return VFMT5_8_UINT;
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8_SSCALED:
      return VFMT5_8_SINT;
   case PIPE_FORMAT_R8G8_UNORM: return VFMT5_8_8_UNORM;
   case PIPE_FORMAT_R8G8_SNORM: return VFMT5_8_8_SNORM;
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_USCALED:
      return VFMT5_8_8_UINT;
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8_SSCALED:
      return VFMT5_8_8_SINT;
   case PIPE_FORMAT_R8G8B8_UNORM: return VFMT5_8_8_8_UNORM;
   case PIPE_FORMAT_R8G8B8_SNORM: return VFMT5_8_8_8_SNORM;
   case PIPE_FORMAT_R8G8B8_UINT:
   case PIPE_FORMAT_R8G8B8_USCALED:
      return VFMT5_8_8_8_UINT;
   case PIPE_FORMAT_R8G8B8_SINT:
   case PIPE_FORMAT_R8G8B8_SSCALED:
      return VFMT5_8_8_8_SINT;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      return VFMT5_8_8_8_8_UNORM;
   case PIPE_FORMAT_R8G8B8A8_SNORM: return VFMT5_8_8_8_8_SNORM;
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_USCALED:
      return VFMT5_8_8_8_8_UINT;
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R8G8B8A8_SSCALED:
      return VFMT5_8_8_8_8_SINT;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      return VFMT5_10_10_10_2_UNORM;
   case PIPE_FORMAT_R10G10B10A2_SNORM:
   case PIPE_FORMAT_B10G10R10A2_SNORM:
      return VFMT5_10_10_10_2_SNORM;
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_B10G10R10A2_UINT:
   case PIPE_FORMAT_R10G10B10A2_USCALED:
   case PIPE_FORMAT_B10G10R10A2_USCALED:
      return VFMT5_10_10_10_2_UINT;
   case PIPE_FORMAT_R10G10B10A2_SINT:
   case PIPE_FORMAT_B10G10R10A2_SINT:
   case PIPE_FORMAT_R10G10B10A2_SSCALED:
   case PIPE_FORMAT_B10G10R10A2_SSCALED:
      return VFMT5_10_10_10_2_SINT;
   case PIPE_FORMAT_R16_UNORM: return VFMT5_16_UNORM;
   case PIPE_FORMAT_R16_SNORM: return VFMT5_16_SNORM;
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_USCALED:
      return VFMT5_16_UINT;
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16_SSCALED:
      return VFMT5_16_SINT;
   case PIPE_FORMAT_R16_FLOAT: return VFMT5_16_FLOAT;
   case PIPE_FORMAT_R16G16_UNORM: return VFMT5_16_16_UNORM;
   case PIPE_FORMAT_R16G16_SNORM: return VFMT5_16_16_SNORM;
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_USCALED:
      return VFMT5_16_16_UINT;
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16_SSCALED:
      return VFMT5_16_16_SINT;
   case PIPE_FORMAT_R16G16_FLOAT: return VFMT5_16_16_FLOAT;
   case PIPE_FORMAT_R16G16B16_UNORM: return VFMT5_16_16_16_UNORM;
   case PIPE_FORMAT_R16G16B16_SNORM: return VFMT5_16_16_16_SNORM;
   case PIPE_FORMAT_R16G16B16_UINT:
   case PIPE_FORMAT_R16G16B16_USCALED:
      return VFMT5_16_16_16_UINT;
   case PIPE_FORMAT_R16G16B16_SINT:
   case PIPE_FORMAT_R16G16B16_SSCALED:
      return VFMT5_16_16_16_SINT;
   case PIPE_FORMAT_R16G16B16_FLOAT: return VFMT5_16_16_16_FLOAT;
   case PIPE_FORMAT_R16G16B16A16_UNORM: return VFMT5_16_16_16_16_UNORM;
   case PIPE_FORMAT_R16G16B16A16_SNORM: return VFMT5_16_16_16_16_SNORM;
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_USCALED:
      return VFMT5_16_16_16_16_UINT;
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R16G16B16A16_SSCALED:
      return VFMT5_16_16_16_16_SINT;
   case PIPE_FORMAT_R16G16B16A16_FLOAT: return VFMT5_16_16_16_16_FLOAT;
   case PIPE_FORMAT_R32_FLOAT: return VFMT5_32_FLOAT;
   case PIPE_FORMAT_R32_UINT: return VFMT5_32_UINT;
   case PIPE_FORMAT_R32_SINT: return VFMT5_32_SINT;
   case PIPE_FORMAT_R32G32_FLOAT: return VFMT5_32_32_FLOAT;
   case PIPE_FORMAT_R32G32_UINT: return VFMT5_32_32_UINT;
   case PIPE_FORMAT_R32G32_SINT: return VFMT5_32_32_SINT;
   case PIPE_FORMAT_R32G32B32_FLOAT: return VFMT5_32_32_32_FLOAT;
   case PIPE_FORMAT_R32G32B32_UINT: return VFMT5_32_32_32_UINT;
   case PIPE_FORMAT_R32G32B32_SINT: return VFMT5_32_32_32_SINT;
   case PIPE_FORMAT_R32G32B32A32_FLOAT: return VFMT5_32_32_32_32_FLOAT;
   case PIPE_FORMAT_R32G32B32A32_UINT: return VFMT5_32_32_32_32_UINT;
   case PIPE_FORMAT_R32G32B32A32_SINT: return VFMT5_32_32_32_32_SINT;
   default:
      return VFMT5_NONE;
   }
}

static enum a5xx_tex_fmt
a5xx_pipe2tex(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8_SRGB:
   case PIPE_FORMAT_S8_UINT:
      return TFMT5_8_UNORM;
   case PIPE_FORMAT_R8_SNORM: return TFMT5_8_SNORM;
   case PIPE_FORMAT_R8_UINT: return TFMT5_8_UINT;
   case PIPE_FORMAT_R8_SINT: return TFMT5_8_SINT;
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8_SRGB:
      return TFMT5_8_8_UNORM;
   case PIPE_FORMAT_R8G8_SNORM: return TFMT5_8_8_SNORM;
   case PIPE_FORMAT_R8G8_UINT: return TFMT5_8_8_UINT;
   case PIPE_FORMAT_R8G8_SINT: return TFMT5_8_8_SINT;
   case PIPE_FORMAT_R5G6B5_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
      return TFMT5_5_6_5_UNORM;
   case PIPE_FORMAT_R5G5B5A1_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_B5G5R5X1_UNORM:
      return TFMT5_5_5_5_1_UNORM;
   case PIPE_FORMAT_A1B5G5R5_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
      return (enum a5xx_tex_fmt)0x0c; /* TFMT5_1_5_5_5_UNORM, verified on FD506 */
   case PIPE_FORMAT_R4G4B4A4_UNORM:
   case PIPE_FORMAT_B4G4R4A4_UNORM:
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_A4B4G4R4_UNORM:
      return TFMT5_4_4_4_4_UNORM;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_A8B8G8R8_UNORM:
   case PIPE_FORMAT_X8B8G8R8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_X8R8G8B8_UNORM:
      return TFMT5_8_8_8_8_UNORM;
   case PIPE_FORMAT_R8G8B8A8_SNORM: return TFMT5_8_8_8_8_SNORM;
   case PIPE_FORMAT_R8G8B8A8_UINT: return TFMT5_8_8_8_8_UINT;
   case PIPE_FORMAT_R8G8B8A8_SINT: return TFMT5_8_8_8_8_SINT;
   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_Z16_UNORM:
      return TFMT5_16_UNORM;
   case PIPE_FORMAT_R16_SNORM: return TFMT5_16_SNORM;
   case PIPE_FORMAT_R16_FLOAT: return TFMT5_16_FLOAT;
   case PIPE_FORMAT_R16_UINT: return TFMT5_16_UINT;
   case PIPE_FORMAT_R16_SINT: return TFMT5_16_SINT;
   case PIPE_FORMAT_R16G16_UNORM: return TFMT5_16_16_UNORM;
   case PIPE_FORMAT_R16G16_SNORM: return TFMT5_16_16_SNORM;
   case PIPE_FORMAT_R16G16_FLOAT: return TFMT5_16_16_FLOAT;
   case PIPE_FORMAT_R16G16_UINT: return TFMT5_16_16_UINT;
   case PIPE_FORMAT_R16G16_SINT: return TFMT5_16_16_SINT;
   case PIPE_FORMAT_R16G16B16A16_UNORM: return TFMT5_16_16_16_16_UNORM;
   case PIPE_FORMAT_R16G16B16A16_SNORM: return TFMT5_16_16_16_16_SNORM;
   case PIPE_FORMAT_R16G16B16A16_FLOAT: return TFMT5_16_16_16_16_FLOAT;
   case PIPE_FORMAT_R16G16B16A16_UINT: return TFMT5_16_16_16_16_UINT;
   case PIPE_FORMAT_R16G16B16A16_SINT: return TFMT5_16_16_16_16_SINT;
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT:
      return TFMT5_32_FLOAT;
   case PIPE_FORMAT_R32_UINT: return TFMT5_32_UINT;
   case PIPE_FORMAT_R32_SINT: return TFMT5_32_SINT;
   case PIPE_FORMAT_R32G32_FLOAT: return TFMT5_32_32_FLOAT;
   case PIPE_FORMAT_R32G32_UINT: return TFMT5_32_32_UINT;
   case PIPE_FORMAT_R32G32_SINT: return TFMT5_32_32_SINT;
   case PIPE_FORMAT_R32G32B32_FLOAT: return TFMT5_32_32_32_FLOAT;
   case PIPE_FORMAT_R32G32B32_UINT: return TFMT5_32_32_32_UINT;
   case PIPE_FORMAT_R32G32B32_SINT: return TFMT5_32_32_32_SINT;
   case PIPE_FORMAT_R32G32B32A32_FLOAT: return TFMT5_32_32_32_32_FLOAT;
   case PIPE_FORMAT_R32G32B32A32_UINT: return TFMT5_32_32_32_32_UINT;
   case PIPE_FORMAT_R32G32B32A32_SINT: return TFMT5_32_32_32_32_SINT;
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:
      return TFMT5_X8Z24_UNORM;
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      return TFMT5_10_10_10_2_UNORM;
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_B10G10R10A2_UINT:
      return TFMT5_10_10_10_2_UINT;
   case PIPE_FORMAT_R11G11B10_FLOAT: return TFMT5_11_11_10_FLOAT;
   case PIPE_FORMAT_R9G9B9E5_FLOAT: return TFMT5_9_9_9_E5_FLOAT;
   /* Compressed formats (matching fd5_format.c) */
   case PIPE_FORMAT_ETC1_RGB8: return TFMT5_ETC1;
   case PIPE_FORMAT_ETC2_RGB8:
   case PIPE_FORMAT_ETC2_SRGB8:
      return TFMT5_ETC2_RGB8;
   case PIPE_FORMAT_ETC2_RGB8A1:
   case PIPE_FORMAT_ETC2_SRGB8A1:
      return TFMT5_ETC2_RGB8A1;
   case PIPE_FORMAT_ETC2_RGBA8:
   case PIPE_FORMAT_ETC2_SRGBA8:
      return TFMT5_ETC2_RGBA8;
   case PIPE_FORMAT_ETC2_R11_UNORM: return TFMT5_ETC2_R11_UNORM;
   case PIPE_FORMAT_ETC2_R11_SNORM: return TFMT5_ETC2_R11_SNORM;
   case PIPE_FORMAT_ETC2_RG11_UNORM: return TFMT5_ETC2_RG11_UNORM;
   case PIPE_FORMAT_ETC2_RG11_SNORM: return TFMT5_ETC2_RG11_SNORM;
   case PIPE_FORMAT_DXT1_RGB:
   case PIPE_FORMAT_DXT1_SRGB:
   case PIPE_FORMAT_DXT1_RGBA:
   case PIPE_FORMAT_DXT1_SRGBA:
      return TFMT5_DXT1;
   case PIPE_FORMAT_DXT3_RGBA:
   case PIPE_FORMAT_DXT3_SRGBA:
      return TFMT5_DXT3;
   case PIPE_FORMAT_DXT5_RGBA:
   case PIPE_FORMAT_DXT5_SRGBA:
      return TFMT5_DXT5;
   case PIPE_FORMAT_RGTC1_UNORM:
   case PIPE_FORMAT_LATC1_UNORM:
      return TFMT5_RGTC1_UNORM;
   case PIPE_FORMAT_RGTC1_SNORM:
   case PIPE_FORMAT_LATC1_SNORM:
      return TFMT5_RGTC1_SNORM;
   case PIPE_FORMAT_RGTC2_UNORM:
   case PIPE_FORMAT_LATC2_UNORM:
      return TFMT5_RGTC2_UNORM;
   case PIPE_FORMAT_RGTC2_SNORM:
   case PIPE_FORMAT_LATC2_SNORM:
      return TFMT5_RGTC2_SNORM;
   case PIPE_FORMAT_BPTC_RGBA_UNORM:
   case PIPE_FORMAT_BPTC_SRGBA:
      return TFMT5_BPTC;
   case PIPE_FORMAT_BPTC_RGB_FLOAT: return TFMT5_BPTC_FLOAT;
   case PIPE_FORMAT_BPTC_RGB_UFLOAT: return TFMT5_BPTC_UFLOAT;
   case PIPE_FORMAT_ASTC_4x4:
   case PIPE_FORMAT_ASTC_4x4_SRGB:
      return TFMT5_ASTC_4x4;
   case PIPE_FORMAT_ASTC_5x4:
   case PIPE_FORMAT_ASTC_5x4_SRGB:
      return TFMT5_ASTC_5x4;
   case PIPE_FORMAT_ASTC_5x5:
   case PIPE_FORMAT_ASTC_5x5_SRGB:
      return TFMT5_ASTC_5x5;
   case PIPE_FORMAT_ASTC_6x5:
   case PIPE_FORMAT_ASTC_6x5_SRGB:
      return TFMT5_ASTC_6x5;
   case PIPE_FORMAT_ASTC_6x6:
   case PIPE_FORMAT_ASTC_6x6_SRGB:
      return TFMT5_ASTC_6x6;
   case PIPE_FORMAT_ASTC_8x5:
   case PIPE_FORMAT_ASTC_8x5_SRGB:
      return TFMT5_ASTC_8x5;
   case PIPE_FORMAT_ASTC_8x6:
   case PIPE_FORMAT_ASTC_8x6_SRGB:
      return TFMT5_ASTC_8x6;
   case PIPE_FORMAT_ASTC_8x8:
   case PIPE_FORMAT_ASTC_8x8_SRGB:
      return TFMT5_ASTC_8x8;
   case PIPE_FORMAT_ASTC_10x5:
   case PIPE_FORMAT_ASTC_10x5_SRGB:
      return TFMT5_ASTC_10x5;
   case PIPE_FORMAT_ASTC_10x6:
   case PIPE_FORMAT_ASTC_10x6_SRGB:
      return TFMT5_ASTC_10x6;
   case PIPE_FORMAT_ASTC_10x8:
   case PIPE_FORMAT_ASTC_10x8_SRGB:
      return TFMT5_ASTC_10x8;
   case PIPE_FORMAT_ASTC_10x10:
   case PIPE_FORMAT_ASTC_10x10_SRGB:
      return TFMT5_ASTC_10x10;
   case PIPE_FORMAT_ASTC_12x10:
   case PIPE_FORMAT_ASTC_12x10_SRGB:
      return TFMT5_ASTC_12x10;
   case PIPE_FORMAT_ASTC_12x12:
   case PIPE_FORMAT_ASTC_12x12_SRGB:
      return TFMT5_ASTC_12x12;
   default:
      return TFMT5_NONE;
   }
}

static enum a3xx_color_swap
a5xx_pipe2swap(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_B5G5R5X1_UNORM:
   case PIPE_FORMAT_B4G4R4A4_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_B10G10R10X2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UINT:
      return WXYZ;
   case PIPE_FORMAT_A4B4G4R4_UNORM:
   case PIPE_FORMAT_A8B8G8R8_UNORM:
   case PIPE_FORMAT_X8B8G8R8_UNORM:
   case PIPE_FORMAT_A8B8G8R8_SRGB:
   case PIPE_FORMAT_X8B8G8R8_SRGB:
   case PIPE_FORMAT_A1B5G5R5_UNORM:
      return XYZW;
   case PIPE_FORMAT_A4R4G4B4_UNORM:
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_X8R8G8B8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_SRGB:
   case PIPE_FORMAT_X8R8G8B8_SRGB:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
      return ZYXW;
   default:
      return WZYX;
   }
}

static enum a5xx_depth_format
a5xx_pipe2depth(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z16_UNORM:
      return DEPTH5_16;
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_X8Z24_UNORM:
   case PIPE_FORMAT_S8_UINT_Z24_UNORM:
      return DEPTH5_24_8;
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      return DEPTH5_32;
   default:
      return DEPTH5_NONE;
   }
}

static enum a5xx_color_fmt
a5xx_raw_fmt_for_cpp(uint32_t cpp)
{
   switch (cpp) {
   case 1: return RB5_R8_UNORM;
   case 2: return RB5_R8G8_UNORM;
   case 4: return RB5_R8G8B8A8_UNORM;
   case 8: return RB5_R16G16B16A16_UNORM;
   case 16: return RB5_R32G32B32A32_FLOAT;
   default: return RB5_NONE;
   }
}

static bool
a5xx_rb_dp2_clock_gating_disabled(uint32_t gpu_id)
{
   switch (gpu_id) {
   case 505:
   case 506:
   case 508:
   case 509:
   case 512:
      return true;
   default:
      return false;
   }
}

static bool
a5xx_lm_load_kill_disabled(uint32_t gpu_id)
{
   switch (gpu_id) {
   case 505:
   case 506:
   case 508:
   case 509:
   case 512:
   case 540:
      return true;
   default:
      return false;
   }
}

static void
emit_msaa_one(struct a5xx_buf *b)
{
   emit_pkt4(b, REG_A5XX_TPL1_TP_RAS_MSAA_CNTL, 2);
   emit(b, A5XX_TPL1_TP_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE));
   emit(b, A5XX_TPL1_TP_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
           A5XX_TPL1_TP_DEST_MSAA_CNTL_MSAA_DISABLE);

   emit_pkt4(b, REG_A5XX_RB_RAS_MSAA_CNTL, 2);
   emit(b, A5XX_RB_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE));
   emit(b, A5XX_RB_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
           A5XX_RB_DEST_MSAA_CNTL_MSAA_DISABLE);

   emit_pkt4(b, REG_A5XX_GRAS_SC_RAS_MSAA_CNTL, 2);
   emit(b, A5XX_GRAS_SC_RAS_MSAA_CNTL_SAMPLES(MSAA_ONE));
   emit(b, A5XX_GRAS_SC_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE) |
           A5XX_GRAS_SC_DEST_MSAA_CNTL_MSAA_DISABLE);
}

static void
emit_bypass_window_impl(struct a5xx_buf *b,
                        uint32_t x1, uint32_t y1,
                        uint32_t x2, uint32_t y2,
                        bool for_draw)
{
   emit_wfi(b);
   emit_reg(b, REG_A5XX_RB_CCU_CNTL, 0x10000000);
   emit_reg(b, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);

   emit_pkt4(b, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   emit(b, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(x1) |
           A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(y1));
   emit(b, A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(x2) |
           A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(y2));

   emit_pkt4(b, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   emit(b, A5XX_RB_RESOLVE_CNTL_1_X(x1) | A5XX_RB_RESOLVE_CNTL_1_Y(y1));
   emit(b, A5XX_RB_RESOLVE_CNTL_2_X(x2) | A5XX_RB_RESOLVE_CNTL_2_Y(y2));

   emit_reg(b, REG_A5XX_RB_WINDOW_OFFSET,
            A5XX_RB_WINDOW_OFFSET_X(0) | A5XX_RB_WINDOW_OFFSET_Y(0));

   emit_reg(b, REG_A5XX_RB_RENDER_CNTL, for_draw ? 0x8 : 0x0);
   emit_reg(b, REG_A5XX_GRAS_SC_CNTL, 0x8);
   emit_msaa_one(b);
}

static void
emit_blit2d_copy_impl(struct a5xx_buf *b,
                      enum a5xx_color_fmt sfmt, enum a5xx_tile_mode stile,
                      enum a3xx_color_swap sswap, uint64_t saddr,
                      uint32_t spitch, uint32_t sarr,
                      uint32_t sx1, uint32_t sy1, uint32_t sx2, uint32_t sy2,
                      enum a5xx_color_fmt dfmt, enum a5xx_tile_mode dtile,
                      enum a3xx_color_swap dswap, uint64_t daddr,
                      uint32_t dpitch, uint32_t darr,
                      uint32_t dx1, uint32_t dy1, uint32_t dx2, uint32_t dy2)
{
   emit_pkt7(b, CP_SET_RENDER_MODE, 1);
   emit(b, CP_SET_RENDER_MODE_0_MODE(BLIT2D));

   emit_pkt4(b, REG_A5XX_RB_2D_SRC_INFO, 9);
   emit(b, A5XX_RB_2D_SRC_INFO_COLOR_FORMAT(sfmt) |
           A5XX_RB_2D_SRC_INFO_TILE_MODE(stile) |
           A5XX_RB_2D_SRC_INFO_COLOR_SWAP(sswap));
   emit_qw(b, saddr);
   /* ARRAY_PITCH is 16 bits shr=6 (max 0x3fffc0); avoid wrapping >= 4 MiB sizes. */
   emit(b, A5XX_RB_2D_SRC_SIZE_PITCH(spitch) |
           A5XX_RB_2D_SRC_SIZE_ARRAY_PITCH((sarr > 0x3fffc0u ? 0u : sarr)));
   for (int i = 0; i < 5; i++)
      emit(b, 0x0);

   emit_reg(b, REG_A5XX_GRAS_2D_SRC_INFO,
            A5XX_GRAS_2D_SRC_INFO_COLOR_FORMAT(sfmt) |
            A5XX_GRAS_2D_SRC_INFO_TILE_MODE(stile) |
            A5XX_GRAS_2D_SRC_INFO_COLOR_SWAP(sswap));

   emit_pkt4(b, REG_A5XX_RB_2D_DST_INFO, 9);
   emit(b, A5XX_RB_2D_DST_INFO_COLOR_FORMAT(dfmt) |
           A5XX_RB_2D_DST_INFO_TILE_MODE(dtile) |
           A5XX_RB_2D_DST_INFO_COLOR_SWAP(dswap));
   emit_qw(b, daddr);
   emit(b, A5XX_RB_2D_DST_SIZE_PITCH(dpitch) |
           A5XX_RB_2D_DST_SIZE_ARRAY_PITCH((darr > 0x3fffc0u ? 0u : darr)));
   for (int i = 0; i < 5; i++)
      emit(b, 0x0);

   emit_reg(b, REG_A5XX_GRAS_2D_DST_INFO,
            A5XX_GRAS_2D_DST_INFO_COLOR_FORMAT(dfmt) |
            A5XX_GRAS_2D_DST_INFO_TILE_MODE(dtile) |
            A5XX_GRAS_2D_DST_INFO_COLOR_SWAP(dswap));

   emit_pkt7(b, CP_BLIT, 5);
   emit(b, CP_BLIT_0_OP(BLIT_OP_COPY));
   emit(b, CP_BLIT_1_SRC_X1(sx1) | CP_BLIT_1_SRC_Y1(sy1));
   emit(b, CP_BLIT_2_SRC_X2(sx2) | CP_BLIT_2_SRC_Y2(sy2));
   emit(b, CP_BLIT_3_DST_X1(dx1) | CP_BLIT_3_DST_Y1(dy1));
   emit(b, CP_BLIT_4_DST_X2(dx2) | CP_BLIT_4_DST_Y2(dy2));

   emit_pkt7(b, CP_SET_RENDER_MODE, 1);
   emit(b, CP_SET_RENDER_MODE_0_MODE(END2D));
   emit_wfi(b);
}

uint32_t
tu_a5xx_hw_emit_restore(uint32_t *out,
                        uint32_t gpu_id,
                        uint32_t num_sp_cores,
                        uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t sp_pwr = num_sp_cores - 1;

   emit_render_mode(&b, BYPASS);
   emit_cache_flush(&b);

   emit_reg(&b, REG_A5XX_HLSQ_UPDATE_CNTL, 0xfffff);
   emit_reg(&b, REG_A5XX_PC_RESTART_INDEX, 0xffffffff);
   emit_reg(&b, REG_A5XX_PC_RASTER_CNTL, 0x00000012);

   emit_pkt4(&b, REG_A5XX_GRAS_SU_POINT_MINMAX, 2);
   emit(&b, A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
            A5XX_GRAS_SU_POINT_MINMAX_MAX(4092.0f));
   emit(&b, A5XX_GRAS_SU_POINT_SIZE(0.5f));

   emit_reg(&b, REG_A5XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_SP_VS_CONFIG_MAX_CONST, 0);
   emit_reg(&b, REG_A5XX_SP_FS_CONFIG_MAX_CONST, 0);

   emit_pkt4(&b, REG_A5XX_UNKNOWN_E292, 2);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_reg(&b, REG_A5XX_RB_MODE_CNTL, 0x00000044);
   emit_reg(&b, REG_A5XX_RB_DBG_ECO_CNTL,
            0x00100000 |
            COND(a5xx_rb_dp2_clock_gating_disabled(gpu_id), BIT(9)));

   emit_reg(&b, REG_A5XX_VFD_MODE_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_PC_MODE_CNTL, 0x0000001f);
   emit_reg(&b, REG_A5XX_SP_MODE_CNTL, 0x0000001e);

   if (gpu_id == 540) {
      emit_reg(&b, REG_A5XX_SP_DBG_ECO_CNTL, 0x800);
      emit_reg(&b, REG_A5XX_HLSQ_DBG_ECO_CNTL, 0x0);
   } else {
      emit_reg(&b, REG_A5XX_SP_DBG_ECO_CNTL, 0x40000800);
   }

   emit_reg(&b, REG_A5XX_TPL1_MODE_CNTL, 0x00000544);

   emit_pkt4(&b, REG_A5XX_HLSQ_TIMEOUT_THRESHOLD_0, 2);
   emit(&b, 0x00000080);
   emit(&b, 0x00000000);

   emit_reg(&b, REG_A5XX_VPC_DBG_ECO_CNTL,
            A5XX_VPC_DBG_ECO_CNTL_ALLFLATOPTDIS |
            COND(a5xx_lm_load_kill_disabled(gpu_id), BIT(23)));

   emit_reg(&b, REG_A5XX_HLSQ_MODE_CNTL, 0x00000001);
   emit_reg(&b, REG_A5XX_VPC_MODE_CNTL, 0x0);

   emit_pkt7(&b, CP_SET_DRAW_STATE, 3);
   emit(&b, CP_SET_DRAW_STATE__0_COUNT(0) |
            CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
            CP_SET_DRAW_STATE__0_GROUP_ID(0));
   emit(&b, CP_SET_DRAW_STATE__1_ADDR_LO(0));
   emit(&b, CP_SET_DRAW_STATE__2_ADDR_HI(0));

   emit_reg(&b, REG_A5XX_GRAS_SU_CONSERVATIVE_RAS_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_GRAS_SC_BIN_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_VPC_FS_PRIMITIVEID_CNTL, 0x000000ff);
   emit_reg(&b, REG_A5XX_VPC_SO_OVERRIDE, A5XX_VPC_SO_OVERRIDE_SO_DISABLE);

   emit_pkt4(&b, REG_A5XX_VPC_SO_BUFFER_BASE(0), 3);
   emit(&b, 0x0);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_pkt4(&b, REG_A5XX_VPC_SO_FLUSH_BASE(0), 2);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_reg(&b, REG_A5XX_PC_GS_PARAM, 0x0);
   emit_reg(&b, REG_A5XX_PC_HS_PARAM, 0x0);
   emit_reg(&b, REG_A5XX_TPL1_TP_FS_ROTATION_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_UNKNOWN_E004, 0x0);
   emit_reg(&b, REG_A5XX_GRAS_SU_LAYERED, 0x0);
   emit_reg(&b, REG_A5XX_VPC_SO_BUF_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_VPC_SO_BUFFER_OFFSET(0), 0x0);
   emit_reg(&b, REG_A5XX_PC_GS_LAYERED, 0x0);
   emit_reg(&b, REG_A5XX_UNKNOWN_E5AB, 0x0);
   emit_reg(&b, REG_A5XX_UNKNOWN_E5C2, 0x0);

   emit_pkt4(&b, REG_A5XX_VPC_SO_BUFFER_BASE(1), 3);
   emit(&b, 0x0);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_pkt4(&b, REG_A5XX_VPC_SO_BUFFER_OFFSET(1), 6);
   for (int i = 0; i < 6; i++)
      emit(&b, 0x0);

   emit_pkt4(&b, REG_A5XX_VPC_SO_BUFFER_OFFSET(2), 6);
   for (int i = 0; i < 6; i++)
      emit(&b, 0x0);

   emit_pkt4(&b, REG_A5XX_VPC_SO_BUFFER_OFFSET(3), 3);
   for (int i = 0; i < 3; i++)
      emit(&b, 0x0);

   emit_reg(&b, REG_A5XX_UNKNOWN_E5DB, 0x0);
   emit_reg(&b, REG_A5XX_SP_HS_CTRL_REG0, 0x0);
   emit_reg(&b, REG_A5XX_SP_GS_CTRL_REG0, 0x0);

   emit_pkt4(&b, REG_A5XX_TPL1_VS_TEX_COUNT, 4);
   for (int i = 0; i < 4; i++)
      emit(&b, 0x0);

   emit_pkt4(&b, REG_A5XX_TPL1_FS_TEX_COUNT, 2);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL, 0x0);

   emit_lrz_flush(&b, ts_iova);

   emit_pkt7(&b, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   emit(&b, 0x0);

   emit_event(&b, PC_CCU_INVALIDATE_COLOR, ts_iova, false);

   emit_reg(&b, REG_A5XX_PC_POWER_CNTL, sp_pwr);
   emit_reg(&b, REG_A5XX_VFD_POWER_CNTL, sp_pwr);

   emit_wfi(&b);
   emit_reg(&b, REG_A5XX_RB_CCU_CNTL, 0x10000000);
   emit_reg(&b, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_flush_all(uint32_t *out, uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_wfi(&b);
   emit_event(&b, PC_CCU_FLUSH_COLOR_TS, ts_iova, true);
   emit_event(&b, PC_CCU_FLUSH_DEPTH_TS, ts_iova, true);
   emit_event(&b, CACHE_FLUSH_TS, ts_iova, true);
   emit_event(&b, PC_CCU_INVALIDATE_COLOR, ts_iova, false);
   emit_event(&b, PC_CCU_INVALIDATE_DEPTH, ts_iova, false);
   emit_cache_flush(&b);
   return (uint32_t)(b.cur - b.start);
}

static void
a5xx_pack_clear_color(enum pipe_format pfmt,
                      enum a3xx_color_swap swap,
                      const uint32_t color_u32[4],
                      union util_color *uc)
{
   union pipe_color_union swapped;
   switch (swap) {
   case WZYX:
      swapped.ui[0] = color_u32[0];
      swapped.ui[1] = color_u32[1];
      swapped.ui[2] = color_u32[2];
      swapped.ui[3] = color_u32[3];
      break;
   case WXYZ:
      swapped.ui[2] = color_u32[0];
      swapped.ui[1] = color_u32[1];
      swapped.ui[0] = color_u32[2];
      swapped.ui[3] = color_u32[3];
      break;
   case ZYXW:
      swapped.ui[3] = color_u32[0];
      swapped.ui[0] = color_u32[1];
      swapped.ui[1] = color_u32[2];
      swapped.ui[2] = color_u32[3];
      break;
   case XYZW:
      swapped.ui[3] = color_u32[0];
      swapped.ui[2] = color_u32[1];
      swapped.ui[1] = color_u32[2];
      swapped.ui[0] = color_u32[3];
      break;
   }

   memset(uc, 0, sizeof(*uc));
   if (pfmt == PIPE_FORMAT_A1B5G5R5_UNORM || pfmt == PIPE_FORMAT_A1R5G5B5_UNORM) {
      union pipe_color_union raw;
      memcpy(raw.ui, color_u32, sizeof(raw.ui));
      util_pack_color_union(PIPE_FORMAT_R5G5B5A1_UNORM, uc, &raw);
      return;
   }
   util_pack_color_union(pfmt, uc, &swapped);
}

uint32_t
tu_a5xx_hw_clear_color_rect(uint32_t *out,
                            enum pipe_format pfmt,
                            uint32_t tile_mode_u32,
                            uint64_t addr,
                            uint32_t stride,
                            uint32_t layer_stride,
                            uint32_t x1, uint32_t y1,
                            uint32_t x2, uint32_t y2,
                            const uint32_t color_u32[4],
                            uint64_t ts_iova)
{
   const enum a5xx_color_fmt fmt = a5xx_pipe2color(pfmt);
   if (fmt == RB5_NONE)
      return 0;

   const enum a5xx_tile_mode tile_mode = (enum a5xx_tile_mode)tile_mode_u32;
   const enum a3xx_color_swap swap = tile_mode ? WZYX : a5xx_pipe2swap(pfmt);
   const bool srgb = util_format_is_srgb(pfmt);
   const bool sint = util_format_is_pure_sint(pfmt);
   const bool is_uint = util_format_is_pure_uint(pfmt);

   union util_color uc;
   /* Match fd5_draw.c: always pre-swap with a5xx_pipe2swap(pfmt) so uc holds
    * canonical WZYX channel order regardless of tile_mode. RB_MRT_BUF_INFO's
    * COLOR_SWAP then applies WXYZ for linear or WZYX for tiled surfaces. */
   a5xx_pack_clear_color(pfmt, a5xx_pipe2swap(pfmt), color_u32, &uc);

   struct a5xx_buf b = { .start = out, .cur = out };
   emit_bypass_window_impl(&b, x1, y1, x2, y2, false);

   emit_pkt4(&b, REG_A5XX_RB_MRT_BUF_INFO(0), 5);
   emit(&b, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(fmt) |
            A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(tile_mode) |
            A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(swap) |
            COND(srgb, A5XX_RB_MRT_BUF_INFO_COLOR_SRGB));
   emit(&b, A5XX_RB_MRT_PITCH(stride));
   emit(&b, A5XX_RB_MRT_ARRAY_PITCH(layer_stride));
   emit_qw(&b, addr);

   emit_reg(&b, REG_A5XX_SP_FS_MRT_REG(0),
            A5XX_SP_FS_MRT_REG_COLOR_FORMAT(fmt) |
            COND(sint, A5XX_SP_FS_MRT_REG_COLOR_SINT) |
            COND(is_uint, A5XX_SP_FS_MRT_REG_COLOR_UINT) |
            COND(srgb, A5XX_SP_FS_MRT_REG_COLOR_SRGB));

   emit_pkt4(&b, REG_A5XX_RB_MRT_FLAG_BUFFER(0), 4);
   emit(&b, 0x0);
   emit(&b, 0x0);
   emit(&b, A5XX_RB_MRT_FLAG_BUFFER_PITCH(0));
   emit(&b, A5XX_RB_MRT_FLAG_BUFFER_ARRAY_PITCH(0));

   emit_reg(&b, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(BLIT_MRT0));
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL,
            A5XX_RB_CLEAR_CNTL_FAST_CLEAR | A5XX_RB_CLEAR_CNTL_MASK(0xf));

   emit_pkt4(&b, REG_A5XX_RB_CLEAR_COLOR_DW0, 4);
   emit(&b, uc.ui[0]);
   emit(&b, uc.ui[1]);
   emit(&b, uc.ui[2]);
   emit(&b, uc.ui[3]);

   emit_event(&b, CCU_RESOLVE, ts_iova, true);
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL, 0x0);

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_clear_ds_rect(uint32_t *out,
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
                         uint64_t ts_iova)
{
   const enum a5xx_depth_format dfmt = a5xx_pipe2depth(pfmt);
   if (dfmt == DEPTH5_NONE)
      return 0;

   /* On A5xx, BLIT_ZS fast-clear rejects DEPTH5_32 (matches fd5_draw.c).
    * Clear Z32_FLOAT as RB5_R32_FLOAT MRT0, then flush color & invalidate depth
    * so subsequent depth tests observe the cleared values.
    */
   if (pfmt == PIPE_FORMAT_Z32_FLOAT) {
      if (!clear_depth)
         return 0;
      float d = (float)depth;
      uint32_t col[4] = { 0, 0, 0, 0 };
      memcpy(&col[0], &d, sizeof(d));
      uint32_t n = tu_a5xx_hw_clear_color_rect(out, PIPE_FORMAT_R32_FLOAT,
                                               TILE5_LINEAR, addr, stride,
                                               layer_stride, x1, y1, x2, y2,
                                               col, ts_iova);
      n += tu_a5xx_hw_emit_flush_all(out + n, ts_iova);
      return n;
   }
   if (dfmt == DEPTH5_32)
      return 0;

   uint32_t mask = 0;
   if (clear_depth)
      mask |= 0x1;
   if (clear_stencil)
      mask |= 0x2;
   if (!mask)
      return 0;

   const uint32_t packed = util_pack_z_stencil(pfmt, depth, stencil);
   struct a5xx_buf b = { .start = out, .cur = out };

   emit_bypass_window_impl(&b, x1, y1, x2, y2, false);

   emit_pkt4(&b, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
   emit(&b, A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT(dfmt));
   emit_qw(&b, addr);
   emit(&b, A5XX_RB_DEPTH_BUFFER_PITCH(stride));
   emit(&b, A5XX_RB_DEPTH_BUFFER_ARRAY_PITCH(layer_stride));

   emit_reg(&b, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO,
            A5XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT(dfmt));

   emit_pkt4(&b, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE, 3);
   emit(&b, 0x0);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_reg(&b, REG_A5XX_RB_STENCIL_INFO, 0x0);

   emit_reg(&b, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(BLIT_ZS));
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL,
            A5XX_RB_CLEAR_CNTL_FAST_CLEAR | A5XX_RB_CLEAR_CNTL_MASK(mask));
   emit_reg(&b, REG_A5XX_RB_CLEAR_COLOR_DW0, packed);

   emit_event(&b, CCU_RESOLVE, ts_iova, true);
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL, 0x0);

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_blit2d_setup(uint32_t *out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_wfi(&b);
   emit_reg(&b, REG_A5XX_RB_CCU_CNTL, 0x10000000);
   emit_reg(&b, REG_A5XX_RB_RENDER_CNTL, 0x00000008);
   emit_reg(&b, REG_A5XX_RB_2D_BLIT_CNTL, 0x86000000);
   emit_reg(&b, REG_A5XX_GRAS_2D_BLIT_CNTL, 0x86000000);
   emit_reg(&b, REG_A5XX_UNKNOWN_2184, 0x00000009);
   emit_reg(&b, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);
   emit_reg(&b, REG_A5XX_RB_MODE_CNTL, 0x00000004);
   emit_reg(&b, REG_A5XX_SP_MODE_CNTL, 0x0000000c);
   emit_reg(&b, REG_A5XX_TPL1_MODE_CNTL, 0x00000344);
   emit_reg(&b, REG_A5XX_HLSQ_MODE_CNTL, 0x00000002);
   emit_reg(&b, REG_A5XX_GRAS_CL_CNTL, 0x00000181);
   return (uint32_t)(b.cur - b.start);
}

bool
tu_a5xx_hw_can_blit2d_cpp(uint32_t cpp)
{
   return a5xx_raw_fmt_for_cpp(cpp) != RB5_NONE;
}

bool
tu_a5xx_hw_can_copy_format(enum pipe_format pfmt)
{
   return a5xx_pipe2color(pfmt) != RB5_NONE;
}

bool
tu_a5xx_hw_can_tex_format(enum pipe_format pfmt)
{
   return a5xx_pipe2tex(pfmt) != TFMT5_NONE;
}

bool
tu_a5xx_hw_can_tile_format(enum pipe_format pfmt)
{
   if (util_format_is_depth_or_stencil(pfmt) || util_format_is_compressed(pfmt))
      return false;
   if (util_format_get_blockwidth(pfmt) != 1 || util_format_get_blockheight(pfmt) != 1)
      return false;
   if (!util_is_power_of_two_nonzero(util_format_get_blocksize(pfmt)))
      return false;
   /* Match fd5_blitter.c::ok_format() exclusions for TILE5_3. */
   switch (pfmt) {
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_B10G10R10A2_UINT:
   case PIPE_FORMAT_A1B5G5R5_UNORM:
   case PIPE_FORMAT_A1R5G5B5_UNORM:
      return false;
   default:
      break;
   }
   return a5xx_pipe2color(pfmt) != RB5_NONE && a5xx_pipe2tex(pfmt) != TFMT5_NONE;
}

uint32_t
tu_a5xx_hw_blit2d_copy_raw(uint32_t *out,
                           uint32_t cpp,
                           uint64_t saddr, uint32_t spitch, uint32_t sarr,
                           uint32_t sx1, uint32_t sy1,
                           uint32_t sx2, uint32_t sy2,
                           uint64_t daddr, uint32_t dpitch, uint32_t darr,
                           uint32_t dx1, uint32_t dy1,
                           uint32_t dx2, uint32_t dy2)
{
   const enum a5xx_color_fmt fmt = a5xx_raw_fmt_for_cpp(cpp);
   if (fmt == RB5_NONE)
      return 0;

   struct a5xx_buf b = { .start = out, .cur = out };
   emit_blit2d_copy_impl(&b,
                         fmt, TILE5_LINEAR, WZYX, saddr, spitch, sarr,
                         sx1, sy1, sx2, sy2,
                         fmt, TILE5_LINEAR, WZYX, daddr, dpitch, darr,
                         dx1, dy1, dx2, dy2);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_blit2d_copy_fmt(uint32_t *out,
                           enum pipe_format spfmt, uint32_t stile_u32,
                           uint64_t saddr, uint32_t spitch, uint32_t sarr,
                           uint32_t sx1, uint32_t sy1,
                           uint32_t sx2, uint32_t sy2,
                           enum pipe_format dpfmt, uint32_t dtile_u32,
                           uint64_t daddr, uint32_t dpitch, uint32_t darr,
                           uint32_t dx1, uint32_t dy1,
                           uint32_t dx2, uint32_t dy2)
{
   const enum a5xx_color_fmt sfmt = a5xx_pipe2color(spfmt);
   const enum a5xx_color_fmt dfmt = a5xx_pipe2color(dpfmt);
   if (sfmt == RB5_NONE || dfmt == RB5_NONE)
      return 0;

   const enum a5xx_tile_mode stile = (enum a5xx_tile_mode)stile_u32;
   const enum a5xx_tile_mode dtile = (enum a5xx_tile_mode)dtile_u32;
   const enum a3xx_color_swap sswap = stile ? WZYX : a5xx_pipe2swap(spfmt);
   const enum a3xx_color_swap dswap = dtile ? WZYX : a5xx_pipe2swap(dpfmt);

   struct a5xx_buf b = { .start = out, .cur = out };
   emit_blit2d_copy_impl(&b,
                         sfmt, stile, sswap, saddr, spitch, sarr,
                         sx1, sy1, sx2, sy2,
                         dfmt, dtile, dswap, daddr, dpitch, darr,
                         dx1, dy1, dx2, dy2);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_mem_to_mem(uint32_t *out,
                      uint64_t dst,
                      uint64_t src,
                      uint32_t dwords)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   for (uint32_t i = 0; i < dwords; i++) {
      emit_pkt7(&b, CP_MEM_TO_MEM, 5);
      emit(&b, 0x0);
      emit_qw(&b, dst + (uint64_t)i * 4);
      emit_qw(&b, src + (uint64_t)i * 4);
   }
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_fill_mem(uint32_t *out, uint64_t dst, uint32_t data, uint32_t dwords)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt7(&b, CP_MEM_WRITE, 2 + dwords);
   emit_qw(&b, dst);
   for (uint32_t i = 0; i < dwords; i++)
      emit(&b, data);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_write_mem(uint32_t *out, uint64_t dst, const uint32_t *data, uint32_t dwords)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt7(&b, CP_MEM_WRITE, 2 + dwords);
   emit_qw(&b, dst);
   for (uint32_t i = 0; i < dwords; i++)
      emit(&b, data[i]);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_wait_mem_writes(uint32_t *out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt7(&b, CP_WAIT_MEM_WRITES, 0);
   emit_wfi(&b);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_wfi(uint32_t *out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_wfi(&b);
   return (uint32_t)(b.cur - b.start);
}

/* ---- Milestone 3: Graphics pipeline, state & draw emitters ---- */

static enum adreno_compare_func
vk_cmp_to_a5xx(uint32_t vk_op)
{
   switch (vk_op) {
   case 0: return FUNC_NEVER;
   case 1: return FUNC_LESS;
   case 2: return FUNC_EQUAL;
   case 3: return FUNC_LEQUAL;
   case 4: return FUNC_GREATER;
   case 5: return FUNC_NOTEQUAL;
   case 6: return FUNC_GEQUAL;
   case 7: return FUNC_ALWAYS;
   default: return FUNC_ALWAYS;
   }
}

static enum adreno_stencil_op
vk_stencil_to_a5xx(uint32_t vk_op)
{
   switch (vk_op) {
   case 0: return STENCIL_KEEP;
   case 1: return STENCIL_ZERO;
   case 2: return STENCIL_REPLACE;
   case 3: return STENCIL_INCR_CLAMP;
   case 4: return STENCIL_DECR_CLAMP;
   case 5: return STENCIL_INVERT;
   case 6: return STENCIL_INCR_WRAP;
   case 7: return STENCIL_DECR_WRAP;
   default: return STENCIL_KEEP;
   }
}

static enum adreno_rb_blend_factor
vk_blend_factor_to_a5xx(uint32_t f)
{
   switch (f) {
   case 0: return FACTOR_ZERO;
   case 1: return FACTOR_ONE;
   case 2: return FACTOR_SRC_COLOR;
   case 3: return FACTOR_ONE_MINUS_SRC_COLOR;
   case 4: return FACTOR_DST_COLOR;
   case 5: return FACTOR_ONE_MINUS_DST_COLOR;
   case 6: return FACTOR_SRC_ALPHA;
   case 7: return FACTOR_ONE_MINUS_SRC_ALPHA;
   case 8: return FACTOR_DST_ALPHA;
   case 9: return FACTOR_ONE_MINUS_DST_ALPHA;
   case 10: return FACTOR_CONSTANT_COLOR;
   case 11: return FACTOR_ONE_MINUS_CONSTANT_COLOR;
   case 12: return FACTOR_CONSTANT_ALPHA;
   case 13: return FACTOR_ONE_MINUS_CONSTANT_ALPHA;
   case 14: return FACTOR_SRC_ALPHA_SATURATE;
   case 15: return FACTOR_SRC1_COLOR;
   case 16: return FACTOR_ONE_MINUS_SRC1_COLOR;
   case 17: return FACTOR_SRC1_ALPHA;
   case 18: return FACTOR_ONE_MINUS_SRC1_ALPHA;
   default: return FACTOR_ONE;
   }
}

static enum a3xx_rb_blend_opcode
vk_blend_op_to_a5xx(uint32_t op)
{
   switch (op) {
   case 0: return BLEND_DST_PLUS_SRC;
   case 1: return BLEND_SRC_MINUS_DST;
   case 2: return BLEND_DST_MINUS_SRC;
   case 3: return BLEND_MIN_DST_SRC;
   case 4: return BLEND_MAX_DST_SRC;
   default: return BLEND_DST_PLUS_SRC;
   }
}

static enum a3xx_rop_code
vk_logic_op_to_a5xx(uint32_t op)
{
   switch (op) {
   case 0: return ROP_CLEAR;
   case 1: return ROP_AND;
   case 2: return ROP_AND_REVERSE;
   case 3: return ROP_COPY;
   case 4: return ROP_AND_INVERTED;
   case 5: return ROP_NOOP;
   case 6: return ROP_XOR;
   case 7: return ROP_OR;
   case 8: return ROP_NOR;
   case 9: return ROP_EQUIV;
   case 10: return ROP_INVERT;
   case 11: return ROP_OR_REVERSE;
   case 12: return ROP_COPY_INVERTED;
   case 13: return ROP_OR_INVERTED;
   case 14: return ROP_NAND;
   case 15: return ROP_SET;
   default: return ROP_COPY;
   }
}

static enum adreno_pa_su_sc_draw
vk_poly_mode_to_a5xx(uint32_t m)
{
   switch (m) {
   case 1: return PC_DRAW_LINES;
   case 2: return PC_DRAW_POINTS;
   default: return PC_DRAW_TRIANGLES;
   }
}

static enum pc_di_primtype
vk_topo_to_a5xx(uint32_t topo)
{
   switch (topo) {
   case 0: return DI_PT_POINTLIST;
   case 1: return DI_PT_LINELIST;
   case 2: return DI_PT_LINESTRIP;
   case 3: return DI_PT_TRILIST;
   case 4: return DI_PT_TRISTRIP;
   case 5: return DI_PT_TRIFAN;
   case 6: return DI_PT_LINE_ADJ;
   case 7: return DI_PT_LINESTRIP_ADJ;
   case 8: return DI_PT_TRI_ADJ;
   case 9: return DI_PT_TRISTRIP_ADJ;
   default: return DI_PT_TRILIST;
   }
}

static enum a5xx_tex_filter
vk_filter_to_a5xx(uint32_t f, bool aniso)
{
   if (f == 1)
      return aniso ? A5XX_TEX_ANISO : A5XX_TEX_LINEAR;
   return A5XX_TEX_NEAREST;
}

static enum a5xx_tex_clamp
vk_addr_to_a5xx(uint32_t mode, bool *needs_border)
{
   switch (mode) {
   case 0: return A5XX_TEX_REPEAT;
   case 1: return A5XX_TEX_MIRROR_REPEAT;
   case 2: return A5XX_TEX_CLAMP_TO_EDGE;
   case 3:
      *needs_border = true;
      return A5XX_TEX_CLAMP_TO_BORDER;
   case 4: return A5XX_TEX_MIRROR_CLAMP;
   default: return A5XX_TEX_REPEAT;
   }
}

static enum a5xx_tex_swiz
swiz_to_a5xx(unsigned char s)
{
   switch (s) {
   case PIPE_SWIZZLE_X: return A5XX_TEX_X;
   case PIPE_SWIZZLE_Y: return A5XX_TEX_Y;
   case PIPE_SWIZZLE_Z: return A5XX_TEX_Z;
   case PIPE_SWIZZLE_W: return A5XX_TEX_W;
   case PIPE_SWIZZLE_0: return A5XX_TEX_ZERO;
   case PIPE_SWIZZLE_1: return A5XX_TEX_ONE;
   default: return A5XX_TEX_X;
   }
}

uint32_t
tu_a5xx_hw_emit_window(uint32_t *out,
                       uint32_t x1, uint32_t y1,
                       uint32_t x2, uint32_t y2,
                       bool for_draw)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_bypass_window_impl(&b, x1, y1, x2, y2, for_draw);
   return (uint32_t)(b.cur - b.start);
}

static void
emit_mrt_impl(struct a5xx_buf *b,
              uint32_t nr_bufs,
              const struct tu_a5xx_hw_mrt *bufs,
              bool dual_src_blend,
              const struct tu_a5xx_hw_gmem_layout *gmem)
{
   uint8_t mrt_comp[8] = {0};

   for (uint32_t i = 0; i < 8; i++) {
      enum a5xx_color_fmt fmt = 0;
      enum a5xx_tile_mode tile_mode = gmem ? TILE5_2 : TILE5_LINEAR;
      enum a3xx_color_swap swap = WZYX;
      bool srgb = false, sint = false, is_uint = false;
      uint32_t stride = 0, size = 0;
      uint64_t addr = 0;

      if (i < nr_bufs && bufs[i].valid) {
         fmt = a5xx_pipe2color(bufs[i].format);
         srgb = util_format_is_srgb(bufs[i].format);
         sint = util_format_is_pure_sint(bufs[i].format);
         is_uint = util_format_is_pure_uint(bufs[i].format);
         if (gmem) {
            tile_mode = TILE5_2;
            swap = bufs[i].tile_mode ? WZYX : a5xx_pipe2swap(bufs[i].format);
            stride = gmem->bin_w * gmem->cbuf_cpp[i];
            size = stride * gmem->bin_h;
            addr = gmem->cbuf_base[i];
         } else {
            tile_mode = (enum a5xx_tile_mode)bufs[i].tile_mode;
            swap = tile_mode ? WZYX : a5xx_pipe2swap(bufs[i].format);
            stride = bufs[i].stride;
            size = bufs[i].layer_stride;
            addr = bufs[i].iova;
         }
         mrt_comp[i] = 0xf;
      }

      emit_pkt4(b, REG_A5XX_RB_MRT_BUF_INFO(i), 5);
      emit(b, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(fmt) |
              A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(tile_mode) |
              A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(swap) |
              COND(gmem != NULL, 0x800) |
              COND(srgb, A5XX_RB_MRT_BUF_INFO_COLOR_SRGB));
      emit(b, A5XX_RB_MRT_PITCH(stride));
      emit(b, A5XX_RB_MRT_ARRAY_PITCH(size));
      emit_qw(b, addr);

      emit_reg(b, REG_A5XX_SP_FS_MRT_REG(i),
               A5XX_SP_FS_MRT_REG_COLOR_FORMAT(fmt) |
               COND(sint, A5XX_SP_FS_MRT_REG_COLOR_SINT) |
               COND(is_uint, A5XX_SP_FS_MRT_REG_COLOR_UINT) |
               COND(srgb, A5XX_SP_FS_MRT_REG_COLOR_SRGB));

      emit_pkt4(b, REG_A5XX_RB_MRT_FLAG_BUFFER(i), 4);
      emit(b, 0x0);
      emit(b, 0x0);
      emit(b, A5XX_RB_MRT_FLAG_BUFFER_PITCH(0));
      emit(b, A5XX_RB_MRT_FLAG_BUFFER_ARRAY_PITCH(0));
   }

   if (dual_src_blend)
      mrt_comp[1] = 0xf;

   emit_reg(b, REG_A5XX_RB_RENDER_COMPONENTS,
            A5XX_RB_RENDER_COMPONENTS_RT0(mrt_comp[0]) |
            A5XX_RB_RENDER_COMPONENTS_RT1(mrt_comp[1]) |
            A5XX_RB_RENDER_COMPONENTS_RT2(mrt_comp[2]) |
            A5XX_RB_RENDER_COMPONENTS_RT3(mrt_comp[3]) |
            A5XX_RB_RENDER_COMPONENTS_RT4(mrt_comp[4]) |
            A5XX_RB_RENDER_COMPONENTS_RT5(mrt_comp[5]) |
            A5XX_RB_RENDER_COMPONENTS_RT6(mrt_comp[6]) |
            A5XX_RB_RENDER_COMPONENTS_RT7(mrt_comp[7]));
}

uint32_t
tu_a5xx_hw_emit_mrt(uint32_t *out,
                    uint32_t nr_bufs,
                    const struct tu_a5xx_hw_mrt *bufs,
                    bool dual_src_blend)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_mrt_impl(&b, nr_bufs, bufs, dual_src_blend, NULL);
   return (uint32_t)(b.cur - b.start);
}

static void
emit_zs_impl(struct a5xx_buf *b,
             const struct tu_a5xx_hw_zs *zs,
             const struct tu_a5xx_hw_gmem_layout *gmem)
{
   if (zs && zs->valid) {
      const enum a5xx_depth_format dfmt = a5xx_pipe2depth(zs->format);
      uint32_t stride, size;
      uint64_t addr;
      if (gmem) {
         stride = gmem->bin_w * gmem->zsbuf_cpp;
         size = stride * gmem->bin_h;
         addr = gmem->zsbuf_base;
      } else {
         stride = zs->stride;
         size = zs->layer_stride;
         addr = zs->iova;
      }

      emit_pkt4(b, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
      emit(b, A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT(dfmt));
      emit_qw(b, addr);
      emit(b, A5XX_RB_DEPTH_BUFFER_PITCH(stride));
      emit(b, A5XX_RB_DEPTH_BUFFER_ARRAY_PITCH(size));

      emit_reg(b, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO,
               A5XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT(dfmt));

      emit_pkt4(b, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE, 3);
      emit(b, 0x0); emit(b, 0x0); emit(b, 0x0);

      if (gmem && zs->lrz_iova && zs->lrz_pitch) {
         emit_pkt4(b, REG_A5XX_GRAS_LRZ_BUFFER_BASE, 3);
         emit_qw(b, zs->lrz_iova + 0x1000);
         emit(b, A5XX_GRAS_LRZ_BUFFER_PITCH(zs->lrz_pitch));
         emit_pkt4(b, REG_A5XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE, 2);
         emit_qw(b, zs->lrz_iova);
      } else {
         emit_pkt4(b, REG_A5XX_GRAS_LRZ_BUFFER_BASE, 3);
         emit(b, 0x0); emit(b, 0x0); emit(b, 0x0);
         emit_pkt4(b, REG_A5XX_GRAS_LRZ_FAST_CLEAR_BUFFER_BASE, 2);
         emit(b, 0x0); emit(b, 0x0);
      }
   } else {
      emit_pkt4(b, REG_A5XX_RB_DEPTH_BUFFER_INFO, 5);
      emit(b, A5XX_RB_DEPTH_BUFFER_INFO_DEPTH_FORMAT(DEPTH5_NONE));
      emit(b, 0x0); emit(b, 0x0); emit(b, 0x0); emit(b, 0x0);

      emit_reg(b, REG_A5XX_GRAS_SU_DEPTH_BUFFER_INFO,
               A5XX_GRAS_SU_DEPTH_BUFFER_INFO_DEPTH_FORMAT(DEPTH5_NONE));

      emit_pkt4(b, REG_A5XX_RB_DEPTH_FLAG_BUFFER_BASE, 3);
      emit(b, 0x0); emit(b, 0x0); emit(b, 0x0);
   }
   emit_reg(b, REG_A5XX_RB_STENCIL_INFO, 0x0);
}

uint32_t
tu_a5xx_hw_emit_zs(uint32_t *out, const struct tu_a5xx_hw_zs *zs)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_zs_impl(&b, zs, NULL);
   return (uint32_t)(b.cur - b.start);
}

static void
emit_shader_load(struct a5xx_buf *b, enum a4xx_state_block sb,
                 uint64_t iova, uint32_t instrlen)
{
   emit_pkt7(b, CP_LOAD_STATE4, 3);
   emit(b, CP_LOAD_STATE4_0_DST_OFF(0) |
           CP_LOAD_STATE4_0_STATE_SRC(SS4_INDIRECT) |
           CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
           CP_LOAD_STATE4_0_NUM_UNIT(instrlen));
   emit(b, CP_LOAD_STATE4_1_EXT_SRC_ADDR((uint32_t)(iova & ~0x3u)) |
           CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER));
   emit(b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI((uint32_t)(iova >> 32)));
}

static void
emit_shader_obj(struct a5xx_buf *b, uint16_t reg,
                uint64_t iova, uint64_t pvt_iova,
                uint32_t per_fiber, uint32_t per_sp)
{
   emit_pkt4(b, reg, 6);
   emit_qw(b, iova);
   emit(b, A5XX_SP_VS_PVT_MEM_PARAM_MEMSIZEPERITEM(per_fiber) |
           A5XX_SP_VS_PVT_MEM_PARAM_HWSTACKOFFSET(per_sp));
   emit_qw(b, pvt_iova);
   emit(b, A5XX_SP_VS_PVT_MEM_SIZE_TOTALPVTMEMSIZE(per_sp));
}

uint32_t
tu_a5xx_hw_emit_program_ex(uint32_t *out,
                           const struct tu_a5xx_hw_prog *prog,
                           bool binning)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const struct tu_a5xx_hw_stage_vs *vs = &prog->vs;
   const struct tu_a5xx_hw_stage_fs *fs = &prog->fs;

   uint32_t vs_instrlen = vs->instrlen;
   uint32_t fs_instrlen = binning ? 0 : fs->instrlen;
   uint32_t fs_constlen = binning ? 0 : fs->constlen;
   if (vs_instrlen + fs_instrlen > 64) {
      if (fs_instrlen < 64)
         vs_instrlen = 0;
      else if (vs_instrlen < 64)
         fs_instrlen = 0;
      else
         vs_instrlen = fs_instrlen = 0;
   }

   const uint32_t vs_constoff = 0;
   const uint32_t fs_constoff = vs->constlen;
   const uint32_t vs_instroff = 0;
   const uint32_t fs_instroff = 64 - fs_instrlen;
   const enum a3xx_threadsize fssz =
      (!binning && fs->double_threadsize) ? FOUR_QUADS : TWO_QUADS;

   emit_pkt4(&b, REG_A5XX_HLSQ_VS_CONFIG, 5);
   emit(&b, A5XX_HLSQ_VS_CONFIG_CONSTOBJECTOFFSET(vs_constoff) |
            A5XX_HLSQ_VS_CONFIG_SHADEROBJOFFSET(vs_instroff) |
            A5XX_HLSQ_VS_CONFIG_ENABLED);
   emit(&b, A5XX_HLSQ_FS_CONFIG_CONSTOBJECTOFFSET(fs_constoff) |
            A5XX_HLSQ_FS_CONFIG_SHADEROBJOFFSET(fs_instroff) |
            A5XX_HLSQ_FS_CONFIG_ENABLED);
   emit(&b, A5XX_HLSQ_HS_CONFIG_CONSTOBJECTOFFSET(fs_constoff + fs_constlen) |
            A5XX_HLSQ_HS_CONFIG_SHADEROBJOFFSET(fs_instroff));
   emit(&b, A5XX_HLSQ_DS_CONFIG_CONSTOBJECTOFFSET(fs_constoff + fs_constlen) |
            A5XX_HLSQ_DS_CONFIG_SHADEROBJOFFSET(fs_instroff));
   emit(&b, A5XX_HLSQ_GS_CONFIG_CONSTOBJECTOFFSET(fs_constoff + fs_constlen) |
            A5XX_HLSQ_GS_CONFIG_SHADEROBJOFFSET(fs_instroff));

   emit_reg(&b, REG_A5XX_HLSQ_CS_CONFIG, 0x0);

   emit_pkt4(&b, REG_A5XX_HLSQ_VS_CNTL, 5);
   emit(&b, A5XX_HLSQ_VS_CNTL_INSTRLEN(vs_instrlen) |
            COND(vs->has_ssbo, A5XX_HLSQ_VS_CNTL_SSBO_ENABLE));
   emit(&b, A5XX_HLSQ_FS_CNTL_INSTRLEN(fs_instrlen) |
            COND(!binning && fs->has_ssbo, A5XX_HLSQ_FS_CNTL_SSBO_ENABLE));
   emit(&b, 0x0);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_pkt4(&b, REG_A5XX_SP_VS_CONFIG, 5);
   emit(&b, A5XX_SP_VS_CONFIG_CONSTOBJECTOFFSET(vs_constoff) |
            A5XX_SP_VS_CONFIG_SHADEROBJOFFSET(vs_instroff) |
            A5XX_SP_VS_CONFIG_ENABLED);
   emit(&b, A5XX_SP_FS_CONFIG_CONSTOBJECTOFFSET(fs_constoff) |
            A5XX_SP_FS_CONFIG_SHADEROBJOFFSET(fs_instroff) |
            A5XX_SP_FS_CONFIG_ENABLED);
   emit(&b, A5XX_SP_HS_CONFIG_CONSTOBJECTOFFSET(fs_constoff + fs_constlen) |
            A5XX_SP_HS_CONFIG_SHADEROBJOFFSET(fs_instroff));
   emit(&b, A5XX_SP_DS_CONFIG_CONSTOBJECTOFFSET(fs_constoff + fs_constlen) |
            A5XX_SP_DS_CONFIG_SHADEROBJOFFSET(fs_instroff));
   emit(&b, A5XX_SP_GS_CONFIG_CONSTOBJECTOFFSET(fs_constoff + fs_constlen) |
            A5XX_SP_GS_CONFIG_SHADEROBJOFFSET(fs_instroff));

   emit_reg(&b, REG_A5XX_SP_CS_CONFIG, 0x0);

   emit_pkt4(&b, REG_A5XX_HLSQ_VS_CONSTLEN, 2);
   emit(&b, vs->constlen);
   emit(&b, vs_instrlen);
   emit_pkt4(&b, REG_A5XX_HLSQ_FS_CONSTLEN, 2);
   emit(&b, fs_constlen);
   emit(&b, fs_instrlen);
   emit_pkt4(&b, REG_A5XX_HLSQ_HS_CONSTLEN, 2);
   emit(&b, 0); emit(&b, 0);
   emit_pkt4(&b, REG_A5XX_HLSQ_DS_CONSTLEN, 2);
   emit(&b, 0); emit(&b, 0);
   emit_pkt4(&b, REG_A5XX_HLSQ_GS_CONSTLEN, 2);
   emit(&b, 0); emit(&b, 0);
   emit_pkt4(&b, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
   emit(&b, 0); emit(&b, 0);

   emit_reg(&b, REG_A5XX_SP_VS_CTRL_REG0,
            A5XX_SP_VS_CTRL_REG0_HALFREGFOOTPRINT(vs->max_half_reg + 1) |
            A5XX_SP_VS_CTRL_REG0_FULLREGFOOTPRINT(vs->max_reg + 1) |
            COND(vs_instrlen != 0, A5XX_SP_VS_CTRL_REG0_BUFFER) |
            0x2 |
            A5XX_SP_VS_CTRL_REG0_BRANCHSTACK(vs->branchstack) |
            COND(vs->need_pixlod, A5XX_SP_VS_CTRL_REG0_PIXLODENABLE));

   emit_pkt4(&b, REG_A5XX_VPC_VAR_DISABLE(0), 4);
   emit(&b, ~prog->varmask[0]);
   emit(&b, ~prog->varmask[1]);
   emit(&b, ~prog->varmask[2]);
   emit(&b, ~prog->varmask[3]);

   for (uint32_t i = 0, j = 0; i < 16 && j < prog->var_cnt; i++) {
      uint32_t reg = 0;
      reg |= A5XX_SP_VS_OUT_REG_A_REGID(prog->var[j].regid);
      reg |= A5XX_SP_VS_OUT_REG_A_COMPMASK(prog->var[j].compmask);
      j++;
      if (j < prog->var_cnt) {
         reg |= A5XX_SP_VS_OUT_REG_B_REGID(prog->var[j].regid);
         reg |= A5XX_SP_VS_OUT_REG_B_COMPMASK(prog->var[j].compmask);
         j++;
      }
      emit_reg(&b, REG_A5XX_SP_VS_OUT_REG(i), reg);
   }

   for (uint32_t i = 0, j = 0; i < 8 && j < prog->var_cnt; i++) {
      uint32_t reg = 0;
      reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC0(prog->var[j++].loc);
      if (j < prog->var_cnt)
         reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC1(prog->var[j++].loc);
      if (j < prog->var_cnt)
         reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC2(prog->var[j++].loc);
      if (j < prog->var_cnt)
         reg |= A5XX_SP_VS_VPC_DST_REG_OUTLOC3(prog->var[j++].loc);
      emit_reg(&b, REG_A5XX_SP_VS_VPC_DST_REG(i), reg);
   }

   emit_shader_obj(&b, REG_A5XX_SP_VS_OBJ_START,
                   vs->iova, vs->pvtmem_iova,
                   vs->pvtmem_per_fiber, vs->pvtmem_per_sp);
   if (vs_instrlen)
      emit_shader_load(&b, SB4_VS_SHADER, vs->iova, vs_instrlen);

   emit_reg(&b, REG_A5XX_PC_PRIM_VTX_CNTL,
            COND(vs->writes_psize, A5XX_PC_PRIM_VTX_CNTL_PSIZE));
   emit_reg(&b, REG_A5XX_SP_PRIMITIVE_CNTL,
            A5XX_SP_PRIMITIVE_CNTL_VSOUT(prog->var_cnt));
   emit_reg(&b, REG_A5XX_VPC_CNTL_0,
            A5XX_VPC_CNTL_0_STRIDE_IN_VPC(prog->max_loc) |
            COND(!binning && fs->total_in_gt0, A5XX_VPC_CNTL_0_VARYING) |
            0x10000);

   emit_shader_obj(&b, REG_A5XX_SP_FS_OBJ_START,
                   fs->iova, binning ? 0 : fs->pvtmem_iova,
                   binning ? 0 : fs->pvtmem_per_fiber,
                   binning ? 0 : fs->pvtmem_per_sp);

   const uint32_t zwcoord_regid =
      (!binning && A5XX_VALIDREG(fs->coord_regid)) ? (fs->coord_regid + 2) : A5XX_REGID_EMPTY;
   const bool need_lin_pix = !binning &&
      (fs->fragcoord_compmask != 0 || fs->frag_face ||
       A5XX_VALIDREG(fs->ij_regid[6]) || A5XX_VALIDREG(fs->ij_regid[1]));

   emit_pkt4(&b, REG_A5XX_HLSQ_CONTROL_0_REG, 5);
   emit(&b, A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(fssz) |
            A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(TWO_QUADS) |
            0x00000880);
   emit(&b, A5XX_HLSQ_CONTROL_1_REG_PRIMALLOCTHRESHOLD(63));
   if (binning) {
      emit(&b, A5XX_HLSQ_CONTROL_2_REG_FACEREGID(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_2_REG_SAMPLEID(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_2_REG_SAMPLEMASK(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_2_REG_CENTERRHW(A5XX_REGID_EMPTY));
      emit(&b, A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_CENTROID(A5XX_REGID_EMPTY));
      emit(&b, A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE(A5XX_REGID_EMPTY) |
               A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE(A5XX_REGID_EMPTY));
      emit_reg(&b, REG_A5XX_SP_FS_CTRL_REG0,
               0x40002 |
               A5XX_SP_FS_CTRL_REG0_THREADSIZE(fssz) |
               A5XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(1) |
               A5XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(1));
   } else {
      emit(&b, A5XX_HLSQ_CONTROL_2_REG_FACEREGID(fs->face_regid) |
               A5XX_HLSQ_CONTROL_2_REG_SAMPLEID(fs->samp_id_regid) |
               A5XX_HLSQ_CONTROL_2_REG_SAMPLEMASK(fs->samp_mask_regid) |
               A5XX_HLSQ_CONTROL_2_REG_CENTERRHW(fs->ij_regid[6]));
      emit(&b, A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_PIXEL(fs->ij_regid[0]) |
               A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_PIXEL(fs->ij_regid[1]) |
               A5XX_HLSQ_CONTROL_3_REG_IJ_PERSP_CENTROID(fs->ij_regid[2]) |
               A5XX_HLSQ_CONTROL_3_REG_IJ_LINEAR_CENTROID(fs->ij_regid[3]));
      emit(&b, A5XX_HLSQ_CONTROL_4_REG_XYCOORDREGID(fs->coord_regid) |
               A5XX_HLSQ_CONTROL_4_REG_ZWCOORDREGID(zwcoord_regid) |
               A5XX_HLSQ_CONTROL_4_REG_IJ_PERSP_SAMPLE(fs->ij_regid[4]) |
               A5XX_HLSQ_CONTROL_4_REG_IJ_LINEAR_SAMPLE(fs->ij_regid[5]));
      emit_reg(&b, REG_A5XX_SP_FS_CTRL_REG0,
               COND(fs->total_in_gt0, A5XX_SP_FS_CTRL_REG0_VARYING) |
               0x40002 |
               COND(fs_instrlen != 0, A5XX_SP_FS_CTRL_REG0_BUFFER) |
               A5XX_SP_FS_CTRL_REG0_THREADSIZE(fssz) |
               A5XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(fs->max_half_reg + 1) |
               A5XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(fs->max_reg + 1) |
               A5XX_SP_FS_CTRL_REG0_BRANCHSTACK(fs->branchstack) |
               COND(fs->need_pixlod, A5XX_SP_FS_CTRL_REG0_PIXLODENABLE));
   }

   emit_reg(&b, REG_A5XX_HLSQ_UPDATE_CNTL, 0x020fffff);
   emit_reg(&b, REG_A5XX_VPC_GS_SIV_CNTL, 0x0000ffff);
   emit_reg(&b, REG_A5XX_SP_SP_CNTL, 0x00000010);

   if (binning) {
      emit_reg(&b, REG_A5XX_GRAS_CNTL, 0x0);
      emit_pkt4(&b, REG_A5XX_RB_RENDER_CONTROL0, 2);
      emit(&b, 0x0);
      emit(&b, 0x0);
      emit_pkt4(&b, REG_A5XX_SP_FS_OUTPUT_REG(0), 8);
      for (uint32_t i = 0; i < 8; i++)
         emit(&b, A5XX_SP_FS_OUTPUT_REG_REGID(A5XX_REGID_EMPTY));
   } else {
      emit_reg(&b, REG_A5XX_GRAS_CNTL,
               COND(A5XX_VALIDREG(fs->ij_regid[0]), A5XX_GRAS_CNTL_IJ_PERSP_PIXEL) |
               COND(A5XX_VALIDREG(fs->ij_regid[2]), A5XX_GRAS_CNTL_IJ_PERSP_CENTROID) |
               COND(A5XX_VALIDREG(fs->ij_regid[4]), A5XX_GRAS_CNTL_IJ_PERSP_SAMPLE) |
               COND(need_lin_pix, A5XX_GRAS_CNTL_IJ_LINEAR_PIXEL) |
               COND(A5XX_VALIDREG(fs->ij_regid[3]), A5XX_GRAS_CNTL_IJ_LINEAR_CENTROID) |
               COND(A5XX_VALIDREG(fs->ij_regid[5]), A5XX_GRAS_CNTL_IJ_LINEAR_SAMPLE) |
               COND(fs->fragcoord_compmask != 0,
                    A5XX_GRAS_CNTL_COORD_MASK(fs->fragcoord_compmask)));

      emit_pkt4(&b, REG_A5XX_RB_RENDER_CONTROL0, 2);
      emit(&b, COND(A5XX_VALIDREG(fs->ij_regid[0]), A5XX_RB_RENDER_CONTROL0_IJ_PERSP_PIXEL) |
               COND(A5XX_VALIDREG(fs->ij_regid[2]), A5XX_RB_RENDER_CONTROL0_IJ_PERSP_CENTROID) |
               COND(A5XX_VALIDREG(fs->ij_regid[4]), A5XX_RB_RENDER_CONTROL0_IJ_PERSP_SAMPLE) |
               COND(need_lin_pix, A5XX_RB_RENDER_CONTROL0_IJ_LINEAR_PIXEL) |
               COND(A5XX_VALIDREG(fs->ij_regid[3]), A5XX_RB_RENDER_CONTROL0_IJ_LINEAR_CENTROID) |
               COND(A5XX_VALIDREG(fs->ij_regid[5]), A5XX_RB_RENDER_CONTROL0_IJ_LINEAR_SAMPLE) |
               COND(fs->fragcoord_compmask != 0,
                    A5XX_RB_RENDER_CONTROL0_COORD_MASK(fs->fragcoord_compmask)));
      emit(&b, COND(A5XX_VALIDREG(fs->samp_mask_regid), A5XX_RB_RENDER_CONTROL1_SAMPLEMASK) |
               COND(fs->frag_face, A5XX_RB_RENDER_CONTROL1_FACENESS) |
               COND(A5XX_VALIDREG(fs->samp_id_regid), A5XX_RB_RENDER_CONTROL1_SAMPLEID) |
               COND(A5XX_VALIDREG(fs->ij_regid[6]), A5XX_RB_RENDER_CONTROL1_CENTERRHW) |
               COND(fs->sample_shading, A5XX_RB_RENDER_CONTROL1_SAMPLEMODE(3)));

      emit_pkt4(&b, REG_A5XX_SP_FS_OUTPUT_REG(0), 8);
      for (uint32_t i = 0; i < 8; i++) {
         emit(&b, A5XX_SP_FS_OUTPUT_REG_REGID(fs->color_regid[i]) |
                  COND(fs->color_regid[i] & A5XX_HALF_REG_ID,
                       A5XX_SP_FS_OUTPUT_REG_HALF_PRECISION));
      }
   }

   emit_reg(&b, REG_A5XX_VPC_PACK,
            A5XX_VPC_PACK_NUMNONPOSVAR(prog->pos_loc) |
            A5XX_VPC_PACK_PSIZELOC(prog->psize_loc));

   emit_pkt4(&b, REG_A5XX_VPC_VARYING_INTERP_MODE(0), 8);
   for (uint32_t i = 0; i < 8; i++)
      emit(&b, binning ? 0x0 : fs->vinterp[i]);
   emit_pkt4(&b, REG_A5XX_VPC_VARYING_PS_REPL_MODE(0), 8);
   for (uint32_t i = 0; i < 8; i++)
      emit(&b, binning ? 0x0 : fs->vpsrepl[i]);

   const uint8_t clip_cull = vs->clip_mask | vs->cull_mask;
   emit_reg(&b, REG_A5XX_GRAS_VS_CL_CNTL,
            A5XX_GRAS_VS_CL_CNTL_CLIP_MASK(vs->clip_mask) |
            A5XX_GRAS_VS_CL_CNTL_CULL_MASK(vs->cull_mask));
   emit_reg(&b, REG_A5XX_VPC_CLIP_CNTL,
            A5XX_VPC_CLIP_CNTL_CLIP_MASK(clip_cull) |
            A5XX_VPC_CLIP_CNTL_CLIP_DIST_03_LOC(prog->clip0_loc) |
            A5XX_VPC_CLIP_CNTL_CLIP_DIST_47_LOC(prog->clip1_loc));
   emit_reg(&b, REG_A5XX_PC_CLIP_CNTL,
            A5XX_PC_CLIP_CNTL_CLIP_MASK(vs->clip_mask));

   if (fs_instrlen)
      emit_shader_load(&b, SB4_FS_SHADER, fs->iova, fs_instrlen);

   emit_pkt4(&b, REG_A5XX_VFD_CONTROL_1, 5);
   emit(&b, A5XX_VFD_CONTROL_1_REGID4VTX(vs->vertex_regid) |
            A5XX_VFD_CONTROL_1_REGID4INST(vs->instance_regid) | 0xfc0000);
   emit(&b, 0x0000fcfc);
   emit(&b, 0x0000fcfc);
   emit(&b, 0x000000fc);
   emit(&b, 0x00000000);

   uint32_t nr = (binning || prog->rasterizer_discard) ? 0 : prog->nr_cbufs;
   bool dual = false;
   if (!binning && !prog->rasterizer_discard && fs->dual_src_blend) {
      nr = 2;
      dual = true;
   }
   /* gl_SampleMask is a multisample-only op; ignore it on single-sample (matches fd5_emit.c). */
   const uint32_t smask_regid = A5XX_REGID_EMPTY;
   const bool writes_smask = false;
   emit_reg(&b, REG_A5XX_RB_FS_OUTPUT_CNTL,
            A5XX_RB_FS_OUTPUT_CNTL_MRT(nr) |
            COND(dual, A5XX_RB_FS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE) |
            COND(!binning && fs->writes_pos, A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_Z) |
            COND(!binning && writes_smask, A5XX_RB_FS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK));
   emit_reg(&b, REG_A5XX_SP_FS_OUTPUT_CNTL,
            A5XX_SP_FS_OUTPUT_CNTL_MRT(nr) |
            COND(dual, A5XX_SP_FS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE) |
            A5XX_SP_FS_OUTPUT_CNTL_DEPTH_REGID(binning ? A5XX_REGID_EMPTY : fs->posz_regid) |
            A5XX_SP_FS_OUTPUT_CNTL_SAMPLEMASK_REGID(smask_regid));

   const bool fragz = !binning && (fs->no_earlyz || fs->has_kill || fs->writes_pos);
   emit_reg(&b, REG_A5XX_RB_DEPTH_PLANE_CNTL,
            COND(fragz, A5XX_RB_DEPTH_PLANE_CNTL_FRAG_WRITES_Z) |
            COND(fragz && fs->fragcoord_compmask != 0,
                 A5XX_RB_DEPTH_PLANE_CNTL_UNK1));
   emit_reg(&b, REG_A5XX_GRAS_SU_DEPTH_PLANE_CNTL,
            COND(fragz, A5XX_GRAS_SU_DEPTH_PLANE_CNTL_FRAG_WRITES_Z) |
            COND(fragz && fs->fragcoord_compmask != 0,
                 A5XX_GRAS_SU_DEPTH_PLANE_CNTL_UNK1));

   emit_reg(&b, REG_A5XX_VPC_SO_OVERRIDE, 0x0);

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_program(uint32_t *out, const struct tu_a5xx_hw_prog *prog)
{
   return tu_a5xx_hw_emit_program_ex(out, prog, false);
}

uint32_t
tu_a5xx_hw_emit_vtx_bufs(uint32_t *out,
                         uint32_t count,
                         const struct tu_a5xx_hw_vtx_attr *attrs)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   uint32_t emitted = 0;

   for (uint32_t i = 0; i < count; i++) {
      const struct tu_a5xx_hw_vtx_attr *a = &attrs[i];
      const enum a5xx_vtx_fmt fmt = a5xx_pipe2vtx(a->format);
      if (fmt == VFMT5_NONE) {
         static enum pipe_format warned_vtx[16];
         static uint32_t warned_vtx_cnt = 0;
         bool seen = false;
         for (uint32_t w = 0; w < warned_vtx_cnt; w++) {
            if (warned_vtx[w] == a->format) { seen = true; break; }
         }
         if (!seen && warned_vtx_cnt < 16) {
            warned_vtx[warned_vtx_cnt++] = a->format;
            mesa_loge("tu-a5xx: unsupported vertex format %s", util_format_name(a->format));
         }
         continue;
      }
      const bool is_int = util_format_is_pure_integer(a->format);

      emit_pkt4(&b, REG_A5XX_VFD_FETCH(emitted), 4);
      emit_qw(&b, a->iova);
      emit(&b, a->size);
      emit(&b, a->stride);

      emit_pkt4(&b, REG_A5XX_VFD_DECODE(emitted), 2);
      emit(&b, A5XX_VFD_DECODE_INSTR_IDX(emitted) |
               A5XX_VFD_DECODE_INSTR_FORMAT(fmt) |
               COND(a->divisor != 0, A5XX_VFD_DECODE_INSTR_INSTANCED) |
               A5XX_VFD_DECODE_INSTR_SWAP(a5xx_pipe2swap(a->format)) |
               A5XX_VFD_DECODE_INSTR_UNK30 |
               COND(!is_int, A5XX_VFD_DECODE_INSTR_FLOAT));
      emit(&b, MAX2(1u, a->divisor));

      emit_reg(&b, REG_A5XX_VFD_DEST_CNTL(emitted),
               A5XX_VFD_DEST_CNTL_INSTR_WRITEMASK(a->compmask) |
               A5XX_VFD_DEST_CNTL_INSTR_REGID(a->regid));
      emitted++;
   }

   emit_reg(&b, REG_A5XX_VFD_CONTROL_0, A5XX_VFD_CONTROL_0_VTXCNT(emitted));
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_rast(uint32_t *out,
                     const struct tu_a5xx_hw_rast *r,
                     uint32_t max_loc,
                     bool prim_restart)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   uint32_t su_cntl = A5XX_GRAS_SU_CNTL_LINEHALFWIDTH(r->line_width / 2.0f) |
                      A5XX_GRAS_SU_CNTL_LINE_MODE(BRESENHAM);
   if (r->cull_front)
      su_cntl |= A5XX_GRAS_SU_CNTL_CULL_FRONT;
   if (r->cull_back)
      su_cntl |= A5XX_GRAS_SU_CNTL_CULL_BACK;
   if (!r->front_ccw)
      su_cntl |= A5XX_GRAS_SU_CNTL_FRONT_CW;
   if (r->depth_bias_enable)
      su_cntl |= A5XX_GRAS_SU_CNTL_POLY_OFFSET;

   uint32_t pc_rast =
      A5XX_PC_RASTER_CNTL_POLYMODE_FRONT_PTYPE(vk_poly_mode_to_a5xx(r->fill_front)) |
      A5XX_PC_RASTER_CNTL_POLYMODE_BACK_PTYPE(vk_poly_mode_to_a5xx(r->fill_back));
   if (r->fill_front != 0 || r->fill_back != 0)
      pc_rast |= A5XX_PC_RASTER_CNTL_POLYMODE_ENABLE;

   uint32_t cl_cntl = 0;
   if (r->depth_clamp) {
      cl_cntl |= A5XX_GRAS_CL_CNTL_ZNEAR_CLIP_DISABLE |
                 A5XX_GRAS_CL_CNTL_ZFAR_CLIP_DISABLE |
                 A5XX_GRAS_CL_CNTL_Z_CLAMP_ENABLE;
   }
   if (r->clip_halfz)
      cl_cntl |= A5XX_GRAS_CL_CNTL_ZERO_GB_SCALE_Z;

   emit_reg(&b, REG_A5XX_GRAS_SU_CNTL, su_cntl);
   emit_pkt4(&b, REG_A5XX_GRAS_SU_POINT_MINMAX, 2);
   emit(&b, A5XX_GRAS_SU_POINT_MINMAX_MIN(1.0f) |
            A5XX_GRAS_SU_POINT_MINMAX_MAX(4092.0f));
   emit(&b, A5XX_GRAS_SU_POINT_SIZE(1.0f));

   emit_pkt4(&b, REG_A5XX_GRAS_SU_POLY_OFFSET_SCALE, 3);
   emit(&b, A5XX_GRAS_SU_POLY_OFFSET_SCALE(r->depth_bias_slope));
   emit(&b, A5XX_GRAS_SU_POLY_OFFSET_OFFSET(r->depth_bias_constant));
   emit(&b, A5XX_GRAS_SU_POLY_OFFSET_OFFSET_CLAMP(r->depth_bias_clamp));

   emit_reg(&b, REG_A5XX_PC_RASTER_CNTL, pc_rast);
   emit_reg(&b, REG_A5XX_GRAS_CL_CNTL, cl_cntl);

   emit_reg(&b, REG_A5XX_PC_PRIMITIVE_CNTL,
            COND(r->provoking_last, A5XX_PC_PRIMITIVE_CNTL_PROVOKING_VTX_LAST) |
            A5XX_PC_PRIMITIVE_CNTL_STRIDE_IN_VPC(max_loc) |
            COND(prim_restart, A5XX_PC_PRIMITIVE_CNTL_PRIMITIVE_RESTART));

   return (uint32_t)(b.cur - b.start);
}

static bool
a5xx_factor_is_dual(uint32_t f)
{
   return f >= 15 && f <= 18; /* VK_BLEND_FACTOR_{SRC1,ONE_MINUS_SRC1}_{COLOR,ALPHA} */
}

uint32_t
tu_a5xx_hw_emit_blend(uint32_t *out,
                      const struct tu_a5xx_hw_blend *bl,
                      const enum pipe_format *rt_fmts)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const enum a3xx_rop_code rop =
      bl->logic_op_enable ? vk_logic_op_to_a5xx(bl->logic_op) : ROP_COPY;
   uint32_t mrt_blend = 0;
   const bool dual_src_blend =
      bl->rt_count > 0 && bl->rt[0].blend_enable &&
      (a5xx_factor_is_dual(bl->rt[0].rgb_src) ||
       a5xx_factor_is_dual(bl->rt[0].rgb_dst) ||
       a5xx_factor_is_dual(bl->rt[0].alpha_src) ||
       a5xx_factor_is_dual(bl->rt[0].alpha_dst));

   for (uint32_t i = 0; i < 8; i++) {
      const struct tu_a5xx_hw_rt_blend *rt =
         (i < bl->rt_count) ? &bl->rt[i] : (bl->rt_count ? &bl->rt[0] : NULL);
      const enum pipe_format pfmt = rt_fmts ? rt_fmts[i] : PIPE_FORMAT_NONE;
      const bool is_int = pfmt != PIPE_FORMAT_NONE && util_format_is_pure_integer(pfmt);
      const bool has_alpha = pfmt == PIPE_FORMAT_NONE || util_format_has_alpha(pfmt);

      uint32_t control = A5XX_RB_MRT_CONTROL_ROP_CODE(rop) |
                         COND(bl->logic_op_enable, A5XX_RB_MRT_CONTROL_ROP_ENABLE) |
                         A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE(rt ? rt->write_mask : 0xf);
      uint32_t blend_ctrl = 0;

      if (rt && rt->blend_enable && !is_int) {
         control |= A5XX_RB_MRT_CONTROL_BLEND |
                    COND(has_alpha, A5XX_RB_MRT_CONTROL_BLEND2);
         blend_ctrl =
            A5XX_RB_MRT_BLEND_CONTROL_RGB_SRC_FACTOR(vk_blend_factor_to_a5xx(rt->rgb_src)) |
            A5XX_RB_MRT_BLEND_CONTROL_RGB_BLEND_OPCODE(vk_blend_op_to_a5xx(rt->rgb_op)) |
            A5XX_RB_MRT_BLEND_CONTROL_RGB_DEST_FACTOR(vk_blend_factor_to_a5xx(rt->rgb_dst)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_SRC_FACTOR(vk_blend_factor_to_a5xx(rt->alpha_src)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_BLEND_OPCODE(vk_blend_op_to_a5xx(rt->alpha_op)) |
            A5XX_RB_MRT_BLEND_CONTROL_ALPHA_DEST_FACTOR(vk_blend_factor_to_a5xx(rt->alpha_dst));
         mrt_blend |= (1u << i);
      }
      if (is_int) {
         control &= A5XX_RB_MRT_CONTROL_COMPONENT_ENABLE__MASK;
         control |= A5XX_RB_MRT_CONTROL_ROP_CODE(ROP_COPY);
      }

      emit_reg(&b, REG_A5XX_RB_MRT_CONTROL(i), control);
      emit_reg(&b, REG_A5XX_RB_MRT_BLEND_CONTROL(i), blend_ctrl);
   }

   emit_reg(&b, REG_A5XX_SP_BLEND_CNTL,
            A5XX_SP_BLEND_CNTL_ENABLE_BLEND(mrt_blend) |
            A5XX_SP_BLEND_CNTL_UNK8 |
            COND(dual_src_blend, A5XX_SP_BLEND_CNTL_DUAL_COLOR_IN_ENABLE) |
            COND(bl->alpha_to_coverage, A5XX_SP_BLEND_CNTL_ALPHA_TO_COVERAGE));
   emit_reg(&b, REG_A5XX_RB_BLEND_CNTL,
            A5XX_RB_BLEND_CNTL_ENABLE_BLEND(mrt_blend) |
            COND(dual_src_blend, A5XX_RB_BLEND_CNTL_DUAL_COLOR_IN_ENABLE) |
            COND(bl->alpha_to_coverage, A5XX_RB_BLEND_CNTL_ALPHA_TO_COVERAGE) |
            COND(bl->alpha_to_one, A5XX_RB_BLEND_CNTL_ALPHA_TO_ONE) |
            A5XX_RB_BLEND_CNTL_INDEPENDENT_BLEND |
            A5XX_RB_BLEND_CNTL_SAMPLE_MASK(bl->sample_mask));

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_blend_color(uint32_t *out, const float c[4])
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt4(&b, REG_A5XX_RB_BLEND_RED, 8);
   emit(&b, A5XX_RB_BLEND_RED_FLOAT(c[0]) |
            A5XX_RB_BLEND_RED_UINT(CLAMP(c[0], 0.f, 1.f) * 0xff) |
            A5XX_RB_BLEND_RED_SINT(CLAMP(c[0], -1.f, 1.f) * 0x7f));
   emit(&b, A5XX_RB_BLEND_RED_F32(c[0]));
   emit(&b, A5XX_RB_BLEND_GREEN_FLOAT(c[1]) |
            A5XX_RB_BLEND_GREEN_UINT(CLAMP(c[1], 0.f, 1.f) * 0xff) |
            A5XX_RB_BLEND_GREEN_SINT(CLAMP(c[1], -1.f, 1.f) * 0x7f));
   emit(&b, A5XX_RB_BLEND_RED_F32(c[1]));
   emit(&b, A5XX_RB_BLEND_BLUE_FLOAT(c[2]) |
            A5XX_RB_BLEND_BLUE_UINT(CLAMP(c[2], 0.f, 1.f) * 0xff) |
            A5XX_RB_BLEND_BLUE_SINT(CLAMP(c[2], -1.f, 1.f) * 0x7f));
   emit(&b, A5XX_RB_BLEND_BLUE_F32(c[2]));
   emit(&b, A5XX_RB_BLEND_ALPHA_FLOAT(c[3]) |
            A5XX_RB_BLEND_ALPHA_UINT(CLAMP(c[3], 0.f, 1.f) * 0xff) |
            A5XX_RB_BLEND_ALPHA_SINT(CLAMP(c[3], -1.f, 1.f) * 0x7f));
   emit(&b, A5XX_RB_BLEND_ALPHA_F32(c[3]));
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_zsa(uint32_t *out,
                    const struct tu_a5xx_hw_zsa *zsa,
                    bool color0_is_int)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   (void)color0_is_int;

   uint32_t depth_cntl = A5XX_RB_DEPTH_CNTL_ZFUNC(vk_cmp_to_a5xx(zsa->depth_func));
   if (zsa->depth_test)
      depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_TEST_ENABLE |
                    A5XX_RB_DEPTH_CNTL_Z_READ_ENABLE;
   if (zsa->depth_write)
      depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_WRITE_ENABLE;
   if (zsa->depth_clamp)
      depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_CLAMP_ENABLE;

   uint32_t stencil_cntl = 0;
   if (zsa->stencil_test) {
      stencil_cntl =
         A5XX_RB_STENCIL_CONTROL_STENCIL_READ |
         A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE |
         A5XX_RB_STENCIL_CONTROL_FUNC(vk_cmp_to_a5xx(zsa->front.func)) |
         A5XX_RB_STENCIL_CONTROL_FAIL(vk_stencil_to_a5xx(zsa->front.fail_op)) |
         A5XX_RB_STENCIL_CONTROL_ZPASS(vk_stencil_to_a5xx(zsa->front.pass_op)) |
         A5XX_RB_STENCIL_CONTROL_ZFAIL(vk_stencil_to_a5xx(zsa->front.zfail_op)) |
         A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE_BF |
         A5XX_RB_STENCIL_CONTROL_FUNC_BF(vk_cmp_to_a5xx(zsa->back.func)) |
         A5XX_RB_STENCIL_CONTROL_FAIL_BF(vk_stencil_to_a5xx(zsa->back.fail_op)) |
         A5XX_RB_STENCIL_CONTROL_ZPASS_BF(vk_stencil_to_a5xx(zsa->back.pass_op)) |
         A5XX_RB_STENCIL_CONTROL_ZFAIL_BF(vk_stencil_to_a5xx(zsa->back.zfail_op));
   }

   emit_reg(&b, REG_A5XX_RB_ALPHA_CONTROL, 0x0);
   emit_reg(&b, REG_A5XX_RB_STENCIL_CONTROL, stencil_cntl);
   emit_reg(&b, REG_A5XX_GRAS_LRZ_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_RB_DEPTH_CNTL, depth_cntl);

   emit_pkt4(&b, REG_A5XX_RB_STENCILREFMASK, 2);
   emit(&b, A5XX_RB_STENCILREFMASK_STENCILWRITEMASK(zsa->front.write_mask) |
            A5XX_RB_STENCILREFMASK_STENCILMASK(zsa->front.compare_mask) |
            A5XX_RB_STENCILREFMASK_STENCILREF(zsa->front.ref));
   emit(&b, A5XX_RB_STENCILREFMASK_BF_STENCILWRITEMASK(zsa->back.write_mask) |
            A5XX_RB_STENCILREFMASK_BF_STENCILMASK(zsa->back.compare_mask) |
            A5XX_RB_STENCILREFMASK_BF_STENCILREF(zsa->back.ref));

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_stencil_ref(uint32_t *out, const struct tu_a5xx_hw_zsa *zsa)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt4(&b, REG_A5XX_RB_STENCILREFMASK, 2);
   emit(&b, A5XX_RB_STENCILREFMASK_STENCILWRITEMASK(zsa->front.write_mask) |
            A5XX_RB_STENCILREFMASK_STENCILMASK(zsa->front.compare_mask) |
            A5XX_RB_STENCILREFMASK_STENCILREF(zsa->front.ref));
   emit(&b, A5XX_RB_STENCILREFMASK_BF_STENCILWRITEMASK(zsa->back.write_mask) |
            A5XX_RB_STENCILREFMASK_BF_STENCILMASK(zsa->back.compare_mask) |
            A5XX_RB_STENCILREFMASK_BF_STENCILREF(zsa->back.ref));
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_viewport(uint32_t *out,
                         float x, float y, float w, float h,
                         float min_depth, float max_depth,
                         bool depth_clamp)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const float sx = w * 0.5f;
   const float sy = h * 0.5f;
   const float sz = max_depth - min_depth;
   const float ox = x + sx;
   const float oy = y + sy;
   const float oz = min_depth;

   emit_wfi(&b);
   emit_pkt4(&b, REG_A5XX_GRAS_CL_VPORT_XOFFSET_0, 6);
   emit(&b, A5XX_GRAS_CL_VPORT_XOFFSET_0(ox));
   emit(&b, A5XX_GRAS_CL_VPORT_XSCALE_0(sx));
   emit(&b, A5XX_GRAS_CL_VPORT_YOFFSET_0(oy));
   emit(&b, A5XX_GRAS_CL_VPORT_YSCALE_0(sy));
   emit(&b, A5XX_GRAS_CL_VPORT_ZOFFSET_0(oz));
   emit(&b, A5XX_GRAS_CL_VPORT_ZSCALE_0(sz));

   if (depth_clamp) {
      emit_pkt4(&b, REG_A5XX_GRAS_CL_VIEWPORT_ZCLAMP_NEAR_0, 2);
      emit(&b, A5XX_GRAS_CL_VIEWPORT_ZCLAMP_NEAR_0(min_depth));
      emit(&b, A5XX_GRAS_CL_VIEWPORT_ZCLAMP_FAR_0(max_depth));
      emit_pkt4(&b, REG_A5XX_RB_VIEWPORT_ZCLAMP_NEAR, 2);
      emit(&b, A5XX_RB_VIEWPORT_ZCLAMP_NEAR(min_depth));
      emit(&b, A5XX_RB_VIEWPORT_ZCLAMP_FAR(max_depth));
   }
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_scissor(uint32_t *out,
                        int32_t x, int32_t y,
                        uint32_t w, uint32_t h)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t minx = x > 0 ? (uint32_t)x : 0;
   const uint32_t miny = y > 0 ? (uint32_t)y : 0;
   const uint32_t maxx = (w > 0 && (int64_t)x + (int64_t)w > 0) ?
      (uint32_t)((int64_t)x + (int64_t)w - 1) : 0;
   const uint32_t maxy = (h > 0 && (int64_t)y + (int64_t)h > 0) ?
      (uint32_t)((int64_t)y + (int64_t)h - 1) : 0;

   emit_pkt4(&b, REG_A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0, 2);
   emit(&b, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X(minx) |
            A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y(miny));
   emit(&b, A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_X(maxx) |
            A5XX_GRAS_SC_SCREEN_SCISSOR_TL_0_Y(maxy));

   emit_pkt4(&b, REG_A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0, 2);
   emit(&b, A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_X(minx) |
            A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_Y(miny));
   emit(&b, A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_X(maxx) |
            A5XX_GRAS_SC_VIEWPORT_SCISSOR_TL_0_Y(maxy));

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_const_direct(uint32_t *out,
                             bool is_fs,
                             uint32_t regid,
                             uint32_t dwords,
                             const uint32_t *data)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const enum a4xx_state_block sb = is_fs ? SB4_FS_SHADER : SB4_VS_SHADER;
   emit_pkt7(&b, CP_LOAD_STATE4, 3 + dwords);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(regid / 4) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
            CP_LOAD_STATE4_0_NUM_UNIT(dwords / 4));
   emit(&b, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
            CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < dwords; i++)
      emit(&b, data[i]);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_const_ptrs(uint32_t *out,
                           bool is_fs,
                           uint32_t regid,
                           uint32_t num,
                           const uint64_t *iovas)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const enum a4xx_state_block sb = is_fs ? SB4_FS_SHADER : SB4_VS_SHADER;
   const uint32_t anum = align(num, 2);
   emit_pkt7(&b, CP_LOAD_STATE4, 3 + 2 * anum);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(regid / 4) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
            CP_LOAD_STATE4_0_NUM_UNIT(anum / 2));
   emit(&b, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
            CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < num; i++) {
      if (iovas[i]) {
         emit_qw(&b, iovas[i]);
      } else {
         emit(&b, 0xbad00000 | (i << 16));
         emit(&b, 0xbad00000 | (i << 16));
      }
   }
   for (uint32_t i = num; i < anum; i++) {
      emit(&b, 0xffffffff);
      emit(&b, 0xffffffff);
   }
   return (uint32_t)(b.cur - b.start);
}

void
tu_a5xx_hw_pack_sampler(struct tu_a5xx_hw_sampler *out,
                        const struct tu_a5xx_hw_sampler_desc *d)
{
   memset(out, 0, sizeof(*out));
   unsigned aniso = d->aniso_enable ? util_last_bit(MIN2((unsigned)d->max_aniso >> 1, 8u)) : 0;
   bool miplinear = (d->mip_mode == 1);

   out->texsamp[0] =
      COND(miplinear, A5XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR) |
      A5XX_TEX_SAMP_0_XY_MAG(vk_filter_to_a5xx(d->mag_filter, aniso != 0)) |
      A5XX_TEX_SAMP_0_XY_MIN(vk_filter_to_a5xx(d->min_filter, aniso != 0)) |
      A5XX_TEX_SAMP_0_ANISO(aniso) |
      A5XX_TEX_SAMP_0_WRAP_S(vk_addr_to_a5xx(d->addr_u, &out->needs_border)) |
      A5XX_TEX_SAMP_0_WRAP_T(vk_addr_to_a5xx(d->addr_v, &out->needs_border)) |
      A5XX_TEX_SAMP_0_WRAP_R(vk_addr_to_a5xx(d->addr_w, &out->needs_border)) |
      A5XX_TEX_SAMP_0_LOD_BIAS(d->mip_lod_bias);

   out->texsamp[1] =
      COND(d->unnorm_coords, A5XX_TEX_SAMP_1_UNNORM_COORDS) |
      A5XX_TEX_SAMP_1_MIN_LOD(d->min_lod) |
      A5XX_TEX_SAMP_1_MAX_LOD(d->max_lod);
   if (d->compare_enable)
      out->texsamp[1] |= A5XX_TEX_SAMP_1_COMPARE_FUNC(vk_cmp_to_a5xx(d->compare_op));

   /* VkBorderColor enum: 0/1 transparent black, 2/3 opaque black, 4/5 opaque white,
    * 1000287003/1000287004 float/int custom EXT */
   switch (d->border_color) {
   case 2: out->border_f[3] = 1.0f; break;
   case 3: out->border_u[3] = 1; out->border_is_int = true; break;
   case 4:
      out->border_f[0] = out->border_f[1] = out->border_f[2] = out->border_f[3] = 1.0f;
      break;
   case 5:
      out->border_u[0] = out->border_u[1] = out->border_u[2] = out->border_u[3] = 1;
      out->border_is_int = true;
      break;
   case 1: out->border_is_int = true; break;
   case 1000287003u: /* VK_BORDER_COLOR_FLOAT_CUSTOM_EXT */
      memcpy(out->border_f, d->custom_border_f, sizeof(out->border_f));
      break;
   case 1000287004u: /* VK_BORDER_COLOR_INT_CUSTOM_EXT */
      memcpy(out->border_u, d->custom_border_u, sizeof(out->border_u));
      out->border_is_int = true;
      break;
   default: break;
   }
}

bool
tu_a5xx_hw_pack_tex_view(struct tu_a5xx_hw_tex_view *out,
                         enum pipe_format pfmt,
                         uint32_t tile_mode_u32,
                         uint32_t tex_type,
                         uint32_t width,
                         uint32_t height,
                         uint32_t depth_or_layers,
                         uint32_t pitch,
                         uint32_t pitchalign,
                         uint32_t layer_size,
                         uint32_t min_layer_size,
                         uint32_t mip_levels,
                         uint64_t iova,
                         const unsigned char swiz[4])
{
   memset(out, 0, sizeof(*out));
   const enum a5xx_tex_fmt fmt = a5xx_pipe2tex(pfmt);
   if (fmt == TFMT5_NONE) {
      static enum pipe_format warned_tex[16];
      static uint32_t warned_tex_cnt = 0;
      bool seen = false;
      for (uint32_t w = 0; w < warned_tex_cnt; w++) {
         if (warned_tex[w] == pfmt) { seen = true; break; }
      }
      if (!seen && warned_tex_cnt < 16) {
         warned_tex[warned_tex_cnt++] = pfmt;
         mesa_loge("tu-a5xx: unsupported texture format %s", util_format_name(pfmt));
      }
      return false;
   }

   const struct util_format_description *desc = util_format_description(pfmt);
   unsigned char rswiz[4];
   if (pfmt == PIPE_FORMAT_A1B5G5R5_UNORM) {
      /* TFMT5_1_5_5_5_UNORM (0x0c) outputs (B[5:1], G[10:6], R[15:11], A[0]) on FD506. */
      const unsigned char s1555[4] = {
         PIPE_SWIZZLE_Z, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_X, PIPE_SWIZZLE_W,
      };
      util_format_compose_swizzles(s1555, swiz, rswiz);
   } else if (pfmt == PIPE_FORMAT_A1R5G5B5_UNORM) {
      const unsigned char s1555[4] = {
         PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W,
      };
      util_format_compose_swizzles(s1555, swiz, rswiz);
   } else if (tile_mode_u32 != 0 && pfmt != PIPE_FORMAT_X24S8_UINT &&
              a5xx_pipe2swap(pfmt) != WZYX) {
      /* Tiled RB/BLIT2D resolves ignore COLOR_SWAP and store canonical WZYX. */
      const unsigned char tiled_swiz[4] = {
         PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z,
         util_format_has_alpha(pfmt) ? PIPE_SWIZZLE_W : PIPE_SWIZZLE_1,
      };
      util_format_compose_swizzles(tiled_swiz, swiz, rswiz);
   } else {
      util_format_compose_swizzles(desc->swizzle, swiz, rswiz);
   }

   enum a5xx_tex_type ttype = A5XX_TEX_2D;
   switch (tex_type) {
   case 0: ttype = A5XX_TEX_1D; break;
   case 1: ttype = A5XX_TEX_2D; break;
   case 2: ttype = A5XX_TEX_3D; break;
   case 3: ttype = A5XX_TEX_CUBE; break;
   default: ttype = A5XX_TEX_2D; break;
   }

   out->texconst[0] =
      A5XX_TEX_CONST_0_TILE_MODE((enum a5xx_tile_mode)tile_mode_u32) |
      A5XX_TEX_CONST_0_FMT(fmt) |
      A5XX_TEX_CONST_0_SAMPLES(MSAA_ONE) |
      A5XX_TEX_CONST_0_SWIZ_X(swiz_to_a5xx(rswiz[0])) |
      A5XX_TEX_CONST_0_SWIZ_Y(swiz_to_a5xx(rswiz[1])) |
      A5XX_TEX_CONST_0_SWIZ_Z(swiz_to_a5xx(rswiz[2])) |
      A5XX_TEX_CONST_0_SWIZ_W(swiz_to_a5xx(rswiz[3])) |
      A5XX_TEX_CONST_0_MIPLVLS(mip_levels > 0 ? mip_levels - 1 : 0) |
      COND(util_format_is_srgb(pfmt), A5XX_TEX_CONST_0_SRGB);

   out->texconst[1] = A5XX_TEX_CONST_1_WIDTH(width) |
                      A5XX_TEX_CONST_1_HEIGHT(height);
   out->texconst[2] = A5XX_TEX_CONST_2_PITCHALIGN(pitchalign >= 6 ? pitchalign - 6 : 0) |
                      A5XX_TEX_CONST_2_PITCH(pitch) |
                      A5XX_TEX_CONST_2_TYPE(ttype);
   if (tex_type == 2) {
      out->texconst[3] = A5XX_TEX_CONST_3_MIN_LAYERSZ(min_layer_size) |
                         A5XX_TEX_CONST_3_ARRAY_PITCH(layer_size);
   } else {
      out->texconst[3] = A5XX_TEX_CONST_3_ARRAY_PITCH(layer_size);
   }
   out->texconst[4] = (uint32_t)iova;
   out->texconst[5] = (uint32_t)(iova >> 32) |
                      A5XX_TEX_CONST_5_DEPTH(depth_or_layers);
   out->iova = iova;
   return true;
}

bool
tu_a5xx_hw_pack_buffer_view(struct tu_a5xx_hw_tex_view *out,
                            enum pipe_format pfmt,
                            uint64_t iova,
                            uint64_t size_bytes)
{
   memset(out, 0, sizeof(*out));
   const enum a5xx_tex_fmt fmt = a5xx_pipe2tex(pfmt);
   const uint32_t bs = util_format_get_blocksize(pfmt);
   if (fmt == TFMT5_NONE || bs == 0)
      return false;

   uint64_t elements = size_bytes / bs;
   const uint64_t max_elems = (1ull << 27);
   if (elements > max_elems)
      elements = max_elems;

   const struct util_format_description *desc = util_format_description(pfmt);
   out->texconst[0] =
      A5XX_TEX_CONST_0_TILE_MODE(TILE5_LINEAR) |
      A5XX_TEX_CONST_0_FMT(fmt) |
      A5XX_TEX_CONST_0_SAMPLES(MSAA_ONE) |
      A5XX_TEX_CONST_0_SWIZ_X(swiz_to_a5xx(desc->swizzle[0])) |
      A5XX_TEX_CONST_0_SWIZ_Y(swiz_to_a5xx(desc->swizzle[1])) |
      A5XX_TEX_CONST_0_SWIZ_Z(swiz_to_a5xx(desc->swizzle[2])) |
      A5XX_TEX_CONST_0_SWIZ_W(swiz_to_a5xx(desc->swizzle[3])) |
      COND(util_format_is_srgb(pfmt), A5XX_TEX_CONST_0_SRGB);

   out->texconst[1] = A5XX_TEX_CONST_1_WIDTH((uint32_t)(elements & 0x7fff)) |
                      A5XX_TEX_CONST_1_HEIGHT((uint32_t)(elements >> 15));
   out->texconst[2] = A5XX_TEX_CONST_2_BUFFER |
                      A5XX_TEX_CONST_2_TYPE(A5XX_TEX_BUFFER);
   out->texconst[3] = 0;
   out->texconst[4] = (uint32_t)iova;
   out->texconst[5] = (uint32_t)(iova >> 32);
   out->iova = iova;
   return true;
}

void
tu_a5xx_hw_pack_border_color(void *dst128,
                             const struct tu_a5xx_hw_sampler *s)
{
   struct PACKED bcolor_entry {
      uint32_t fp32[4];
      uint16_t ui16[4];
      int16_t si16[4];
      uint16_t fp16[4];
      uint16_t rgb565;
      uint16_t rgb5a1;
      uint16_t rgba4;
      uint8_t __pad0[2];
      uint8_t ui8[4];
      int8_t si8[4];
      uint32_t rgb10a2;
      uint32_t z24;
      uint16_t srgb[4];
      uint8_t __pad1[56];
   } *e = (struct bcolor_entry *)dst128;

   STATIC_ASSERT(sizeof(*e) == A5XX_BORDER_COLOR_ENTRY_BYTES);
   memset(e, 0, sizeof(*e));
   for (int c = 0; c < 4; c++) {
      if (s->border_is_int) {
         e->fp32[c] = s->border_u[c];
         e->fp16[c] = (uint16_t)s->border_u[c];
         e->ui16[c] = (uint16_t)s->border_u[c];
         e->si16[c] = (int16_t)s->border_u[c];
         e->ui8[c] = (uint8_t)s->border_u[c];
         e->si8[c] = (int8_t)s->border_u[c];
      } else {
         float f = s->border_f[c];
         float f_u = CLAMP(f, 0.f, 1.f);
         float f_s = CLAMP(f, -1.f, 1.f);
         e->fp32[c] = fui(f);
         e->fp16[c] = _mesa_float_to_half(f);
         e->srgb[c] = _mesa_float_to_half(f_u);
         e->ui16[c] = (uint16_t)(f_u * 0xffff);
         e->si16[c] = (int16_t)(f_s * 0x7fff);
         e->ui8[c] = (uint8_t)(f_u * 0xff);
         e->si8[c] = (int8_t)(f_s * 0x7f);
         if (c == 1)
            e->rgb565 |= (uint16_t)((int)(f_u * 0x3f) << 5);
         else if (c < 3)
            e->rgb565 |= (uint16_t)((int)(f_u * 0x1f) << (c ? 11 : 0));
         if (c == 3)
            e->rgb5a1 |= (f_u > 0.5f) ? 0x8000 : 0;
         else
            e->rgb5a1 |= (uint16_t)((int)(f_u * 0x1f) << (c * 5));
         if (c == 3)
            e->rgb10a2 |= ((uint32_t)(f_u * 0x3) << 30);
         else
            e->rgb10a2 |= ((uint32_t)(f_u * 0x3ff) << (c * 10));
         e->rgba4 |= (uint16_t)((int)(f_u * 0xf) << (c * 4));
         if (c == 0) e->z24 = (uint32_t)(f_u * 0xffffff);
      }
   }
}

uint32_t
tu_a5xx_hw_emit_tex_state(uint32_t *out,
                          bool is_fs,
                          uint32_t num_samplers,
                          const struct tu_a5xx_hw_sampler *samplers,
                          uint32_t bcolor_offset,
                          uint32_t num_textures,
                          const struct tu_a5xx_hw_tex_view *textures)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const enum a4xx_state_block sb = is_fs ? SB4_FS_TEX : SB4_VS_TEX;

   if (num_samplers > 0) {
      emit_pkt7(&b, CP_LOAD_STATE4, 3 + 4 * num_samplers);
      emit(&b, CP_LOAD_STATE4_0_DST_OFF(0) |
               CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
               CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
               CP_LOAD_STATE4_0_NUM_UNIT(num_samplers));
      emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
               CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < num_samplers; i++) {
         emit(&b, samplers[i].texsamp[0]);
         emit(&b, samplers[i].texsamp[1]);
         emit(&b, samplers[i].texsamp[2] |
                  A5XX_TEX_SAMP_2_BCOLOR_OFFSET(bcolor_offset + i));
         emit(&b, samplers[i].texsamp[3]);
      }
   }

   if (num_textures > 0) {
      emit_pkt7(&b, CP_LOAD_STATE4, 3 + 12 * num_textures);
      emit(&b, CP_LOAD_STATE4_0_DST_OFF(0) |
               CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
               CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
               CP_LOAD_STATE4_0_NUM_UNIT(num_textures));
      emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
               CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < num_textures; i++) {
         for (int k = 0; k < 12; k++)
            emit(&b, textures[i].texconst[k]);
      }
   }

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_tex_counts(uint32_t *out, uint32_t vs_count, uint32_t fs_count)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_reg(&b, REG_A5XX_TPL1_VS_TEX_COUNT, vs_count);
   emit_reg(&b, REG_A5XX_TPL1_FS_TEX_COUNT, fs_count);
   emit_reg(&b, REG_A5XX_TPL1_CS_TEX_COUNT, 0);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_border_color_base(uint32_t *out, uint64_t iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt4(&b, REG_A5XX_TPL1_TP_BORDER_COLOR_BASE_ADDR, 2);
   emit_qw(&b, iova);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_draw_ex(uint32_t *out,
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
                        uint32_t **vis_dword_out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const enum pc_di_primtype prim = vk_topo_to_a5xx(vk_topology);
   const enum a4xx_index_size idx_type =
      (index_size == 1) ? INDEX4_SIZE_8_BIT :
      ((index_size == 2) ? INDEX4_SIZE_16_BIT : INDEX4_SIZE_32_BIT);
   const enum pc_di_src_sel src_sel =
      indexed ? DI_SRC_SEL_DMA : DI_SRC_SEL_AUTO_INDEX;

   emit_pkt4(&b, REG_A5XX_VFD_INDEX_OFFSET, 2);
   emit(&b, (uint32_t)vertex_offset);
   emit(&b, first_instance);

   emit_reg(&b, REG_A5XX_PC_RESTART_INDEX, restart_index);

   if (emit_vis_override) {
      emit_pkt7(&b, CP_SET_VISIBILITY_OVERRIDE, 1);
      emit(&b, 0x1);
   }

   emit_pkt7(&b, CP_DRAW_INDX_OFFSET, indexed ? 7 : 3);
   if (vis_dword_out)
      *vis_dword_out = b.cur;
   emit(&b, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
            CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(src_sel) |
            CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(idx_type) |
            CP_DRAW_INDX_OFFSET_0_VIS_CULL(
               use_visibility ? USE_VISIBILITY : IGNORE_VISIBILITY));
   emit(&b, instance_count);
   emit(&b, count);
   if (indexed) {
      emit(&b, 0x0);
      emit_qw(&b, index_iova);
      emit(&b, max_indices);
   }

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_draw(uint32_t *out,
                     uint32_t vk_topology,
                     bool indexed,
                     uint32_t index_size,
                     uint64_t index_iova,
                     uint32_t max_indices,
                     uint32_t count,
                     uint32_t instance_count,
                     int32_t vertex_offset,
                     uint32_t first_instance,
                     uint32_t restart_index)
{
   return tu_a5xx_hw_emit_draw_ex(out, vk_topology, indexed, index_size,
                                  index_iova, max_indices, count,
                                  instance_count, vertex_offset,
                                  first_instance, restart_index,
                                  true, false, NULL);
}

uint32_t
tu_a5xx_hw_emit_draw_indirect(uint32_t *out,
                              uint32_t vk_topology,
                              bool indexed,
                              uint32_t index_size,
                              uint64_t index_iova,
                              uint32_t max_indices,
                              uint64_t indirect_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const enum pc_di_primtype prim = vk_topo_to_a5xx(vk_topology);

   emit_pkt7(&b, CP_SET_VISIBILITY_OVERRIDE, 1);
   emit(&b, 0x1);

   if (indexed) {
      const enum a4xx_index_size idx_type =
         (index_size == 1) ? INDEX4_SIZE_8_BIT :
         ((index_size == 2) ? INDEX4_SIZE_16_BIT : INDEX4_SIZE_32_BIT);
      emit_pkt7(&b, CP_DRAW_INDX_INDIRECT, 6);
      emit(&b, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
               CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_DMA) |
               CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(idx_type) |
               CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY));
      emit_qw(&b, index_iova);
      emit(&b, A5XX_CP_DRAW_INDX_INDIRECT_3_MAX_INDICES(max_indices));
      emit_qw(&b, indirect_iova);
   } else {
      emit_pkt7(&b, CP_DRAW_INDIRECT, 3);
      emit(&b, CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(prim) |
               CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(DI_SRC_SEL_AUTO_INDEX) |
               CP_DRAW_INDX_OFFSET_0_VIS_CULL(IGNORE_VISIBILITY));
      emit_qw(&b, indirect_iova);
   }

   emit_wfi(&b);
   return (uint32_t)(b.cur - b.start);
}

/* ---- Milestone 4: Compute, SSBO, & Storage Image emitters ---- */

uint32_t
tu_a5xx_hw_emit_cs_prog(uint32_t *out,
                        const struct tu_a5xx_hw_stage_cs *cs)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const enum a3xx_threadsize thrsz =
      cs->double_threadsize ? FOUR_QUADS : TWO_QUADS;

   emit_wfi(&b);

   /* Match fd5_compute.c::cs_program_emit() register-for-register.
    * Keep instrlen=0 (fetch directly from SP_CS_OBJ_START) for reliability.
    */
   emit_reg(&b, REG_A5XX_SP_SP_CNTL, 0x00000000);
   emit_reg(&b, REG_A5XX_HLSQ_CONTROL_0_REG,
            A5XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(TWO_QUADS) |
            A5XX_HLSQ_CONTROL_0_REG_CSTHREADSIZE(thrsz) |
            0x00000880);

   emit_reg(&b, REG_A5XX_SP_CS_CTRL_REG0,
            A5XX_SP_CS_CTRL_REG0_THREADSIZE(thrsz) |
            A5XX_SP_CS_CTRL_REG0_HALFREGFOOTPRINT(cs->max_half_reg + 1) |
            A5XX_SP_CS_CTRL_REG0_FULLREGFOOTPRINT(cs->max_reg + 1) |
            A5XX_SP_CS_CTRL_REG0_BRANCHSTACK(cs->branchstack) |
            0x2);

   emit_reg(&b, REG_A5XX_HLSQ_CS_CONFIG,
            A5XX_HLSQ_CS_CONFIG_CONSTOBJECTOFFSET(0) |
            A5XX_HLSQ_CS_CONFIG_SHADEROBJOFFSET(0) |
            A5XX_HLSQ_CS_CONFIG_ENABLED);

   emit_reg(&b, REG_A5XX_HLSQ_CS_CNTL,
            A5XX_HLSQ_CS_CNTL_INSTRLEN(0) |
            (cs->has_ssbo ? A5XX_HLSQ_CS_CNTL_SSBO_ENABLE : 0));

   emit_reg(&b, REG_A5XX_SP_CS_CONFIG,
            A5XX_SP_CS_CONFIG_CONSTOBJECTOFFSET(0) |
            A5XX_SP_CS_CONFIG_SHADEROBJOFFSET(0) |
            A5XX_SP_CS_CONFIG_ENABLED);

   emit_pkt4(&b, REG_A5XX_HLSQ_CS_CONSTLEN, 2);
   emit(&b, cs->constlen);
   emit(&b, 0); /* HLSQ_CS_INSTRLEN */

   emit_pkt4(&b, REG_A5XX_SP_CS_OBJ_START, 2);
   emit_qw(&b, cs->iova);

   emit_reg(&b, REG_A5XX_HLSQ_UPDATE_CNTL, 0x1f00000);

   emit_pkt4(&b, REG_A5XX_HLSQ_CS_CNTL_0, 2);
   emit(&b, A5XX_HLSQ_CS_CNTL_0_WGIDCONSTID(cs->wgid_regid) |
            A5XX_HLSQ_CS_CNTL_0_UNK0((63u << 2) | 0u) |
            A5XX_HLSQ_CS_CNTL_0_UNK1((63u << 2) | 0u) |
            A5XX_HLSQ_CS_CNTL_0_LOCALIDREGID(cs->local_id_regid));
   emit(&b, A5XX_HLSQ_CS_CNTL_1_WORKITEMRASTORDER(WORKITEMRASTORDER_LINEAR));

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_cs_const_direct(uint32_t *out,
                                uint32_t regid,
                                uint32_t dwords,
                                const uint32_t *data)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_wfi(&b);
   emit_pkt7(&b, CP_LOAD_STATE4, 3 + dwords);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(regid / 4) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
            CP_LOAD_STATE4_0_NUM_UNIT(dwords / 4));
   emit(&b, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
            CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < dwords; i++)
      emit(&b, data[i]);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_cs_const_ptrs(uint32_t *out,
                              uint32_t regid,
                              uint32_t num,
                              const uint64_t *iovas)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t anum = align(num, 2);
   emit_wfi(&b);
   emit_pkt7(&b, CP_LOAD_STATE4, 3 + 2 * anum);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(regid / 4) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_SHADER) |
            CP_LOAD_STATE4_0_NUM_UNIT(anum / 2));
   emit(&b, CP_LOAD_STATE4_1_EXT_SRC_ADDR(0) |
            CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < num; i++) {
      if (iovas[i]) {
         emit_qw(&b, iovas[i]);
      } else {
         emit(&b, 0xbad00000 | (i << 16));
         emit(&b, 0xbad00000 | (i << 16));
      }
   }
   for (uint32_t i = num; i < anum; i++) {
      emit(&b, 0xffffffff);
      emit(&b, 0xffffffff);
   }
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_cs_tex_state(uint32_t *out,
                             uint32_t num_samplers,
                             const struct tu_a5xx_hw_sampler *samplers,
                             uint32_t bcolor_offset,
                             uint32_t num_textures,
                             const struct tu_a5xx_hw_tex_view *textures)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   if (num_samplers > 0) {
      emit_pkt7(&b, CP_LOAD_STATE4, 3 + 4 * num_samplers);
      emit(&b, CP_LOAD_STATE4_0_DST_OFF(0) |
               CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
               CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_TEX) |
               CP_LOAD_STATE4_0_NUM_UNIT(num_samplers));
      emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_SHADER) |
               CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < num_samplers; i++) {
         emit(&b, samplers[i].texsamp[0]);
         emit(&b, samplers[i].texsamp[1]);
         emit(&b, samplers[i].texsamp[2] |
                  A5XX_TEX_SAMP_2_BCOLOR_OFFSET(bcolor_offset + i));
         emit(&b, samplers[i].texsamp[3]);
      }
   }
   if (num_textures > 0) {
      emit_pkt7(&b, CP_LOAD_STATE4, 3 + 12 * num_textures);
      emit(&b, CP_LOAD_STATE4_0_DST_OFF(0) |
               CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
               CP_LOAD_STATE4_0_STATE_BLOCK(SB4_CS_TEX) |
               CP_LOAD_STATE4_0_NUM_UNIT(num_textures));
      emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
               CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
      for (uint32_t i = 0; i < num_textures; i++) {
         for (uint32_t j = 0; j < 12; j++)
            emit(&b, textures[i].texconst[j]);
      }
   }
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_cs_tex_counts(uint32_t *out,
                              uint32_t cs_count,
                              bool has_storage_image)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_reg(&b, REG_A5XX_TPL1_VS_TEX_COUNT, 0);
   emit_reg(&b, REG_A5XX_TPL1_HS_TEX_COUNT, 0);
   emit_reg(&b, REG_A5XX_TPL1_DS_TEX_COUNT, 0);
   emit_reg(&b, REG_A5XX_TPL1_GS_TEX_COUNT, 0);
   emit_reg(&b, REG_A5XX_TPL1_FS_TEX_COUNT, 0);
   emit_reg(&b, REG_A5XX_TPL1_CS_TEX_COUNT, has_storage_image ? ~0u : cs_count);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_ssbos(uint32_t *out,
                      bool is_cs,
                      uint32_t count,
                      const struct tu_a5xx_hw_ssbo_desc *ssbos)
{
   if (count == 0)
      return 0;

   struct a5xx_buf b = { .start = out, .cur = out };
   const enum a4xx_state_block sb = is_cs ? SB4_CS_SSBO : SB4_SSBO;

   /* On A5xx SSBO size is in bytes: WIDTH = sz[15:0], HEIGHT = sz[31:16]. */
   emit_pkt7(&b, CP_LOAD_STATE4, 3 + 2 * count);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(0) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
            CP_LOAD_STATE4_0_NUM_UNIT(count));
   emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
            CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < count; i++) {
      uint32_t sz = ssbos[i].size;
      emit(&b, A5XX_SSBO_1_0_WIDTH(sz & 0xffffu));
      emit(&b, A5XX_SSBO_1_1_HEIGHT(sz >> 16));
   }

   emit_pkt7(&b, CP_LOAD_STATE4, 3 + 2 * count);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(0) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(sb) |
            CP_LOAD_STATE4_0_NUM_UNIT(count));
   emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_UBO) |
            CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   for (uint32_t i = 0; i < count; i++)
      emit_qw(&b, ssbos[i].iova);

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_image_slot(uint32_t *out,
                           bool is_cs,
                           uint32_t ssbo_slot,
                           int32_t tex_slot,
                           const struct tu_a5xx_hw_image_desc *img)
{
   if (!img->valid)
      return 0;

   const enum a5xx_tex_fmt fmt = a5xx_pipe2tex(img->format);
   if (fmt == TFMT5_NONE)
      return 0;

   struct a5xx_buf b = { .start = out, .cur = out };
   const enum a4xx_state_block imgsb = is_cs ? SB4_CS_SSBO : SB4_SSBO;
   const enum a4xx_state_block texsb = is_cs ? SB4_CS_TEX : SB4_FS_TEX;
   const bool srgb = util_format_is_srgb(img->format);

   enum a5xx_tex_type ttype = A5XX_TEX_2D;
   switch (img->tex_type) {
   case 0: ttype = A5XX_TEX_1D; break;
   case 1: ttype = A5XX_TEX_2D; break;
   case 2: ttype = A5XX_TEX_3D; break;
   case 3: ttype = A5XX_TEX_CUBE; break;
   default: ttype = A5XX_TEX_2D; break;
   }

   /* Optional TEX_CONST for imageLoad() */
   if (tex_slot >= 0) {
      const unsigned char id_swiz[4] = {
         PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W
      };
      const struct util_format_description *desc =
         util_format_description(img->format);
      unsigned char rswiz[4];
      util_format_compose_swizzles(desc->swizzle, id_swiz, rswiz);

      emit_pkt7(&b, CP_LOAD_STATE4, 3 + 12);
      emit(&b, CP_LOAD_STATE4_0_DST_OFF((uint32_t)tex_slot) |
               CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
               CP_LOAD_STATE4_0_STATE_BLOCK(texsb) |
               CP_LOAD_STATE4_0_NUM_UNIT(1));
      emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
               CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
      emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));

      emit(&b, A5XX_TEX_CONST_0_FMT(fmt) |
               A5XX_TEX_CONST_0_TILE_MODE((enum a5xx_tile_mode)img->tile_mode) |
               A5XX_TEX_CONST_0_SWIZ_X(swiz_to_a5xx(rswiz[0])) |
               A5XX_TEX_CONST_0_SWIZ_Y(swiz_to_a5xx(rswiz[1])) |
               A5XX_TEX_CONST_0_SWIZ_Z(swiz_to_a5xx(rswiz[2])) |
               A5XX_TEX_CONST_0_SWIZ_W(swiz_to_a5xx(rswiz[3])) |
               (srgb ? A5XX_TEX_CONST_0_SRGB : 0));
      emit(&b, A5XX_TEX_CONST_1_WIDTH(img->width) |
               A5XX_TEX_CONST_1_HEIGHT(img->height));
      emit(&b, A5XX_TEX_CONST_2_PITCHALIGN(img->pitchalign > 6 ? img->pitchalign - 6 : 0) |
               A5XX_TEX_CONST_2_TYPE(ttype) |
               A5XX_TEX_CONST_2_PITCH(img->pitch));
      emit(&b, A5XX_TEX_CONST_3_ARRAY_PITCH(img->array_pitch));
      emit(&b, (uint32_t)img->iova);
      emit(&b, (uint32_t)(img->iova >> 32) | A5XX_TEX_CONST_5_DEPTH(img->depth));
      for (int i = 0; i < 6; i++)
         emit(&b, 0);
   }

   /* SSBO slot for imageStore() */
   emit_pkt7(&b, CP_LOAD_STATE4, 3 + 2);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(ssbo_slot) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(imgsb) |
            CP_LOAD_STATE4_0_NUM_UNIT(1));
   emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_CONSTANTS) |
            CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   emit(&b, A5XX_SSBO_1_0_FMT(fmt) | A5XX_SSBO_1_0_WIDTH(img->width));
   emit(&b, A5XX_SSBO_1_1_HEIGHT(img->height) |
            A5XX_SSBO_1_1_DEPTH(img->depth));

   emit_pkt7(&b, CP_LOAD_STATE4, 3 + 2);
   emit(&b, CP_LOAD_STATE4_0_DST_OFF(ssbo_slot) |
            CP_LOAD_STATE4_0_STATE_SRC(SS4_DIRECT) |
            CP_LOAD_STATE4_0_STATE_BLOCK(imgsb) |
            CP_LOAD_STATE4_0_NUM_UNIT(1));
   emit(&b, CP_LOAD_STATE4_1_STATE_TYPE(ST4_UBO) |
            CP_LOAD_STATE4_1_EXT_SRC_ADDR(0));
   emit(&b, CP_LOAD_STATE4_2_EXT_SRC_ADDR_HI(0));
   emit_qw(&b, img->iova);

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_cs_dispatch(uint32_t *out,
                            const uint32_t local_size[3],
                            const uint32_t num_groups[3],
                            bool indirect,
                            uint64_t indirect_iova,
                            uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t lx = local_size[0] ? local_size[0] : 1;
   const uint32_t ly = local_size[1] ? local_size[1] : 1;
   const uint32_t lz = local_size[2] ? local_size[2] : 1;

   emit_pkt4(&b, REG_A5XX_HLSQ_CS_NDRANGE_0, 7);
   emit(&b, A5XX_HLSQ_CS_NDRANGE_0_KERNELDIM(3) |
            A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEX(lx - 1) |
            A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEY(ly - 1) |
            A5XX_HLSQ_CS_NDRANGE_0_LOCALSIZEZ(lz - 1));
   emit(&b, A5XX_HLSQ_CS_NDRANGE_1_GLOBALSIZE_X(lx * num_groups[0]));
   emit(&b, 0);
   emit(&b, A5XX_HLSQ_CS_NDRANGE_3_GLOBALSIZE_Y(ly * num_groups[1]));
   emit(&b, 0);
   emit(&b, A5XX_HLSQ_CS_NDRANGE_5_GLOBALSIZE_Z(lz * num_groups[2]));
   emit(&b, 0);

   emit_pkt4(&b, REG_A5XX_HLSQ_CS_KERNEL_GROUP_X, 3);
   emit(&b, 1);
   emit(&b, 1);
   emit(&b, 1);

   if (indirect) {
      emit_wfi(&b);
      emit_event(&b, CACHE_FLUSH_TS, ts_iova, true);
      emit_cache_flush(&b);
      emit_pkt7(&b, CP_EXEC_CS_INDIRECT, 4);
      emit(&b, 0x00000000);
      emit_qw(&b, indirect_iova);
      emit(&b, A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(lx - 1) |
               A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(ly - 1) |
               A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(lz - 1));
   } else {
      emit_pkt7(&b, CP_EXEC_CS, 4);
      emit(&b, 0x00000000);
      emit(&b, CP_EXEC_CS_1_NGROUPS_X(num_groups[0]));
      emit(&b, CP_EXEC_CS_2_NGROUPS_Y(num_groups[1]));
      emit(&b, CP_EXEC_CS_3_NGROUPS_Z(num_groups[2]));
   }

   return (uint32_t)(b.cur - b.start);
}

/* ---- Milestone 10: Tiled GMEM & Hardware VSC Binning ---- */

bool
tu_a5xx_hw_gmem_color_fmt_ok(enum pipe_format pfmt)
{
   return a5xx_pipe2color(pfmt) != RB5_NONE &&
          util_format_get_blockwidth(pfmt) == 1 &&
          util_format_get_blockheight(pfmt) == 1;
}

bool
tu_a5xx_hw_gmem_zs_fmt_ok(enum pipe_format pfmt)
{
   switch (pfmt) {
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z16_UNORM:
   case PIPE_FORMAT_Z32_FLOAT:
      return true;
   default:
      return false;
   }
}

static unsigned
gmem_div_align(unsigned num, unsigned denom, unsigned al)
{
   return util_align_npot(DIV_ROUND_UP(num, denom), al);
}

static bool
gmem_try_layout(struct tu_a5xx_hw_gmem_layout *gmem,
                uint32_t gmem_size,
                uint32_t gmem_page_align,
                uint32_t width, uint32_t height,
                uint32_t nbins_x, uint32_t nbins_y,
                const uint32_t cbuf_cpp[8],
                uint32_t zsbuf_cpp)
{
   const uint32_t tile_align_w = 64;
   const uint32_t tile_align_h = 32;
   const uint32_t tile_max_w = 1024;
   const uint32_t tile_max_h = 1024;

   if (!nbins_x || !nbins_y)
      return false;

   uint32_t bin_w = gmem_div_align(width, nbins_x, tile_align_w);
   uint32_t bin_h = gmem_div_align(height, nbins_y, tile_align_h);
   if (bin_w > tile_max_w || bin_h > tile_max_h)
      return false;

   uint32_t total = 0;
   for (uint32_t i = 0; i < 8; i++) {
      gmem->cbuf_base[i] = 0;
      if (cbuf_cpp[i]) {
         gmem->cbuf_base[i] = util_align_npot(total, gmem_page_align);
         total = gmem->cbuf_base[i] + cbuf_cpp[i] * bin_w * bin_h;
      }
   }
   gmem->zsbuf_base = 0;
   if (zsbuf_cpp) {
      gmem->zsbuf_base = util_align_npot(total, gmem_page_align);
      total = gmem->zsbuf_base + zsbuf_cpp * bin_w * bin_h;
   }

   if (total > gmem_size)
      return false;

   gmem->bin_w = bin_w;
   gmem->bin_h = bin_h;
   gmem->nbins_x = DIV_ROUND_UP(width, bin_w);
   gmem->nbins_y = DIV_ROUND_UP(height, bin_h);
   return true;
}

bool
tu_a5xx_hw_compute_gmem_layout(struct tu_a5xx_hw_gmem_layout *out,
                               uint32_t gmem_size,
                               uint32_t num_sp_cores,
                               uint32_t width,
                               uint32_t height,
                               uint32_t nr_cbufs,
                               const uint32_t cbuf_cpp[8],
                               uint32_t zsbuf_cpp)
{
   memset(out, 0, sizeof(*out));
   if (!width || !height || !gmem_size)
      return false;

   bool has_any = (zsbuf_cpp != 0);
   for (uint32_t i = 0; i < nr_cbufs && i < 8; i++) {
      if (cbuf_cpp[i])
         has_any = true;
   }
   if (!has_any)
      return false;

   const uint32_t tile_align_w = 64;
   const uint32_t tile_align_h = 32;
   const uint32_t tile_max_w = 1024;
   const uint32_t tile_max_h = 1024;
   const uint32_t gmem_page_align = MAX2(1u, num_sp_cores) * 0x1000u;

   uint32_t nbins_x = 1, nbins_y = 1;
   uint32_t max_nbins_x = MAX2(1u, DIV_ROUND_UP(width, tile_align_w));
   uint32_t max_nbins_y = MAX2(1u, DIV_ROUND_UP(height, tile_align_h));

   while (gmem_div_align(width, nbins_x, tile_align_w) > tile_max_w)
      nbins_x++;
   while (gmem_div_align(height, nbins_y, tile_align_h) > tile_max_h)
      nbins_y++;

   while (!gmem_try_layout(out, gmem_size, gmem_page_align,
                           width, height, nbins_x, nbins_y,
                           cbuf_cpp, zsbuf_cpp)) {
      if (nbins_x >= max_nbins_x && nbins_y >= max_nbins_y)
         return false;
      if ((nbins_y > nbins_x || nbins_y >= max_nbins_y) &&
          nbins_x < max_nbins_x) {
         nbins_x++;
      } else {
         nbins_y++;
      }
   }

   if (nbins_x > 1 && nbins_y < max_nbins_y &&
       ((nbins_x - 1) * (nbins_y + 1)) < (nbins_x * nbins_y) &&
       gmem_try_layout(out, gmem_size, gmem_page_align,
                       width, height, nbins_x - 1, nbins_y + 1,
                       cbuf_cpp, zsbuf_cpp)) {
      nbins_x--;
      nbins_y++;
   } else if (nbins_y > 1 && nbins_x < max_nbins_x &&
              ((nbins_x + 1) * (nbins_y - 1)) < (nbins_x * nbins_y) &&
              gmem_try_layout(out, gmem_size, gmem_page_align,
                              width, height, nbins_x + 1, nbins_y - 1,
                              cbuf_cpp, zsbuf_cpp)) {
      nbins_x++;
      nbins_y--;
   }

   if (!gmem_try_layout(out, gmem_size, gmem_page_align,
                        width, height, nbins_x, nbins_y,
                        cbuf_cpp, zsbuf_cpp))
      return false;

   out->width = width;
   out->height = height;
   out->nr_cbufs = MIN2(nr_cbufs, 8u);
   for (uint32_t i = 0; i < out->nr_cbufs; i++)
      out->cbuf_cpp[i] = cbuf_cpp[i];
   out->zsbuf_cpp = zsbuf_cpp;

   /* Assign VSC pipes matching freedreno_gmem.c. */
   const uint32_t npipes = A5XX_VSC_NUM_PIPES;
   uint32_t tpp_x = 1, tpp_y = 1;
   while (DIV_ROUND_UP(out->nbins_y, tpp_y) > npipes)
      tpp_y += 2;
   while ((DIV_ROUND_UP(out->nbins_y, tpp_y) *
           DIV_ROUND_UP(out->nbins_x, tpp_x)) > npipes)
      tpp_x += 1;
   out->maxpw = tpp_x;
   out->maxph = tpp_y;

   uint32_t xoff = 0, yoff = 0, i;
   for (i = 0; i < npipes; i++) {
      struct tu_a5xx_hw_vsc_pipe *pipe = &out->vsc_pipe[i];
      if (xoff >= out->nbins_x) {
         xoff = 0;
         yoff += tpp_y;
      }
      if (yoff >= out->nbins_y)
         break;
      pipe->x = xoff;
      pipe->y = yoff;
      pipe->w = MIN2(tpp_x, out->nbins_x - xoff);
      pipe->h = MIN2(tpp_y, out->nbins_y - yoff);
      xoff += tpp_x;
   }
   out->num_vsc_pipes = MAX2(1u, i);
   return true;
}

bool
tu_a5xx_hw_use_hw_binning(const struct tu_a5xx_hw_gmem_layout *gmem)
{
   if (gmem->maxpw > 15 || gmem->maxph > 15)
      return false;
   if ((gmem->maxpw * gmem->maxph) > 32)
      return false;
   return (gmem->nbins_x * gmem->nbins_y) > 2;
}

void
tu_a5xx_hw_gmem_tiles(const struct tu_a5xx_hw_gmem_layout *gmem,
                      struct tu_a5xx_hw_gmem_tile *out_tiles)
{
   uint32_t tile_n[A5XX_VSC_NUM_PIPES] = {0};
   uint32_t t = 0, yoff = 0;
   const uint32_t pipes_x = DIV_ROUND_UP(gmem->nbins_x, gmem->maxpw);

   for (uint32_t i = 0; i < gmem->nbins_y; i++) {
      uint32_t xoff = 0;
      uint32_t bh = MIN2(gmem->bin_h, gmem->height - yoff);
      for (uint32_t j = 0; j < gmem->nbins_x; j++) {
         uint32_t p = ((i / gmem->maxph) * pipes_x) + (j / gmem->maxpw);
         uint32_t bw = MIN2(gmem->bin_w, gmem->width - xoff);
         struct tu_a5xx_hw_gmem_tile *tile = &out_tiles[t++];
         tile->xoff = xoff;
         tile->yoff = yoff;
         tile->bin_w = bw;
         tile->bin_h = bh;
         tile->p = (uint8_t)p;
         tile->n = (uint8_t)tile_n[p]++;
         xoff += bw;
      }
      yoff += bh;
   }

   /* 'S' pattern across alternating rows for better texture cache locality. */
   for (uint32_t i = 0; i < gmem->nbins_y; i += 2) {
      uint32_t col0 = gmem->nbins_x * i;
      for (uint32_t j = 0; j < gmem->nbins_x / 2; j++) {
         struct tu_a5xx_hw_gmem_tile tmp = out_tiles[col0 + j];
         out_tiles[col0 + j] = out_tiles[col0 + gmem->nbins_x - j - 1];
         out_tiles[col0 + gmem->nbins_x - j - 1] = tmp;
      }
   }
}

uint32_t
tu_a5xx_hw_emit_render_cntl(uint32_t *out, bool blit, bool binning)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_reg(&b, REG_A5XX_RB_RENDER_CNTL,
            COND(binning, A5XX_RB_RENDER_CNTL_BINNING_PASS) |
            COND(binning, A5XX_RB_RENDER_CNTL_DISABLE_COLOR_PIPE) |
            COND(!blit, 0x8));
   emit_reg(&b, REG_A5XX_GRAS_SC_CNTL,
            0x00000008 |
            COND(binning, A5XX_GRAS_SC_CNTL_BINNING_PASS));
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_vis_override(uint32_t *out, uint32_t val)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt7(&b, CP_SET_VISIBILITY_OVERRIDE, 1);
   emit(&b, val);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_tile_init(uint32_t *out,
                          uint32_t nr_cbufs,
                          const struct tu_a5xx_hw_mrt *bufs,
                          const struct tu_a5xx_hw_zs *zs,
                          const struct tu_a5xx_hw_gmem_layout *gmem,
                          uint32_t num_sp_cores,
                          uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t sp_pwr = num_sp_cores ? (num_sp_cores - 1) : 0;

   /* Restore 3D mode registers in case a BLIT2D copy ran earlier in this cmdbuf. */
   emit_reg(&b, REG_A5XX_RB_MODE_CNTL, 0x00000044);
   emit_reg(&b, REG_A5XX_SP_MODE_CNTL, 0x0000001e);
   emit_reg(&b, REG_A5XX_TPL1_MODE_CNTL, 0x00000544);
   emit_reg(&b, REG_A5XX_HLSQ_MODE_CNTL, 0x00000001);
   emit_reg(&b, REG_A5XX_VPC_MODE_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL, 0x0);

   emit_lrz_flush(&b, ts_iova);

   emit_reg(&b, REG_A5XX_GRAS_CL_CNTL, 0x00000080);

   emit_pkt7(&b, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   emit(&b, 0x0);

   emit_reg(&b, REG_A5XX_PC_POWER_CNTL, sp_pwr);
   emit_reg(&b, REG_A5XX_VFD_POWER_CNTL, sp_pwr);

   emit_wfi(&b);
   emit_reg(&b, REG_A5XX_RB_CCU_CNTL, 0x7c13c080);

   emit_zs_impl(&b, zs, gmem);
   emit_mrt_impl(&b, nr_cbufs, bufs, false, gmem);

   emit_reg(&b, REG_A5XX_VPC_SO_OVERRIDE, 0x0);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_binning_prologue(uint32_t *out,
                                 const struct tu_a5xx_hw_gmem_layout *gmem,
                                 uint64_t vsc_size_iova,
                                 uint64_t vsc_pipe_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t x2 = gmem->width - 1;
   const uint32_t y2 = gmem->height - 1;

   emit_render_mode(&b, BINNING);

   emit_reg(&b, REG_A5XX_RB_CNTL,
            A5XX_RB_CNTL_WIDTH(gmem->bin_w) |
            A5XX_RB_CNTL_HEIGHT(gmem->bin_h));

   emit_pkt4(&b, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   emit(&b, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(0) |
            A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(0));
   emit(&b, A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(x2) |
            A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(y2));

   emit_pkt4(&b, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   emit(&b, A5XX_RB_RESOLVE_CNTL_1_X(0) | A5XX_RB_RESOLVE_CNTL_1_Y(0));
   emit(&b, A5XX_RB_RESOLVE_CNTL_2_X(x2) | A5XX_RB_RESOLVE_CNTL_2_Y(y2));

   emit_pkt4(&b, REG_A5XX_VSC_BIN_SIZE, 3);
   emit(&b, A5XX_VSC_BIN_SIZE_WIDTH(gmem->bin_w) |
            A5XX_VSC_BIN_SIZE_HEIGHT(gmem->bin_h));
   emit_qw(&b, vsc_size_iova);

   emit_pkt4(&b, REG_A5XX_UNKNOWN_0BC5, 2);
   emit(&b, 0x0);
   emit(&b, 0x0);

   emit_pkt4(&b, REG_A5XX_VSC_PIPE_CONFIG_REG(0), A5XX_VSC_NUM_PIPES);
   for (uint32_t i = 0; i < A5XX_VSC_NUM_PIPES; i++) {
      const struct tu_a5xx_hw_vsc_pipe *pipe = &gmem->vsc_pipe[i];
      emit(&b, A5XX_VSC_PIPE_CONFIG_REG_X(pipe->x) |
               A5XX_VSC_PIPE_CONFIG_REG_Y(pipe->y) |
               A5XX_VSC_PIPE_CONFIG_REG_W(pipe->w) |
               A5XX_VSC_PIPE_CONFIG_REG_H(pipe->h));
   }

   emit_pkt4(&b, REG_A5XX_VSC_PIPE_DATA_ADDRESS_LO(0), A5XX_VSC_NUM_PIPES * 2);
   for (uint32_t i = 0; i < A5XX_VSC_NUM_PIPES; i++)
      emit_qw(&b, vsc_pipe_iova + (uint64_t)i * A5XX_VSC_PIPE_SIZE);

   emit_pkt4(&b, REG_A5XX_VSC_PIPE_DATA_LENGTH_REG(0), A5XX_VSC_NUM_PIPES);
   for (uint32_t i = 0; i < A5XX_VSC_NUM_PIPES; i++)
      emit(&b, A5XX_VSC_PIPE_SIZE - 32);

   emit_msaa_one(&b);

   emit_reg(&b, REG_A5XX_VPC_MODE_CNTL, A5XX_VPC_MODE_CNTL_BINNING_PASS);
   emit_event(&b, VSC_BINNING_START, 0, false);

   emit_reg(&b, REG_A5XX_RB_WINDOW_OFFSET,
            A5XX_RB_WINDOW_OFFSET_X(0) | A5XX_RB_WINDOW_OFFSET_Y(0));

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_binning_epilogue(uint32_t *out, uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_event(&b, VSC_BINNING_END, ts_iova, false);
   emit_event(&b, CACHE_FLUSH_TS, ts_iova, true);
   emit_wfi(&b);
   emit_reg(&b, REG_A5XX_VPC_MODE_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_VPC_SO_OVERRIDE, A5XX_VPC_SO_OVERRIDE_SO_DISABLE);
   emit_lrz_flush(&b, ts_iova);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_set_render_mode_gmem(uint32_t *out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_render_mode(&b, GMEM);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_tile_prep(uint32_t *out,
                          const struct tu_a5xx_hw_gmem_tile *tile,
                          bool use_binning,
                          const struct tu_a5xx_hw_gmem_layout *gmem,
                          uint64_t vsc_size_iova,
                          uint64_t vsc_pipe_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t x1 = tile->xoff;
   const uint32_t y1 = tile->yoff;
   const uint32_t x2 = tile->xoff + tile->bin_w - 1;
   const uint32_t y2 = tile->yoff + tile->bin_h - 1;

   emit_pkt4(&b, REG_A5XX_GRAS_SC_WINDOW_SCISSOR_TL, 2);
   emit(&b, A5XX_GRAS_SC_WINDOW_SCISSOR_TL_X(x1) |
            A5XX_GRAS_SC_WINDOW_SCISSOR_TL_Y(y1));
   emit(&b, A5XX_GRAS_SC_WINDOW_SCISSOR_BR_X(x2) |
            A5XX_GRAS_SC_WINDOW_SCISSOR_BR_Y(y2));

   emit_pkt4(&b, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   emit(&b, A5XX_RB_RESOLVE_CNTL_1_X(x1) | A5XX_RB_RESOLVE_CNTL_1_Y(y1));
   emit(&b, A5XX_RB_RESOLVE_CNTL_2_X(x2) | A5XX_RB_RESOLVE_CNTL_2_Y(y2));

   if (use_binning) {
      const struct tu_a5xx_hw_vsc_pipe *pipe = &gmem->vsc_pipe[tile->p];
      emit_pkt7(&b, CP_WAIT_FOR_ME, 0);
      emit_pkt7(&b, CP_SET_VISIBILITY_OVERRIDE, 1);
      emit(&b, 0x0);
      emit_pkt7(&b, CP_SET_BIN_DATA5, 5);
      emit(&b, CP_SET_BIN_DATA5_0_VSC_SIZE(pipe->w * pipe->h) |
               CP_SET_BIN_DATA5_0_VSC_N(tile->n));
      emit_qw(&b, vsc_pipe_iova + (uint64_t)tile->p * A5XX_VSC_PIPE_SIZE);
      emit_qw(&b, vsc_size_iova + (uint64_t)tile->p * 4);
   } else {
      emit_pkt7(&b, CP_SET_VISIBILITY_OVERRIDE, 1);
      emit(&b, 0x1);
   }

   emit_reg(&b, REG_A5XX_RB_WINDOW_OFFSET,
            A5XX_RB_WINDOW_OFFSET_X(x1) | A5XX_RB_WINDOW_OFFSET_Y(y1));
   return (uint32_t)(b.cur - b.start);
}

static void
emit_mem2gmem_surf(struct a5xx_buf *b,
                   uint32_t gmem_base,
                   uint32_t cpp,
                   const struct tu_a5xx_hw_gmem_layout *gmem,
                   enum a5xx_blit_buf buf,
                   uint64_t ts_iova)
{
   const uint32_t stride = gmem->bin_w * cpp;
   const uint32_t size = stride * gmem->bin_h;

   emit_pkt4(b, REG_A5XX_RB_BLIT_FLAG_DST, 4);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, 0x0);

   emit_pkt4(b, REG_A5XX_RB_RESOLVE_CNTL_3, 5);
   emit(b, 0x0);
   emit(b, gmem_base);
   emit(b, 0x0);
   emit(b, A5XX_RB_BLIT_DST_PITCH(stride));
   emit(b, A5XX_RB_BLIT_DST_ARRAY_PITCH(size));

   emit_reg(b, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(buf));
   emit_event(b, CCU_RESOLVE, ts_iova, true);
}

uint32_t
tu_a5xx_hw_emit_mem2gmem(uint32_t *out,
                         const struct tu_a5xx_hw_gmem_layout *gmem,
                         uint32_t nr_cbufs,
                         const struct tu_a5xx_hw_mrt *bufs,
                         uint32_t restore_color_mask,
                         const struct tu_a5xx_hw_zs *zs,
                         bool restore_zs,
                         uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };

   emit_mrt_impl(&b, nr_cbufs, bufs, false, NULL);
   emit_reg(&b, REG_A5XX_RB_CNTL,
            A5XX_RB_CNTL_WIDTH(gmem->bin_w) |
            A5XX_RB_CNTL_HEIGHT(gmem->bin_h) |
            A5XX_RB_CNTL_BYPASS);
   emit_msaa_one(&b);
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL, 0x0);

   for (uint32_t i = 0; i < nr_cbufs && i < 8; i++) {
      if (!bufs[i].valid || !(restore_color_mask & (1u << i)))
         continue;
      emit_mem2gmem_surf(&b, gmem->cbuf_base[i], gmem->cbuf_cpp[i],
                         gmem, (enum a5xx_blit_buf)(BLIT_MRT0 + i), ts_iova);
   }

   if (restore_zs && zs && zs->valid) {
      /* Hack-import linear sysmem depth/stencil via MRT0 (matches fd5_gmem.c). */
      const enum a5xx_color_fmt fmt = a5xx_pipe2color(zs->format);
      emit_pkt4(&b, REG_A5XX_RB_MRT_BUF_INFO(0), 5);
      emit(&b, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(fmt) |
               A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_LINEAR) |
               A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(WZYX));
      emit(&b, A5XX_RB_MRT_PITCH(zs->stride));
      emit(&b, A5XX_RB_MRT_ARRAY_PITCH(zs->layer_stride));
      emit_qw(&b, zs->iova);
      emit_mem2gmem_surf(&b, gmem->zsbuf_base, gmem->zsbuf_cpp,
                         gmem, BLIT_MRT0, ts_iova);
   }

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_tile_renderprep(uint32_t *out,
                                const struct tu_a5xx_hw_gmem_layout *gmem,
                                uint32_t nr_cbufs,
                                const struct tu_a5xx_hw_mrt *bufs,
                                const struct tu_a5xx_hw_zs *zs)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_reg(&b, REG_A5XX_RB_CNTL,
            A5XX_RB_CNTL_WIDTH(gmem->bin_w) |
            A5XX_RB_CNTL_HEIGHT(gmem->bin_h));
   emit_zs_impl(&b, zs, gmem);
   emit_mrt_impl(&b, nr_cbufs, bufs, false, gmem);
   emit_msaa_one(&b);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_gmem_clear_color(uint32_t *out,
                                 uint32_t mrt_idx,
                                 enum pipe_format pfmt,
                                 const uint32_t color_u32[4],
                                 uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   union util_color uc;
   a5xx_pack_clear_color(pfmt, a5xx_pipe2swap(pfmt), color_u32, &uc);

   emit_reg(&b, REG_A5XX_RB_BLIT_CNTL,
            A5XX_RB_BLIT_CNTL_BUF((enum a5xx_blit_buf)(BLIT_MRT0 + mrt_idx)));
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL,
            A5XX_RB_CLEAR_CNTL_FAST_CLEAR | A5XX_RB_CLEAR_CNTL_MASK(0xf));
   emit_pkt4(&b, REG_A5XX_RB_CLEAR_COLOR_DW0, 4);
   emit(&b, uc.ui[0]);
   emit(&b, uc.ui[1]);
   emit(&b, uc.ui[2]);
   emit(&b, uc.ui[3]);
   emit_event(&b, CCU_RESOLVE, ts_iova, true);
   return (uint32_t)(b.cur - b.start);
}

static void
emit_mrt_slot_impl(struct a5xx_buf *b,
                   uint32_t i,
                   const struct tu_a5xx_hw_mrt *buf,
                   const struct tu_a5xx_hw_gmem_layout *gmem)
{
   enum a5xx_color_fmt fmt = 0;
   enum a5xx_tile_mode tile_mode = gmem ? TILE5_2 : TILE5_LINEAR;
   enum a3xx_color_swap swap = WZYX;
   bool srgb = false, sint = false, is_uint = false;
   uint32_t stride = 0, size = 0;
   uint64_t addr = 0;

   if (buf && buf->valid) {
      fmt = a5xx_pipe2color(buf->format);
      srgb = util_format_is_srgb(buf->format);
      sint = util_format_is_pure_sint(buf->format);
      is_uint = util_format_is_pure_uint(buf->format);
      if (gmem) {
         tile_mode = TILE5_2;
         swap = buf->tile_mode ? WZYX : a5xx_pipe2swap(buf->format);
         stride = gmem->bin_w * gmem->cbuf_cpp[i];
         size = stride * gmem->bin_h;
         addr = gmem->cbuf_base[i];
      } else {
         tile_mode = (enum a5xx_tile_mode)buf->tile_mode;
         swap = tile_mode ? WZYX : a5xx_pipe2swap(buf->format);
         stride = buf->stride;
         size = buf->layer_stride;
         addr = buf->iova;
      }
   }

   emit_pkt4(b, REG_A5XX_RB_MRT_BUF_INFO(i), 5);
   emit(b, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(fmt) |
           A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(tile_mode) |
           A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(swap) |
           COND(gmem != NULL, 0x800) |
           COND(srgb, A5XX_RB_MRT_BUF_INFO_COLOR_SRGB));
   emit(b, A5XX_RB_MRT_PITCH(stride));
   emit(b, A5XX_RB_MRT_ARRAY_PITCH(size));
   emit_qw(b, addr);

   emit_reg(b, REG_A5XX_SP_FS_MRT_REG(i),
            A5XX_SP_FS_MRT_REG_COLOR_FORMAT(fmt) |
            COND(sint, A5XX_SP_FS_MRT_REG_COLOR_SINT) |
            COND(is_uint, A5XX_SP_FS_MRT_REG_COLOR_UINT) |
            COND(srgb, A5XX_SP_FS_MRT_REG_COLOR_SRGB));

   emit_pkt4(b, REG_A5XX_RB_MRT_FLAG_BUFFER(i), 4);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, A5XX_RB_MRT_FLAG_BUFFER_PITCH(0));
   emit(b, A5XX_RB_MRT_FLAG_BUFFER_ARRAY_PITCH(0));
}

uint32_t
tu_a5xx_hw_emit_gmem_clear_ds(uint32_t *out,
                              const struct tu_a5xx_hw_gmem_layout *gmem,
                              const struct tu_a5xx_hw_mrt *mrt0,
                              enum pipe_format pfmt,
                              bool clear_depth,
                              bool clear_stencil,
                              double depth,
                              uint8_t stencil,
                              uint64_t ts_iova)
{
   if (pfmt == PIPE_FORMAT_Z32_FLOAT) {
      if (!clear_depth)
         return 0;
      /* A5xx BLIT_ZS fast-clear rejects DEPTH5_32; alias zsbuf in GMEM as
       * RB5_R32_FLOAT MRT0 (TILE5_2), clear it, invalidate depth CCU, then
       * restore MRT0.
       */
      struct a5xx_buf b = { .start = out, .cur = out };
      const uint32_t stride = gmem->bin_w * 4;
      const uint32_t size = stride * gmem->bin_h;
      const float d = (float)depth;
      uint32_t bits = 0;
      memcpy(&bits, &d, sizeof(bits));

      emit_pkt4(&b, REG_A5XX_RB_MRT_BUF_INFO(0), 5);
      emit(&b, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(RB5_R32_FLOAT) |
               A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_2) |
               A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(WZYX) |
               0x800);
      emit(&b, A5XX_RB_MRT_PITCH(stride));
      emit(&b, A5XX_RB_MRT_ARRAY_PITCH(size));
      emit_qw(&b, gmem->zsbuf_base);

      emit_reg(&b, REG_A5XX_SP_FS_MRT_REG(0),
               A5XX_SP_FS_MRT_REG_COLOR_FORMAT(RB5_R32_FLOAT));
      emit_pkt4(&b, REG_A5XX_RB_MRT_FLAG_BUFFER(0), 4);
      emit(&b, 0x0); emit(&b, 0x0); emit(&b, 0x0); emit(&b, 0x0);

      emit_reg(&b, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(BLIT_MRT0));
      emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL,
               A5XX_RB_CLEAR_CNTL_FAST_CLEAR | A5XX_RB_CLEAR_CNTL_MASK(0xf));
      emit_pkt4(&b, REG_A5XX_RB_CLEAR_COLOR_DW0, 4);
      emit(&b, bits); emit(&b, 0); emit(&b, 0); emit(&b, 0);
      emit_event(&b, CCU_RESOLVE, ts_iova, true);
      emit_event(&b, PC_CCU_INVALIDATE_DEPTH, ts_iova, false);

      emit_mrt_slot_impl(&b, 0, mrt0, gmem);
      return (uint32_t)(b.cur - b.start);
   }

   uint32_t mask = 0;
   if (clear_depth)
      mask |= 0x1;
   if (clear_stencil)
      mask |= 0x2;
   if (!mask)
      return 0;

   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t packed = util_pack_z_stencil(pfmt, depth, stencil);
   emit_reg(&b, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(BLIT_ZS));
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL,
            A5XX_RB_CLEAR_CNTL_FAST_CLEAR | A5XX_RB_CLEAR_CNTL_MASK(mask));
   emit_reg(&b, REG_A5XX_RB_CLEAR_COLOR_DW0, packed);
   emit_event(&b, CCU_RESOLVE, ts_iova, true);
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_gmem_clear_end(uint32_t *out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL, 0x0);
   return (uint32_t)(b.cur - b.start);
}

static void
emit_gmem2mem_surf(struct a5xx_buf *b,
                   uint64_t sysmem_iova,
                   uint32_t pitch,
                   uint32_t layer_stride,
                   bool tiled,
                   enum a5xx_blit_buf buf,
                   uint64_t ts_iova)
{
   emit_pkt4(b, REG_A5XX_RB_BLIT_FLAG_DST, 4);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, 0x0);
   emit(b, 0x0);

   emit_pkt4(b, REG_A5XX_RB_RESOLVE_CNTL_3, 5);
   emit(b, 0x00000004 | COND(tiled, A5XX_RB_RESOLVE_CNTL_3_TILED));
   emit_qw(b, sysmem_iova);
   emit(b, A5XX_RB_BLIT_DST_PITCH(pitch));
   emit(b, A5XX_RB_BLIT_DST_ARRAY_PITCH(layer_stride));

   emit_reg(b, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(buf));
   emit_reg(b, REG_A5XX_RB_CLEAR_CNTL, 0x0);
   emit_event(b, CCU_RESOLVE, ts_iova, true);
}

uint32_t
tu_a5xx_hw_emit_gmem2mem(uint32_t *out,
                         const struct tu_a5xx_hw_gmem_layout *gmem,
                         uint32_t nr_cbufs,
                         const struct tu_a5xx_hw_mrt *bufs,
                         uint32_t store_color_mask,
                         const struct tu_a5xx_hw_zs *zs,
                         bool store_zs,
                         uint64_t ts_iova)
{
   (void)gmem;
   struct a5xx_buf b = { .start = out, .cur = out };

   if (store_zs && zs && zs->valid) {
      emit_gmem2mem_surf(&b, zs->iova, zs->stride, zs->layer_stride,
                         false, BLIT_ZS, ts_iova);
   }
   for (uint32_t i = 0; i < nr_cbufs && i < 8; i++) {
      if (!bufs[i].valid || !(store_color_mask & (1u << i)))
         continue;
      emit_gmem2mem_surf(&b, bufs[i].iova, bufs[i].stride, bufs[i].layer_stride,
                         bufs[i].tile_mode != 0,
                         (enum a5xx_blit_buf)(BLIT_MRT0 + i), ts_iova);
   }
   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_tile_fini(uint32_t *out, uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt7(&b, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   emit(&b, 0x0);
   emit_lrz_flush(&b, ts_iova);
   emit_wfi(&b);
   emit_event(&b, CACHE_FLUSH_TS, ts_iova, true);
   emit_event(&b, PC_CCU_INVALIDATE_COLOR, ts_iova, false);
   emit_event(&b, PC_CCU_INVALIDATE_DEPTH, ts_iova, false);
   emit_cache_flush(&b);
   emit_render_mode(&b, BYPASS);
   emit_wfi(&b);
   emit_reg(&b, REG_A5XX_RB_CCU_CNTL, 0x10000000);
   emit_reg(&b, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);
   return (uint32_t)(b.cur - b.start);
}

/* ---- Milestone 20: LRZ (Z16/Z24) in GMEM ---- */

uint32_t
tu_a5xx_hw_lrz_calc(uint32_t width,
                    uint32_t height,
                    uint32_t *pitch_out,
                    uint32_t *height_out)
{
   /* Matches fdl5_lrz_layout_init() for single-sample targets. */
   const uint32_t lrz_pitch = align(DIV_ROUND_UP(width, 8), 64);
   const uint32_t lrz_height = DIV_ROUND_UP(height, 8);
   if (pitch_out)
      *pitch_out = lrz_pitch;
   if (height_out)
      *height_out = lrz_height;
   return lrz_pitch * lrz_height * 2u + 0x1000u;
}

uint32_t
tu_a5xx_hw_emit_lrz_clear(uint32_t *out,
                          uint64_t lrz_iova,
                          uint32_t lrz_pitch,
                          uint32_t lrz_height,
                          double depth,
                          uint64_t ts_iova)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   const uint32_t clear_z16 = util_pack_z(PIPE_FORMAT_Z16_UNORM, depth);
   const uint32_t data_bytes = lrz_pitch * lrz_height * 2u;

   emit_wfi(&b);
   emit_reg(&b, REG_A5XX_RB_CCU_CNTL, 0x10000000);
   emit_reg(&b, REG_A5XX_HLSQ_UPDATE_CNTL, 0x20fffff);
   emit_reg(&b, REG_A5XX_GRAS_SU_CNTL,
            A5XX_GRAS_SU_CNTL_LINEHALFWIDTH(0.0f) |
            A5XX_GRAS_SU_CNTL_LINE_MODE(BRESENHAM));
   emit_reg(&b, REG_A5XX_GRAS_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_GRAS_CL_CNTL, 0x00000181);
   emit_reg(&b, REG_A5XX_GRAS_LRZ_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_RB_RENDER_CNTL, 0x0);
   emit_reg(&b, REG_A5XX_RB_DEST_MSAA_CNTL,
            A5XX_RB_DEST_MSAA_CNTL_SAMPLES(MSAA_ONE));
   emit_reg(&b, REG_A5XX_RB_BLIT_CNTL, A5XX_RB_BLIT_CNTL_BUF(BLIT_MRT0));
   emit_reg(&b, REG_A5XX_RB_CLEAR_CNTL,
            A5XX_RB_CLEAR_CNTL_FAST_CLEAR | A5XX_RB_CLEAR_CNTL_MASK(0xf));
   emit_reg(&b, REG_A5XX_RB_CNTL, A5XX_RB_CNTL_BYPASS);

   /* Zero the 4 KiB GRAS_LRZ_FAST_CLEAR_BUFFER at offset 0 (64x32 R16_UNORM). */
   emit_pkt4(&b, REG_A5XX_RB_MRT_BUF_INFO(0), 5);
   emit(&b, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(RB5_R16_UNORM) |
            A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_LINEAR) |
            A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(WZYX));
   emit(&b, A5XX_RB_MRT_PITCH(64u * 2u));
   emit(&b, A5XX_RB_MRT_ARRAY_PITCH(0x1000u));
   emit_qw(&b, lrz_iova);
   emit_reg(&b, REG_A5XX_RB_CLEAR_COLOR_DW0, 0x0);
   emit_pkt4(&b, REG_A5XX_VSC_RESOLVE_CNTL, 2);
   emit(&b, A5XX_VSC_RESOLVE_CNTL_X(64u) | A5XX_VSC_RESOLVE_CNTL_Y(32u));
   emit(&b, 0x0);
   emit_pkt4(&b, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   emit(&b, A5XX_RB_RESOLVE_CNTL_1_X(0) | A5XX_RB_RESOLVE_CNTL_1_Y(0));
   emit(&b, A5XX_RB_RESOLVE_CNTL_2_X(63u) | A5XX_RB_RESOLVE_CNTL_2_Y(31u));
   emit_event(&b, CCU_RESOLVE, ts_iova, true);
   emit_wfi(&b);

   /* Clear LRZ buffer at offset 0x1000 to packed Z16 depth clear value. */
   emit_pkt4(&b, REG_A5XX_RB_MRT_BUF_INFO(0), 5);
   emit(&b, A5XX_RB_MRT_BUF_INFO_COLOR_FORMAT(RB5_R16_UNORM) |
            A5XX_RB_MRT_BUF_INFO_COLOR_TILE_MODE(TILE5_LINEAR) |
            A5XX_RB_MRT_BUF_INFO_COLOR_SWAP(WZYX));
   emit(&b, A5XX_RB_MRT_PITCH(lrz_pitch * 2u));
   emit(&b, A5XX_RB_MRT_ARRAY_PITCH(data_bytes));
   emit_qw(&b, lrz_iova + 0x1000u);
   emit_reg(&b, REG_A5XX_RB_CLEAR_COLOR_DW0, clear_z16);
   emit_pkt4(&b, REG_A5XX_VSC_RESOLVE_CNTL, 2);
   emit(&b, A5XX_VSC_RESOLVE_CNTL_X(lrz_pitch) | A5XX_VSC_RESOLVE_CNTL_Y(lrz_height));
   emit(&b, 0x0);
   emit_pkt4(&b, REG_A5XX_RB_RESOLVE_CNTL_1, 2);
   emit(&b, A5XX_RB_RESOLVE_CNTL_1_X(0) | A5XX_RB_RESOLVE_CNTL_1_Y(0));
   emit(&b, A5XX_RB_RESOLVE_CNTL_2_X(lrz_pitch - 1u) | A5XX_RB_RESOLVE_CNTL_2_Y(lrz_height - 1u));
   emit_event(&b, CCU_RESOLVE, ts_iova, true);
   emit_wfi(&b);

   return (uint32_t)(b.cur - b.start);
}

uint32_t
tu_a5xx_hw_emit_lrz_cntl(uint32_t *out,
                         uint32_t lrz_cntl,
                         uint32_t **cntl_dword_out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_pkt4(&b, REG_A5XX_GRAS_LRZ_CNTL, 1);
   if (cntl_dword_out)
      *cntl_dword_out = b.cur;
   emit(&b, lrz_cntl);
   return (uint32_t)(b.cur - b.start);
}

static void
a5xx_update_lrz_stencil(uint32_t *gras_lrz_cntl,
                        bool *lrz_write,
                        const struct tu_a5xx_hw_stencil_op *s)
{
   const bool writes = (s->write_mask != 0) &&
      (s->fail_op != 0 || s->pass_op != 0 || s->zfail_op != 0); /* 0 = KEEP */
   switch (s->func) {
   case 7: /* VK_COMPARE_OP_ALWAYS */
      if (writes) {
         *gras_lrz_cntl = 0;
         *lrz_write = false;
      }
      break;
   case 0: /* VK_COMPARE_OP_NEVER */
      *lrz_write = false;
      break;
   default:
      *lrz_write = false;
      if (writes)
         *gras_lrz_cntl = 0;
      break;
   }
}

void
tu_a5xx_hw_calc_lrz_cntl(const struct tu_a5xx_hw_zsa *zsa,
                         const struct tu_a5xx_hw_blend *blend,
                         const struct tu_a5xx_hw_stage_fs *fs,
                         int *dir_inout,
                         bool *valid_inout,
                         uint32_t *draw_cntl_out,
                         uint32_t *bin_cntl_out)
{
   *draw_cntl_out = 0;
   *bin_cntl_out = 0;
   if (!*valid_inout)
      return;

   uint32_t cntl = 0;
   bool lrz_write = false;
   bool invalidate = false;
   int zsa_dir = 0;

   if (zsa->depth_test) {
      lrz_write = zsa->depth_write;
      switch (zsa->depth_func) {
      case 1: /* VK_COMPARE_OP_LESS */
      case 3: /* VK_COMPARE_OP_LESS_OR_EQUAL */
         cntl = A5XX_GRAS_LRZ_CNTL_ENABLE;
         zsa_dir = 1;
         break;
      case 4: /* VK_COMPARE_OP_GREATER */
      case 6: /* VK_COMPARE_OP_GREATER_OR_EQUAL */
         cntl = A5XX_GRAS_LRZ_CNTL_ENABLE | A5XX_GRAS_LRZ_CNTL_GREATER;
         zsa_dir = 2;
         break;
      case 0: /* VK_COMPARE_OP_NEVER */
         cntl = A5XX_GRAS_LRZ_CNTL_ENABLE;
         lrz_write = false;
         zsa_dir = 1;
         break;
      case 7: /* VK_COMPARE_OP_ALWAYS */
      case 5: /* VK_COMPARE_OP_NOT_EQUAL */
         cntl = 0;
         lrz_write = false;
         if (zsa->depth_write)
            invalidate = true;
         break;
      case 2: /* VK_COMPARE_OP_EQUAL */
      default:
         cntl = 0;
         lrz_write = false;
         break;
      }
   }

   if (zsa->stencil_test) {
      a5xx_update_lrz_stencil(&cntl, &lrz_write, &zsa->front);
      a5xx_update_lrz_stencil(&cntl, &lrz_write, &zsa->back);
   }

   bool blend_lrz_write = !blend->alpha_to_coverage && !blend->logic_op_enable;
   for (uint32_t i = 0; i < blend->rt_count && i < 8; i++) {
      if (blend->rt[i].blend_enable)
         blend_lrz_write = false;
   }

   const bool no_lrz = fs->writes_pos || fs->no_earlyz;
   const bool no_lrz_write = no_lrz || fs->has_kill;

   if (no_lrz && zsa->depth_test && zsa->depth_write)
      *valid_inout = false;
   if (zsa->depth_test && *dir_inout != 0 && zsa_dir != 0 && *dir_inout != zsa_dir)
      *valid_inout = false;
   if (invalidate)
      *valid_inout = false;

   if (!*valid_inout || no_lrz || cntl == 0)
      return;

   *draw_cntl_out = cntl;
   *bin_cntl_out = cntl | ((lrz_write && !no_lrz_write && blend_lrz_write)
                           ? A5XX_GRAS_LRZ_CNTL_LRZ_WRITE : 0);

   if (zsa->depth_test && zsa->depth_write && zsa_dir != 0)
      *dir_inout = zsa_dir;
}
