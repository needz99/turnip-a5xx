/*
 * Copyright © 2026 turnip-a5xx contributors (AI-assisted bring-up)
 * SPDX-License-Identifier: MIT
 *
 * Register sequences derived from src/gallium/drivers/freedreno/a5xx/
 * (fd5_emit.c, fd5_emit.h, fd5_gmem.c, fd5_draw.c, fd5_blitter.c, fd5_format.c).
 */

#include "tu_a5xx_hw.h"

#include "common/freedreno_common.h"
#include "fd5_hw.h"
#include "freedreno_pm4.h"
#include "util/u_math.h"
#include "util/u_pack_color.h"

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
   case PIPE_FORMAT_B5G6R5_UNORM:
      return RB5_R5G6B5_UNORM;
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_B5G5R5X1_UNORM:
      return RB5_R5G5B5A1_UNORM;
   case PIPE_FORMAT_B4G4R4A4_UNORM:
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
   case PIPE_FORMAT_A8B8G8R8_UNORM:
   case PIPE_FORMAT_X8B8G8R8_UNORM:
   case PIPE_FORMAT_A8B8G8R8_SRGB:
   case PIPE_FORMAT_X8B8G8R8_SRGB:
      return XYZW;
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_X8R8G8B8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_SRGB:
   case PIPE_FORMAT_X8R8G8B8_SRGB:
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
   case 1:
      return RB5_R8_UNORM;
   case 2:
      return RB5_R8G8_UNORM;
   case 4:
      return RB5_R8G8B8A8_UNORM;
   case 8:
      return RB5_R16G16B16A16_UNORM;
   case 16:
      return RB5_R32G32B32A32_FLOAT;
   default:
      return RB5_NONE;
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
emit_bypass_window(struct a5xx_buf *b,
                   uint32_t x1, uint32_t y1,
                   uint32_t x2, uint32_t y2)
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

   emit_reg(b, REG_A5XX_RB_RENDER_CNTL, 0x0);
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
   emit(b, A5XX_RB_2D_SRC_SIZE_PITCH(spitch) |
           A5XX_RB_2D_SRC_SIZE_ARRAY_PITCH(sarr));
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
           A5XX_RB_2D_DST_SIZE_ARRAY_PITCH(darr));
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
   emit_event(&b, PC_CCU_FLUSH_COLOR_TS, ts_iova, true);
   emit_event(&b, PC_CCU_FLUSH_DEPTH_TS, ts_iova, true);
   emit_event(&b, PC_CCU_INVALIDATE_COLOR, ts_iova, false);
   emit_cache_flush(&b);
   return (uint32_t)(b.cur - b.start);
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

   union util_color uc = {0};
   util_pack_color_union(pfmt, &uc, &swapped);

   struct a5xx_buf b = { .start = out, .cur = out };
   emit_bypass_window(&b, x1, y1, x2, y2);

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
   if (dfmt == DEPTH5_NONE || dfmt == DEPTH5_32)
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

   emit_bypass_window(&b, x1, y1, x2, y2);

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
tu_a5xx_hw_wfi(uint32_t *out)
{
   struct a5xx_buf b = { .start = out, .cur = out };
   emit_wfi(&b);
   return (uint32_t)(b.cur - b.start);
}
