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

#ifdef __cplusplus
}
#endif

#endif /* TU_A5XX_HW_H */
