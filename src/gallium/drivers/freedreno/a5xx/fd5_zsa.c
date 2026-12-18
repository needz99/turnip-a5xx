/*
 * Copyright © 2016 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "pipe/p_state.h"
#include "util/u_memory.h"
#include "util/u_string.h"

#include "fd5_context.h"
#include "fd5_format.h"
#include "fd5_zsa.h"

static void
update_lrz_stencil(struct fd5_zsa_stateobj *so, enum pipe_compare_func func,
                   bool stencil_write)
{
   switch (func) {
   case PIPE_FUNC_ALWAYS:
      if (stencil_write) {
         so->gras_lrz_cntl = 0;
         so->lrz_write = false;
      }
      break;
   case PIPE_FUNC_NEVER:
      so->lrz_write = false;
      break;
   default:
      so->lrz_write = false;
      if (stencil_write)
         so->gras_lrz_cntl = 0;
      break;
   }
}

void *
fd5_zsa_state_create(struct pipe_context *pctx,
                     const struct pipe_depth_stencil_alpha_state *cso)
{
   struct fd5_zsa_stateobj *so;

   so = CALLOC_STRUCT(fd5_zsa_stateobj);
   if (!so)
      return NULL;

   so->base = *cso;
   so->lrz_direction = FD_LRZ_UNKNOWN;

   if (cso->depth_enabled) {
      if (cso->depth_writemask)
         so->lrz_write = true;

      switch (cso->depth_func) {
      case PIPE_FUNC_LESS:
      case PIPE_FUNC_LEQUAL:
         so->gras_lrz_cntl = A5XX_GRAS_LRZ_CNTL_ENABLE;
         so->lrz_direction = FD_LRZ_LESS;
         break;

      case PIPE_FUNC_GREATER:
      case PIPE_FUNC_GEQUAL:
         so->gras_lrz_cntl =
            A5XX_GRAS_LRZ_CNTL_ENABLE | A5XX_GRAS_LRZ_CNTL_GREATER;
         so->lrz_direction = FD_LRZ_GREATER;
         break;

      case PIPE_FUNC_NEVER:
         so->gras_lrz_cntl = A5XX_GRAS_LRZ_CNTL_ENABLE;
         so->lrz_write = false;
         so->lrz_direction = FD_LRZ_LESS;
         break;

      case PIPE_FUNC_ALWAYS:
      case PIPE_FUNC_NOTEQUAL:
         so->gras_lrz_cntl = 0;
         so->lrz_write = false;
         if (cso->depth_writemask)
            so->invalidate_lrz = true;
         break;

      case PIPE_FUNC_EQUAL:
      default:
         so->gras_lrz_cntl = 0;
         so->lrz_write = false;
         break;
      }
   }

   if (cso->stencil[0].enabled) {
      update_lrz_stencil(so, cso->stencil[0].func,
                         util_writes_stencil(&cso->stencil[0]));
      if (cso->stencil[1].enabled)
         update_lrz_stencil(so, cso->stencil[1].func,
                            util_writes_stencil(&cso->stencil[1]));
   }

   if (cso->alpha_enabled && cso->alpha_func != PIPE_FUNC_ALWAYS)
      so->lrz_write = false;

   so->rb_depth_cntl |=
      A5XX_RB_DEPTH_CNTL_ZFUNC(cso->depth_func); /* maps 1:1 */

   if (cso->depth_enabled)
      so->rb_depth_cntl |=
         A5XX_RB_DEPTH_CNTL_Z_TEST_ENABLE | A5XX_RB_DEPTH_CNTL_Z_READ_ENABLE;

   if (cso->depth_writemask)
      so->rb_depth_cntl |= A5XX_RB_DEPTH_CNTL_Z_WRITE_ENABLE;

   if (cso->stencil[0].enabled) {
      const struct pipe_stencil_state *s = &cso->stencil[0];

      so->rb_stencil_control |=
         A5XX_RB_STENCIL_CONTROL_STENCIL_READ |
         A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE |
         A5XX_RB_STENCIL_CONTROL_FUNC(s->func) | /* maps 1:1 */
         A5XX_RB_STENCIL_CONTROL_FAIL(fd_stencil_op(s->fail_op)) |
         A5XX_RB_STENCIL_CONTROL_ZPASS(fd_stencil_op(s->zpass_op)) |
         A5XX_RB_STENCIL_CONTROL_ZFAIL(fd_stencil_op(s->zfail_op));
      so->rb_stencilrefmask |=
         A5XX_RB_STENCILREFMASK_STENCILWRITEMASK(s->writemask) |
         A5XX_RB_STENCILREFMASK_STENCILMASK(s->valuemask);

      if (cso->stencil[1].enabled) {
         const struct pipe_stencil_state *bs = &cso->stencil[1];

         so->rb_stencil_control |=
            A5XX_RB_STENCIL_CONTROL_STENCIL_ENABLE_BF |
            A5XX_RB_STENCIL_CONTROL_FUNC_BF(bs->func) | /* maps 1:1 */
            A5XX_RB_STENCIL_CONTROL_FAIL_BF(fd_stencil_op(bs->fail_op)) |
            A5XX_RB_STENCIL_CONTROL_ZPASS_BF(fd_stencil_op(bs->zpass_op)) |
            A5XX_RB_STENCIL_CONTROL_ZFAIL_BF(fd_stencil_op(bs->zfail_op));
         so->rb_stencilrefmask_bf |=
            A5XX_RB_STENCILREFMASK_BF_STENCILWRITEMASK(bs->writemask) |
            A5XX_RB_STENCILREFMASK_BF_STENCILMASK(bs->valuemask);
      }
   }

   if (cso->alpha_enabled) {
      uint32_t ref = cso->alpha_ref_value * 255.0f;
      so->rb_alpha_control =
         A5XX_RB_ALPHA_CONTROL_ALPHA_TEST |
         A5XX_RB_ALPHA_CONTROL_ALPHA_REF(ref) |
         A5XX_RB_ALPHA_CONTROL_ALPHA_TEST_FUNC(cso->alpha_func);
      //		so->rb_depth_control |=
      //			A5XX_RB_DEPTH_CONTROL_EARLY_Z_DISABLE;
   }

   return so;
}
