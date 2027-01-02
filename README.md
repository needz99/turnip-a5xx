# turnip-a5xx

[![AI-Assisted](https://img.shields.io/badge/development-AI--Assisted-blueviolet)](#ai-assisted-development-notice)
[![Upstream Base](https://img.shields.io/badge/Mesa%20Base-26.3.2-blue)](https://gitlab.freedesktop.org/mesa/mesa)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.1.363%20%2B%20KHR-brightgreen)](#milestone-progress-branch-a5xx-vulkan-wip)
[![Target GPU](https://img.shields.io/badge/Adreno-5xx%20%2F%20A506-green)](#target-hardware)
[![Kernel](https://img.shields.io/badge/DRM%2FKMD-msm%20(mainline)-orange)](#target-hardware)

Experimental **Vulkan (Turnip `a5xx` bring-up)** and **tuned Freedreno (`a5xx`)** fork based on **Mesa 26.3.2**, targeting Qualcomm Adreno 5xx GPUs on mainline Linux (`drm/msm`).

> [!IMPORTANT]
> ### AI-Assisted Development Notice
> This repository is **AI-assisted** (`ai-assisted`): code exploration, patch drafting, and boilerplate generation are performed with AI tooling under human supervision, hardware debugging, and on-device testing on physical Adreno 506 silicon.
>
> **Status:** Experimental bring-up (`a5xx-vulkan-wip`). Vulkan `1.1.363` renders `vkcube --validate`, `vkmark`, RetroArch XMB, PPSSPP (`rROOTAGE`, `Cave Story`), and Azahar 3DS (*Digimon World Re-Digitize Decode*) on `FD506` with zero GPU/IOMMU faults in tests. Contributions, code reviews, register corrections, and reports from other `a5xx` users are very welcome!

---

## Branches

- **`main`** (`76ccaf1`): Mesa 26.3.2 base with tuned Gallium `fd5` fixes (`TILE5_3` swap/linear demotion, LRZ hardening, GMEM alignment, DRM modifier handling).
- **`a5xx-vulkan-wip`**: Experimental Turnip `a5xx` Vulkan driver (`turnip-a5xx`, milestones **M1–M24** on top of `main`).

---

## Why This Project Exists

Upstream Mesa Turnip (`src/freedreno/vulkan/`) targets **Adreno 6xx/7xx/8xx (`gen >= 6`)**, leaving **Adreno 5xx** without open-source Vulkan support on mainline Linux.

Even though Adreno 506 supports Vulkan 1.0 in Qualcomm's proprietary Android driver, bringing it up in Turnip requires adapting `a6xx+` assumptions (descriptor sets, `CP_LOAD_STATE4`, GMEM/blit/resolve, sync, and `a5xx` register emission) to `a5xx` hardware.

---

## Target Hardware

- **Primary Test Device:** Xiaomi Redmi Note 4 / 4X (`mido`, Snapdragon 625 / `msm8953`, **Adreno 506 / `FD506`**, `136 KiB` GMEM, 16 VSC pipes)
- **OS / Userspace:** Debian Trixie 13 `arm64` (`glibc`), X11 & Wayland *(initially started on Void Linux `aarch64`)*
- **Kernel Driver:** Mainline Linux `drm/msm` (`7.1.x`)
- **Potential Sibling GPUs (`a5xx`):** `a505`, `a506`, `a508`, `a509`, `a510`, `a512`, `a530`, `a540`

---

## Milestone Progress (branch `a5xx-vulkan-wip`)

- [x] **Base Setup (`76ccaf1`):** Forked from `mesa-26.3.2` with tuned Gallium `fd5` baseline (`TILE5_3`, LRZ, GMEM alignment, DRM modifiers)
- [x] **M1 (`d32e2da`):** Driver skeleton passing `vulkaninfo --summary` on `FD506`
- [x] **M2 (`cfe7dbb`):** Linear image layout, clears, copies, and Wayland swapchain
- [x] **M3 (`3a480b2`):** Graphics pipeline, descriptors, depth buffer, and `vkcube`
- [x] **M4 (`effb0ed`):** Compute pipelines, SSBOs, storage images, and barriers
- [x] **M5 (`e035255`):** Fill/update buffer, 1:1 blit, indirect draw, and shared compute memory
- [x] **M6 (`ca7c88d`):** Clear `D32_SFLOAT` depth via `RB5_R32_FLOAT` `MRT0`
- [x] **M7 (`715f56d`):** Final Vulkan 1.0 Core symbols & `ir3` `gen < 6` `UBO_PTRS` overlap fix
- [x] **M8 (`260ef37`):** Scaled, flipped & cross-format `CmdBlitImage` shader path
- [x] **M9 (`0c2276b`):** Byte-exact unaligned buffer ↔ image copy fallback
- [x] **M10 (`be2e244`):** Tiled GMEM (`136 KiB`) rendering & HW VSC binning (16 pipes)
- [x] **M11 (`27a8daf`):** Fix `BLIT2D` `ARRAY_PITCH` overfetch IOMMU fault & auto-sysmem GMEM heuristic
- [x] **M12 (`cfac29e`):** `Z32_FLOAT` GMEM, `RB_CCU_CNTL` `BYPASS` fix & 6 `VK_KHR` extensions (`bind_memory2`, `create_renderpass2`, `dedicated_allocation`, `get_memory_requirements2`, `maintenance1`, `storage_buffer_storage_class`)
- [x] **M13 (`5a94b77`):** `TILE5_3` optimal 2D textures & color render targets (canonical `WZYX` swizzle/clear swap handling & unaligned scratch staging)
- [x] **M14 (`ccb2971`):** `pipeline_mutex` for parallel shader compilation, `KHR_maintenance2` + `KHR_multiview` (`KHR_create_renderpass2` deps), recycled cmdbuf upload arena (max 32 chunks) & `a5xx_draw_cache` state dirty-tracking
- [x] **M15 (`c937225`):** Vulkan `1.1.363` core, `KHR_timeline_semaphore` (`vk_sync`), VK 1.1 properties/overrides & `auto_sysmem` heuristic fix (keep `depth_rw` passes in GMEM)
- [x] **M16 (`798e9c6`):** Symmetric 16-bit packed UNORM formats (`R4G4B4A4`, `A4R4G4B4`, `A4B4G4R4`, `R5G6B5`, `R5G5B5A1`) fixing Azahar 3DS scaled `CmdBlitImage` on `VK_FORMAT_R4G4B4A4_UNORM_PACK16`
- [x] **M17 (`7b7b49d`):** `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` (`A5XX_TEX_BUFFER` / `A5XX_TEX_CONST_2_BUFFER`), `VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT`, `CopyDescriptorSet` `dst->gen++`, and expanded `a5xx_pipe2tex` / `a5xx_pipe2vtx` formats (fixing Azahar PICA LUT bindings & unlocking *Digimon World Re-Digitize Decode* opening FMV)
- [x] **M18 (`00fa54f`):** Compressed texture formats (`ETC1`/`ETC2`/`ASTC_LDR`/`DXT1-5`/`RGTC1-2`/`BPTC`, block-aware buffer↔image & image↔image copies), `VK_EXT_index_type_uint8` (`INDEX4_SIZE_8_BIT`), `VK_EXT_custom_border_color`, and `VK_EXT_pipeline_creation_cache_control`
- [x] **M19 (`5ecdd68`):** `VK_EXT_extended_dynamic_state` (all 12 core + `EXT` entrypoints: dynamic cull mode, front face, primitive topology, viewport/scissor with count, `CmdBindVertexBuffers2` dynamic stride & size bounds, depth test/write/compare op, stencil test/op, no-op depth bounds enable)
- [x] **M20 (`fe997a0`):** Hardware LRZ (`Z16_UNORM` / `Z24_UNORM_S8_UINT`) in GMEM (matching `fd5_draw.c`/`fd5_zsa.c`/`fd5_blend.c`: GPU fast-clear, binning-pass LRZ write, tile-pass LRZ test, safe invalidation/disable on `discard`/blend/stencil/`ALWAYS`/dir switch/bypass; `TU_A5XX_NO_LRZ=1` override)
- [x] **M21 (`905b0e6`):** `VK_KHR_depth_stencil_resolve` (`SAMPLE_ZERO` subpass resolve via `CmdCopyImage2` in `CmdNextSubpass2`/`CmdEndRenderPass2`) & `VK_EXT_tooling_info` (via `vk_common_GetPhysicalDeviceToolProperties`)
- [x] **M22 (`8a76e76`):** Graphics-stage FS SSBO/storage image emission (`a5xx_emit_ssbo_and_images`, `HLSQ_FS_CNTL_SSBO_ENABLE`, `TPL1_FS_TEX_COUNT = ~0u` — fixing missing bindings on Azahar `img=1` draws), `DUAL_COLOR_IN_ENABLE` on `SP_BLEND_CNTL`/`RB_BLEND_CNTL`, 8/16-bit `PC_RESTART_INDEX`, independent front/back dynamic stencil masks/ref tracking, single-sample `gl_SampleMask` ignore, format-drop `mesa_loge` warnings, and `TU_A5XX_DIAG=1` draw diagnostic
- [x] **M23 (`fc3ee64`):** Map `PIPE_FORMAT_A1B5G5R5_UNORM` & `PIPE_FORMAT_A1R5G5B5_UNORM` to `TFMT5_1_5_5_5_UNORM` (`0x0c`, verified on `FD506` with `ZYXW`/`XYZW` swizzles — fixing missing UI icons/avatars in Azahar *Digimon World Re-Digitize Decode*), add fast `BLIT2D` raw linear same-format `CmdCopyImage2` fallback (eliminating `unsupported CmdCopyImage format` spam), guard `RB_2D_{SRC,DST}_SIZE_ARRAY_PITCH` `> 0x3fffc0` to `0`, and log format names + tile modes on unsupported `CmdCopyImage2`
- [x] **M24 (`8c79079`):** Map `PIPE_FORMAT_A1B5G5R5_UNORM` & `PIPE_FORMAT_A1R5G5B5_UNORM` to `RB5_R5G5B5A1_UNORM` (`0x0a`) with `COLOR_SWAP = XYZW` / `ZYXW`, pack clear color in canonical `R5G5B5A1` `WZYX` order, and keep both formats linear (`tu_a5xx_hw_can_tile_format`) to match `TFMT5_1_5_5_5_UNORM` (`0x0c`) — fixing dropped clears/draws on `64x248` `R5G5B5A1` render targets and making DIGITTER message boxes render cleanly in Azahar *Digimon World Re-Digitize Decode*

---

## Verified Test Results (`FD506`, M24)

- **Driver identity:** `driverName = turnip-a5xx`, `apiVersion = 1.1.363`, `driverVersion = 26.3.2`
- **Correctness suites (zero new `dmesg` GPU/IOMMU faults):**
  - `test_m24_rb1555`: **4/4 PASS** (`DEFAULT` & `NO_GMEM`: `R5G5B5A1_PACK16` & `B5G5R5A1_PACK16` × `LINEAR`/`OPTIMAL`, pixel-exact `0xf801/0x07c1/0x003f/0xfffe` & `0x003f/0x07c1/0xf801/0xfffe`)
  - `test_m24_clear`: **7/7 PASS** (`CmdClearColorImage` zero/R/G/B/mid on `R5G5B5A1_PACK16` & `B5G5R5A1_PACK16`, `bad=0/16384`)
  - `test_m23_copy`: **3/3 PASS** (`A1R5G5B5_PACK16`, `R5G5B5A1_PACK16`, `B5G5R5A1_PACK16` `CmdCopyImage` `56x8` `(0,248)->(8,0)`, `bad=0/16384`)
  - `test_1555`: **3/3 PASS** (`R5G5B5A1_PACK16`, `B5G5R5A1_PACK16`, `A1R5G5B5_PACK16` pixel-exact `TL/TR/BL/BR`)
  - `test_blit2d_4m`: **PASS** (`1024x1024x4` linear round-trip `bad=0/1048576` with `> 0x3fffc0` guarded to `0`)
  - `test_m22`: **9/9 PASS** × 3 modes (`DEFAULT GMEM`, `FORCE_GMEM=1`, `NO_GMEM=1`: `dual_src_blend`, `UINT16`/`UINT8` `primitiveRestart`, single-face dynamic stencil preserving back face)
  - `test_m22_img`: **3/3 PASS** (graphics FS `imageLoad`, `imageStore`, `SSBO` write)
  - `test_m21`: **3/3 PASS** (`DEFAULT` & `NO_GMEM`: `VK_EXT_tooling_info`, `depth_stencil_resolve` props, `D24S8` `SAMPLE_ZERO` resolve `raw=0x5a400000`, `z=0.2500`, `s=0x5a`)
  - `test_m20`: **8/8 PASS** × 4 modes (`DEFAULT LRZ ON`, `NO_LRZ=1`, `NO_BINNING=1`, `NO_GMEM=1`: `D24S8` & `D16` `LESS`+`discard`, blend overlay, reverse-Z `GREATER`, mid-RP `ALWAYS` invalidation)
  - `test_m19`: **9/9 PASS** × 3 modes (`DEFAULT GMEM`, `FORCE_GMEM=1`, `NO_GMEM=1`: dynamic cull/front-face/topology, `ScissorWithCount`, `CmdBindVertexBuffers2` stride + NULL preservation, depth test/write/compare op, stencil test/op)
  - `test_m18`: **6/6 PASS** in GMEM & `NO_GMEM` (`VK_PIPELINE_COMPILE_REQUIRED`, `BC1_RGBA`, `ETC2_RGBA8`, `ASTC_4x4` copy round-trip + sampling, `VK_EXT_custom_border_color`, `VK_EXT_index_type_uint8`)
  - `test_m17`: **PASS** (`RGBA8` + `RG8` `uniform samplerBuffer` `texelFetch` exact match `(255,128,16,255)` in GMEM & `NO_GMEM`)
  - `test_m16`: **16/16 PASS** (`R4G4B4A4`, `B4G4R4A4`, `A4R4G4B4`, `A4B4G4R4`, `R5G6B5`, `B5G6R5`, `A1R5G5B5`, `A1B5G5R5` × `LINEAR`/`TILE5_3`, GMEM & `NO_GMEM`: copy round-trip, scaled blit, `vkCmdClearColorImage`, RP `LOAD_OP_CLEAR`)
  - `test_tile5`: **8/8 PASS** across `DEFAULT (TILE5_3)`, `TU_A5XX_FORCE_GMEM=1`, `TU_A5XX_NO_GMEM=1`, and `TU_A5XX_NO_TILE5=1` *(multi-mode run prior to `ARRAY_PITCH > 0x3fffc0` guard; `DEFAULT` re-verified post-guard)*
  - `test_gmem`: **7/7 PASS** across `DEFAULT`, `FORCE_GMEM=1`, and `NO_GMEM=1`
  - `test_m12`: **PASS** across `DEFAULT` *(earlier runs verified `FORCE_GMEM=1` & `NO_GMEM=1`)* (`KHR` exts, `RenderPass2`, negative viewport height)
  - Real apps: `vkcube --validate`, RetroArch XMB (`RGB565` swapchain), PPSSPP `v2.0.2` (`rROOTAGE` validation-clean, `Cave Story` `35 FPS` default / `50 FPS` `NO_GMEM=1`), and Azahar 3DS Flatpak `2127.1.1` (*Digimon World Re-Digitize Decode* enables `VK_KHR_swapchain`, `VK_KHR_image_format_list`, `VK_KHR_create_renderpass2`, `VK_KHR_depth_stencil_resolve`, `VK_EXT_tooling_info`, `VK_EXT_extended_dynamic_state`, `VK_EXT_custom_border_color`, `VK_EXT_index_type_uint8`, `VK_EXT_pipeline_creation_cache_control` — **9 extensions**; UI icons/avatars, battle damage numbers, and DIGITTER message boxes all render cleanly from save game `d00.bin` at `~39% / 95%`, `12 FPS`, `43.85 ms` vs `llvmpipe` `20% / 95%`, `6 FPS`, `81.14 ms`, zero `tu-a5xx: unsupported` warnings, zero `TU: error:`)
- **Headless 1080p benchmarks** *(use `--winsys headless`; Xorg present overhead caps XCB `vkmark`)*:
  - `1080p 24L back-to-front heavy FS (D24S8)`: **`0.51 FPS` (`1978.11 ms`)** (`NO_LRZ=1`) → **`9.06 FPS` (`110.34 ms`)** (`LRZ ON`, **17.9× speedup**)
  - `1080p 16L blend+D32_SFLOAT`: **32.47 FPS (30.795 ms/frame)** *(M24 run)*
  - `vkmark --winsys headless -s 1920x1080`: Score **482** (`vertex` 523/528, `texture` 544/541, `shading` 500/499/498/501, `effect2d` 237/75, `desktop` 424, `cube` 710, `clear` 686)

---

## Debug / Override Environment Variables

| Variable | Effect |
| --- | --- |
| `TU_A5XX_NO_GMEM=1` | Force sysmem bypass (disable tiled GMEM) |
| `TU_A5XX_FORCE_GMEM=1` | Force tiled GMEM (bypass auto-sysmem heuristic) |
| `TU_A5XX_NO_BINNING=1` | Disable HW VSC binning inside GMEM |
| `TU_A5XX_NO_TILE5=1` | Force linear layout instead of `TILE5_3` for `OPTIMAL` 2D images |
| `TU_A5XX_NO_LRZ=1` | Disable hardware LRZ in GMEM |
| `TU_A5XX_DIAG=1` | Log deduplicated draw pipeline state signatures via `mesa_logi` |

---

## Known Limitations & Next Steps

- **Hardware-unsupported extensions on `a5xx`:** `VK_EXT_shader_stencil_export` (no `STENCIL_REGID` in `a5xx.xml` `SP_FS_OUTPUT_CNTL` / `RB_FS_OUTPUT_CNTL`), `VK_EXT_fragment_shader_interlock`, `VK_KHR_fragment_shader_barycentric`.
- **Planned:** Deeper Azahar 3DS gameplay verification, and additional Vulkan 1.1+ / `VK_EXT` extensions.

---

## Building (Isolated Prefix Recommended)

Install into an isolated prefix (e.g. `/opt/mesa-mido`) to avoid overwriting your distro's stock Mesa:

```sh
meson setup build-mido \
  --prefix=/opt/mesa-mido \
  --buildtype=release \
  -Db_ndebug=true \
  -Dgallium-drivers=freedreno \
  -Dvulkan-drivers=freedreno \
  -Dfreedreno-kmds=msm \
  -Dplatforms=wayland,x11 \
  -Dllvm=disabled \
  -Dxmlconfig=enabled \
  -Dshader-cache=enabled \
  -Dzstd=enabled

ninja -C build-mido -j4
```

Test without touching system drivers:

```sh
VK_ICD_FILENAMES=/path/to/local-icd.json vulkaninfo --summary
```

---

## Credits & License

- Built on top of the [Mesa 3D Graphics Library](https://mesa3d.org) (`mesa-26.3.2`) and the reverse-engineering / `rnndb` / `ir3` / `fd5` work by the **Freedreno** community.
- Upstream Mesa instructions and support info remain in [README.rst](README.rst).
- Licensed under the same open-source licenses as upstream Mesa (primarily **MIT**; see `licenses/`).
