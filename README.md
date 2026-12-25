# turnip-a5xx

[![AI-Assisted](https://img.shields.io/badge/development-AI--Assisted-blueviolet)](#ai-assisted-development-notice)
[![Upstream Base](https://img.shields.io/badge/Mesa%20Base-26.3.2-blue)](https://gitlab.freedesktop.org/mesa/mesa)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.0.363%20%2B%206%20KHR-brightgreen)](#milestone-progress-branch-a5xx-vulkan-wip)
[![Target GPU](https://img.shields.io/badge/Adreno-5xx%20%2F%20A506-green)](#target-hardware)
[![Kernel](https://img.shields.io/badge/DRM%2FKMD-msm%20(mainline)-orange)](#target-hardware)

Experimental **Vulkan (Turnip `a5xx` bring-up)** and **tuned Freedreno (`a5xx`)** fork based on **Mesa 26.3.2**, targeting Qualcomm Adreno 5xx GPUs on mainline Linux (`drm/msm`).

> [!IMPORTANT]
> ### AI-Assisted Development Notice
> This repository is **AI-assisted** (`ai-assisted`): code exploration, patch drafting, and boilerplate generation are performed with AI tooling under human supervision, hardware debugging, and on-device testing on physical Adreno 506 silicon.
>
> **Status:** Experimental bring-up (`a5xx-vulkan-wip`). Vulkan 1.0 Core + 6 `VK_KHR` extensions render `vkcube --validate`, `vkmark`, and RetroArch XMB on `FD506` with zero GPU/IOMMU faults in tests. Contributions, code reviews, register corrections, and reports from other `a5xx` users are very welcome!

---

## Branches

- **`main`** (`76ccaf1`): Mesa 26.3.2 base with tuned Gallium `fd5` fixes (`TILE5_3` swap/linear demotion, LRZ hardening, GMEM alignment, DRM modifier handling).
- **`a5xx-vulkan-wip`**: Experimental Turnip `a5xx` Vulkan driver (`turnip-a5xx`, milestones **M1–M13** on top of `main`).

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

---

## Verified Test Results (`FD506`, M13)

- **Driver identity:** `driverName = turnip-a5xx`, `apiVersion = 1.0.363`, `driverVersion = 26.3.2`
- **Correctness suites (zero `dmesg` GPU/IOMMU faults):**
  - `test_tile5`: **8/8 PASS** across `DEFAULT (TILE5_3)`, `TU_A5XX_FORCE_GMEM=1`, `TU_A5XX_NO_GMEM=1`, and `TU_A5XX_NO_TILE5=1` (`RGBA8`/`BGRA8` 512×512 & 128×128 round-trip/sample/swap, unaligned `bufferOffset`, mipmaps crossing `w < 64` linear fallback, `LOAD_OP_LOAD` + blend + `D24S8` + scaled `CmdBlitImage`, `STORAGE` & `A2B10G10R10` linear fallbacks)
  - `test_gmem`: **7/7 PASS** across `DEFAULT`, `FORCE_GMEM=1`, and `NO_GMEM=1`
  - `test_m12`: **PASS** across `DEFAULT`, `FORCE_GMEM=1`, and `NO_GMEM=1` (`KHR` exts, `RenderPass2`, negative viewport height)
  - `vkcube --validate` and RetroArch XMB (`RGB565` swapchain): clean
- **Headless 1080p benchmarks** *(use `--winsys headless`; Xorg present overhead caps XCB `vkmark`)*:
  - `1080p 16L blend+D32_SFLOAT`: **32.39 FPS (30.870 ms/frame)**
  - `vkmark --winsys headless -s 1920x1080`: Score **434** (`TILE5_3` default) vs **440** (`TU_A5XX_NO_TILE5=1`); under `TU_A5XX_FORCE_GMEM=1`, both tie at Score **384** on the 4-scene subset (`effect2d`, `desktop`, `texture`, `clear`) — and `[texture]` jumps from **342 FPS → 522 FPS (+52.6%)** under `FORCE_GMEM=1`!

---

## Debug / Override Environment Variables

| Variable | Effect |
| --- | --- |
| `TU_A5XX_NO_GMEM=1` | Force sysmem bypass (disable tiled GMEM) |
| `TU_A5XX_FORCE_GMEM=1` | Force tiled GMEM (bypass auto-sysmem heuristic) |
| `TU_A5XX_NO_BINNING=1` | Disable HW VSC binning inside GMEM |
| `TU_A5XX_NO_TILE5=1` | Force linear layout instead of `TILE5_3` for `OPTIMAL` 2D images |

---

## Known Limitations & Next Steps

- **Auto-sysmem heuristic tuning (M14 candidate):** `vkmark [texture]` runs **+52.6% faster** under `TU_A5XX_FORCE_GMEM=1` (`522` vs `342 FPS`), while `desktop`/`effect2d` lose ~4–7% with `TILE5_3` in sysmem bypass mode.
- **Scratch staging lifetime:** `tu_a5xx_alloc_scratch()` currently suballocates from `ctx->uploads` (safe for async command buffers, but long-running apps doing repeated unaligned `TILE5_3` copies will eventually need per-frame recycling/ring buffering).
- **Planned:** LRZ acceleration for `Z16`/`Z24`, Vulkan 1.1 capability audit, and real-world app testing (e.g., PPSSPP).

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
