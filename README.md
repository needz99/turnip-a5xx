# turnip-a5xx

[![AI-Assisted](https://img.shields.io/badge/development-AI--Assisted-blueviolet)](#ai-assisted-development-notice)
[![Upstream Base](https://img.shields.io/badge/Mesa%20Base-26.3.2-blue)](https://gitlab.freedesktop.org/mesa/mesa)
[![Target GPU](https://img.shields.io/badge/Adreno-5xx%20%2F%20A506-green)](#target-hardware)
[![Kernel](https://img.shields.io/badge/DRM%2FKMD-msm%20(mainline)-orange)](#target-hardware)

Experimental **Vulkan (Turnip `a5xx` bring-up)** and **tuned Freedreno (`a5xx`)** fork based on **Mesa 26.3.2**, targeting Qualcomm Adreno 5xx GPUs on mainline Linux (`drm/msm`).

> [!IMPORTANT]
> ### AI-Assisted Development Notice
> This repository is **AI-assisted** (`ai-assisted`): code exploration, patch drafting, and boilerplate generation are performed with AI tooling under human supervision, hardware debugging, and on-device testing on physical Adreno 506 silicon.
>
> **Status:** Early / Experimental bring-up. Contributions, code reviews, register corrections, and hardware test reports from other `a5xx` users and Mesa developers are very welcome!

---

## Why This Project Exists

Upstream Mesa Turnip (`src/freedreno/vulkan/`) targets **Adreno 6xx/7xx/8xx (`gen >= 6`)**, leaving **Adreno 5xx** without open-source Vulkan support on mainline Linux, while Gallium Freedreno `a5xx` receives minimal maintenance compared to newer generations.

Even though Adreno 506 supports Vulkan 1.0 in Qualcomm's proprietary Android driver, bringing it up in Turnip requires adapting `a6xx+` assumptions (descriptor sets, `CP_LOAD_STATE`, GMEM/blit/resolve, sync, and `a5xx` register emission) to `a5xx` hardware.

---

## Target Hardware

- **Primary Test Device:** Xiaomi Redmi Note 4X (`mido`, Snapdragon 625 / `msm8953`, **Adreno 506 / FD506**)
- **OS / Userspace:** Void Linux `aarch64` (`glibc`), Wayland & X11/Xwayland
- **Kernel Driver:** Mainline Linux `drm/msm` (`7.1.x+`)
- **Potential Sibling GPUs (`a5xx`):** `a505`, `a506`, `a508`, `a509`, `a510`, `a512`, `a530`, `a540`

---

## Roadmap

- [x] **Base Setup:** Forked from upstream `mesa-26.3.2`
- [ ] **Phase 1 — Gallium `fd5` Baseline & Profiling:** Build tuned `freedreno` release for `cortex-a53`, audit `a506` rendering glitches, and test `ttile` / `lrz` stability
- [ ] **Phase 2 — Turnip `a5xx` Bring-up ("Vulkan Lite"):**
  - Enable `gen == 5` detection in `tu_device.cc`
  - Wire `fdl5` memory layout & `a5xx` GMEM configuration
  - Implement basic `a5xx` renderpass, clear, blit, and command emission
  - Implement non-bindless `a5xx` descriptor / state loading (`CP_LOAD_STATE4`)
  - **First milestone:** `vkcube` rendering cleanly on `FD506` over Wayland/X11
- [ ] **Phase 3 — Compatibility & Polish:** Compute, depth/stencil resolve, barriers, and broader Vulkan 1.0 app compatibility

---

## Building (Freedreno / Turnip Experimental)

```sh
meson setup build \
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

ninja -C build
```

*(Note: Turnip `a5xx` code is currently work-in-progress; check commit history before enabling `-Dvulkan-drivers=freedreno` on `a5xx` hardware.)*

---

## Credits & License

- Built on top of the [Mesa 3D Graphics Library](https://mesa3d.org) (`mesa-26.3.2`) and the reverse-engineering / `rnndb` / `ir3` / `fd5` work by the **Freedreno** community.
- Upstream Mesa instructions and support info remain in [README.rst](README.rst).
- Licensed under the same open-source licenses as upstream Mesa (primarily **MIT**; see `licenses/`).
