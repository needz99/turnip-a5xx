/*
 * Copyright © 2026 turnip-a5xx contributors (AI-assisted bring-up)
 * SPDX-License-Identifier: MIT
 */

#include "tu_a5xx.h"

#include <stdio.h>
#include <string.h>

#include "git_sha1.h"
#include "tu_device.h"
#include "tu_wsi.h"

/* CP_ALWAYS_ON_COUNTER runs at a fixed 19.2 MHz on Adreno 5xx/6xx. */
#define A5XX_ALWAYS_ON_FREQUENCY 19200000

void
tu_a5xx_physical_device_init(struct tu_physical_device *device)
{
   /* A5xx has no A6xx-style CCU cache split inside GMEM; expose the full GMEM
    * reported by drm/msm (136 KiB on A506, 4 KiB page aligned for 1 SP core).
    */
   device->usable_gmem_size_gmem = device->gmem_size;
   memset(&device->config_gmem, 0, sizeof(device->config_gmem));
   memset(&device->config_sysmem, 0, sizeof(device->config_sysmem));

   /* Conservative non-bindless descriptor set budget for Vulkan 1.0 bring-up. */
   device->usable_sets = 4;
   device->reserved_set_idx = -1;
}

void
tu_a5xx_get_device_extensions(const struct tu_physical_device *device,
                              struct vk_device_extension_table *ext)
{
   *ext = (struct vk_device_extension_table) { .table = {
      .KHR_bind_memory2 = true,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_driver_properties = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_image_format_list = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_multiview = true,
      .KHR_relaxed_block_layout = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_shader_draw_parameters = true,
      .KHR_storage_buffer_storage_class = true,
#ifdef TU_USE_WSI_PLATFORM
      .KHR_swapchain = true,
#endif
      .KHR_timeline_semaphore = true,
      .KHR_variable_pointers = true,
      .EXT_custom_border_color = true,
      .EXT_extended_dynamic_state = true,
      .EXT_index_type_uint8 = true,
      .EXT_physical_device_drm = !strcmp(device->instance->knl->name, "kgsl") ? false : true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_tooling_info = true,
   } };
}

void
tu_a5xx_get_features(struct tu_physical_device *pdevice,
                     struct vk_features *features)
{
   *features = (struct vk_features) { false };

   /* Honest Vulkan 1.0 core subset for early non-bindless A5xx bring-up. */
   features->fullDrawIndexUint32 = true;
   features->imageCubeArray = true;
   features->independentBlend = true;
   features->sampleRateShading = true;
   features->dualSrcBlend = true;
   features->logicOp = true;
   features->depthClamp = true;
   features->depthBiasClamp = true;
   features->fillModeNonSolid = true;
   features->wideLines = true;
   features->largePoints = true;
   features->alphaToOne = true;
   features->samplerAnisotropy = true;
   features->textureCompressionETC2 = true;
   features->textureCompressionASTC_LDR = true;
   features->textureCompressionBC = true;
   features->occlusionQueryPrecise = true;
   features->fragmentStoresAndAtomics = true;
   features->shaderClipDistance = true;
   features->shaderCullDistance = true;

   /* Vulkan 1.1 / timeline semaphores (handled via vk_sync in tu_knl_drm_msm) */
   features->timelineSemaphore = true;

   /* VK_EXT_custom_border_color / VK_EXT_extended_dynamic_state / index8 / cache */
   features->customBorderColors = true;
   features->customBorderColorWithoutFormat = true;
   features->extendedDynamicState = true;
   features->indexTypeUint8 = true;
   features->pipelineCreationCacheControl = true;
}

void
tu_a5xx_get_properties(struct tu_physical_device *pdevice,
                       struct vk_properties *props)
{
   const VkSampleCountFlags sample_counts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;

   /* Non-bindless A5xx Vulkan 1.0 limits (aligned with freedreno_screen.c). */
   props->maxImageDimension1D = 16384;
   props->maxImageDimension2D = 16384;
   props->maxImageDimension3D = 2048;
   props->maxImageDimensionCube = 16384;
   props->maxImageArrayLayers = 256;
   props->maxTexelBufferElements = 1 << 27;
   props->maxUniformBufferRange = 65536;
   props->maxStorageBufferRange = 1 << 27;
   props->maxPushConstantsSize = 128;
   props->maxMemoryAllocationCount = 4096;
   props->maxSamplerAllocationCount = 4000;
   props->bufferImageGranularity = 64;
   props->sparseAddressSpaceSize = 0;

   props->maxBoundDescriptorSets = pdevice->usable_sets;
   props->maxPerStageDescriptorSamplers = 16;
   props->maxPerStageDescriptorUniformBuffers = 12;
   props->maxPerStageDescriptorStorageBuffers = 4;
   props->maxPerStageDescriptorSampledImages = 16;
   props->maxPerStageDescriptorStorageImages = 4;
   props->maxPerStageDescriptorInputAttachments = 4;
   props->maxPerStageResources = 64;

   props->maxDescriptorSetSamplers = 32;
   props->maxDescriptorSetUniformBuffers = 24;
   props->maxDescriptorSetUniformBuffersDynamic = 8;
   props->maxDescriptorSetStorageBuffers = 24;
   props->maxDescriptorSetStorageBuffersDynamic = 4;
   props->maxDescriptorSetSampledImages = 32;
   props->maxDescriptorSetStorageImages = 24;
   props->maxDescriptorSetInputAttachments = 4;

   props->maxVertexInputAttributes = 16;
   props->maxVertexInputBindings = 16;
   props->maxVertexInputAttributeOffset = 4095;
   props->maxVertexInputBindingStride = 2048;
   props->maxVertexOutputComponents = 64;
   props->maxFragmentInputComponents = 64;
   props->maxFragmentOutputAttachments = 8;
   props->maxFragmentDualSrcAttachments = 1;
   props->maxFragmentCombinedOutputResources = 32;

   props->maxComputeSharedMemorySize = pdevice->info->cs_shared_mem_size;
   props->maxComputeWorkGroupCount[0] = 65535;
   props->maxComputeWorkGroupCount[1] = 65535;
   props->maxComputeWorkGroupCount[2] = 65535;
   props->maxComputeWorkGroupInvocations = 1024;
   props->maxComputeWorkGroupSize[0] = 1024;
   props->maxComputeWorkGroupSize[1] = 1024;
   props->maxComputeWorkGroupSize[2] = 64;

   props->subPixelPrecisionBits = 8;
   props->subTexelPrecisionBits = 8;
   props->mipmapPrecisionBits = 8;
   props->maxDrawIndexedIndexValue = UINT32_MAX;
   props->maxDrawIndirectCount = 1;
   props->maxSamplerLodBias = 4095.0f / 256.0f;
   props->maxSamplerAnisotropy = 16.0f;
   props->maxViewports = 1;
   props->maxViewportDimensions[0] = 16384;
   props->maxViewportDimensions[1] = 16384;
   props->viewportBoundsRange[0] = -32768.0f;
   props->viewportBoundsRange[1] = 32767.0f;
   props->viewportSubPixelBits = 8;
   props->minMemoryMapAlignment = 4096;
   props->minTexelBufferOffsetAlignment = 64;
   props->minUniformBufferOffsetAlignment = 64;
   props->minStorageBufferOffsetAlignment = 4;
   props->minTexelOffset = -16;
   props->maxTexelOffset = 15;
   props->minTexelGatherOffset = -32;
   props->maxTexelGatherOffset = 31;
   props->minInterpolationOffset = -0.5f;
   props->maxInterpolationOffset = 0.4375f;
   props->subPixelInterpolationOffsetBits = 4;
   props->maxFramebufferWidth = 16384;
   props->maxFramebufferHeight = 16384;
   props->maxFramebufferLayers = 256;
   props->framebufferColorSampleCounts = sample_counts;
   props->framebufferDepthSampleCounts = sample_counts;
   props->framebufferStencilSampleCounts = sample_counts;
   props->framebufferNoAttachmentsSampleCounts = sample_counts;
   props->maxColorAttachments = 8;
   props->sampledImageColorSampleCounts = sample_counts;
   props->sampledImageIntegerSampleCounts = sample_counts;
   props->sampledImageDepthSampleCounts = sample_counts;
   props->sampledImageStencilSampleCounts = sample_counts;
   props->storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   props->maxSampleMaskWords = 1;
   props->timestampComputeAndGraphics = true;
   props->timestampPeriod = 1000000000.0f / (float)A5XX_ALWAYS_ON_FREQUENCY;
   props->maxClipDistances = 8;
   props->maxCullDistances = 8;
   props->maxCombinedClipAndCullDistances = 8;
   props->discreteQueuePriorities = 2;
   props->pointSizeRange[0] = 1.0f;
   props->pointSizeRange[1] = 4092.0f;
   props->lineWidthRange[0] = 1.0f;
   props->lineWidthRange[1] = 16.0f;
   props->pointSizeGranularity = 0.0625f;
   props->lineWidthGranularity = 0.5f;
   props->strictLines = false;
   props->standardSampleLocations = true;
   props->optimalBufferCopyOffsetAlignment = 128;
   props->optimalBufferCopyRowPitchAlignment = 128;
   props->nonCoherentAtomSize = 64;

   /* Vulkan 1.1 core properties */
   props->subgroupSize = 32;
   props->subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   props->subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT;
   props->subgroupQuadOperationsInAllStages = false;
   props->protectedNoFault = false;
   props->maxPerSetDescriptors = 64;
   props->maxMemoryAllocationSize = 0xFFFFFFFFull;

   /* VK_KHR_maintenance2 / VK_KHR_multiview (required by KHR_create_renderpass2) */
   props->pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
   props->maxMultiviewViewCount = 0;
   props->maxMultiviewInstanceIndex = 0;

   /* VK_KHR_depth_stencil_resolve */
   props->supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   props->supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   props->independentResolveNone = false;
   props->independentResolve = false;

   /* VK_EXT_custom_border_color */
   props->maxCustomBorderColorSamplers = 16;

   props->apiVersion = VK_MAKE_VERSION(1, 1, VK_HEADER_VERSION);
   props->driverVersion = vk_get_driver_version();
   props->vendorID = pdevice->instance->drirc.debug.force_vk_vendor != 0 ?
                     pdevice->instance->drirc.debug.force_vk_vendor : 0x5143;
   props->deviceID = pdevice->dev_id.chip_id;
   props->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;

   snprintf(props->deviceName, sizeof(props->deviceName), "%s",
            (strlen(pdevice->instance->drirc.debug.force_vk_devicename) > 0) ?
            pdevice->instance->drirc.debug.force_vk_devicename : pdevice->name);
   memcpy(props->pipelineCacheUUID, pdevice->cache_uuid, VK_UUID_SIZE);

   memcpy(props->deviceUUID, pdevice->device_uuid, VK_UUID_SIZE);
   memcpy(props->driverUUID, pdevice->driver_uuid, VK_UUID_SIZE);
   memset(props->deviceLUID, 0, VK_LUID_SIZE);
   props->deviceNodeMask = 0;
   props->deviceLUIDValid = false;

   /* VK_KHR_driver_properties */
   props->driverID = VK_DRIVER_ID_MESA_TURNIP;
   memset(props->driverName, 0, sizeof(props->driverName));
   snprintf(props->driverName, VK_MAX_DRIVER_NAME_SIZE, "turnip-a5xx");
   memset(props->driverInfo, 0, sizeof(props->driverInfo));
   snprintf(props->driverInfo, VK_MAX_DRIVER_INFO_SIZE,
            "Mesa " PACKAGE_VERSION MESA_GIT_SHA1 " (experimental a5xx)");
   props->conformanceVersion = (VkConformanceVersion) { 0, 0, 0, 0 };
}

bool
tu_a5xx_trace_record_ts(struct u_trace *ut,
                        void *cs,
                        void *timestamps,
                        uint64_t offset_B,
                        uint32_t)
{
   return false;
}
