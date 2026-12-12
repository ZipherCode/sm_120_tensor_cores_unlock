// vkprobe.cpp -- probe V0 of the Vulkan one-context track (2026-09-29, user's revised decision:
// this machine ships on Windows, so Vulkan is the only unmeasured door to the OS's shaders and the
// tensor math in ONE context; D3D12+CUDA were measured never to co-run a kernel on this WDDM stack).
//
// V0 is pure enumeration, no device, no dispatch, zero TDR risk: it asks the driver for the actual
// cooperative-matrix table (shapes, component types incl. fp8 E4M3, scopes, saturation), the
// float8 feature bits, the cooperative-matrix2 feature bits, and the queue families (how many
// compute queues exist -- probe V3 asks whether two Vulkan queues co-run, the question WDDM
// answered "no" across APIs).  vulkaninfo prints the feature bits but not the per-shape table;
// this is the table's first measurement on this card.
//
// BUILD OUR OWN rules: no Vulkan SDK is installed or used.  The two headers under
// third_party\Vulkan-Headers\ are Khronos' published API description (Apache-2.0/MIT, fetched with
// their license); the only binary touched is vulkan-1.dll, the loader Windows already ships,
// loaded dynamically.  Every declaration comes from the header, nothing is hand-guessed.
//
// build (no SDK, no import lib):
//   cl.exe /std:c++17 /EHsc /O2 /nologo /I third_party\Vulkan-Headers\include\vulkan vkprobe.cpp /Fe:vkprobe.exe
// run:
//   vkprobe.exe            (writes the table to stdout; the harness saves it to a dated log)

#define VK_NO_PROTOTYPES
#include "vulkan_core.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cstdio>
#include <vector>
#include <string>

static PFN_vkGetInstanceProcAddr ipa;
template <typename T> static T get(VkInstance inst, const char* name) { return (T)ipa(inst, name); }

static const char* comp_name(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
        case VK_COMPONENT_TYPE_SINT8_KHR:   return "s8";
        case VK_COMPONENT_TYPE_SINT16_KHR:  return "s16";
        case VK_COMPONENT_TYPE_SINT32_KHR:  return "s32";
        case VK_COMPONENT_TYPE_SINT64_KHR:  return "s64";
        case VK_COMPONENT_TYPE_UINT8_KHR:   return "u8";
        case VK_COMPONENT_TYPE_UINT16_KHR:  return "u16";
        case VK_COMPONENT_TYPE_UINT32_KHR:  return "u32";
        case VK_COMPONENT_TYPE_UINT64_KHR:  return "u64";
#ifdef VK_EXT_shader_float8
        case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "fp8-e4m3";
        case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "fp8-e5m2";
#endif
#ifdef VK_KHR_shader_bfloat16
        case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
#endif
        default: { static char b[32]; snprintf(b, sizeof b, "0x%x", (unsigned)t); return b; }
    }
}
static const char* scope_name(VkScopeKHR s) {
    switch (s) {
        case VK_SCOPE_DEVICE_KHR: return "device";
        case VK_SCOPE_WORKGROUP_KHR: return "workgroup";
        case VK_SCOPE_SUBGROUP_KHR: return "subgroup";
        case VK_SCOPE_QUEUE_FAMILY_KHR: return "queue-family";
        default: { static char b[32]; snprintf(b, sizeof b, "0x%x", (unsigned)s); return b; }
    }
}

int main() {
#ifdef _WIN32
    HMODULE dll = LoadLibraryA("vulkan-1.dll");
    if (!dll) { printf("[vkprobe] no vulkan-1.dll: this Windows has no Vulkan loader\n"); return 1; }
    ipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
#else
    void* dll = dlopen("libvulkan.so.1", RTLD_NOW); if (!dll) dll = dlopen("libvulkan.so", RTLD_NOW);
    if (!dll) { printf("[vkprobe] no libvulkan.so.1: install the Vulkan loader (the libvulkan1 package) and the NVIDIA driver\n"); return 1; }
    ipa = (PFN_vkGetInstanceProcAddr)dlsym(dll, "vkGetInstanceProcAddr");
#endif
    if (!ipa) { printf("[vkprobe] the Vulkan loader has no vkGetInstanceProcAddr\n"); return 1; }

    auto vkCreateInstance = get<PFN_vkCreateInstance>(nullptr, "vkCreateInstance");
    VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "gpuos-vkprobe"; app.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
    VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &app;
    VkInstance inst{};
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) { printf("[vkprobe] vkCreateInstance failed\n"); return 1; }

    auto vkEnumeratePhysicalDevices = get<PFN_vkEnumeratePhysicalDevices>(inst, "vkEnumeratePhysicalDevices");
    auto vkGetPhysicalDeviceProperties2 = get<PFN_vkGetPhysicalDeviceProperties2>(inst, "vkGetPhysicalDeviceProperties2");
    auto vkGetPhysicalDeviceFeatures2 = get<PFN_vkGetPhysicalDeviceFeatures2>(inst, "vkGetPhysicalDeviceFeatures2");
    auto vkGetPhysicalDeviceQueueFamilyProperties = get<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    auto vkGetCoopMatProps = get<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n); vkEnumeratePhysicalDevices(inst, &n, devs.data());
    printf("[vkprobe] %u physical device(s); loader is the Windows-shipped vulkan-1.dll, no SDK\n", n);

    for (uint32_t d = 0; d < n; d++) {
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
        VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &cmp };
        vkGetPhysicalDeviceProperties2(devs[d], &p2);
        const auto& p = p2.properties;
        printf("\n== device %u: %s  api %u.%u.%u  driver 0x%08x  vendor 0x%04x ==\n", d, p.deviceName,
               VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion),
               p.driverVersion, p.vendorID);

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
#ifdef VK_EXT_shader_float8
        VkPhysicalDeviceShaderFloat8FeaturesEXT f8{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT };
        cmf.pNext = &f8;
#endif
#ifdef VK_NV_cooperative_matrix2
        VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV };
#ifdef VK_EXT_shader_float8
        f8.pNext = &cm2;
#else
        cmf.pNext = &cm2;
#endif
#endif
        VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &cmf };
        vkGetPhysicalDeviceFeatures2(devs[d], &f2);
        printf("  cooperativeMatrix=%d robustBufferAccess=%d supportedStages=0x%x (0x20=compute)\n",
               cmf.cooperativeMatrix, cmf.cooperativeMatrixRobustBufferAccess, cmp.cooperativeMatrixSupportedStages);
#ifdef VK_EXT_shader_float8
        printf("  shaderFloat8=%d shaderFloat8CooperativeMatrix=%d\n", f8.shaderFloat8, f8.shaderFloat8CooperativeMatrix);
#endif
#ifdef VK_NV_cooperative_matrix2
        printf("  coopmat2: workgroupScope=%d flexibleDimensions=%d reductions=%d conversions=%d perElementOps=%d tensorAddressing=%d blockLoads=%d\n",
               cm2.cooperativeMatrixWorkgroupScope, cm2.cooperativeMatrixFlexibleDimensions, cm2.cooperativeMatrixReductions,
               cm2.cooperativeMatrixConversions, cm2.cooperativeMatrixPerElementOperations, cm2.cooperativeMatrixTensorAddressing,
               cm2.cooperativeMatrixBlockLoads);
#endif
        if (vkGetCoopMatProps) {
            uint32_t nc = 0; vkGetCoopMatProps(devs[d], &nc, nullptr);
            std::vector<VkCooperativeMatrixPropertiesKHR> cs(nc);
            for (auto& c : cs) c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            vkGetCoopMatProps(devs[d], &nc, cs.data());
            printf("  cooperative-matrix table: %u entries (MxNxK  A  B  C  Result  sat  scope)\n", nc);
            int nfp8 = 0;
            for (auto& c : cs) {
                bool fp8 = false;
#ifdef VK_EXT_shader_float8
                fp8 = (c.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT || c.AType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT);
#endif
                if (fp8) nfp8++;
                printf("   %s %3ux%-3ux%-3u  %-8s %-8s %-8s %-8s %d  %s\n", fp8 ? "*" : " ",
                       c.MSize, c.NSize, c.KSize, comp_name(c.AType), comp_name(c.BType), comp_name(c.CType),
                       comp_name(c.ResultType), c.saturatingAccumulation, scope_name(c.scope));
            }
            printf("  fp8 rows (*): %d of %u\n", nfp8, nc);
        } else printf("  vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR not resolvable through this loader\n");

        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qs(nq); vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, qs.data());
        printf("  queue families: %u  (V3's question: do two compute queues co-run on this driver?)\n", nq);
        for (uint32_t q = 0; q < nq; q++)
            printf("    family %u: count %2u flags 0x%03x%s%s%s%s\n", q, qs[q].queueCount, qs[q].queueFlags,
                   (qs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? " gfx" : "", (qs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) ? " compute" : "",
                   (qs[q].queueFlags & VK_QUEUE_TRANSFER_BIT) ? " copy" : "", (qs[q].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) ? " sparse" : "");
    }
    printf("\n[vkprobe] V0 done: enumeration only, nothing dispatched.\n");
    return 0;
}
