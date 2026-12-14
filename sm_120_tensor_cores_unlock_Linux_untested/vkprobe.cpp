// vkprobe.cpp -- lists what the Vulkan driver offers for tensor-core work: for every physical device the cooperative-matrix table (shapes,
// component types including fp8 e4m3 / e5m2, scopes, saturation), the float8 and cooperative-matrix2 feature bits and the queue families.
// Enumeration only: no logical device is created and nothing is dispatched.  vulkaninfo prints the feature bits but not the per-shape table.
//
// The CMake configure step compiles and runs this file to detect the card: it reads the "would use device N: <name>" line.  The last lines say
// which device tc_gemm.exe, proof.exe and physics.exe would pick (the first one with VK_KHR_cooperative_matrix, VK_EXT_shader_float8 and the
// 16x16x32 e4m3 -> f16 and 16x16x16 f16 -> f32 rows; the environment variable TC_DEVICE=<index> overrides, as it does for them).
//
// No Vulkan SDK is used.  The headers under third_party\Vulkan-Headers\ are Khronos' published API description (Apache-2.0 / MIT); the only
// binary touched is the system's Vulkan loader (vulkan-1.dll or libvulkan.so.1), loaded at run time.
//
// build: the root CMakeLists.txt builds it into build\<folder>\vkprobe.exe.  By hand:
//   cl.exe /std:c++17 /EHsc /O2 /nologo /I third_party\Vulkan-Headers\include\vulkan vkprobe.cpp
// run:   vkprobe.exe            (writes to stdout; exit status 1 if no Vulkan loader or no device)

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#define VK_NO_PROTOTYPES
#include "vulkan_core.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    if (!dll) { printf("[vkprobe] cannot load Vulkan: %s\nInstall the Vulkan loader (libvulkan.so.1) and the NVIDIA Vulkan driver.\n", dlerror()); return 1; }
    ipa = (PFN_vkGetInstanceProcAddr)dlsym(dll, "vkGetInstanceProcAddr");
#endif
    if (!ipa) { printf("[vkprobe] the Vulkan loader has no vkGetInstanceProcAddr\n"); return 1; }

    auto vkCreateInstance = get<PFN_vkCreateInstance>(nullptr, "vkCreateInstance");
    VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "sm120-vkprobe"; app.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
    VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &app;
    VkInstance inst{};
    if (!vkCreateInstance) { printf("[vkprobe] Vulkan loader has no vkCreateInstance\n"); return 1; }
    const VkResult created = vkCreateInstance(&ici, nullptr, &inst);
    if (created != VK_SUCCESS) { printf("[vkprobe] vkCreateInstance failed (VkResult %d). Check the Vulkan 1.3 loader and driver.\n", (int)created); return 1; }

    auto vkEnumeratePhysicalDevices = get<PFN_vkEnumeratePhysicalDevices>(inst, "vkEnumeratePhysicalDevices");
    auto vkGetPhysicalDeviceProperties2 = get<PFN_vkGetPhysicalDeviceProperties2>(inst, "vkGetPhysicalDeviceProperties2");
    auto vkGetPhysicalDeviceFeatures2 = get<PFN_vkGetPhysicalDeviceFeatures2>(inst, "vkGetPhysicalDeviceFeatures2");
    auto vkGetPhysicalDeviceQueueFamilyProperties = get<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    auto vkGetCoopMatProps = get<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    auto vkEnumerateDeviceExtensionProperties = get<PFN_vkEnumerateDeviceExtensionProperties>(inst, "vkEnumerateDeviceExtensionProperties");
    if (!vkGetPhysicalDeviceProperties2 || !vkGetPhysicalDeviceFeatures2) {
        printf("[vkprobe] Vulkan properties/features queries unavailable. Check the Vulkan 1.3 loader and driver.\n");
        return 1;
    }

    uint32_t n = 0;
    if (vkEnumeratePhysicalDevices(inst, &n, nullptr) != VK_SUCCESS) { printf("[vkprobe] vkEnumeratePhysicalDevices failed\n"); return 1; }
    if (!n) { printf("[vkprobe] no Vulkan physical device\n"); return 1; }
    std::vector<VkPhysicalDevice> devs(n);
    if (vkEnumeratePhysicalDevices(inst, &n, devs.data()) != VK_SUCCESS) { printf("[vkprobe] vkEnumeratePhysicalDevices failed\n"); return 1; }
    printf("[vkprobe] %u physical device(s)\n", n);
    long want = -1;   // TC_DEVICE=<index>, as for tc_gemm.exe
    if (const char* env = getenv("TC_DEVICE")) { char* end = nullptr; want = strtol(env, &end, 10); if (end == env || *end || want < 0 || want >= (long)n) { printf("[vkprobe] TC_DEVICE=%s is not a device index (0 .. %u)\n", env, n - 1); return 1; } }
    long pick = -1; std::string pick_name;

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
        bool cm = false, listed = false;   // VK_KHR_cooperative_matrix listed; and VK_EXT_shader_float8 as well
        {
            uint32_t ne = 0; std::vector<VkExtensionProperties> ep; bool f8e = false;
            if (vkEnumerateDeviceExtensionProperties(devs[d], nullptr, &ne, nullptr) == VK_SUCCESS) {
                ep.resize(ne);
                if (vkEnumerateDeviceExtensionProperties(devs[d], nullptr, &ne, ep.data()) == VK_SUCCESS)
                    for (auto& x : ep) { if (!strcmp(x.extensionName, "VK_KHR_cooperative_matrix")) cm = true; if (!strcmp(x.extensionName, "VK_EXT_shader_float8")) f8e = true; }
            }
            listed = cm && f8e;
            printf("  extensions: VK_KHR_cooperative_matrix %s, VK_EXT_shader_float8 %s\n", cm ? "yes" : "no", f8e ? "yes" : "no");
        }
        bool shape_fp8 = false, shape_f16 = false;   // the 16x16x32 e4m3 -> f16 row and the 16x16x16 f16 -> f32 row (subgroup scope)
        if (vkGetCoopMatProps && cm) {
            uint32_t nc = 0;
            if (vkGetCoopMatProps(devs[d], &nc, nullptr) != VK_SUCCESS) { printf("  cooperative-matrix table: the query failed\n"); nc = 0; }
            std::vector<VkCooperativeMatrixPropertiesKHR> cs(nc);
            for (auto& c : cs) { c = {}; c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; }
            if (nc && vkGetCoopMatProps(devs[d], &nc, cs.data()) != VK_SUCCESS) { printf("  cooperative-matrix table: the query failed\n"); nc = 0; cs.clear(); }
            printf("  cooperative-matrix table: %u entries (MxNxK  A  B  C  Result  sat  scope)\n", nc);
            int nfp8 = 0;
            for (auto& c : cs) {
                bool fp8 = false;
#ifdef VK_EXT_shader_float8
                fp8 = (c.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT || c.AType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT);
                if (c.scope == VK_SCOPE_SUBGROUP_KHR && c.MSize == 16 && c.NSize == 16 && c.KSize == 32 && c.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT && c.BType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                    c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR) shape_fp8 = true;
#endif
                if (c.scope == VK_SCOPE_SUBGROUP_KHR && c.MSize == 16 && c.NSize == 16 && c.KSize == 16 && c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) shape_f16 = true;
                if (fp8) nfp8++;
                printf("   %s %3ux%-3ux%-3u  %-8s %-8s %-8s %-8s %d  %s\n", fp8 ? "*" : " ",
                       c.MSize, c.NSize, c.KSize, comp_name(c.AType), comp_name(c.BType), comp_name(c.CType),
                       comp_name(c.ResultType), c.saturatingAccumulation, scope_name(c.scope));
            }
            printf("  fp8 rows (*): %d of %u\n", nfp8, nc);
        } else printf("  cooperative-matrix table: not available (%s)\n", !cm ? "the device does not list VK_KHR_cooperative_matrix" : "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR is not resolvable through this loader");
        if (listed && shape_fp8 && shape_f16 && (want < 0 || want == (long)d) && pick < 0) { pick = (long)d; pick_name = p.deviceName; }

        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qs(nq); vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, qs.data());
        printf("  queue families: %u\n", nq);
        for (uint32_t q = 0; q < nq; q++)
            printf("    family %u: count %2u flags 0x%03x%s%s%s%s\n", q, qs[q].queueCount, qs[q].queueFlags,
                   (qs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) ? " gfx" : "", (qs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) ? " compute" : "",
                   (qs[q].queueFlags & VK_QUEUE_TRANSFER_BIT) ? " copy" : "", (qs[q].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) ? " sparse" : "");
    }
    if (pick >= 0) printf("\n[vkprobe] tc_gemm would use device %ld: %s\n", pick, pick_name.c_str());
    else printf("\n[vkprobe] no device%s has the 16x16x32 fp8-e4m3 -> f16 and 16x16x16 f16 -> f32 cooperative-matrix rows: tc_gemm cannot run here\n", want >= 0 ? " selected by TC_DEVICE" : "");
    printf("[vkprobe] done: enumeration only, nothing dispatched.\n");
    return 0;
}
