// tc_gemm.cpp -- one fp8 or fp16 cooperative-matrix GEMM on the card's tensor cores, through the SPIR-V that spirv\ emits (make_modules.py), the
// system's Vulkan loader (vulkan-1.dll on Windows, libvulkan.so.1 on Linux, loaded at run time) and the Khronos headers.  No Vulkan SDK, no CUDA,
// no import library.
//
//   tc_gemm.exe check [kind] [M N K]            X[M x K] * W[N x K]^T + bias on the tensor cores against a host reference, on two datasets:
//        "int"   small integers (-2..2): every partial sum is exact, so the device's f32 result must be BIT-IDENTICAL to the host's integer sums;
//        "rand"  random values: the kernels that accumulate in f16 inside each K block (fp8, f16_fast, the wide tiles) must stay within 4 % / 0.5 %
//                (max / mean error) of max |ref|, the f32-accumulating ones (f16, f16_plain) within 0.1 % / 0.01 %.
//        M and N multiples of the kernel's tile (128 unless its name says otherwise), K a multiple of 128; defaults 256 256 1024.
//   tc_gemm.exe rate  [kind] [M N K [launches]] the same kernel on device-local buffers, 5 warm-ups then the timed launches (default 20), best and median
//                                               in TFLOP/s; defaults 16384 2048 2048.
//   tc_gemm.exe stats [kind]                    the driver's compile statistics for the kernel (registers a thread, spills, shared memory), where the
//                                               driver has VK_KHR_pipeline_executable_properties.
//   kind: fp8 (the default: bin\tc_pack.spv packs X from f32 to e4m3 on the device first), f16, f16_fast, f16_plain, fp8_w128x64x128e,
//         f16_w128x64x64e, or any other bin\tc_gemm_<kind>.spv; a "_w<BM>x<BN>x<BK>" in the name gives its tile.  The f16 kernels (spirv\gen_tc16.py,
//         16 x 16 x 16 tiles) take f16 operands that the host converts: f16_fast accumulates each K block in f16 and folds it into f32, f16
//         accumulates every MulAdd in f32 (staged), f16_plain is the unstaged readable one.
//
// THE DEVICE: the first physical device that lists VK_KHR_cooperative_matrix and VK_EXT_shader_float8 and has the 16 x 16 x 32 e4m3 -> f16 and
// 16 x 16 x 16 f16 -> f32 rows in its cooperative-matrix table; set TC_DEVICE=<index> to use a particular one.  The chosen device is printed.
//
// WHAT SWITCHES THE PATH ON (all of it is in init_device()):
//   the device extensions VK_KHR_cooperative_matrix and VK_EXT_shader_float8, the features cooperativeMatrix, shaderFloat8 +
//   shaderFloat8CooperativeMatrix, Vulkan 1.2's shaderFloat16 / shaderInt8 / storageBuffer8BitAccess / vulkanMemoryModel (+DeviceScope),
//   Vulkan 1.1's storageBuffer16BitAccess; and the module's capabilities (CooperativeMatrixKHR, Float8CooperativeMatrixEXT, ...) which
//   spirv\gen_spirv.py declares.  The driver lowers OpCooperativeMatrixMulAddKHR on a 16 x 16 x 32 fp8 tile to the card's tensor-core
//   instruction; the shape must be in the device's cooperative-matrix table (vkprobe.exe prints it).
//
// build: the root CMakeLists.txt (run.cmd) builds it into build\<folder>\tc_gemm.exe with the modules in build\<folder>\bin\.  By hand:
//   cl.exe /std:c++17 /EHsc /O2 /I third_party\Vulkan-Headers\include\vulkan tc_gemm.cpp
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#define VK_NO_PROTOTYPES
#include "vulkan_core.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>
#endif
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

#define CHK(x, what) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { printf("[tc_gemm] %s failed: VkResult %d (line %d)\n", what, (int)r_, __LINE__); exit(2); } } while (0)

static PFN_vkGetInstanceProcAddr ipa; static PFN_vkGetDeviceProcAddr dpa;
static VkInstance inst; static VkPhysicalDevice phys; static VkDevice dev;
#define IFN(n) static PFN_##n n;
IFN(vkCreateInstance) IFN(vkEnumeratePhysicalDevices) IFN(vkGetPhysicalDeviceProperties) IFN(vkGetPhysicalDeviceQueueFamilyProperties)
IFN(vkGetPhysicalDeviceMemoryProperties) IFN(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) IFN(vkCreateDevice) IFN(vkGetDeviceQueue)
IFN(vkCreateBuffer) IFN(vkGetBufferMemoryRequirements) IFN(vkAllocateMemory) IFN(vkBindBufferMemory) IFN(vkMapMemory) IFN(vkCreateShaderModule)
IFN(vkCreateDescriptorSetLayout) IFN(vkCreatePipelineLayout) IFN(vkCreateComputePipelines) IFN(vkCreateDescriptorPool) IFN(vkAllocateDescriptorSets)
IFN(vkUpdateDescriptorSets) IFN(vkCreateCommandPool) IFN(vkAllocateCommandBuffers) IFN(vkBeginCommandBuffer) IFN(vkCmdBindPipeline)
IFN(vkCmdBindDescriptorSets) IFN(vkCmdPushConstants) IFN(vkCmdDispatch) IFN(vkCmdPipelineBarrier) IFN(vkEndCommandBuffer) IFN(vkCreateFence)
IFN(vkQueueSubmit) IFN(vkWaitForFences) IFN(vkDeviceWaitIdle)
IFN(vkEnumerateDeviceExtensionProperties) IFN(vkGetPhysicalDeviceFeatures2) IFN(vkGetPipelineExecutablePropertiesKHR) IFN(vkGetPipelineExecutableStatisticsKHR)
static bool want_stats = false;   // the stats command: VK_KHR_pipeline_executable_properties switched on, the pipelines created with CAPTURE_STATISTICS

#ifdef _WIN32
static double now_ms() { static LARGE_INTEGER f = {}; LARGE_INTEGER c; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return 1e3 * (double)c.QuadPart / (double)f.QuadPart; }
static std::string exe_dir() { char b[4096]; DWORD n = GetModuleFileNameA(nullptr, b, sizeof b); std::string s(b, n); return s.substr(0, s.find_last_of("\\/") + 1); }
#else
static double now_ms() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static std::string exe_dir() { char b[4096]; ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1); std::string s(b, n > 0 ? (size_t)n : 0); size_t p = s.find_last_of('/'); return p == std::string::npos ? std::string("./") : s.substr(0, p + 1); }
#endif
static bool read_file(const std::string& p, std::vector<uint8_t>& out) {
    FILE* f = fopen(p.c_str(), "rb"); if (!f) return false;
    const long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1; bool ok = n > 0 && fseek(f, 0, SEEK_SET) == 0;
    if (ok) { out.resize((size_t)n); ok = fread(out.data(), 1, (size_t)n, f) == (size_t)n; }
    fclose(f); return ok;
}
// M, N, K non-zero, M and N multiples of the tile, K of 128; the modules index with 32 bits, so each of M*K, N*K and M*N must stay below 2^32
static bool sizes_ok(uint32_t M, uint32_t N, uint32_t K, uint32_t BM, uint32_t BN, const char* tag) {
    if (!M || !N || !K || M % BM || N % BN || K % 128) { printf("[%s] M must be a multiple of %u, N of %u, K of 128 (none zero)\n", tag, BM, BN); return false; }
    if ((uint64_t)M * K > 0xFFFFFFFFull || (uint64_t)N * K > 0xFFFFFFFFull || (uint64_t)M * N > 0xFFFFFFFFull) { printf("[%s] M*K, N*K and M*N must each be below 2^32\n", tag); return false; }
    return true;
}

static uint32_t fam_gfx = ~0u, memtype_sys = ~0u, memtype_bar = ~0u, memtype_dev = ~0u;

// ---------------------------------------------------------------- choosing the device: the extensions and the cooperative-matrix rows the modules need
static bool device_extensions(VkPhysicalDevice d, std::vector<VkExtensionProperties>& out) {
    uint32_t n = 0; if (vkEnumerateDeviceExtensionProperties(d, nullptr, &n, nullptr) != VK_SUCCESS) return false;
    out.resize(n); return vkEnumerateDeviceExtensionProperties(d, nullptr, &n, out.data()) == VK_SUCCESS;
}
static bool has_extension(const std::vector<VkExtensionProperties>& ex, const char* name) { for (auto& x : ex) if (!strcmp(x.extensionName, name)) return true; return false; }
struct Shapes {   // what a device's cooperative-matrix table offers on the subgroup scope
    bool exts = false;                                                   // VK_KHR_cooperative_matrix and VK_EXT_shader_float8 are listed
    uint32_t entries = 0;
    bool fp8_f16 = false, fp8_f32 = false, f16_f32 = false, f16_f16 = false;   // 16x16x32 e4m3 x e4m3 -> f16 | -> f32; 16x16x16 f16 x f16 -> f32 | -> f16
    bool ok() const { return exts && fp8_f16 && f16_f32; }              // the fp8 kernels' block accumulator and the f16 kernels' accumulator
};
static bool read_shapes(VkPhysicalDevice d, Shapes& s) {   // false: the driver's answer could not be read
    std::vector<VkExtensionProperties> ex; if (!device_extensions(d, ex)) return false;
    s.exts = has_extension(ex, "VK_KHR_cooperative_matrix") && has_extension(ex, "VK_EXT_shader_float8");
    if (!s.exts || !vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) return true;
    uint32_t nc = 0; if (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(d, &nc, nullptr) != VK_SUCCESS) return false;
    std::vector<VkCooperativeMatrixPropertiesKHR> cs(nc); for (auto& c : cs) { c = {}; c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR; }
    if (nc && vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(d, &nc, cs.data()) != VK_SUCCESS) return false;
    s.entries = nc;
    for (auto& c : cs) {
        if (c.scope != VK_SCOPE_SUBGROUP_KHR || c.MSize != 16 || c.NSize != 16) continue;
        const bool same_ab = c.AType == c.BType, same_cr = c.CType == c.ResultType;
        if (c.KSize == 32 && same_ab && c.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT && same_cr) { if (c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR) s.fp8_f16 = true; if (c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) s.fp8_f32 = true; }
        if (c.KSize == 16 && same_ab && c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && same_cr) { if (c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) s.f16_f32 = true; if (c.CType == VK_COMPONENT_TYPE_FLOAT16_KHR) s.f16_f16 = true; }
    }
    return true;
}

// ---------------------------------------------------------------- the device: the extensions and features that switch the tensor-core path on
static void init_device() {
#ifdef _WIN32
    HMODULE dll = LoadLibraryA("vulkan-1.dll"); if (!dll) { printf("[tc_gemm] no vulkan-1.dll: this Windows has no Vulkan loader\n"); exit(2); }
    ipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, "vkGetInstanceProcAddr");
#else
    void* dll = dlopen("libvulkan.so.1", RTLD_NOW); if (!dll) dll = dlopen("libvulkan.so", RTLD_NOW);
    if (!dll) { printf("[tc_gemm] cannot load Vulkan: %s\nInstall the Vulkan loader (libvulkan.so.1) and the NVIDIA Vulkan driver.\n", dlerror()); exit(2); }
    ipa = (PFN_vkGetInstanceProcAddr)dlsym(dll, "vkGetInstanceProcAddr");
#endif
    if (!ipa) { printf("[tc_gemm] the Vulkan loader has no vkGetInstanceProcAddr\n"); exit(2); }
#define LI(n) n = (PFN_##n)ipa(inst, #n);
    LI(vkCreateInstance)
    if (!vkCreateInstance) { printf("[tc_gemm] Vulkan loader has no vkCreateInstance\n"); exit(2); }
    VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO }; app.pApplicationName = "tensor-core-path"; app.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);
    VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &app;
    CHK(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");
    LI(vkEnumeratePhysicalDevices) LI(vkGetPhysicalDeviceProperties) LI(vkGetPhysicalDeviceQueueFamilyProperties) LI(vkGetPhysicalDeviceMemoryProperties) LI(vkCreateDevice) LI(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) LI(vkEnumerateDeviceExtensionProperties) LI(vkGetPhysicalDeviceFeatures2)
    dpa = (PFN_vkGetDeviceProcAddr)ipa(inst, "vkGetDeviceProcAddr");
    uint32_t n = 0; CHK(vkEnumeratePhysicalDevices(inst, &n, nullptr), "vkEnumeratePhysicalDevices");
    if (!n) { printf("[tc_gemm] no Vulkan device\n"); exit(2); }
    std::vector<VkPhysicalDevice> ds(n); CHK(vkEnumeratePhysicalDevices(inst, &n, ds.data()), "vkEnumeratePhysicalDevices");
    long want = -1;   // TC_DEVICE=<index>: use that device; otherwise the first one with the extensions and shapes the modules need
    if (const char* env = getenv("TC_DEVICE")) { char* end = nullptr; want = strtol(env, &end, 10); if (end == env || *end || want < 0 || want >= (long)n) { printf("[tc_gemm] TC_DEVICE=%s is not a device index (0 .. %u)\n", env, n - 1); exit(2); } }
    Shapes sh; uint32_t pick = ~0u;
    for (uint32_t i = 0; i < n && pick == ~0u; i++) {
        if (want >= 0 && (long)i != want) continue;
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(ds[i], &p); Shapes s; const bool read = read_shapes(ds[i], s);
        printf("[tc_gemm] device %u: %s: %s\n", i, p.deviceName, !read ? "could not read its extensions or cooperative-matrix table" : !s.exts ? "no VK_KHR_cooperative_matrix + VK_EXT_shader_float8" : !s.ok() ? "no 16x16x32 fp8-e4m3 -> f16 and 16x16x16 f16 -> f32 rows in its table" : "usable");
        if (read && s.ok()) { pick = i; sh = s; }
    }
    if (pick == ~0u) { printf("[tc_gemm] no usable device: the module needs the 16x16x32 fp8-e4m3 -> f16 and 16x16x16 f16 -> f32 cooperative-matrix shapes (vkprobe lists each device's table)\n"); exit(2); }
    phys = ds[pick]; VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(phys, &pp);
    printf("[tc_gemm] using device %u: %s, Vulkan %u.%u.%u, driver 0x%08x\n", pick, pp.deviceName, VK_API_VERSION_MAJOR(pp.apiVersion), VK_API_VERSION_MINOR(pp.apiVersion), VK_API_VERSION_PATCH(pp.apiVersion), pp.driverVersion);
    printf("[tc_gemm] cooperative-matrix table: %u entries; 16x16x32 fp8-e4m3 -> f16: present, -> f32: %s; 16x16x16 f16 -> f32: present, -> f16: %s\n", sh.entries, sh.fp8_f32 ? "present" : "absent", sh.f16_f16 ? "present" : "absent");
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr); std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    for (uint32_t i = 0; i < nq && fam_gfx == ~0u; i++) if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) fam_gfx = i;
    for (uint32_t i = 0; i < nq && fam_gfx == ~0u; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) fam_gfx = i;
    if (fam_gfx == ~0u) { printf("[tc_gemm] no compute queue family\n"); exit(2); }
    float prio = 1.f; VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO }; qci.queueFamilyIndex = fam_gfx; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    // THE FEATURE CHAIN: float8 (+ its cooperative-matrix use) -> cooperative matrix -> Vulkan 1.2 (f16, int8, 8-bit storage, the Vulkan memory model) -> Vulkan 1.1 (16-bit storage)
    VkPhysicalDeviceShaderFloat8FeaturesEXT f8{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT }; f8.shaderFloat8 = 1; f8.shaderFloat8CooperativeMatrix = 1;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &f8 }; cm.cooperativeMatrix = 1;
    VkPhysicalDeviceVulkan12Features v12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &cm }; v12.shaderFloat16 = 1; v12.shaderInt8 = 1; v12.storageBuffer8BitAccess = 1; v12.vulkanMemoryModel = 1; v12.vulkanMemoryModelDeviceScope = 1;
    VkPhysicalDeviceVulkan11Features v11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12 }; v11.storageBuffer16BitAccess = 1;
    VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11 };
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, &f8 }; pe.pipelineExecutableInfo = 1;   // the stats command only
    std::vector<const char*> exts = { "VK_KHR_cooperative_matrix", "VK_EXT_shader_float8" };
    if (want_stats) {   // the driver's statistics of the compiled pipelines (registers a thread, spills, ...): the extension and its feature must exist
        std::vector<VkExtensionProperties> ep; const bool have = device_extensions(phys, ep) && has_extension(ep, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR q{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR }; VkPhysicalDeviceFeatures2 qf2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q }; vkGetPhysicalDeviceFeatures2(phys, &qf2);
        if (!have || !q.pipelineExecutableInfo) { printf("[stats] this driver has no VK_KHR_pipeline_executable_properties: no pipeline statistics here\n"); exit(2); }
        exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME); cm.pNext = &pe;
    }
    VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2 }; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = (uint32_t)exts.size(); dci.ppEnabledExtensionNames = exts.data();
    CHK(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice (VK_KHR_cooperative_matrix + VK_EXT_shader_float8 + the memory-model features)");
#define LD(n) n = (PFN_##n)dpa(dev, #n);
    LD(vkGetDeviceQueue) LD(vkCreateBuffer) LD(vkGetBufferMemoryRequirements) LD(vkAllocateMemory) LD(vkBindBufferMemory) LD(vkMapMemory) LD(vkCreateShaderModule)
    LD(vkCreateDescriptorSetLayout) LD(vkCreatePipelineLayout) LD(vkCreateComputePipelines) LD(vkCreateDescriptorPool) LD(vkAllocateDescriptorSets) LD(vkUpdateDescriptorSets)
    LD(vkCreateCommandPool) LD(vkAllocateCommandBuffers) LD(vkBeginCommandBuffer) LD(vkCmdBindPipeline) LD(vkCmdBindDescriptorSets) LD(vkCmdPushConstants) LD(vkCmdDispatch)
    LD(vkCmdPipelineBarrier) LD(vkEndCommandBuffer) LD(vkCreateFence) LD(vkQueueSubmit) LD(vkWaitForFences) LD(vkDeviceWaitIdle)
    if (want_stats) { LD(vkGetPipelineExecutablePropertiesKHR) LD(vkGetPipelineExecutableStatisticsKHR) }
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    const VkMemoryPropertyFlags hc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount && memtype_sys == ~0u; i++) if ((mp.memoryTypes[i].propertyFlags & hc) == hc && !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) memtype_sys = i;
    for (uint32_t i = 0; i < mp.memoryTypeCount && memtype_sys == ~0u; i++) if ((mp.memoryTypes[i].propertyFlags & hc) == hc) memtype_sys = i;
    for (uint32_t i = 0; i < mp.memoryTypeCount && memtype_bar == ~0u; i++) if ((mp.memoryTypes[i].propertyFlags & (hc | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) == (hc | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) memtype_bar = i;
    for (uint32_t i = 0; i < mp.memoryTypeCount && memtype_dev == ~0u; i++) if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) memtype_dev = i;
    if (memtype_sys == ~0u) { printf("[tc_gemm] no host-coherent memory type\n"); exit(2); }
    printf("[tc_gemm] queue family %u; memory types: host-coherent %u, device-local host-visible %s, device-local %s\n", fam_gfx, memtype_sys, memtype_bar == ~0u ? "none" : std::to_string(memtype_bar).c_str(), memtype_dev == ~0u ? "none" : std::to_string(memtype_dev).c_str());
}

// ---------------------------------------------------------------- buffers, the layout (6 storage bindings + 32 bytes of push constants), pipelines, one command buffer of stages
struct Buf { VkBuffer b{}; VkDeviceMemory m{}; void* map{}; VkDeviceSize size{}; };
static Buf make_buf(VkDeviceSize size, uint32_t memtype = ~0u) {
    if (memtype == ~0u) memtype = memtype_sys;
    Buf x; x.size = size; VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO }; bci.size = size; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHK(vkCreateBuffer(dev, &bci, nullptr, &x.b), "vkCreateBuffer");
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, x.b, &mr);
    VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO }; mai.allocationSize = mr.size; mai.memoryTypeIndex = memtype;
    CHK(vkAllocateMemory(dev, &mai, nullptr, &x.m), "vkAllocateMemory"); CHK(vkBindBufferMemory(dev, x.b, x.m, 0), "vkBindBufferMemory");
    if (memtype != memtype_dev) { CHK(vkMapMemory(dev, x.m, 0, VK_WHOLE_SIZE, 0, &x.map), "vkMapMemory"); memset(x.map, 0, (size_t)size); }
    return x;
}
static VkDescriptorSetLayout dsl; static VkPipelineLayout pl; static VkDescriptorPool pool; static VkQueue queue; static VkCommandPool cpool;
static void init_layouts() {
    VkDescriptorSetLayoutBinding b[6]; for (int i = 0; i < 6; i++) { b[i] = {}; b[i].binding = i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo li{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO }; li.bindingCount = 6; li.pBindings = b; CHK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl), "descriptor set layout");
    VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 32 }; VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }; pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    CHK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl), "pipeline layout");
    VkDescriptorPoolSize ps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96 }; VkDescriptorPoolCreateInfo pci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO }; pci.maxSets = 16; pci.poolSizeCount = 1; pci.pPoolSizes = &ps; CHK(vkCreateDescriptorPool(dev, &pci, nullptr, &pool), "descriptor pool");
    vkGetDeviceQueue(dev, fam_gfx, 0, &queue); VkCommandPoolCreateInfo ci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; ci.queueFamilyIndex = fam_gfx; CHK(vkCreateCommandPool(dev, &ci, nullptr, &cpool), "command pool");
}
static VkPipeline make_pipeline(const std::string& spv) {
    std::vector<uint8_t> code; if (!read_file(spv, code)) { printf("[tc_gemm] cannot read %s (run.cmd builds the modules)\n", spv.c_str()); exit(2); }
    if (code.size() % 4) { printf("[tc_gemm] %s is not a SPIR-V module (size not a multiple of 4)\n", spv.c_str()); exit(2); }
    VkShaderModuleCreateInfo smci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO }; smci.codeSize = code.size(); smci.pCode = (const uint32_t*)code.data(); VkShaderModule sm; CHK(vkCreateShaderModule(dev, &smci, nullptr, &sm), spv.c_str());
    VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO }; cpi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO }; cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sm; cpi.stage.pName = "main"; cpi.layout = pl; if (want_stats) cpi.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    double t0 = now_ms(); VkPipeline p; CHK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &p), (spv + " pipeline").c_str());
    printf("[tc_gemm] pipeline %s: %zu bytes of SPIR-V, the driver's compile %.1f ms\n", spv.substr(spv.find_last_of("\\/") + 1).c_str(), code.size(), now_ms() - t0); return p;
}
static VkDescriptorSet make_set(const Buf* bufs[6]) {
    VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO }; ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl; VkDescriptorSet s; CHK(vkAllocateDescriptorSets(dev, &ai, &s), "descriptor set");
    VkDescriptorBufferInfo bi[6]; VkWriteDescriptorSet w[6];
    for (int i = 0; i < 6; i++) { bi[i] = { bufs[i]->b, 0, VK_WHOLE_SIZE }; w[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET }; w[i].dstSet = s; w[i].dstBinding = i; w[i].descriptorCount = 1; w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bi[i]; }
    vkUpdateDescriptorSets(dev, 6, w, 0, nullptr); return s;
}
struct Stage { VkPipeline p; VkDescriptorSet s; const void* pc; uint32_t pcsize; uint32_t gx, gy; };
static double run_stages(const std::vector<Stage>& st, double timeout_ms) {   // one command buffer, a compute -> compute barrier between the stages; returns the submit -> fence time in ms
    VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; ai.commandPool = cpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1; VkCommandBuffer cb; CHK(vkAllocateCommandBuffers(dev, &ai, &cb), "command buffer");
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; CHK(vkBeginCommandBuffer(cb, &bi), "begin");
    VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER }; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    for (size_t i = 0; i < st.size(); i++) {
        if (i) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st[i].p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &st[i].s, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, st[i].pcsize, st[i].pc); vkCmdDispatch(cb, st[i].gx, st[i].gy, 1);
    }
    CHK(vkEndCommandBuffer(cb), "end");
    VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; VkFence f; CHK(vkCreateFence(dev, &fi, nullptr, &f), "fence"); VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    double t0 = now_ms(); CHK(vkQueueSubmit(queue, 1, &si, f), "vkQueueSubmit");
    VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, (uint64_t)(timeout_ms * 1e6)); double t = now_ms() - t0;
    if (r != VK_SUCCESS) { printf("[tc_gemm] the fence did not signal in %.0f ms (VkResult %d)\n", timeout_ms, (int)r); exit(2); }
    return t;
}

// ---------------------------------------------------------------- the modules' interfaces (what gen_spirv.py declares)
struct PackPC { uint32_t M, F, Kpad; float inv; };                                   // tc_pack: binding 0 X (f32, M x F), binding 1 O (fp8, M x Kpad); 256 elements a workgroup
struct GemmPC { uint32_t M, N, K, mode; float os, inv_next; uint32_t fmamode, amax_word; };   // tc_gemm_fp8: 0 A (fp8, M x K), 1 W (fp8, N x K), 2 bias (f32, N), 3 fp8 out (mode 0), 4 f32 out (mode 1), 5 amax words (mode 0); one 128 x 128 tile a workgroup: dispatch (N / 128, M / 128)

// fp8 e4m3 on the host (the decode of the bytes the device holds: exponent bias 7, three mantissa bits, subnormals, no infinity, 0x7F / 0xFF = NaN)
static float e4m3_to_f32(uint8_t b) { int s = b >> 7, e = (b >> 3) & 15, m = b & 7; float v = e ? ldexpf(1.0f + m / 8.0f, e - 7) : ldexpf(m / 8.0f, -6); return s ? -v : v; }
static uint8_t small_int_to_e4m3(int v) {   // -2..2 exactly: 0 -> 0x00, +-1 -> exponent 7 mantissa 0, +-2 -> exponent 8
    if (v == 0) return 0; uint8_t s = v < 0 ? 0x80 : 0; int a = v < 0 ? -v : v; return (uint8_t)(s | ((a == 1 ? 7 : 8) << 3));
}
// f16 on the host (IEEE half: bias 15, ten mantissa bits; the conversion rounds to nearest even)
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4); const uint32_t sign = (x >> 16) & 0x8000u; const int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127; uint32_t mant = x & 0x7FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);                                                       // too large: infinity
    if (exp < -14) {                                                                                        // a subnormal half, or zero
        if (exp < -25) return (uint16_t)sign;
        mant |= 0x800000u; const int sh = 13 + (-14 - exp); uint32_t m = mant >> sh; const uint32_t rem = mant & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (m & 1))) m++;
        return (uint16_t)(sign | m);
    }
    const uint32_t m = mant >> 13, rem = mant & 0x1FFFu; uint32_t h = sign | ((uint32_t)(exp + 15) << 10) | m;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1))) h++;                                                  // a carry out of the mantissa lands in the exponent, correctly
    return (uint16_t)h;
}
static float f16_to_f32(uint16_t h) { const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023; float v = e ? ldexpf(1.0f + m / 1024.0f, e - 15) : ldexpf(m / 1024.0f, -14); return s ? -v : v; }
static uint32_t rng_state = 0x1234567u; static uint32_t rng() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

// ---------------------------------------------------------------- check: the product on the tensor cores against the host, two datasets, fp8 or f16
static void tile_of(const std::string& kind, uint32_t& BM, uint32_t& BN) {   // "<fmt>_w<BM>x<BN>[x<BK>]" = a wide-tile module (spirv\gen_tc_wide.py); else the 128 x 128 tile
    BM = BN = 128; size_t w = kind.find("_w"); if (w != std::string::npos) { unsigned a = 0, b = 0; if (sscanf(kind.c_str() + w + 2, "%ux%u", &a, &b) == 2 && a && b) { BM = a; BN = b; } }
}
static bool is_f16(const std::string& kind) { return kind.rfind("f16", 0) == 0; }
static int run_check(uint32_t M, uint32_t N, uint32_t K, const std::string& bin, const std::string& kind) {
    uint32_t BM, BN; tile_of(kind, BM, BN);
    if (!sizes_ok(M, N, K, BM, BN, "check")) return 2;
    const bool f16 = is_f16(kind); const char* fmt = kind.c_str(); const size_t es = f16 ? 2 : 1;   // bytes per element of A and W
    VkPipeline p_pack = f16 ? VK_NULL_HANDLE : make_pipeline(bin + "tc_pack.spv"), p_gemm = make_pipeline(bin + "tc_gemm_" + kind + ".spv");
    const uint32_t wmem = memtype_bar != ~0u ? memtype_bar : memtype_sys;
    Buf X = make_buf(f16 ? 64 : (VkDeviceSize)M * K * 4), Xq = make_buf((VkDeviceSize)M * K * es), W = make_buf((VkDeviceSize)N * K * es, wmem), Bias = make_buf((VkDeviceSize)N * 4, wmem), O32 = make_buf((VkDeviceSize)M * N * 4), dummy = make_buf(64);
    const Buf* s0[6] = { &X, &Xq, &dummy, &dummy, &dummy, &dummy }; const Buf* s1[6] = { &Xq, &W, &Bias, &dummy, &O32, &dummy };
    VkDescriptorSet d0 = f16 ? VK_NULL_HANDLE : make_set(s0), d1 = make_set(s1);
    int failed = 0;
    for (int ds = 0; ds < 2; ds++) {
        const bool exact = ds == 0; rng_state = 0x1234567u + ds;
        float* bias = (float*)Bias.map;
        std::vector<float> xa((size_t)M * K), wa((size_t)N * K);   // the operands AS THE DEVICE HOLDS THEM, decoded on the host: every input identical, only the summation differs
        if (f16) {
            uint16_t* xh = (uint16_t*)Xq.map; uint16_t* wh = (uint16_t*)W.map;   // ints -2..2 | uniform [-4, 4] and [-2, 2], rounded to half on the host
            for (size_t i = 0; i < xa.size(); i++) { xh[i] = f32_to_f16(exact ? (float)((int)(rng() % 5) - 2) : ((int)(rng() % 2001) - 1000) / 250.0f); xa[i] = f16_to_f32(xh[i]); }
            for (size_t i = 0; i < wa.size(); i++) { wh[i] = f32_to_f16(exact ? (float)((int)(rng() % 5) - 2) : ((int)(rng() % 2001) - 1000) / 500.0f); wa[i] = f16_to_f32(wh[i]); }
        } else {
            float* x = (float*)X.map; uint8_t* w = (uint8_t*)W.map;
            for (size_t i = 0; i < xa.size(); i++) x[i] = exact ? (float)((int)(rng() % 5) - 2) : ((int)(rng() % 2001) - 1000) / 250.0f;   // ints -2..2 | uniform [-4, 4]; the device packs them to e4m3
            for (size_t i = 0; i < wa.size(); i++) { if (exact) w[i] = small_int_to_e4m3((int)(rng() % 5) - 2); else { uint8_t e = (uint8_t)(3 + rng() % 8), m = (uint8_t)(rng() % 8), s = (uint8_t)(rng() % 2); w[i] = (uint8_t)((s << 7) | (e << 3) | m); } wa[i] = e4m3_to_f32(w[i]); }   // random e4m3 bytes: exponents 3..10, never the NaN code
        }
        for (uint32_t j = 0; j < N; j++) bias[j] = exact ? (float)((int)(rng() % 5) - 2) : ((int)(rng() % 2001) - 1000) / 1000.0f;
        memset(O32.map, 0, (size_t)M * N * 4);
        PackPC pp{ M, K, K, 1.0f }; GemmPC g{ M, N, K, 1, 1.0f, 1.0f, 1, 0 };
        std::vector<Stage> st; if (!f16) st.push_back({ p_pack, d0, &pp, sizeof pp, (uint32_t)(((uint64_t)M * K + 255) / 256), 1 }); st.push_back({ p_gemm, d1, &g, sizeof g, N / BN, M / BM });
        double t = run_stages(st, 10000);
        if (!f16) { const uint8_t* xq = (const uint8_t*)Xq.map; for (size_t i = 0; i < xa.size(); i++) xa[i] = e4m3_to_f32(xq[i]); }   // X as the pack wrote it
        const float* got = (const float*)O32.map;
        double max_err = 0, sum_err = 0, max_ref = 0; size_t bits_differ = 0, first = (size_t)-1;
        for (uint32_t m = 0; m < M; m++) for (uint32_t n2 = 0; n2 < N; n2++) {
            double acc = 0; const float* xr = &xa[(size_t)m * K]; const float* wr = &wa[(size_t)n2 * K]; for (uint32_t k = 0; k < K; k++) acc += (double)xr[k] * wr[k];
            const float ref = (float)(acc + bias[n2]); const float gv = got[(size_t)m * N + n2]; const double err = fabs((double)gv - ref);
            if (err > max_err) max_err = err; sum_err += err; if (fabs(ref) > max_ref) max_ref = fabs(ref);
            uint32_t a, b; memcpy(&a, &gv, 4); memcpy(&b, &ref, 4); if (a != b) { if (first == (size_t)-1) first = (size_t)m * N + n2; bits_differ++; }
        }
        const double mean_err = sum_err / ((double)M * N);
        if (exact) {
            printf("[check] %s int  M=%u N=%u K=%u: the tensor-core product vs the host's exact integer sums: %s", fmt, M, N, K, bits_differ ? "DIFFER" : "BIT-IDENTICAL");
            if (bits_differ) { printf(" (%zu of %zu values; first at row %zu col %zu: device %g)", bits_differ, (size_t)M * N, first / N, first % N, got[first]); failed = 1; }
            printf("; %.3f ms%s\n", t, f16 ? "" : " pack + GEMM");
        } else {
            const bool blk = !f16 || kind.find("fast") != std::string::npos || kind.find("_w") != std::string::npos;   // f16 block accumulation: the fp8 kernel, f16_fast, the wide-tile kernels
            const double tol_max = blk ? 0.04 : 1e-3, tol_mean = blk ? 0.005 : 1e-4;
            const bool ok = max_err <= tol_max * max_ref && mean_err <= tol_mean * max_ref;
            printf("[check] %s rand M=%u N=%u K=%u: %s on the device vs f64 on the host: max |err| %.5f, mean |err| %.6f, max |ref| %.2f (%.3f%% / %.4f%% of it; the tolerance %.2f%% / %.3f%%): %s; %.3f ms\n", fmt, M, N, K,
                   !f16 ? "fp8 inputs, f16 accumulation per K block" : blk ? "f16 inputs, f16 accumulation per K block" : "f16 inputs, f32 accumulation", max_err, mean_err, max_ref, 100 * max_err / max_ref, 100 * mean_err / max_ref, 100 * tol_max, 100 * tol_mean, ok ? "within the tolerance" : "OUTSIDE the tolerance", t);
            if (!ok) failed = 1;
        }
    }
    printf("[check] %s %s\n", fmt, failed ? "FAIL" : "PASS: the product ran on the tensor cores through our SPIR-V (the exact dataset bit-identical, the random one inside the tolerance)");
    return failed;
}

// ---------------------------------------------------------------- rate: the kernel on device-local buffers, best of 3
static uint32_t rate_reps = 20;   // rate's timed launches (the optional 4th number after M N K)
static int run_rate(uint32_t M, uint32_t N, uint32_t K, const std::string& bin, const std::string& kind) {
    uint32_t BM, BN; tile_of(kind, BM, BN);
    if (!sizes_ok(M, N, K, BM, BN, "rate")) return 2;
    // A driver can expose all local VRAM as host-visible (full BAR).
    const uint32_t local = memtype_dev != ~0u ? memtype_dev : memtype_bar;
    if (local == ~0u) { printf("[rate] no device-local memory type\n"); return 2; }
    const bool f16 = is_f16(kind); const size_t es = f16 ? 2 : 1; VkPipeline p_gemm = make_pipeline(bin + "tc_gemm_" + kind + ".spv");
    Buf A = make_buf((VkDeviceSize)M * K * es, local), W = make_buf((VkDeviceSize)N * K * es, local), Bias = make_buf((VkDeviceSize)N * 4, local), O32 = make_buf((VkDeviceSize)M * N * 4, local), dummy = make_buf(64);
    const Buf* s1[6] = { &A, &W, &Bias, &dummy, &O32, &dummy }; VkDescriptorSet d1 = make_set(s1);
    GemmPC g{ M, N, K, 1, 1.0f, 1.0f, 1, 0 };
    // 5 warm-up launches (the card's clock settles under load), then rate_reps timed ones: the best and the median are both reported, because a single
    // 1-3 ms launch reads whatever clock the card is at that instant (fp8 reads anywhere from 72 to 106 TFLOP/s as a "best of 3")
    std::vector<double> ts; for (int rep = 0; rep < 5 + (int)rate_reps; rep++) { double t = run_stages({ { p_gemm, d1, &g, sizeof g, N / BN, M / BM } }, 20000); if (rep >= 5) ts.push_back(t); }
    std::sort(ts.begin(), ts.end()); const double best = ts.front(), med = ts[ts.size() / 2], flop = 2.0 * M * N * K;
    printf("[rate] %s M=%u N=%u K=%u f32 out: best %.3f ms = %.1f TFLOP/s, median %.3f ms = %.1f TFLOP/s (%u timed launches after 5 warm-ups, host-timed submit -> fence); %u workgroups of 256 threads, a %u x %u tile each\n",
           kind.c_str(), M, N, K, best, flop / best / 1e9, med, flop / med / 1e9, rate_reps, (N / BN) * (M / BM), BM, BN);
    return 0;
}

// THE STATS COMMAND: what the driver made of our module -- the register count a thread, the spills (local memory), the shared memory -- through
// VK_KHR_pipeline_executable_properties.  The register count decides how many workgroups an SM holds (65,536 registers an SM: 256 threads x 255 = one
// workgroup), and that decides whether a workgroup's epilogue and output stores overlap another workgroup's MulAdds.
static void print_stats(VkPipeline p, const std::string& what) {
    VkPipelineInfoKHR pi{ VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR }; pi.pipeline = p; uint32_t ne = 0; CHK(vkGetPipelineExecutablePropertiesKHR(dev, &pi, &ne, nullptr), "vkGetPipelineExecutablePropertiesKHR");
    std::vector<VkPipelineExecutablePropertiesKHR> ex(ne); for (auto& x : ex) { x.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR; x.pNext = nullptr; }
    CHK(vkGetPipelineExecutablePropertiesKHR(dev, &pi, &ne, ex.data()), "vkGetPipelineExecutablePropertiesKHR");
    for (uint32_t i = 0; i < ne; i++) {
        printf("[stats] %s: executable %u '%s' (%s), subgroup size %u\n", what.c_str(), i, ex[i].name, ex[i].description, ex[i].subgroupSize);
        VkPipelineExecutableInfoKHR ei{ VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR }; ei.pipeline = p; ei.executableIndex = i; uint32_t ns = 0;
        CHK(vkGetPipelineExecutableStatisticsKHR(dev, &ei, &ns, nullptr), "vkGetPipelineExecutableStatisticsKHR");
        std::vector<VkPipelineExecutableStatisticKHR> st(ns); for (auto& s : st) { s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR; s.pNext = nullptr; }
        CHK(vkGetPipelineExecutableStatisticsKHR(dev, &ei, &ns, st.data()), "vkGetPipelineExecutableStatisticsKHR");
        for (auto& s : st) {
            char v[64];
            switch (s.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: snprintf(v, sizeof v, "%s", s.value.b32 ? "true" : "false"); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: snprintf(v, sizeof v, "%lld", (long long)s.value.i64); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: snprintf(v, sizeof v, "%llu", (unsigned long long)s.value.u64); break;
                default: snprintf(v, sizeof v, "%g", s.value.f64); break;
            }
            printf("[stats]     %-36s %14s   %s\n", s.name, v, s.description);
        }
    }
}
static int run_stats(const std::string& bin, const std::string& kind) {
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(phys, &pp);
    printf("[stats] device limits: maxComputeSharedMemorySize %u B, maxComputeWorkGroupInvocations %u\n", pp.limits.maxComputeSharedMemorySize, pp.limits.maxComputeWorkGroupInvocations);
    if (kind == "fp8") print_stats(make_pipeline(bin + "tc_pack.spv"), "tc_pack");
    print_stats(make_pipeline(bin + "tc_gemm_" + kind + ".spv"), "tc_gemm_" + kind);
    return 0;
}

static void usage() {
    printf("usage: tc_gemm check [kind] [M N K]\n"
           "       tc_gemm rate  [kind] [M N K [launches]]\n"
           "       tc_gemm stats [kind]\n"
           "  kind: fp8 (default) | f16 | f16_fast | f16_plain | fp8_w128x64x128e | f16_w128x64x64e | any bin/tc_gemm_<kind>.spv\n"
           "  M and N multiples of the kernel's tile (128 unless the kind names one), K a multiple of 128; defaults: check 256 256 1024, rate 16384 2048 2048, 20 launches\n"
           "  TC_DEVICE=<index> picks the GPU (default: the first with the cooperative-matrix shapes the modules need)\n");
}
static bool parse_u32(const char* s, uint32_t& v) {
    if (*s == '-') return false;
    char* end = nullptr; const unsigned long long x = strtoull(s, &end, 0); if (end == s || *end || x > 0xFFFFFFFFull) return false;
    v = (uint32_t)x; return true;
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(); return 2; }
    const std::string mode = argv[1];
    if (mode != "check" && mode != "rate" && mode != "stats") { printf("unknown mode %s\n", mode.c_str()); usage(); return 2; }
    const bool rate = mode == "rate"; const std::string bin = exe_dir() + "bin/"; want_stats = mode == "stats";
    int a = 2; std::string kind = "fp8";
    if (argc > a && (std::string(argv[a]).rfind("f16", 0) == 0 || std::string(argv[a]).rfind("fp8", 0) == 0)) kind = argv[a++];   // fp8* | f16*: any bin/tc_gemm_<kind>.spv; a "_w<BM>x<BN>" in the name = its tile
    const int extra = argc - a;   // the arguments after the kind: none, or M N K (and for rate also the number of timed launches)
    if (!(extra == 0 || (!want_stats && extra == 3) || (rate && extra == 4))) { printf("%s: unexpected arguments (a kind starts with fp8 or f16, then M N K%s)\n", mode.c_str(), rate ? " and the number of launches" : ""); usage(); return 2; }
    uint32_t M = rate ? 16384 : 256, N = rate ? 2048 : 256, K = rate ? 2048 : 1024;
    if (extra >= 3 && !(parse_u32(argv[a], M) && parse_u32(argv[a + 1], N) && parse_u32(argv[a + 2], K))) { printf("M, N and K must be unsigned integers\n"); usage(); return 2; }
    if (extra == 4 && (!parse_u32(argv[a + 3], rate_reps) || !rate_reps)) { printf("the number of launches must be a positive integer\n"); usage(); return 2; }
    init_device(); init_layouts();
    if (mode == "check") return run_check(M, N, K, bin, kind);
    if (mode == "rate") return run_rate(M, N, K, bin, kind);
    return run_stats(bin, kind);
}
