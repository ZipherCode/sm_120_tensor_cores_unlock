// proof.cpp -- an adversarial harness for the tensor-core GEMMs: it answers the questions a skeptic asks of tc_gemm.exe.
//
//   1. "Your check runs at 256 x 256 x 1024 but you time 16384 x 2048 x 2048."  -> every one of the 33.5 M outputs of the TIMED size is checked.
//   2. "Your timed launches may be no-ops reusing an earlier result."           -> the output is poisoned with NaN before EVERY timed launch, and
//                                                                                 every timed launch's output is checked afterwards.
//   3. "Host submit->fence timing is noisy / includes the wrong thing."          -> GPU timestamps around the dispatch alone, next to host time.
//   4. "Maybe the checker passes anything."                                        -> two sabotages, each of which must be caught EXACTLY:
//                                                                                 (a) dispatch half the workgroups: exactly half the outputs must fail;
//                                                                                 (b) change ONE element of W after the reference is fixed: exactly the
//                                                                                     outputs that element feeds must change, by exactly the predicted amount.
//   5. "Speed with toy data."                                                       -> timed again on random fp data (checked against f64).
//   6. "Is it really the tensor cores?"                                             -> sustain mode for nvidia-smi + the SM count from the driver, so the rate
//                                                                                 can be held against what sm_120 could do without its tensor cores at max clock.
//
// It reuses tc_gemm.cpp's device setup verbatim (the same features, the same modules), and adds only what the questions need.
#define NOMINMAX
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#define VK_NO_PROTOTYPES
#include "vulkan_core.h"
// tc_gemm.cpp's device creation, extended (without editing it) by VK_NV_cooperative_matrix2 when the card has it: the workgroup-scope kernels need it
static VkResult cm2_create_device(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice*);
#define vkCreateDevice(...) cm2_create_device(__VA_ARGS__)
#define main tc_gemm_main
#include "tc_gemm.cpp"
#undef main
#undef vkCreateDevice
static bool have_cm2 = false;
static VkResult cm2_create_device(VkPhysicalDevice p, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* d) {
    VkDeviceCreateInfo c = *ci; std::vector<const char*> ex(ci->ppEnabledExtensionNames, ci->ppEnabledExtensionNames + ci->enabledExtensionCount);
    static VkPhysicalDeviceCooperativeMatrix2FeaturesNV f{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV };
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV q{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV }; VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q };
    vkGetPhysicalDeviceFeatures2(p, &f2);
    if (q.cooperativeMatrixWorkgroupScope && q.cooperativeMatrixFlexibleDimensions && q.cooperativeMatrixTensorAddressing) {
        f.cooperativeMatrixWorkgroupScope = 1; f.cooperativeMatrixFlexibleDimensions = 1; f.cooperativeMatrixTensorAddressing = 1; f.cooperativeMatrixConversions = q.cooperativeMatrixConversions;
        f.pNext = const_cast<void*>(c.pNext); c.pNext = &f; ex.push_back("VK_NV_cooperative_matrix2"); have_cm2 = true;
    }
    c.enabledExtensionCount = (uint32_t)ex.size(); c.ppEnabledExtensionNames = ex.data();
    return (vkCreateDevice)(p, &c, a, d);
}
#include <thread>
#include <atomic>
#include <random>

static PFN_vkCmdFillBuffer vkCmdFillBuffer_; static PFN_vkCreateQueryPool vkCreateQueryPool_; static PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp_;
static PFN_vkGetQueryPoolResults vkGetQueryPoolResults_; static PFN_vkCmdResetQueryPool vkCmdResetQueryPool_; static PFN_vkFreeCommandBuffers vkFreeCommandBuffers_;
static PFN_vkDestroyFence vkDestroyFence_; static PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2_;
static VkQueryPool qp; static double ts_period_ns = 1; static uint64_t ts_mask = ~0ull;

static void init_proof() {
    vkCmdFillBuffer_ = (PFN_vkCmdFillBuffer)dpa(dev, "vkCmdFillBuffer"); vkCreateQueryPool_ = (PFN_vkCreateQueryPool)dpa(dev, "vkCreateQueryPool");
    vkCmdWriteTimestamp_ = (PFN_vkCmdWriteTimestamp)dpa(dev, "vkCmdWriteTimestamp"); vkGetQueryPoolResults_ = (PFN_vkGetQueryPoolResults)dpa(dev, "vkGetQueryPoolResults");
    vkCmdResetQueryPool_ = (PFN_vkCmdResetQueryPool)dpa(dev, "vkCmdResetQueryPool"); vkFreeCommandBuffers_ = (PFN_vkFreeCommandBuffers)dpa(dev, "vkFreeCommandBuffers");
    vkDestroyFence_ = (PFN_vkDestroyFence)dpa(dev, "vkDestroyFence"); vkGetPhysicalDeviceProperties2_ = (PFN_vkGetPhysicalDeviceProperties2)ipa(inst, "vkGetPhysicalDeviceProperties2");
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(phys, &pp); ts_period_ns = pp.limits.timestampPeriod;
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr); std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    const uint32_t bits = qf[fam_gfx].timestampValidBits; if (!bits) { printf("[proof] queue family has no timestamps\n"); exit(2); } ts_mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
    VkQueryPoolCreateInfo qi{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO }; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2; CHK(vkCreateQueryPool_(dev, &qi, nullptr, &qp), "query pool");
    if (memtype_bar == ~0u) { printf("[proof] needs a device-local host-visible memory type (resizable BAR)\n"); exit(2); }
}

// buffers that can also be filled by the GPU (the NaN poison)
static Buf nbuf(VkDeviceSize size, uint32_t memtype) {
    Buf x; x.size = size; VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO }; bci.size = size; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHK(vkCreateBuffer(dev, &bci, nullptr, &x.b), "vkCreateBuffer"); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, x.b, &mr);
    VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO }; mai.allocationSize = mr.size; mai.memoryTypeIndex = memtype;
    CHK(vkAllocateMemory(dev, &mai, nullptr, &x.m), "vkAllocateMemory (VRAM)"); CHK(vkBindBufferMemory(dev, x.b, x.m, 0), "vkBindBufferMemory");
    if (memtype != memtype_dev) CHK(vkMapMemory(dev, x.m, 0, VK_WHOLE_SIZE, 0, &x.map), "vkMapMemory");
    return x;
}

struct Fill { Buf* b; uint32_t word; };
struct Times { double host_ms, gpu_ms; };
// one submit: [fills] -> barrier -> T0 -> reps x (dispatch, barrier) -> T1.  GPU time = T1 - T0, the dispatches alone.
static Times launch(VkPipeline p, VkDescriptorSet s, const GemmPC& g, uint32_t gx, uint32_t gy, const std::vector<Fill>& fills, int reps = 1) {
    VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; ai.commandPool = cpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1; VkCommandBuffer cb; CHK(vkAllocateCommandBuffers(dev, &ai, &cb), "cb");
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; CHK(vkBeginCommandBuffer(cb, &bi), "begin");
    vkCmdResetQueryPool_(cb, qp, 0, 2);
    for (auto& f : fills) vkCmdFillBuffer_(cb, f.b->b, 0, VK_WHOLE_SIZE, f.word);
    VkMemoryBarrier m1{ VK_STRUCTURE_TYPE_MEMORY_BARRIER }; m1.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT; m1.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m1, 0, nullptr, 0, nullptr);
    vkCmdWriteTimestamp_(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 0);
    VkMemoryBarrier m2{ VK_STRUCTURE_TYPE_MEMORY_BARRIER }; m2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; m2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    for (int r = 0; r < reps; r++) {
        if (r) vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m2, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &s, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof g, &g); vkCmdDispatch(cb, gx, gy, 1);
    }
    vkCmdWriteTimestamp_(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    CHK(vkEndCommandBuffer(cb), "end");
    VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; VkFence f; CHK(vkCreateFence(dev, &fi, nullptr, &f), "fence"); VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    double t0 = now_ms(); CHK(vkQueueSubmit(queue, 1, &si, f), "submit"); CHK(vkWaitForFences(dev, 1, &f, VK_TRUE, 60ull * 1000000000ull), "fence wait"); double th = now_ms() - t0;
    uint64_t ts[2]; CHK(vkGetQueryPoolResults_(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "timestamps");
    vkDestroyFence_(dev, f, nullptr); vkFreeCommandBuffers_(dev, cpool, 1, &cb);
    return { th, (double)((ts[1] - ts[0]) & ts_mask) * ts_period_ns * 1e-6 };
}

// ---------------------------------------------------------------- the data, as the device holds it, and the host's copy of it
struct Problem {
    std::string kind; bool f16, exact; uint32_t M, N, K, BM, BN; VkPipeline p; Buf A, W, Bias, O, dummy; VkDescriptorSet s;
    std::vector<float> xa, wa, bias;   // decoded operands: what the device multiplies, bit for bit
};
static uint8_t int_to_e4m3(int v) { return small_int_to_e4m3(v); }
static void fill_problem(Problem& P, bool exact, uint32_t seed) {
    P.exact = exact; std::mt19937 r(seed); const size_t MK = (size_t)P.M * P.K, NK = (size_t)P.N * P.K;
    P.xa.resize(MK); P.wa.resize(NK); P.bias.resize(P.N);
    auto ival = [&]() { return (int)(r() % 5) - 2; };
    auto fill = [&](void* dst, std::vector<float>& dec, size_t n, float scale) {
        std::vector<uint8_t> tmp(n * (P.f16 ? 2 : 1));   // build in RAM, then one sequential copy into the BAR mapping
        for (size_t i = 0; i < n; i++) {
            if (P.f16) { uint16_t h = f32_to_f16(exact ? (float)ival() : ((int)(r() % 2001) - 1000) / 1000.0f * scale); ((uint16_t*)tmp.data())[i] = h; dec[i] = f16_to_f32(h); }
            else { uint8_t b = exact ? int_to_e4m3(ival()) : (uint8_t)(((r() & 1) << 7) | ((3 + r() % 8) << 3) | (r() % 8)); tmp[i] = b; dec[i] = e4m3_to_f32(b); }
        }
        memcpy(dst, tmp.data(), tmp.size());
    };
    fill(P.A.map, P.xa, MK, 4.0f); fill(P.W.map, P.wa, NK, 2.0f);
    if (P.kind.substr(0, P.kind.find("_w")).find("kn") != std::string::npos) {   // a kernel that takes W as K x N: the same values, transposed in memory
        const size_t es = P.f16 ? 2 : 1; std::vector<uint8_t> src(NK * es), dst(NK * es); memcpy(src.data(), P.W.map, src.size());
        for (uint32_t n = 0; n < P.N; n++) for (uint32_t k = 0; k < P.K; k++) memcpy(&dst[((size_t)k * P.N + n) * es], &src[((size_t)n * P.K + k) * es], es);
        memcpy(P.W.map, dst.data(), dst.size());
    }
    for (uint32_t j = 0; j < P.N; j++) P.bias[j] = exact ? (float)ival() : ((int)(r() % 2001) - 1000) / 1000.0f;
    memcpy(P.Bias.map, P.bias.data(), P.N * 4);
}
static Problem make_problem(const std::string& bin, const std::string& kind, uint32_t M, uint32_t N, uint32_t K) {
    Problem P; P.kind = kind; P.f16 = is_f16(kind); P.M = M; P.N = N; P.K = K; tile_of(kind, P.BM, P.BN);
    if (M % P.BM || N % P.BN || K % 128) { printf("[proof] bad size for %s\n", kind.c_str()); exit(2); }
    const size_t es = P.f16 ? 2 : 1; P.p = make_pipeline(bin + "tc_gemm_" + kind + ".spv");
    P.A = nbuf((VkDeviceSize)M * K * es, memtype_bar); P.W = nbuf((VkDeviceSize)N * K * es, memtype_bar); P.Bias = nbuf((VkDeviceSize)N * 4, memtype_bar);
    P.O = nbuf((VkDeviceSize)M * N * 4, memtype_bar); P.dummy = nbuf(64, memtype_bar);
    const Buf* s1[6] = { &P.A, &P.W, &P.Bias, &P.dummy, &P.O, &P.dummy }; P.s = make_set(s1);
    return P;
}
static GemmPC pc_of(const Problem& P) { return GemmPC{ P.M, P.N, P.K, 1, 1.0f, 1.0f, 1, 0 }; }
static const uint32_t NAN_WORD = 0x7FC00000u;

// ---------------------------------------------------------------- the checks
// FULL: every output, against float sums of the decoded operands (exact for the integer dataset in any order), compared BIT FOR BIT.
// With a sabotage (n0, k0, delta): a differing output is "predicted" if it is in column n0 and equals ref + x[m][k0] * delta exactly.
struct Full { size_t differ = 0, nan = 0, predicted = 0, expected = 0; };
static Full full_check(const Problem& P, std::vector<float>& got, int n0 = -1, int k0 = -1, float delta = 0) {
    got.resize((size_t)P.M * P.N); memcpy(got.data(), P.O.map, got.size() * 4);   // one sequential read of the VRAM through the BAR
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency()); std::atomic<size_t> differ{ 0 }, nan{ 0 }, pred{ 0 }; std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; t++) th.emplace_back([&, t]() {
        size_t d = 0, na = 0, pr = 0;
        for (uint32_t m = t; m < P.M; m += nt) {
            const float* xr = &P.xa[(size_t)m * P.K];
            for (uint32_t n = 0; n < P.N; n++) {
                const float* wr = &P.wa[(size_t)n * P.K]; float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                for (uint32_t k = 0; k < P.K; k += 8) { a0 += xr[k] * wr[k]; a1 += xr[k + 1] * wr[k + 1]; a2 += xr[k + 2] * wr[k + 2]; a3 += xr[k + 3] * wr[k + 3]; a4 += xr[k + 4] * wr[k + 4]; a5 += xr[k + 5] * wr[k + 5]; a6 += xr[k + 6] * wr[k + 6]; a7 += xr[k + 7] * wr[k + 7]; }
                const float ref = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)) + P.bias[n]; const float gv = got[(size_t)m * P.N + n];
                uint32_t a, b; memcpy(&a, &gv, 4); memcpy(&b, &ref, 4);
                if (a != b) { d++; if (gv != gv) na++; if ((int)n == n0) { const float want = ref + xr[k0] * delta; if (gv == want) pr++; } }
            }
        }
        differ += d; nan += na; pred += pr; });
    for (auto& x : th) x.join();
    Full f; f.differ = differ; f.nan = nan; f.predicted = pred;
    if (n0 >= 0) for (uint32_t m = 0; m < P.M; m++) if (P.xa[(size_t)m * P.K + k0] != 0) f.expected++;
    return f;
}
// SAMPLE: nsamp random outputs against f64 sums; exact dataset -> bit for bit, random dataset -> the tolerance tc_gemm.exe uses.
struct Sample { size_t n = 0, differ = 0; double max_err = 0, mean_err = 0, max_ref = 0; bool ok = true; };
static Sample sample_check(const Problem& P, size_t nsamp, uint32_t seed) {
    std::mt19937 r(seed); Sample s; s.n = nsamp; double sum = 0; const float* O = (const float*)P.O.map;
    for (size_t i = 0; i < nsamp; i++) {
        const uint32_t m = r() % P.M, n = r() % P.N; double acc = 0; const float* xr = &P.xa[(size_t)m * P.K]; const float* wr = &P.wa[(size_t)n * P.K];
        for (uint32_t k = 0; k < P.K; k++) acc += (double)xr[k] * wr[k];
        const double ref = acc + P.bias[n]; const float gv = O[(size_t)m * P.N + n]; const float rf = (float)ref;
        if (P.exact) { uint32_t a, b; memcpy(&a, &gv, 4); memcpy(&b, &rf, 4); if (a != b) s.differ++; }
        const double e = gv != gv ? 1e30 : fabs((double)gv - ref); sum += e; s.max_err = std::max(s.max_err, e); s.max_ref = std::max(s.max_ref, fabs(ref));
    }
    s.mean_err = sum / nsamp;
    const bool blk = !P.f16 || P.kind.find("fast") != std::string::npos || P.kind.find("_w") != std::string::npos;
    const double tmax = blk ? 0.04 : 1e-3, tmean = blk ? 0.005 : 1e-4;
    s.ok = P.exact ? s.differ == 0 : (s.max_err <= tmax * s.max_ref && s.mean_err <= tmean * s.max_ref);
    return s;
}

static double tflops(const Problem& P, double ms) { return 2.0 * P.M * P.N * P.K / ms / 1e9; }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// ---------------------------------------------------------------- verify: the whole adversarial sequence for one kernel at the timed size
static int run_verify(const std::string& bin, const std::string& kind, uint32_t M, uint32_t N, uint32_t K, int reps) {
    int fails = 0; std::vector<float> got;
    printf("\n==================== %s   M=%u N=%u K=%u   (%.1f GFLOP per launch) ====================\n", kind.c_str(), M, N, K, 2.0 * M * N * K / 1e9);
    Problem P = make_problem(bin, kind, M, N, K); const GemmPC g = pc_of(P); const uint32_t gx = N / P.BN, gy = M / P.BM;
    std::vector<Fill> poison = { { &P.O, NAN_WORD } };

    // [1] integer dataset, one poisoned launch, EVERY output checked bit for bit
    fill_problem(P, true, 1);
    launch(P.p, P.s, g, gx, gy, poison);
    double t0 = now_ms(); Full f = full_check(P, got); double tc = now_ms() - t0;
    printf("[1] FULL CHECK   integer data, output poisoned with NaN first: %zu of %zu outputs differ from the CPU (bit-for-bit), %zu NaN left   -> %s   (CPU check %.1f s on %u threads)\n",
           f.differ, got.size(), f.nan, f.differ == 0 ? "PASS" : "FAIL", tc / 1e3, std::thread::hardware_concurrency());
    if (f.differ) fails++;

    // [2] the timed launches: poison -> T0 -> GEMM -> T1, then 4096 random outputs of THAT launch checked bit for bit
    for (int w = 0; w < 5; w++) launch(P.p, P.s, g, gx, gy, poison);
    std::vector<double> gpu, host; size_t bad = 0;
    for (int i = 0; i < reps; i++) { Times t = launch(P.p, P.s, g, gx, gy, poison); gpu.push_back(t.gpu_ms); host.push_back(t.host_ms); Sample s = sample_check(P, 4096, 1000 + i); if (!s.ok) bad++; }
    const double gmed = median(gpu), hmed = median(host), gbest = *std::min_element(gpu.begin(), gpu.end());
    printf("[2] TIMED        %d launches, each on a NaN-poisoned output, each launch's output sampled (4096 values, bit-for-bit): %zu of %d launches bad   -> %s\n", reps, bad, reps, bad ? "FAIL" : "PASS");
    printf("                 GPU timestamps (dispatch only): median %.3f ms = %.1f TFLOP/s, best %.3f ms = %.1f TFLOP/s;  host submit->fence (incl. the 128 MB NaN fill): median %.3f ms\n",
           gmed, tflops(P, gmed), gbest, tflops(P, gbest), hmed);
    if (bad) fails++;

    // [3] sabotage A: dispatch only the first half of the workgroup rows. The checker must flag EXACTLY the other half.
    launch(P.p, P.s, g, gx, gy / 2, poison);
    f = full_check(P, got); const size_t half = (size_t)(M / 2) * N;
    const bool sa = f.differ == half && f.nan == half;
    printf("[3] SABOTAGE A   half the workgroups dispatched: %zu outputs flagged (expected exactly %zu, all still NaN: %zu)   -> checker %s\n", f.differ, half, f.nan, sa ? "CAUGHT IT EXACTLY" : "DID NOT behave as predicted");
    if (!sa) fails++;

    // [4] sabotage B: change ONE element of W on the device (k0 of row n0) after the host's reference is fixed.
    const int n0 = (int)(N * 3 / 7), k0 = (int)(K * 5 / 9); const size_t wi = (size_t)n0 * K + k0; const float wold = P.wa[wi]; const float wnew = wold < 2 ? wold + 1 : wold - 1; const float delta = wnew - wold;
    uint8_t save[2]; const size_t es = P.f16 ? 2 : 1; memcpy(save, (uint8_t*)P.W.map + wi * es, es);
    if (P.f16) { uint16_t h = f32_to_f16(wnew); memcpy((uint8_t*)P.W.map + wi * 2, &h, 2); } else ((uint8_t*)P.W.map)[wi] = int_to_e4m3((int)wnew);
    launch(P.p, P.s, g, gx, gy, poison);
    f = full_check(P, got, n0, k0, delta);
    const bool sb = f.differ == f.expected && f.predicted == f.differ && f.expected > 0;
    printf("[4] SABOTAGE B   ONE weight changed, W[%d][%d] %g -> %g: %zu outputs flagged, all in column %d, %zu of them equal to ref + X[m][%d]*(%+g) exactly; predicted %zu (the rows where X[m][%d] != 0)   -> checker %s\n",
           n0, k0, wold, wnew, f.differ, n0, f.predicted, k0, delta, f.expected, k0, sb ? "CAUGHT IT EXACTLY" : "DID NOT behave as predicted");
    if (!sb) fails++;
    memcpy((uint8_t*)P.W.map + wi * es, save, es);

    // [5] random floating-point data: f64 reference on 65,536 sampled outputs, then timed again (speed must not depend on the data being integers)
    fill_problem(P, false, 2);
    launch(P.p, P.s, g, gx, gy, poison);
    Sample s = sample_check(P, 65536, 7);
    printf("[5] RANDOM DATA  %s, 65,536 sampled outputs vs f64: max |err| %.4g, mean |err| %.4g, max |ref| %.4g (%.3f%% / %.4f%%)   -> %s\n",
           P.f16 ? "f16 operands" : "fp8-e4m3 operands (random bytes, exponents 3..10)", s.max_err, s.mean_err, s.max_ref, 100 * s.max_err / s.max_ref, 100 * s.mean_err / s.max_ref, s.ok ? "PASS" : "FAIL");
    if (!s.ok) fails++;
    gpu.clear(); for (int i = 0; i < reps; i++) gpu.push_back(launch(P.p, P.s, g, gx, gy, poison).gpu_ms);
    printf("                 timed on the random data: GPU median %.3f ms = %.1f TFLOP/s\n", median(gpu), tflops(P, median(gpu)));
    printf("[%s] %s: %s\n", kind.c_str(), fails ? "FAIL" : "ALL PASS", fails ? "see above" : "every claim held");
    return fails;
}

// ---------------------------------------------------------------- quick: one kernel, integer data, 65,536 outputs bit-for-bit, then timed (for sweeps)
static int run_quick(const std::string& bin, const std::string& kind, uint32_t M, uint32_t N, uint32_t K, int reps) {
    Problem P = make_problem(bin, kind, M, N, K); const GemmPC g = pc_of(P); const uint32_t gx = N / P.BN, gy = M / P.BM; std::vector<Fill> poison = { { &P.O, NAN_WORD } };
    fill_problem(P, true, 1); launch(P.p, P.s, g, gx, gy, poison); Sample s = sample_check(P, 65536, 5);
    for (int w = 0; w < 5; w++) launch(P.p, P.s, g, gx, gy, {});
    std::vector<double> t; for (int i = 0; i < reps; i++) t.push_back(launch(P.p, P.s, g, gx, gy, {}).gpu_ms);
    const double med = median(t), best = *std::min_element(t.begin(), t.end());
    printf("[quick] %-26s M=%u N=%u K=%u  check %s (%zu of 65536 differ)  GPU median %.3f ms = %.1f TFLOP/s, best %.1f\n", kind.c_str(), M, N, K, s.ok ? "PASS" : "FAIL", s.differ, med, tflops(P, med), tflops(P, best));
    return s.ok ? 0 : 1;
}

// ---------------------------------------------------------------- scale: the time must grow with the work (K doubles -> time doubles), in device-local memory
static int run_scale(const std::string& bin, const std::string& kind) {
    const uint32_t M = 16384, N = 2048; const bool f16 = is_f16(kind); const size_t es = f16 ? 2 : 1; uint32_t BM, BN; tile_of(kind, BM, BN);
    VkPipeline p = make_pipeline(bin + "tc_gemm_" + kind + ".spv");
    printf("\n==================== scaling, %s, M=%u N=%u, device-local VRAM, operands all 1.0 so every output must equal K ====================\n", kind.c_str(), M, N);
    for (uint32_t K = 512; K <= 8192; K *= 2) {
        Buf A = nbuf((VkDeviceSize)M * K * es, memtype_dev), W = nbuf((VkDeviceSize)N * K * es, memtype_dev), B = nbuf((VkDeviceSize)N * 4, memtype_dev), O = nbuf((VkDeviceSize)M * N * 4, memtype_bar), d = nbuf(64, memtype_bar);
        const Buf* s1[6] = { &A, &W, &B, &d, &O, &d }; VkDescriptorSet s = make_set(s1); GemmPC g{ M, N, K, 1, 1.0f, 1.0f, 1, 0 };
        const uint32_t one = f16 ? 0x3C003C00u : 0x38383838u;   // f16 1.0 | e4m3 1.0
        std::vector<Fill> fills = { { &A, one }, { &W, one }, { &B, 0 }, { &O, NAN_WORD } };
        for (int w = 0; w < 3; w++) launch(p, s, g, N / BN, M / BM, fills);
        std::vector<double> t; for (int i = 0; i < 15; i++) t.push_back(launch(p, s, g, N / BN, M / BM, fills).gpu_ms);
        size_t bad = 0; const float* o = (const float*)O.map; std::mt19937 r(K); for (int i = 0; i < 4096; i++) if (o[(size_t)(r() % M) * N + r() % N] != (float)K) bad++;
        const double ms = median(t);
        printf("  K=%5u  %6.1f GFLOP   GPU median %7.3f ms   %6.1f TFLOP/s   sampled outputs == K: %s\n", K, 2.0 * M * N * K / 1e9, ms, 2.0 * M * N * K / ms / 1e9, bad ? "NO" : "yes");
        // (the buffers are left to the process exit; 5 sizes)
        vkDeviceWaitIdle(dev);
        (void)A; (void)W;
        if (bad) return 1;
    }
    return 0;
}

// ---------------------------------------------------------------- sustain: back-to-back launches on random data for N seconds (sample nvidia-smi meanwhile)
static int run_sustain(const std::string& bin, const std::string& kind, double seconds) {
    const uint32_t M = 16384, N = 2048, K = 2048; Problem P = make_problem(bin, kind, M, N, K); fill_problem(P, true, 3); const GemmPC g = pc_of(P);
    printf("\n==================== sustain, %s, %.0f s of back-to-back launches (batches of 50 in one submit, a barrier between launches) ====================\n", kind.c_str(), seconds);
    double gpu = 0; size_t launches = 0; double t0 = now_ms();
    while (now_ms() - t0 < seconds * 1e3) { gpu += launch(P.p, P.s, g, N / P.BN, M / P.BM, {}, 50).gpu_ms; launches += 50; }
    const double wall = now_ms() - t0; Sample s = sample_check(P, 16384, 9);
    printf("[sustain] %zu launches, %.1f TFLOP done; GPU busy %.3f s -> %.1f TFLOP/s; wall %.3f s -> %.1f TFLOP/s (everything included); final output sampled bit-for-bit: %s\n",
           launches, 2.0 * M * N * K * launches / 1e12, gpu / 1e3, 2.0 * M * N * K * launches / gpu / 1e9, wall / 1e3, 2.0 * M * N * K * launches / wall / 1e9, s.ok ? "PASS" : "FAIL");
    return s.ok ? 0 : 1;
}

// ---------------------------------------------------------------- peak: the tensor cores alone (demo\gen_peak.py's modules: nothing but MulAdds in registers)
static int run_peak(const std::string& bin, double seconds) {
    printf("\n==================== the tensor-core ceiling: modules whose only work is OpCooperativeMatrixMulAddKHR (8 independent chains a subgroup) ====================\n");
    Buf A = nbuf(4096, memtype_bar), W = nbuf(4096, memtype_bar), d = nbuf(64, memtype_bar);
    const uint32_t G = 48 * 32; Buf O = nbuf((VkDeviceSize)G * 8 * 64 * 16, memtype_bar);
    const Buf* s1[6] = { &A, &W, &d, &d, &O, &d }; VkDescriptorSet s = make_set(s1);
    for (const char* fmt : { "fp8", "f16" }) for (const char* acc : { "f16", "f32" }) {
        const bool f8 = !strcmp(fmt, "fp8"); const uint32_t pat = f8 ? 0x0A1B0C1Du : 0x1C001E00u;   // small varied operands: the sums stay finite
        for (int i = 0; i < 1024; i++) { ((uint32_t*)A.map)[i] = pat ^ (i * 0x01010101u & 0x03030303u); ((uint32_t*)W.map)[i] = pat; }
        VkPipeline p = make_pipeline(bin + "tc_peak_" + fmt + "_" + acc + ".spv");
        const uint32_t iters = 4096; GemmPC g{ 0, 0, iters, 0, 0, 0, 0, 0 };
        const double flop = (double)G * 8 * iters * 8 * 2 * 16 * 16 * (f8 ? 32 : 16);
        for (int w = 0; w < 5; w++) launch(p, s, g, G, 1, {});
        std::vector<double> t; double t0 = now_ms(); while (now_ms() - t0 < seconds * 1e3) t.push_back(launch(p, s, g, G, 1, {}).gpu_ms);
        const double ms = median(t);
        printf("[peak] %s x %s -> %s accumulate: %7.1f TFLOP/s  (median of %zu dispatches, %.2f ms each)\n", fmt, fmt, acc, flop / ms / 1e9, t.size(), ms);
    }
    return 0;
}

static int run_info() {
    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV };
    VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sm }; vkGetPhysicalDeviceProperties2_(phys, &p2);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    printf("[info] SM count (VK_NV_shader_sm_builtins, from the driver): %u; warps per SM %u; timestamp period %.3f ns\n", sm.shaderSMCount, sm.shaderWarpsPerSM, ts_period_ns);
    auto heap_mib = [&](uint32_t type) { return type == ~0u ? 0.0 : mp.memoryHeaps[mp.memoryTypes[type].heapIndex].size / 1048576.0; };   // a missing memory type is not an index
    printf("[info] BAR heap (device-local + host-visible) %.0f MiB; device-local heap %.0f MiB\n", heap_mib(memtype_bar), heap_mib(memtype_dev));
    {   // VK_NV_cooperative_matrix2: workgroup-scope matrices of flexible size, tensor-addressed loads (the driver builds the staging itself)
        VkPhysicalDeviceCooperativeMatrix2PropertiesNV c2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV };
        VkPhysicalDeviceProperties2 q{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &c2 }; vkGetPhysicalDeviceProperties2_(phys, &q);
        printf("[coopmat2] workgroup-scope max workgroup %u, flexible max dimension %u, reserved shared memory %u B\n", c2.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize, c2.cooperativeMatrixFlexibleDimensionsMaxDimension, c2.cooperativeMatrixWorkgroupScopeReservedSharedMemory);
        auto fn = (PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV)ipa(inst, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV");
        uint32_t n = 0; if (fn && fn(phys, &n, nullptr) == VK_SUCCESS && n) {
            std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> v(n); for (auto& x : v) { x = {}; x.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV; }
            fn(phys, &n, v.data());
            auto ty = [](VkComponentTypeKHR t) -> const char* { switch ((int)t) { case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16"; case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32"; case VK_COMPONENT_TYPE_SINT8_KHR: return "s8"; case VK_COMPONENT_TYPE_UINT8_KHR: return "u8"; case VK_COMPONENT_TYPE_SINT32_KHR: return "s32"; case VK_COMPONENT_TYPE_UINT32_KHR: return "u32"; case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16"; case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "e4m3"; case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "e5m2"; default: return "?"; } };
            for (auto& x : v) printf("[coopmat2]   gran %ux%ux%u  %-5s %-5s %-4s %-4s  scope %s  invocations %u\n", x.MGranularity, x.NGranularity, x.KGranularity, ty(x.AType), ty(x.BType), ty(x.CType), ty(x.ResultType), x.scope == VK_SCOPE_WORKGROUP_KHR ? "workgroup" : "subgroup", x.workgroupInvocations);
        } else printf("[coopmat2] no flexible-dimensions table\n");
    }
    printf("SMCOUNT=%u\n", sm.shaderSMCount);
    return 0;
}

static void proof_usage() {
    printf("usage: proof.exe info                         the card as the driver reports it (SM count, memory heaps, cooperative-matrix2 table)\n"
           "       proof.exe verify  [kind] [reps]        the whole adversarial sequence at 16384 x 2048 x 2048 (default 30 timed launches)\n"
           "       proof.exe quick   [kind [M N K]]       one kernel: 65,536 outputs checked bit for bit, then timed (default 16384 2048 2048)\n"
           "       proof.exe scale   [kind]               K = 512 .. 8192: the time must grow with the work\n"
           "       proof.exe sustain [kind] [seconds]     back-to-back launches for nvidia-smi to watch (default 10 s)\n"
           "       proof.exe peak    [seconds]            the tensor-core ceiling: modules that do nothing but MulAdds (default 3 s each)\n"
           "       proof.exe stats   <kind>...            the driver's compile statistics of the kernels\n"
           "  kind: fp8_w128x64x128e (default) | f16_w128x64x64e | fp8 | f16 | f16_fast | f16_plain | any bin/tc_gemm_<kind>.spv; TC_DEVICE=<index> picks the GPU\n");
}
static bool num(const char* s, double& v) { char* end = nullptr; v = strtod(s, &end); return end != s && !*end && v > 0; }

int main(int argc, char** argv) {
    if (argc < 2) { proof_usage(); return 2; }
    const std::string mode = argv[1], bin = exe_dir() + "..\\bin\\";
    // the arguments per mode: info -, verify [kind] [reps], quick [kind [M N K]], scale [kind], sustain [kind] [seconds], peak [seconds], stats <kind>...
    std::string kind = "fp8_w128x64x128e"; double x[3] = { 0, 0, 0 }; double reps = 30, seconds = mode == "peak" ? 3 : 10; uint32_t M = 16384, N = 2048, K = 2048; bool bad = false;
    const int n = argc - 2; char** v = argv + 2;
    if (mode == "info") bad = n != 0;
    else if (mode == "peak") { bad = n > 1 || (n == 1 && !num(v[0], seconds)); }
    else if (mode == "stats") bad = n < 1;
    else if (mode == "verify" || mode == "sustain") {
        double* dst = mode == "verify" ? &reps : &seconds; bad = n > 2;
        if (!bad && n == 2) { kind = v[0]; bad = !num(v[1], *dst); }
        else if (!bad && n == 1) { if (isdigit((unsigned char)v[0][0])) bad = !num(v[0], *dst); else kind = v[0]; }
    }
    else if (mode == "scale") { bad = n > 1; if (n == 1) kind = v[0]; }
    else if (mode == "quick") {
        bad = !(n == 0 || n == 1 || n == 4); if (n >= 1) kind = v[0];
        if (n == 4) { bad = !(num(v[1], x[0]) && num(v[2], x[1]) && num(v[3], x[2])); M = (uint32_t)x[0]; N = (uint32_t)x[1]; K = (uint32_t)x[2]; }
    }
    else { printf("unknown mode %s\n", mode.c_str()); proof_usage(); return 2; }
    if (bad) { printf("proof: bad arguments for %s\n", mode.c_str()); proof_usage(); return 2; }
    want_stats = mode == "stats";
    init_device(); init_layouts(); init_proof();
    if (mode == "stats") { for (int i = 2; i < argc; i++) print_stats(make_pipeline(bin + "tc_gemm_" + argv[i] + ".spv"), argv[i]); return 0; }
    if (mode == "info") return run_info();
    if (mode == "verify") return run_verify(bin, kind, 16384, 2048, 2048, (int)reps);
    if (mode == "scale") return run_scale(bin, kind);
    if (mode == "quick") return run_quick(bin, kind, M, N, K, 30);
    if (mode == "peak") return run_peak(bin, seconds);
    return run_sustain(bin, kind, seconds);
}
