// physics.cpp -- THE PHYSICS EXERCISE: one simulation, run twice on the same card, side by side.
//
//   left  = STOCK:    the card as it is without the tensor-core path: FP32 arithmetic on the ordinary shader cores (modules that declare
//                     the capabilities Shader + VulkanMemoryModel and nothing else).
//   right = UNLOCKED: the same time step on the tensor cores, through tc_gemm.cpp's device (VK_KHR_cooperative_matrix switched on) and the
//                     folder's fastest fp16 kernel (16 x 16 x 16 OpCooperativeMatrixMulAddKHR).
//
// THE SIMULATION: a wave tank, N x N cells (default 2048).  A paddle on the left sends plane waves at a wall with two slits; rain falls on the
// far side; a rock scatters; the rim absorbs.  The solver is spectral: the wave equation u_tt = c^2 laplacian(u) is diagonal in the cosine basis
// (the tank's own modes), so each mode is advanced EXACTLY over the time step by a 2 x 2 rotation, and everything that is local (paddle, rain,
// rock, wall, rim) is applied in physical space.  One step:
//
//     U^ = D U D^T,  V^ = D V D^T            4 matrix products   (D = the N x N cosine-transform matrix)
//     (U^, V^) <- rotate every mode          element-wise
//     U  = D^T U^ D, V  = D^T V^ D           4 matrix products
//     (U, V)  <- paddle, rain, mask          element-wise
//
// Eight dense N x N x N products a step = 16 N^3 FLOP (137 GFLOP at N = 2048) against 4 N^2 of everything else: the step IS matrix multiplication,
// the one thing a tensor core does.  Both sides run this same arithmetic; only the instruction that multiplies differs.
//
//   physics.exe [N]                    the window: both sides are kept at the SAME GPU time (a running account), so how far each tank gets is the speed-up
//   physics.exe bench [N] [steps]      no window: GPU-timestamped rates of both sides, the GEMM kernels alone, and how closely the two tanks agree
//   physics.exe shot <file.bmp> [N] [frames]   run the window's loop without a window and save the last frame
//
// keys: Space pause, R restart, Esc quit.       build: ..\..\run.cmd build       N: a multiple of 128 (512 .. 4096)
// The GPU is the first device with the cooperative-matrix shapes the kernels need (see tc_gemm.cpp); TC_DEVICE=<index> picks another.
#define NOMINMAX
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#define VK_NO_PROTOTYPES
#include "vulkan_core.h"
#define main tc_gemm_main
#include "tc_gemm.cpp"          // the device: the extensions and features that switch the tensor-core path on, verbatim
#undef main
#include <cctype>
#ifdef TC_HAVE_SDL2
#include <SDL.h>
#endif

static PFN_vkCreateQueryPool vkCreateQueryPool_; static PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp_; static PFN_vkGetQueryPoolResults vkGetQueryPoolResults_;
static PFN_vkCmdResetQueryPool vkCmdResetQueryPool_; static PFN_vkResetCommandBuffer vkResetCommandBuffer_; static PFN_vkResetFences vkResetFences_;
static VkQueryPool qp; static double ts_period_ns = 1; static uint64_t ts_mask = ~0ull; static VkCommandBuffer cb; static VkFence fence;
static const double PI = 3.14159265358979323846;
static const uint32_t SG_BM = 64, SG_BN = 128;   // the stock SGEMM's output tile (gen_physics.py, build_sgemm)

static void init_physics() {
    vkCreateQueryPool_ = (PFN_vkCreateQueryPool)dpa(dev, "vkCreateQueryPool"); vkCmdWriteTimestamp_ = (PFN_vkCmdWriteTimestamp)dpa(dev, "vkCmdWriteTimestamp");
    vkGetQueryPoolResults_ = (PFN_vkGetQueryPoolResults)dpa(dev, "vkGetQueryPoolResults"); vkCmdResetQueryPool_ = (PFN_vkCmdResetQueryPool)dpa(dev, "vkCmdResetQueryPool");
    vkResetCommandBuffer_ = (PFN_vkResetCommandBuffer)dpa(dev, "vkResetCommandBuffer"); vkResetFences_ = (PFN_vkResetFences)dpa(dev, "vkResetFences");
    VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(phys, &pp); ts_period_ns = pp.limits.timestampPeriod;
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr); std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    const uint32_t bits = qf[fam_gfx].timestampValidBits; if (!bits) { printf("[physics] the queue family has no timestamps\n"); exit(2); } ts_mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
    VkQueryPoolCreateInfo qi{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO }; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2; CHK(vkCreateQueryPool_(dev, &qi, nullptr, &qp), "query pool");
    // tc_gemm's pool holds 16 sets and its command pool cannot reset a buffer: this program needs 20 sets and records a command buffer every frame
    VkDescriptorPoolSize ps{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * 64 }; VkDescriptorPoolCreateInfo pci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO }; pci.maxSets = 64; pci.poolSizeCount = 1; pci.pPoolSizes = &ps; CHK(vkCreateDescriptorPool(dev, &pci, nullptr, &pool), "descriptor pool");
    VkCommandPoolCreateInfo ci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO }; ci.queueFamilyIndex = fam_gfx; ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; CHK(vkCreateCommandPool(dev, &ci, nullptr, &cpool), "command pool");
    VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO }; ai.commandPool = cpool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1; CHK(vkAllocateCommandBuffers(dev, &ai, &cb), "command buffer");
    VkFenceCreateInfo fi{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; CHK(vkCreateFence(dev, &fi, nullptr, &fence), "fence");
}

// ---------------------------------------------------------------- the tank
struct PhysPC { uint32_t N, flags; float src, drop_x, drop_y, drop_amp, drop_inv_r2; uint32_t src_quad; };
static const double DT_SECONDS = 0.02;   // the tank is 20.48 m across and the waves run at 1 m/s: N / 1024 cells a step = 0.02 s a step at every N
static const uint64_t LAP_STEPS = 2048;  // the window restarts both tanks when the stock one has done this many steps (two crossings)
static uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }

// what happens at a step: the same for both sides, a function of the step number alone
static PhysPC scene(uint32_t N, uint64_t step, bool want_picture) {
    PhysPC p{}; p.N = N; p.flags = want_picture ? 1 : 0; p.src_quad = (uint32_t)(N * 0.085) / 4;
    const double ramp = step < 32 ? step / 32.0 : 1.0;
    p.src = (float)(0.0785 * ramp * sin(2 * PI * (double)step / 16.0));          // the paddle: 16 steps a period = a wavelength of N / 64 cells
    if (step >= 120 && step % 240 == 120) {                                        // rain: a drop every 240 steps on the far side of the wall
        const uint32_t k = (uint32_t)(step / 240), h1 = hash32(2 * k + 1), h2 = hash32(2 * k + 2); const double sigma = N / 128.0;
        p.drop_x = (float)(N * (0.42 + 0.48 * (h1 & 0xFFFF) / 65535.0)); p.drop_y = (float)(N * (0.10 + 0.80 * (h2 & 0xFFFF) / 65535.0));
        p.drop_amp = 0.9f; p.drop_inv_r2 = (float)(1.0 / (sigma * sigma));
    }
    return p;
}
static double smooth(double d) { const double t = std::min(1.0, std::max(0.0, d * 0.5 + 0.5)); return t * t * (3 - 2 * t); }   // 0 inside (d < -1 cell), 1 outside (d > 1 cell)
// the mask a cell's u and v are multiplied by every step: 0 in rock and wall, a little under 1 in the absorbing rim, 1 in open water
static float mask_at(uint32_t N, double x, double y) {
    const double n = N, edge = std::min(std::min(x, y), std::min(n - 1 - x, n - 1 - y)), w = n / 32;
    double m = edge < w ? 1.0 - 0.12 * (1 - edge / w) * (1 - edge / w) : 1.0;
    const double wx0 = 0.30 * n, wx1 = wx0 + n / 128, slit_half = n / 102.4, s1 = 0.5 * n - n / 16, s2 = 0.5 * n + n / 16;   // the wall: N / 128 thick, two slits 1.25 wavelengths wide, 8 wavelengths apart
    const double d_wall_x = std::max(wx0 - x, x - wx1);                                    // < 0 inside the wall's slab
    const double d_slit = std::min(fabs(y - s1), fabs(y - s2)) - slit_half;                // < 0 inside a slit
    m *= smooth(std::max(d_wall_x, -d_slit));
    const double rx = x - 0.68 * n, ry = y - 0.72 * n; m *= smooth(sqrt(rx * rx + ry * ry) - n / 22);                        // the rock
    return (float)m;
}

struct Side {
    const char* name; bool tc; uint32_t N, gx, gy; float os;
    Buf D, E, U, V, T, Uh, Vh, Uq, Vq, U32, V32, Disp;
    VkPipeline g1, g2, modal, physp; VkDescriptorSet sF1u, sF2u, sF1v, sF2v, sMod, sI1u, sI2u, sI1v, sI2v, sPhys;
    uint64_t step = 0; double ms_step = 0, gpu_ms = 0, credit = 0;   // gpu_ms: the GPU time this side has used since it was last reset; credit: the GPU time it is still owed (the window)
};
static Buf Coef, Mask, Bias, dummy;
static std::vector<uint8_t> rock_px;   // the display's rock / wall pixels

static void upload(Buf& b, const void* src, size_t n) { memcpy(b.map, src, n); }
static void build_shared(uint32_t N, uint32_t mem) {
    const size_t NN = (size_t)N * N; Coef = make_buf(NN * 12, mem); Mask = make_buf(NN * 4, mem); Bias = make_buf((VkDeviceSize)N * 4, mem); dummy = make_buf(64);
    // every mode's exact propagator over one step, with a short-wave filter (the tank's viscosity; it also keeps fp16 rounding from piling up where no wave lives)
    std::vector<float> co(NN * 3), mk(NN); const double dt = N / 1024.0, kc = N / 4.0;
    for (uint32_t p = 0; p < N; p++) for (uint32_t q = 0; q < N; q++) {
        const double w = PI / N * sqrt((double)p * p + (double)q * q), th = w * dt, f = exp(-pow(sqrt((double)p * p + (double)q * q) / kc, 8.0));
        const size_t i = (size_t)p * N + q, quad = i >> 2, j = i & 3;
        co[(quad * 3 + 0) * 4 + j] = (float)(f * cos(th)); co[(quad * 3 + 1) * 4 + j] = (float)(f * (w > 0 ? sin(th) / w : dt)); co[(quad * 3 + 2) * 4 + j] = (float)(-f * w * sin(th));
    }
    for (uint32_t y = 0; y < N; y++) for (uint32_t x = 0; x < N; x++) mk[(size_t)y * N + x] = mask_at(N, x, y);
    upload(Coef, co.data(), NN * 12); upload(Mask, mk.data(), NN * 4);
    const uint32_t P = N / 4; rock_px.assign((size_t)P * P, 0); for (uint32_t y = 0; y < P; y++) for (uint32_t x = 0; x < P; x++) rock_px[(size_t)y * P + x] = mk[(size_t)(4 * y) * N + 4 * x] < 0.5f;
}
static void build_side(Side& s, bool tc, uint32_t N, uint32_t mem, const std::string& bin, const std::string& root_bin) {
    s.tc = tc; s.N = N; s.name = tc ? "UNLOCKED" : "STOCK"; s.os = (float)sqrt(2.0 / N); const size_t NN = (size_t)N * N, es = tc ? 2 : 4;
    // D = the cosine transform scaled to entries of order 1 (the products carry os = sqrt(2 / N)); E = its transpose.  out = A W^T, so
    // T = D U^T then D T^T = D U D^T: the first operand is D (or E) both times and no transpose is ever stored.
    std::vector<float> d(NN), e(NN);
    for (uint32_t p = 0; p < N; p++) for (uint32_t j = 0; j < N; j++) { const float v = (float)((p ? 1.0 : sqrt(0.5)) * cos(PI * p * (j + 0.5) / N)); d[(size_t)p * N + j] = v; e[(size_t)j * N + p] = v; }
    s.D = make_buf(NN * es, mem); s.E = make_buf(NN * es, mem);
    if (tc) { std::vector<uint16_t> h(NN); for (size_t i = 0; i < NN; i++) h[i] = f32_to_f16(d[i]); upload(s.D, h.data(), NN * 2); for (size_t i = 0; i < NN; i++) h[i] = f32_to_f16(e[i]); upload(s.E, h.data(), NN * 2); }
    else { upload(s.D, d.data(), NN * 4); upload(s.E, e.data(), NN * 4); }
    for (Buf* b : { &s.U, &s.V, &s.T, &s.Uq, &s.Vq }) *b = make_buf(NN * es, mem);
    for (Buf* b : { &s.Uh, &s.Vh, &s.U32, &s.V32 }) *b = make_buf(NN * 4, mem);
    s.Disp = make_buf(NN / 16 * 4);   // host memory: the picture, N / 4 x N / 4
    if (tc) { s.g1 = make_pipeline(bin + "ph_gemm_f16_h.spv"); s.g2 = make_pipeline(root_bin + "tc_gemm_f16_w128x64x64e.spv"); s.modal = make_pipeline(bin + "ph_modal_f16.spv"); s.physp = make_pipeline(bin + "ph_phys_f16.spv"); s.gx = N / 64; s.gy = N / 128; }
    else { s.g1 = s.g2 = make_pipeline(bin + "ph_sgemm_f32.spv"); s.modal = make_pipeline(bin + "ph_modal_f32.spv"); s.physp = make_pipeline(bin + "ph_phys_f32.spv"); s.gx = N / SG_BN; s.gy = N / SG_BM; }
    auto gemm_set = [&](Buf& A, Buf& W, Buf& O) { const Buf* b[6] = { &A, &W, &Bias, &dummy, &O, &dummy }; return make_set(b); };
    s.sF1u = gemm_set(s.D, s.U, s.T); s.sF2u = gemm_set(s.D, s.T, s.Uh); s.sF1v = gemm_set(s.D, s.V, s.T); s.sF2v = gemm_set(s.D, s.T, s.Vh);
    s.sI1u = gemm_set(s.E, s.Uq, s.T); s.sI2u = gemm_set(s.E, s.T, s.U32); s.sI1v = gemm_set(s.E, s.Vq, s.T); s.sI2v = gemm_set(s.E, s.T, s.V32);
    { const Buf* b[6] = { &s.Uh, &s.Vh, &Coef, &s.Uq, &s.Vq, &dummy }; s.sMod = make_set(b); }
    { const Buf* b[6] = { &s.U32, &s.V32, &Mask, &s.U, &s.V, &s.Disp }; s.sPhys = make_set(b); }
}
static void reset_side(Side& s) { const size_t n = (size_t)s.N * s.N * (s.tc ? 2 : 4); memset(s.U.map, 0, n); memset(s.V.map, 0, n); s.step = 0; s.gpu_ms = 0; s.credit = 0; }

// ---------------------------------------------------------------- one submit: T0, n steps (a barrier before every dispatch), T1.  Returns the GPU's own time for the steps.
static void dispatch(VkPipeline p, VkDescriptorSet d, const void* pc, uint32_t gx, uint32_t gy) {
    VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER }; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &d, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc); vkCmdDispatch(cb, gx, gy, 1);
}
static void begin_cb() {
    CHK(vkResetCommandBuffer_(cb, 0), "reset"); VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT; CHK(vkBeginCommandBuffer(cb, &bi), "begin");
    vkCmdResetQueryPool_(cb, qp, 0, 2); vkCmdWriteTimestamp_(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 0);
}
static double end_cb() {
    vkCmdWriteTimestamp_(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1); CHK(vkEndCommandBuffer(cb), "end");
    VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb; CHK(vkQueueSubmit(queue, 1, &si, fence), "submit");
    CHK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 120ull * 1000000000ull), "fence wait"); CHK(vkResetFences_(dev, 1, &fence), "fence reset");
    uint64_t ts[2]; CHK(vkGetQueryPoolResults_(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "timestamps");
    return (double)((ts[1] - ts[0]) & ts_mask) * ts_period_ns * 1e-6;
}
static double run_steps(Side& s, uint32_t n, bool picture) {
    const uint32_t N = s.N; GemmPC g{ N, N, N, 1, s.os, 1.0f, 1, 0 }; uint32_t mpc[8] = { N }; const uint32_t eg = (N * (N / 4) + 255) / 256;
    std::vector<PhysPC> pcs(n);
    begin_cb();
    for (uint32_t i = 0; i < n; i++) {
        pcs[i] = scene(N, s.step + i, picture && i + 1 == n);
        dispatch(s.g1, s.sF1u, &g, s.gx, s.gy); dispatch(s.g2, s.sF2u, &g, s.gx, s.gy);        // U^ = D U D^T
        dispatch(s.g1, s.sF1v, &g, s.gx, s.gy); dispatch(s.g2, s.sF2v, &g, s.gx, s.gy);        // V^ = D V D^T
        dispatch(s.modal, s.sMod, mpc, eg, 1);                                                  // every mode, exactly
        dispatch(s.g1, s.sI1u, &g, s.gx, s.gy); dispatch(s.g2, s.sI2u, &g, s.gx, s.gy);        // U = D^T U^ D
        dispatch(s.g1, s.sI1v, &g, s.gx, s.gy); dispatch(s.g2, s.sI2v, &g, s.gx, s.gy);        // V = D^T V^ D
        dispatch(s.physp, s.sPhys, &pcs[i], eg, 1);                                             // paddle, rain, rock, wall, rim
    }
    const double ms = end_cb(); s.step += n; s.gpu_ms += ms; return ms;
}
static double step_flop(uint32_t N) { return 16.0 * N * N * N; }

// ---------------------------------------------------------------- bench: the numbers, no window
static int run_bench(uint32_t N, uint32_t steps, Side S[2]) {
    printf("\n==================== the physics exercise, N = %u: one step = 8 products of %u x %u x %u = %.1f GFLOP ====================\n", N, N, N, N, step_flop(N) / 1e9);
    double rate[2], kern[2];
    for (int i = 0; i < 2; i++) {   // the product kernel alone, on this side's own operands
        Side& s = S[i]; GemmPC g{ N, N, N, 1, s.os, 1.0f, 1, 0 }; std::vector<double> ts;
        for (int rep = 0; rep < 12; rep++) { begin_cb(); for (int k = 0; k < 8; k++) dispatch(s.g2, s.sF2u, &g, s.gx, s.gy); const double ms = end_cb() / 8; if (rep >= 4) ts.push_back(ms); }
        std::sort(ts.begin(), ts.end()); kern[i] = 2.0 * N * N * N / ts[ts.size() / 2] / 1e9;
        printf("[bench] %-8s product kernel alone (%s): median %.3f ms = %.1f TFLOP/s\n", s.name, s.tc ? "fp16 on the tensor cores, OpCooperativeMatrixMulAddKHR 16x16x16" : "FP32 FMA on the shader cores, tiled SGEMM", ts[ts.size() / 2], kern[i]);
    }
    for (int i = 0; i < 2; i++) {
        Side& s = S[i]; reset_side(s); run_steps(s, 4, false); reset_side(s); s.gpu_ms = 0;   // warm-up, then from rest
        while (s.step < steps) run_steps(s, (uint32_t)std::min<uint64_t>(16, steps - s.step), s.step + 16 >= steps);
        rate[i] = s.step / (s.gpu_ms / 1e3);
        printf("[bench] %-8s %u steps in %.1f ms of GPU time: %.3f ms a step = %.1f steps/s = %.1f TFLOP/s through the whole step = %.2fx real time\n", s.name, steps, s.gpu_ms, s.gpu_ms / steps, rate[i], rate[i] * step_flop(N) / 1e12, rate[i] * DT_SECONDS);
    }
    // the two tanks after the same number of steps: two independent implementations (FP32 FMA / fp16 tensor cores) of the same physics
    const size_t P2 = (size_t)(N / 4) * (N / 4); const float* a = (const float*)S[0].Disp.map; const float* b = (const float*)S[1].Disp.map;
    double sa = 0, sd = 0, ma = 0, mb = 0; bool finite = true;
    for (size_t i = 0; i < P2; i++) { if (!std::isfinite(a[i]) || !std::isfinite(b[i])) finite = false; sa += (double)a[i] * a[i]; sd += (double)(a[i] - b[i]) * (a[i] - b[i]); ma = std::max(ma, (double)fabs(a[i])); mb = std::max(mb, (double)fabs(b[i])); }
    const double dev_pct = 100 * sqrt(sd / std::max(sa, 1e-30)); const bool alive = ma > 0.05 && mb > 0.05, ok = finite && alive && dev_pct < 10;
    printf("[bench] after %u steps: max |u| stock %.3f, unlocked %.3f; the unlocked tank differs from the stock one by %.2f%% RMS (fp16 operands against FP32, %u products deep): %s\n",
           steps, ma, mb, dev_pct, 8 * steps, !finite ? "NOT FINITE" : !alive ? "NO WAVES: the simulation did not run" : ok ? "the same physics" : "TOO FAR APART");
    printf("[bench] SPEED-UP of the simulation: %.1fx (%.1f -> %.1f steps/s); of the product kernel alone: %.1fx (%.1f -> %.1f TFLOP/s)\n", rate[1] / rate[0], rate[0], rate[1], kern[1] / kern[0], kern[0], kern[1]);
    printf("RESULT speedup=%.2f stock_steps_s=%.1f unlocked_steps_s=%.1f stock_tflops=%.1f unlocked_tflops=%.1f deviation_pct=%.2f %s\n", rate[1] / rate[0], rate[0], rate[1], kern[0], kern[1], dev_pct, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------- the picture
#if defined(_WIN32) || defined(TC_HAVE_SDL2)
static const int PANEL = 512, GAP = 16, WIN_W = 2 * PANEL + 3 * GAP;
static uint32_t* px;
#ifdef _WIN32
static const int HEAD = 104, FOOT = 64, WIN_H = HEAD + PANEL + FOOT;
static HDC mem_dc; static HBITMAP dib; static HFONT f_big, f_mid, f_small;
static void init_canvas() {
    BITMAPINFO bi{}; bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER); bi.bmiHeader.biWidth = WIN_W; bi.bmiHeader.biHeight = -WIN_H; bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32; bi.bmiHeader.biCompression = BI_RGB;
    mem_dc = CreateCompatibleDC(nullptr); dib = CreateDIBSection(mem_dc, &bi, DIB_RGB_COLORS, (void**)&px, nullptr, 0); SelectObject(mem_dc, dib); SetBkMode(mem_dc, TRANSPARENT);
    auto font = [](int h, int w) { return CreateFontA(h, 0, 0, 0, w, 0, 0, 0, ANSI_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI"); };
    f_big = font(30, FW_BOLD); f_mid = font(21, FW_SEMIBOLD); f_small = font(17, FW_NORMAL);
}
static void text(int x, int y, HFONT f, COLORREF c, const char* fmt, ...) {
    char b[512]; va_list ap; va_start(ap, fmt); const int n = vsnprintf(b, sizeof b, fmt, ap); va_end(ap); SelectObject(mem_dc, f); SetTextColor(mem_dc, c); TextOutA(mem_dc, x, y, b, n);
}
#else
static const int HEAD = GAP, WIN_H = HEAD + PANEL + 2 * GAP + 12;
static std::vector<uint32_t> canvas;
static void init_canvas() { canvas.resize(WIN_W * WIN_H); px = canvas.data(); }
#endif
static void rect(int x0, int y0, int x1, int y1, uint32_t c) { for (int y = std::max(0, y0); y < std::min(WIN_H, y1); y++) for (int x = std::max(0, x0); x < std::min(WIN_W, x1); x++) px[y * WIN_W + x] = c; }
static void draw_panel(const Side& s, int x0, int y0) {
    const int P = s.N / 4; const float* h = (const float*)s.Disp.map;
    for (int y = 0; y < PANEL; y++) { const int sy = y * P / PANEL; uint32_t* row = px + (size_t)(y0 + y) * WIN_W + x0;
        for (int x = 0; x < PANEL; x++) { const int sx = x * P / PANEL; const size_t i = (size_t)sy * P + sx;
            if (rock_px[i]) { row[x] = 0x4A4640; continue; }
            const float v = h[i], vl = h[sx ? i - 1 : i], vu = h[sy ? i - P : i];
            float t = 0.5f + 0.75f * v + 1.6f * ((v - vl) + (v - vu)); t = t < 0 ? 0 : t > 1 ? 1 : t;   // height + a light from the upper left
            int r, g, b; if (t < 0.5f) { const float k = t * 2; r = (int)(6 + 18 * k); g = (int)(18 + 86 * k); b = (int)(52 + 126 * k); } else { const float k = t * 2 - 1; r = (int)(24 + 206 * k); g = (int)(104 + 142 * k); b = (int)(178 + 77 * k); }
            row[x] = (uint32_t)(r << 16 | g << 8 | b);
        } }
}
static double lap_speedup(const Side S[2]) {
    if (S[0].step && S[1].step && S[0].gpu_ms > 0 && S[1].gpu_ms > 0)
        return (S[1].step / S[1].gpu_ms) / (S[0].step / S[0].gpu_ms);
    return S[1].ms_step > 0 ? S[0].ms_step / S[1].ms_step : 0;
}
static void compose(const Side S[2], [[maybe_unused]] bool paused) {
    rect(0, 0, WIN_W, WIN_H, 0x101418);
    const int by = HEAD + PANEL + 10;
    const uint32_t bar[2] = { 0xFFAA5A, 0x6EE696 };
    for (int i = 0; i < 2; i++) {
        const int x0 = GAP + i * (PANEL + GAP);
        draw_panel(S[i], x0, HEAD);
        rect(x0, by, x0 + PANEL, by + 12, 0x242A30);
        rect(x0, by, x0 + (int)(PANEL * std::min(1.0, (double)S[i].step / LAP_STEPS)), by + 12, bar[i]);
    }
#ifdef _WIN32
    const uint32_t N = S[0].N;
    const double sp = lap_speedup(S);
    text(GAP, 8, f_big, RGB(240, 244, 248), "Wave tank, %u x %u cells: every step is 8 matrix products of %u^3 (%.0f GFLOP)", N, N, N, step_flop(N) / 1e9);
    const COLORREF col[2] = { RGB(255, 170, 90), RGB(110, 230, 150) };
    const char* cap[2] = { "STOCK: FP32 on the shader cores", "UNLOCKED: fp16 on the tensor cores" };
    for (int i = 0; i < 2; i++) {
        const Side& s = S[i]; const int x0 = GAP + i * (PANEL + GAP);
        const double sps = s.ms_step > 0 ? 1e3 / s.ms_step : 0;
        text(x0, 46, f_mid, col[i], "%s", cap[i]);
        text(x0, 74, f_small, RGB(200, 206, 212), "%.0f steps/s    %.1f TFLOP/s    %.1fx real time", sps, sps * step_flop(N) / 1e12, sps * DT_SECONDS);
        text(x0, by + 18, f_small, RGB(200, 206, 212), "step %llu  =  %.1f s simulated,  in %.2f s of GPU time", (unsigned long long)s.step, s.step * DT_SECONDS, s.gpu_ms / 1e3);
    }
    if (sp > 0) text(GAP + PANEL + GAP + 350, 38, f_big, RGB(110, 230, 150), "%.1fx faster", sp);
    text(GAP + 330, 49, f_small, RGB(140, 146, 152), paused ? "PAUSED" : "equal GPU time for both");
#endif
}
#ifdef _WIN32
static int save_bmp(const char* path) {
    BITMAPFILEHEADER fh{}; BITMAPINFOHEADER ih{}; ih.biSize = sizeof ih; ih.biWidth = WIN_W; ih.biHeight = -WIN_H; ih.biPlanes = 1; ih.biBitCount = 32; ih.biCompression = BI_RGB;
    fh.bfType = 0x4D42; fh.bfOffBits = sizeof fh + sizeof ih; fh.bfSize = fh.bfOffBits + WIN_W * WIN_H * 4;
    FILE* f = fopen(path, "wb"); if (!f) { printf("[shot] cannot write %s\n", path); return 2; } fwrite(&fh, sizeof fh, 1, f); fwrite(&ih, sizeof ih, 1, f); fwrite(px, 4, (size_t)WIN_W * WIN_H, f); fclose(f); return 0;
}
#else
static int save_bmp(const char* path) {
    SDL_Surface* surface = SDL_CreateRGBSurfaceWithFormatFrom(px, WIN_W, WIN_H, 32, WIN_W * 4, SDL_PIXELFORMAT_RGB888);
    const bool ok = surface && SDL_SaveBMP(surface, path) == 0;
    if (!ok) fprintf(stderr, "[shot] %s\n", SDL_GetError());
    SDL_FreeSurface(surface);
    return ok ? 0 : 2;
}
#endif

// one frame: each side is CREDITED the same GPU time (budget_ms) and CHARGED what the GPU's own timestamps say its steps took.  Steps come whole,
// so a frame's charge is never exactly the budget: the difference stays on the account and is settled in the next frames (a side whose step is
// longer than what it is owed sits a frame out).  Without the account the stock side ran one 13 ms step a frame against 9 unlocked steps in
// 16.6 ms: the tanks drifted apart 9 : 1 under a caption that said 7x.  With it the GPU time of the two sides stays within one step of equal,
// so the step counters themselves show the speed-up.
static void frame(Side S[2], double budget_ms) {
    for (int i = 0; i < 2; i++) { Side& s = S[i]; s.credit += budget_ms;
        const uint32_t n = (uint32_t)std::min(256.0, std::max(0.0, floor(s.credit / s.ms_step + 0.5)));
        if (!n) continue;
        const double ms = run_steps(s, n, true); s.credit -= ms; s.ms_step = 0.8 * s.ms_step + 0.2 * ms / n; }
    if (S[0].step >= LAP_STEPS) { reset_side(S[0]); reset_side(S[1]); }
}
static void warm_up(Side S[2]) { for (int i = 0; i < 2; i++) { run_steps(S[i], 2, true); S[i].ms_step = run_steps(S[i], 2, true) / 2; reset_side(S[i]); } }

#ifdef _WIN32
static bool g_quit = false, g_paused = false, g_reset = false;
static LRESULT CALLBACK wnd_proc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_DESTROY) { g_quit = true; PostQuitMessage(0); return 0; }
    if (m == WM_KEYDOWN) { if (w == VK_ESCAPE) DestroyWindow(h); if (w == VK_SPACE) g_paused = !g_paused; if (w == 'R') g_reset = true; return 0; }
    if (m == WM_PAINT) { PAINTSTRUCT ps; HDC dc = BeginPaint(h, &ps); BitBlt(dc, 0, 0, WIN_W, WIN_H, mem_dc, 0, 0, SRCCOPY); EndPaint(h, &ps); return 0; }
    if (m == WM_ERASEBKGND) return 1;
    return DefWindowProcA(h, m, w, l);
}
static int run_window(Side S[2], double budget_ms) {
    WNDCLASSA wc{}; wc.lpfnWndProc = wnd_proc; wc.hInstance = GetModuleHandleA(nullptr); wc.lpszClassName = "physics_exercise"; wc.hCursor = LoadCursor(nullptr, IDC_ARROW); RegisterClassA(&wc);
    RECT r{ 0, 0, WIN_W, WIN_H }; const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX; AdjustWindowRect(&r, style, FALSE);
    HWND h = CreateWindowA(wc.lpszClassName, "Physics exercise: the same wave tank, stock vs tensor cores   [Space pause, R restart, Esc quit]", style | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, nullptr, nullptr, wc.hInstance, nullptr);
    if (!h) { printf("[physics] no window\n"); return 2; }
    while (!g_quit) {
        MSG msg; while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageA(&msg); }
        if (g_quit) break;
        if (g_reset) { reset_side(S[0]); reset_side(S[1]); g_reset = false; if (g_paused) { run_steps(S[0], 1, true); run_steps(S[1], 1, true); } }
        if (g_paused) Sleep(15); else frame(S, budget_ms);
        compose(S, g_paused); HDC dc = GetDC(h); BitBlt(dc, 0, 0, WIN_W, WIN_H, mem_dc, 0, 0, SRCCOPY); ReleaseDC(h, dc);
    }
    return 0;
}
#else
static int run_window(Side S[2], double budget_ms) {
    if (SDL_Init(SDL_INIT_VIDEO) < 0) {
        fprintf(stderr, "[physics] %s. Use 'physics bench' without a display.\n", SDL_GetError());
        return 2;
    }
    SDL_Window* window = SDL_CreateWindow("Wave tank", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, WIN_W, WIN_H, 0);
    SDL_Renderer* renderer = window ? SDL_CreateRenderer(window, -1, 0) : nullptr;
    SDL_Texture* texture = renderer ? SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB888, SDL_TEXTUREACCESS_STREAMING, WIN_W, WIN_H) : nullptr;
    bool quit = false, paused = false, ok = texture != nullptr;
    while (!quit && ok) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT) quit = true;
            if (event.type != SDL_KEYDOWN || event.key.repeat) continue;
            switch (event.key.keysym.sym) {
                case SDLK_ESCAPE: quit = true; break;
                case SDLK_SPACE: paused = !paused; break;
                case SDLK_r:
                    for (int i = 0; i < 2; ++i) { reset_side(S[i]); if (paused) run_steps(S[i], 1, true); }
                    break;
            }
        }
        if (quit) break;
        if (paused) SDL_Delay(15); else frame(S, budget_ms);
        compose(S, paused);
        char title[256];
        snprintf(title, sizeof title, "Wave tank %s | Left FP32: %llu steps | Right FP16 tensor cores: %llu steps (%.1fx) | Space pause, R restart, Esc quit",
                 paused ? "(paused)" : "", (unsigned long long)S[0].step, (unsigned long long)S[1].step, lap_speedup(S));
        SDL_SetWindowTitle(window, title);
        ok = SDL_UpdateTexture(texture, nullptr, px, WIN_W * 4) == 0 && SDL_RenderCopy(renderer, texture, nullptr, nullptr) == 0;
        if (ok) SDL_RenderPresent(renderer);
    }
    if (!ok) fprintf(stderr, "[physics] SDL: %s\n", SDL_GetError());
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return ok ? 0 : 2;
}
#endif
#endif  // window or snapshot support

int main(int argc, char** argv) {
    const char* usage_text = "usage: physics [N] | bench [N] [steps] | shot <file.bmp> [N] [frames]   (N: a multiple of 128, 512 .. 4096, default 2048; TC_DEVICE=<index> picks the GPU)\n";
    const std::string mode = argc > 1 && !isdigit((unsigned char)argv[1][0]) ? argv[1] : "window"; int a = mode == "window" ? 1 : 2;
    if (mode != "window" && mode != "bench" && mode != "shot") { printf("%s", usage_text); return 2; }
    const char* shot_path = nullptr; if (mode == "shot") { if (argc < 3) { printf("%s", usage_text); return 2; } shot_path = argv[2]; a = 3; }
    if (argc > a + (mode == "window" ? 1 : 2)) { printf("physics: unexpected arguments\n%s", usage_text); return 2; }   // window takes N; bench and shot take N and a count
    auto number = [&](int i, uint32_t def, uint32_t& v) { if (argc <= i) { v = def; return true; } char* end = nullptr; const unsigned long long x = strtoull(argv[i], &end, 0); if (end == argv[i] || *end || argv[i][0] == '-' || x > 0xFFFFFFFFull) return false; v = (uint32_t)x; return true; };
    uint32_t N = 0, count = 0;
    if (!number(a, 2048, N) || !number(a + 1, mode == "bench" ? 256 : 60, count)) { printf("physics: N and the count must be unsigned integers\n%s", usage_text); return 2; }
    if (N < 512 || N > 4096 || N % 128) { printf("[physics] N must be a multiple of 128 between 512 and 4096\n"); return 2; }
#if !defined(_WIN32) && !defined(TC_HAVE_SDL2)
    if (mode != "bench") {
        fprintf(stderr, "[physics] Use 'physics bench' or install SDL2 development files and rebuild for window and shot modes.\n");
        return 2;
    }
#endif
    init_device(); init_layouts(); init_physics();
    const uint32_t mem = memtype_bar != ~0u ? memtype_bar : memtype_sys;   // device-local memory the host can also write (the operands are uploaded once)
    if (memtype_bar == ~0u) printf("[physics] no device-local host-visible memory type: the fields live in host memory, both sides will be slow\n");
    const std::string here = exe_dir(); static Side S[2];
    build_shared(N, mem); build_side(S[0], false, N, mem, here + "bin/", here + "../bin/"); build_side(S[1], true, N, mem, here + "bin/", here + "../bin/");
#if defined(_WIN32) || defined(TC_HAVE_SDL2)
    if (mode == "bench") return run_bench(N, count ? count : 1, S);
    const double budget_ms = 16.0; warm_up(S); init_canvas();
    if (mode == "shot") { for (uint32_t i = 0; i < count; i++) frame(S, budget_ms); compose(S, false); const int rc = save_bmp(shot_path);
        printf("[shot] %u frames: stock at step %llu in %.1f ms of GPU time, unlocked at step %llu in %.1f ms: step ratio %.2f, speed-up (steps per GPU second) %.2f; %s\n", count, (unsigned long long)S[0].step, S[0].gpu_ms, (unsigned long long)S[1].step, S[1].gpu_ms,
               (double)S[1].step / std::max<uint64_t>(1, S[0].step), lap_speedup(S), shot_path); return rc; }
    return run_window(S, budget_ms);
#else
    return run_bench(N, count ? count : 1, S);
#endif
}
