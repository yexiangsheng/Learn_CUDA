// bench_roofline.cu —— 实测 Roofline 三要素: Compute Roof / Bandwidth Roof / Ridge Point
//
// 关键认识: "加速频率"和"Peak FP32"都不是查出来的, 是测出来的:
//   1. clock64() 空转内核  → 直接测出负载下的真实 SM 时钟 (加速频率)
//   2. 纯 FMA 内核         → 实测可达的峰值 FP32 吞吐 (Compute Roof)
//   3. 大缓冲拷贝内核      → 实测可达的显存带宽 (Bandwidth Roof)
//   4. Ridge Point = Compute Roof / Bandwidth Roof
//
// 编译: nvcc -O3 -arch=native -o bench_roofline bench_roofline.cu
// 运行时可另开终端对照真实频率:
//   nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv -lms 300

#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>

#define CHECK(call)                                                       \
    do {                                                                  \
        cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s @ %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);         \
            return 1;                                                     \
        }                                                                 \
    } while (0)

// 每个 SM 的 FP32 核心数, 按 compute capability 查表
// (来源: CUDA Programming Guide "Compute Capabilities" 一章的硬件规格表)
static int fp32CoresPerSM(int major, int minor) {
    switch (major) {
        case 3:  return 192;                      // Kepler
        case 5:  return 128;                      // Maxwell
        case 6:  return (minor == 0) ? 64 : 128;  // Pascal
        case 7:  return 64;                       // Volta / Turing
        case 8:  return (minor == 0) ? 64 : 128;  // Ampere
        default: return 128;                      // Hopper(9) / Blackwell(10, 12)
    }
}

// ---------- Compute Roof 微基准: 除 FMA 外什么都不做 ----------
// 每线程 4 条独立的 FMA 依赖链, 用来掩盖 FMA 延迟, 打满发射吞吐
__global__ void fma_bench(float* out, int iters) {
    const float b = 0.9999f, c = 1e-7f;   // 收敛系数, 数值有界不上溢
    float x0 = threadIdx.x * 1e-9f + blockIdx.x * 1e-6f;
    float x1 = x0 + 1e-9f, x2 = x0 + 2e-9f, x3 = x0 + 3e-9f;
    for (int i = 0; i < iters; ++i) {
        x0 = fmaf(x0, b, c);
        x1 = fmaf(x1, b, c);
        x2 = fmaf(x2, b, c);
        x3 = fmaf(x3, b, c);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3; // 防死代码消除
}

// ---------- 用 clock64() 直接测负载下的真实 SM 时钟 ----------
// 空转指定的 cycle 数, 外面用 event 计时 → 频率 = cycles / 时间
__global__ void spin_bench(long long cycles) {
    long long start = clock64();
    while (clock64() - start < cycles) {}
}

// ---------- Bandwidth Roof 微基准: grid-stride 拷贝 (读 + 写) ----------
__global__ void copy_bench(const float4* __restrict__ src,
                           float4* __restrict__ dst, size_t n) {
    size_t i      = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
}

int main() {
    // ==================== 1. 静态参数 (理论值) ====================
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    int smClockKHz = 0, memClockKHz = 0, busBits = 0;
    CHECK(cudaDeviceGetAttribute(&smClockKHz,  cudaDevAttrClockRate,            0));
    CHECK(cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate,      0));
    CHECK(cudaDeviceGetAttribute(&busBits,     cudaDevAttrGlobalMemoryBusWidth, 0));

    int    coresPerSM = fp32CoresPerSM(prop.major, prop.minor);
    int    cores      = coresPerSM * prop.multiProcessorCount;
    double theorBW    = 2.0 * memClockKHz * 1e3 * (busBits / 8.0) / 1e9;  // GB/s
    double theorTF    = 2.0 * cores * smClockKHz * 1e3 / 1e12;            // 按保守时钟

    printf("==================== 静态参数 ====================\n");
    printf("GPU               : %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("SM × FP32/SM      : %d × %d = %d cores\n",
           prop.multiProcessorCount, coresPerSM, cores);
    printf("API 时钟(保守)    : %.2f GHz\n", smClockKHz / 1e6);
    printf("理论带宽          : %.1f GB/s\n", theorBW);
    printf("理论 FP32(保守钟) : %.2f TFLOP/s\n", theorTF);
    printf("(真实加速频率与真实峰值 → 往下看实测)\n\n");

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    auto timeMS = [&](auto&& launch) {
        cudaEventRecord(t0);
        launch();
        cudaEventRecord(t1);
        cudaEventSynchronize(t1);
        float ms;
        cudaEventElapsedTime(&ms, t0, t1);
        return (double)ms;
    };

    const int threads = 256;
    int perSMBlocks = prop.maxThreadsPerMultiProcessor / threads;
    if (perSMBlocks < 1) perSMBlocks = 1;
    const int blocks = prop.multiProcessorCount * perSMBlocks;  // 恰好占满所有 SM

    // ============ 2. 实测加速频率 (clock64 空转) ============
    spin_bench<<<blocks, threads>>>(100000000LL);   // 预热, 让时钟爬升
    cudaDeviceSynchronize();

    double spinGHz = 0;
    for (int r = 0; r < 3; ++r) {
        const long long cycles = 500000000LL;       // ~0.2 s
        double ms   = timeMS([&] { spin_bench<<<blocks, threads>>>(cycles); });
        double ghz  = cycles / (ms * 1e-3) / 1e9;
        if (ghz > spinGHz) spinGHz = ghz;
    }
    // TFLOP/s = cores × GHz × 2 / 1000
    double peakAtMeasuredClock = 2.0 * cores * spinGHz / 1e3;

    printf("==================== 实测频率 ====================\n");
    printf("负载下 SM 时钟    : %.2f GHz   (clock64 空转实测)\n", spinGHz);
    printf("理论 FP32(实测钟) : %.2f TFLOP/s = %d × %.2f GHz × 2\n\n",
           peakAtMeasuredClock, cores, spinGHz);

    // ============ 3. 实测 Compute Roof (纯 FMA) ============
    float* sink;
    CHECK(cudaMalloc(&sink, (size_t)blocks * threads * sizeof(float)));

    fma_bench<<<blocks, threads>>>(sink, 1 << 20);  // 预热
    cudaDeviceSynchronize();

    const int    iters          = 1 << 24;          // 每线程 2^24 轮 × 4 条 FMA
    const double flopPerLaunch  = 8.0 * iters * blocks * threads;  // 每条 FMA = 2 FLOP

    double bestTFlops = 0;
    for (int r = 0; r < 5; ++r) {
        double ms = timeMS([&] { fma_bench<<<blocks, threads>>>(sink, iters); });
        double tf = flopPerLaunch / (ms * 1e-3) / 1e12;
        if (tf > bestTFlops) bestTFlops = tf;
    }
    // 反推时钟, 与 clock64 实测互相验证:
    // 两者接近 → 核心数查表正确且 FMA 内核确实打满了
    double fmaClockGHz = bestTFlops * 1e12 / (2.0 * cores) / 1e9;

    printf("================= 实测 Compute Roof ================\n");
    printf("峰值 FP32 吞吐    : %.2f TFLOP/s  (纯 FMA 微基准)\n", bestTFlops);
    printf("按吞吐反推时钟    : %.2f GHz   (与 clock64 实测相差 %.1f%%)\n\n",
           fmaClockGHz, fabs(fmaClockGHz / spinGHz - 1.0) * 100);

    // ============ 4. 实测 Bandwidth Roof ============
    const size_t bufBytes = 512ULL << 20;           // 512 MiB, 远大于 L2
    const size_t n4       = bufBytes / sizeof(float4);
    float4 *src, *dst;
    CHECK(cudaMalloc(&src, bufBytes));
    CHECK(cudaMalloc(&dst, bufBytes));
    CHECK(cudaMemset(src, 1, bufBytes));

    const int bwBlocks = prop.multiProcessorCount * 8;
    copy_bench<<<bwBlocks, threads>>>(src, dst, n4);   // 预热
    cudaDeviceSynchronize();

    double bestGBs = 0;
    for (int r = 0; r < 20; ++r) {
        double ms  = timeMS([&] { copy_bench<<<bwBlocks, threads>>>(src, dst, n4); });
        double gbs = 2.0 * bufBytes / (ms * 1e-3) / 1e9;   // 搬运量 = 读 + 写
        if (gbs > bestGBs) bestGBs = gbs;
    }

    printf("================ 实测 Bandwidth Roof ===============\n");
    printf("峰值带宽(读+写)   : %.1f GB/s   (理论 %.1f 的 %.0f%%)\n\n",
           bestGBs, theorBW, bestGBs / theorBW * 100);

    // ==================== 5. Ridge Point ====================
    double ridge = bestTFlops * 1e12 / (bestGBs * 1e9);   // FLOP/Byte

    printf("===================== Roofline ====================\n");
    printf("Compute Roof   C  = %.2f TFLOP/s\n", bestTFlops);
    printf("Bandwidth Roof B  = %.1f GB/s\n", bestGBs);
    printf("Ridge Point  C/B  = %.1f FLOP/Byte\n", ridge);
    printf("\n");
    printf("读法: 算术强度 AI = FLOP 数 / 搬运字节数\n");
    printf("  AI < %.1f → 带宽受限, 性能上限 = AI × B\n", ridge);
    printf("  AI > %.1f → 计算受限, 性能上限 = C\n", ridge);
    printf("\n");
    printf("应用到 GEMM: 理想 AI = 2MNK / [4(MN+NK+KM) 字节], 方阵时 = K/6\n");
    printf("  K = 512  → AI ≈ %d FLOP/Byte\n", 512 / 6);
    printf("  K = 4096 → AI ≈ %d FLOP/Byte → 深入计算受限区\n", 4096 / 6);
    printf("  临界 K ≈ 6 × Ridge ≈ %.0f\n", 6.0 * ridge);

    cudaFree(sink);
    cudaFree(src);
    cudaFree(dst);
    return 0;
}
