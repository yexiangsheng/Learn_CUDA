// 阶段 2 实战 2.3：基线对比 —— 同尺寸下 WMMA（FP16 输入、FP32 累加） vs FP32 CUDA Core
//
// 参战双方：
//   1. sgemmTiled   : 本仓库 mm_03.cuh 的算法（32x32 SMEM tile，无 register tiling），
//                     FP32 CUDA Core —— 计划文档语境里的"kernel 3 水平"基线
//   2. wmmaGlobal   : 每个 warp 负责一个 16x16 输出 tile，fragment 直读 global，
//                     无 SMEM staging、无分块复用 —— 阶段 2 形态的 WMMA
//
// 预期（计划文档原文）："此时 WMMA 版没分块、每个 warp 只算一小块，
// 预期不会快多少，甚至更慢。" —— 留着这个基线，阶段 3 结束后对比 10 倍以上差距。
//
// 实测（RTX 5070 Laptop, sm_120, CUDA 13.5, 2026-12）——"不快甚至更慢"没有发生：
//   2048^3 : sgemmTiled 8.68ms/1.98 TF  vs  wmmaGlobal 1.47ms/11.66 TF  (x5.9)
//   4096^3 : sgemmTiled 78.5ms/1.75 TF  vs  wmmaGlobal 12.7ms/10.80 TF  (x6.2)
// 为什么无分块也没输：①FP16 A+B 很小（2048^3 仅 16MB），L2 兜底吸收了全部重复读，
// 等于把 L2 当"大 SMEM"用（4096^3 时 A+B 共 64MB 已超出 L2，也只掉 7%——
// 65536 个 warp × 256KB/ warp = 16GB 名义读量，而 12.7ms 内 DRAM 至多供 ~5.7GB，
// 其余全 L2 命中）；
// ②本仓库基线是 mm_03 水平（无寄存器分块），1.98 TFLOPS 远低于 FP32 峰值——
// 计划的预期是拿"kernel 6 水平"基线说的。真正的问题看绝对值：11 TF 离 TC 峰值
// 一个量级，阶段 3 分块版（SMEM staging + warp tiling）才是主战场。
//
// 公平性：两版输入是同一批数学值——host 生成后先舍入到 half，再反变换回 float
// 给 FP32 基线用，因此 sgemmTiled 和 wmmaGlobal 算的是完全相同的 GEMM。
//
// 构建：nvcc -arch=sm_120 -O3 wmma_02_bench.cu -o wmma_02_bench

#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define CHECK(call)                                                          \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s @ %s:%d\n", cudaGetErrorString(err),    \
              __FILE__, __LINE__);                                           \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

constexpr int WM = 16, WN = 16, WK = 16; // WMMA 原子 tile
constexpr int TILE = 32;                 // FP32 基线的 SMEM tile（同 mm_03.cuh）

// ---------------- 基线：FP32 CUDA Core，SMEM tiling（mm_03.cuh 同款） ----------------
__global__ void sgemmTiled(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {
  __shared__ float sA[TILE][TILE];
  __shared__ float sB[TILE][TILE];

  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float sum = 0.0f;
  int numTiles = (K + TILE - 1) / TILE;

  for (int t = 0; t < numTiles; t++) {
    int aCol = t * TILE + threadIdx.x;
    int bRow = t * TILE + threadIdx.y;
    sA[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
    sB[threadIdx.y][threadIdx.x] = (col < N && bRow < K) ? B[bRow * N + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TILE; i++)
      sum += sA[threadIdx.y][i] * sB[i][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N)
    C[row * N + col] = sum;
}

// ---------------- WMMA：warp 粒度 16x16 tile，fragment 直读 global ----------------
// 布局约定（同 wmma_01.cu）：A row-major / B col-major，内积维 K 在内存里连续，
// global 加载天然合并。一个 block = 4 个 warp 沿 N 排开 → block 负责 16x64 输出。
__global__ void wmmaGlobal(const __half* __restrict__ A, const __half* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {
  int warpId = threadIdx.x / 32; // 0..3
  int warpM = blockIdx.y;        // 本 block 负责第 blockIdx.y 个 16 行带
  int warpN = blockIdx.x * 4 + warpId;

  wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::row_major> aFrag;
  wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> bFrag;
  wmma::fragment<wmma::accumulator, WM, WN, WK, float> cFrag;
  wmma::fill_fragment(cFrag, 0.0f); // K 循环外清零，跨迭代累加

  const __half* Aptr = A + (size_t)warpM * WM * K; // A row-major: 沿行前进
  const __half* Bptr = B + (size_t)warpN * WN * K; // B col-major: 第 n 列起于 b + n*K

  for (int k0 = 0; k0 < K; k0 += WK) {
    wmma::load_matrix_sync(aFrag, Aptr + k0, K);
    wmma::load_matrix_sync(bFrag, Bptr + k0, K);
    wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);
  }
  wmma::store_matrix_sync(C + (size_t)warpM * WM * N + (size_t)warpN * WN, cFrag, N,
                          wmma::mem_row_major);
}

// ---------------- harness ----------------

// 生成 [-1,1) 随机值并舍入到 half，返回 half 的 float 精确值数组（两 kernel 共用输入）
static float* genData(int n, __half* hOut) {
  float* f = (float*)malloc(n * sizeof(float));
  for (int i = 0; i < n; ++i) {
    __half h = __float2half((float)(rand() * 2.0 / RAND_MAX) - 1.0f);
    hOut[i] = h;
    f[i] = __half2float(h); // float 版基线吃的就是 half 能精确表示的这批值
  }
  return f;
}

// row-major -> col-major 转置拷贝（rows×cols 矩阵）
// 为什么需要它：b_frag 的 col_major 模板参数说的是"B 在内存里按列存"，
// 而 FP32 基线（mm_03 同款）按行存读 B。同一数学矩阵，两份物理拷贝。
static void toColMajor(const __half* src, __half* dst, int rows, int cols) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
}

// CPU 参考：FP16 输入按精确值转 float、FP32 累加（与 TC 口径一致）。
// A/B 都按 row-major 索引——ref 只关心数学值，物理布局交给各 kernel 自己的拷贝。
static void refGemm(const __half* A, const __half* B, int M, int N, int K, float* C) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k)
        acc += __half2float(A[m * K + k]) * __half2float(B[k * N + n]);
      C[m * N + n] = acc;
    }
}

static bool verifyVsRef(const float* got, const float* ref, int n, double tol,
                        const char* tag) {
  double maxAbs = 0.0, maxRel = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = fabs(got[i] - ref[i]);
    double r = d / fmax(fabs(ref[i]), 1e-3); // 分母 clamp：和接近 0 时相对误差没意义
    if (d > maxAbs) maxAbs = d;
    if (r > maxRel) maxRel = r;
  }
  // 判据用绝对误差：FP16 输入乘积在 FP32 里精确，误差只来自 K 项累加顺序，
  // 绝对量级 ~K*2^-24*|值|（K=256 时 < 1e-5）。相对误差只打印参考。
  bool ok = maxAbs < tol;
  printf("  %-12s vs CPU ref: %s (max abs err = %.2e, max rel err = %.2e)\n", tag,
         ok ? "PASS" : "FAIL", maxAbs, maxRel);
  return ok;
}

struct DevBufs {
  __half *dA, *dB;      // FP16 输入（A row-major；B col-major，服务 b_frag）
  float *dAf, *dBf;     // 同一批数学值的 FP32 拷贝，均 row-major（给基线用）
  float* dC;            // FP32 输出
};

static DevBufs upload(const __half* hA, const __half* hB /*row-major, KxN*/,
                      const float* fA, const float* fB, int M, int N, int K) {
  DevBufs d;
  __half* hBcol = (__half*)malloc((size_t)K * N * sizeof(__half));
  toColMajor(hB, hBcol, K, N); // B 的 col-major 物理拷贝，给 wmmaGlobal 用

  CHECK(cudaMalloc(&d.dA, (size_t)M * K * sizeof(__half)));
  CHECK(cudaMalloc(&d.dB, (size_t)K * N * sizeof(__half)));
  CHECK(cudaMalloc(&d.dAf, (size_t)M * K * sizeof(float)));
  CHECK(cudaMalloc(&d.dBf, (size_t)K * N * sizeof(float)));
  CHECK(cudaMalloc(&d.dC, (size_t)M * N * sizeof(float)));
  CHECK(cudaMemcpy(d.dA, hA, (size_t)M * K * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d.dB, hBcol, (size_t)K * N * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d.dAf, fA, (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d.dBf, fB, (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice));
  free(hBcol);
  return d;
}

// warmup + iters 次均值。阶段 5 再引入中位数/锁频等 benchmark 纪律，这里先看量级。
static float bench(const char* tag, void (*launch)(void*), void* ctx, int warmup, int iters) {
  cudaEvent_t t0, t1;
  CHECK(cudaEventCreate(&t0));
  CHECK(cudaEventCreate(&t1));
  for (int i = 0; i < warmup; ++i) launch(ctx);
  CHECK(cudaEventRecord(t0));
  for (int i = 0; i < iters; ++i) launch(ctx);
  CHECK(cudaEventRecord(t1));
  CHECK(cudaEventSynchronize(t1));
  float ms;
  CHECK(cudaEventElapsedTime(&ms, t0, t1));
  ms /= iters;
  printf("  %-12s : %8.3f ms\n", tag, ms);
  CHECK(cudaEventDestroy(t0));
  CHECK(cudaEventDestroy(t1));
  return ms;
}

// ---- 两个 launch thunk，把 kernel 选择塞进同一个 bench() ----
struct BenchCtx {
  DevBufs d;
  int M, N, K;
};
static void launchSgemm(void* p) {
  BenchCtx* c = (BenchCtx*)p;
  dim3 grid(c->N / TILE, c->M / TILE), block(TILE, TILE);
  sgemmTiled<<<grid, block>>>(c->d.dAf, c->d.dBf, c->d.dC, c->M, c->N, c->K);
  CHECK(cudaGetLastError());
}
static void launchWmma(void* p) {
  BenchCtx* c = (BenchCtx*)p;
  dim3 grid(c->N / 64, c->M / 16); // 每 block 4 warp 沿 N 排开 → 16x64
  wmmaGlobal<<<grid, 128>>>(c->d.dA, c->d.dB, c->d.dC, c->M, c->N, c->K);
  CHECK(cudaGetLastError());
}

static void freeBufs(DevBufs& d) {
  cudaFree(d.dA); cudaFree(d.dB); cudaFree(d.dAf); cudaFree(d.dBf); cudaFree(d.dC);
}

// 正确性门禁：小尺寸下两 kernel 各自对 CPU 参考
static bool correctnessGate(int M, int N, int K) {
  printf("[correctness] M=N=K=%d (CPU ref)\n", M);
  __half* hA = (__half*)malloc((size_t)M * K * sizeof(__half));
  __half* hB = (__half*)malloc((size_t)K * N * sizeof(__half));
  float* fA = genData((size_t)M * K, hA);
  float* fB = genData((size_t)K * N, hB);
  float* ref = (float*)malloc((size_t)M * N * sizeof(float));
  refGemm(hA, hB, M, N, K, ref);

  DevBufs d = upload(hA, hB, fA, fB, M, N, K);
  BenchCtx ctx{d, M, N, K};
  float* hC = (float*)malloc((size_t)M * N * sizeof(float));
  bool ok = true;

  launchSgemm(&ctx);
  CHECK(cudaMemcpy(hC, d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  ok &= verifyVsRef(hC, ref, M * N, 1e-4, "sgemmTiled");

  launchWmma(&ctx);
  CHECK(cudaMemcpy(hC, d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  ok &= verifyVsRef(hC, ref, M * N, 1e-4, "wmmaGlobal");

  freeBufs(d);
  free(hA); free(hB); free(fA); free(fB); free(ref); free(hC);
  return ok;
}

// 性能主战：大尺寸计时；两 kernel 结果互验抽查（各自对 CPU ref 在门禁里已做）
static void perfContest(int M, int N, int K, int iters) {
  printf("[perf] M=N=K=%d, warmup 3 + %d iters (mean)\n", M, iters);
  __half* hA = (__half*)malloc((size_t)M * K * sizeof(__half));
  __half* hB = (__half*)malloc((size_t)K * N * sizeof(__half));
  float* fA = genData((size_t)M * K, hA);
  float* fB = genData((size_t)K * N, hB);

  DevBufs d = upload(hA, hB, fA, fB, M, N, K);
  BenchCtx ctx{d, M, N, K};

  float* hC1 = (float*)malloc((size_t)M * N * sizeof(float));
  float* hC2 = (float*)malloc((size_t)M * N * sizeof(float));

  float tSgemm = bench("sgemmTiled", launchSgemm, &ctx, 3, iters);
  CHECK(cudaMemcpy(hC1, d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  float tWmma = bench("wmmaGlobal", launchWmma, &ctx, 3, iters);
  CHECK(cudaMemcpy(hC2, d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

  // 互验：同输入、同为 FP32 累加，差异只剩累加顺序与舍入，抽查 4096 个元素
  double maxRel = 0.0;
  srand(7);
  for (int s = 0; s < 4096; ++s) {
    int i = (int)(((unsigned long long)rand() * M * N) / RAND_MAX);
    double r = fabs(hC1[i] - hC2[i]) / fmax(fabs(hC1[i]), 1e-3);
    if (r > maxRel) maxRel = r;
  }
  printf("  cross-check (4096 samples): max rel err = %.2e -> %s\n", maxRel,
         maxRel < 1e-2 ? "AGREE" : "DISAGREE");

  double flops = 2.0 * M * N * K;
  double tfSgemm = flops / (tSgemm * 1e-3) / 1e12;
  double tfWmma = flops / (tWmma * 1e-3) / 1e12;
  printf("\n  %-14s %10.3f ms %10.2f TFLOPS\n", "sgemmTiled(FP32)", tSgemm, tfSgemm);
  printf("  %-14s %10.3f ms %10.2f TFLOPS   (x%.2f vs baseline)\n", "wmmaGlobal(FP16)", tWmma,
         tfWmma, tfWmma / tfSgemm);

  freeBufs(d);
  free(hA); free(hB); free(fA); free(fB); free(hC1); free(hC2);
}

int main() {
  srand(42);
  if (!correctnessGate(256, 256, 256)) {
    printf("correctness gate FAILED, abort benchmark\n");
    return 1;
  }
  perfContest(2048, 2048, 2048, 20);
  // 4096^3：FP16 输入 A+B 共 64MB，超出 L2 —— 无分块 WMMA 的重复读取
  // 开始落到 DRAM，"每个 warp 只算一小块"的真实代价在这里现形
  perfContest(4096, 4096, 4096, 10);
  return 0;
}
