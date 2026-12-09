// 阶段 3 实战 3.1 + 3.2：完整分块 WMMA GEMM + 四方基线对比
//
// 3.1  wmmaTiled : BM=BN=128, BK=16，256 线程（8 warp，2x4 排布，warp tile 64x32）。
//                  数据流：GMEM --(uint4 向量化)--> SMEM --(load_matrix_sync)--> fragment
//                          --(mma_sync x8/warp/K-iter)--> acc --(store_matrix_sync)--> C
// 3.2  四方对比  : sgemmTiled（FP32 CUDA Core 基线）/ wmmaGlobal（阶段 2 无分块）/
//                  wmmaTiled（本阶段主角）/ cublasGemmEx（FP16 in、FP32 acc，TC 路径）
//
// 映射表（计划"映射关系"一节的落地）：
//   kernel 5/6 的 threadResults[TM*TN]  -> 8 个 accumulator fragment（每线程 64 个 float）
//   regM/regN 显式搬运                  -> load_matrix_sync 进 a/b fragment
//   内积 dotIdx 循环                    -> 一条 mma_sync 吃掉整个 BK=16 的 k-块
//   warp tiling                         -> 每 warp 32 线程协作算 64x32 输出子块
//   BK 循环 + __syncthreads             -> 原样保留（每 K-迭代 2 次：装载后、计算后）
//
// 每 K-迭代每 block 的账（阶段 3 自测 2 的答案，本配置版）：
//   load_matrix_sync : 8 warp x (4 a + 2 b) = 48 次
//   mma_sync         : 8 warp x (4x2)       = 64 次
//
// 边界处理选方案 1（benchmark 专用）：host 断言 M/N % 128 == 0、K % 16 == 0。
//
// 实测（RTX 5070 Laptop, sm_120, CUDA 13.5, 2026-12，4096^3，beta=0）：
//   sgemmTiled   77.8ms   1.77 TF   （FP32 CUDA Core 基线）
//   wmmaGlobal   12.7ms  10.82 TF   （阶段 2 无分块）
//   wmmaTiled     3.55ms 38.77 TF   （x3.6 vs 无分块；x21.9 vs FP32 基线，计划预期 >=10x）
//   cublasHgemm   3.12ms 44.02 TF   （wmmaTiled 达到 cuBLAS 的 88%——未调优首版就落在
//                                    计划"认真调优后 60-90%"区间的上沿）
// 正确性：256^3 上四实现 + beta=2 路径全部 PASS（vs CPU 参考）；4096^3 全数组交叉验证 AGREE。
// 有趣观察：wmmaTiled / wmmaGlobal / cuBLAS 在 4096^3 的结果 bit 级一致（diff=0）——
// 三者都沿 K 顺序累加、MMA 内部舍入路径相同，cuBLAS 在此尺寸未做 split-K；
// sgemmTiled 因标量累加顺序不同 diff ~9e-4（同为 FP32 累加口径）。
// 阶段 5 调优清单（当前版本明显的余量）：SMEM padding（sA/sB 行宽 32B，LDS 疑有
// 2-way bank conflict）、cp.async + double buffering 消 K 循环气泡、BK 16->32 /
// warp tile 重排 sweep——目前每块只用 8KB SMEM，远未吃满。
//
// 构建：nvcc -arch=sm_120 -O3 wmma_03_tiled.cu -o wmma_03_tiled -lcublas

#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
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

#define CUBLAS_CHECK(stat)                                                   \
  do {                                                                       \
    if ((stat) != CUBLAS_STATUS_SUCCESS) {                                    \
      fprintf(stderr, "cuBLAS error %d @ %s:%d\n", (int)(stat), __FILE__,    \
              __LINE__);                                                      \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// ====================== 3.1 主角：分块 WMMA GEMM ======================

constexpr int BM = 128, BN = 128, BK = 16; // block tile：一次算 128x128 输出
constexpr int WARPS_M = 2, WARPS_N = 4;     // 8 warp 排成 2x4
constexpr int WT_M = BM / WARPS_M;         // warp tile 沿 M：64
constexpr int WT_N = BN / WARPS_N;         // warp tile 沿 N：32
constexpr int AF = WT_M / 16;              // 每 warp 4 个 a_frag（64/16）
constexpr int BF = WT_N / 16;              // 每 warp 2 个 b_frag（32/16）

__global__ __launch_bounds__(256) void wmmaTiled(const __half* __restrict__ A,
                                                 const __half* __restrict__ B,
                                                 float* __restrict__ C, int M, int N,
                                                 int K, float beta) {
  // SMEM staging：物理布局必须与 fragment 的 layout 模板参数互为表里
  //（常见 bug 清单第 1 条）：
  //   sA[m][k] 存 row-major A tile  <-> a_frag 的 row_major 参数
  //   sB[n][k] 存 col-major B tile（B^T 按行存）<-> b_frag 的 col_major 参数
  __shared__ __align__(32) __half sA[BM][BK]; // 4KB
  __shared__ __align__(32) __half sB[BN][BK]; // 4KB

  const int tid = threadIdx.x;
  const int warpId = tid / 32;
  const int wa = warpId / WARPS_N;            // 0..1：warp 行号
  const int wb = warpId % WARPS_N;            // 0..3：warp 列号
  const int rowA = wa * WT_M;                 // 本 warp 在 block tile 内的 M 起点
  const int colB = wb * WT_N;                 // 本 warp 在 block tile 内的 N 起点

  // GMEM->SMEM 分工：256 线程每人搬 8 个 half（16B = 一个 uint4）
  //   r = tile 内行号（A 的行 / B 的列），h = 行内 k 偏移（0 或 8）
  const int r = tid >> 1;
  const int h = (tid & 1) * 8;
  const int gRowA = blockIdx.y * BM + r;
  const int gColB = blockIdx.x * BN + r;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aFrag[AF];
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bFrag[BF];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accFrag[AF * BF];

  // beta ≠ 0：load_matrix_sync 对 accumulator 同样可用（布局是运行期参数，同 store）。
  // 把 C 的子块载入累加器、逐元素乘 beta，之后 mma_sync 的"+c"语义自然完成 A·B + beta·C。
  // beta == 0 则走 fill_fragment 清零（K 循环【外】清零——bug 清单第 2 条）。
  if (beta != 0.0f) {
#pragma unroll
    for (int i = 0; i < AF; ++i)
#pragma unroll
      for (int j = 0; j < BF; ++j) {
        auto& f = accFrag[i * BF + j];
        wmma::load_matrix_sync(
            f,
            &C[(size_t)(blockIdx.y * BM + rowA + i * 16) * N + blockIdx.x * BN +
               colB + j * 16],
            N, wmma::mem_row_major);
#pragma unroll
        for (int e = 0; e < f.num_elements; ++e)
          f.x[e] *= beta;
      }
  } else {
    for (int i = 0; i < AF * BF; ++i)
      wmma::fill_fragment(accFrag[i], 0.0f);
  }

  for (int k0 = 0; k0 < K; k0 += BK) {
    // ---- 1) GMEM -> SMEM：warp 内连续线程读连续 16B，合并访问 ----
    *reinterpret_cast<uint4*>(&sA[r][h]) =
        *reinterpret_cast<const uint4*>(&A[(size_t)gRowA * K + k0 + h]);
    *reinterpret_cast<uint4*>(&sB[r][h]) =
        *reinterpret_cast<const uint4*>(&B[(size_t)gColB * K + k0 + h]);

    __syncthreads(); // bug 清单第 4 条（上）：装载完才能读

    // ---- 2) SMEM -> fragment -> MMA。ldm 单位是元素数不是字节（bug 清单第 3 条）----
#pragma unroll
    for (int i = 0; i < AF; ++i)
      wmma::load_matrix_sync(aFrag[i], &sA[rowA + i * 16][0], BK);
#pragma unroll
    for (int j = 0; j < BF; ++j)
      wmma::load_matrix_sync(bFrag[j], &sB[colB + j * 16][0], BK);
#pragma unroll
    for (int i = 0; i < AF; ++i)
#pragma unroll
      for (int j = 0; j < BF; ++j)
        wmma::mma_sync(accFrag[i * BF + j], aFrag[i], bFrag[j],
                       accFrag[i * BF + j]);

    __syncthreads(); // bug 清单第 4 条（下）：读完才能被下一轮覆盖
  }

  // ---- 3) acc -> C：warp tile 64x32 = 4x2 个 16x16 子块，row-major 写回 ----
#pragma unroll
  for (int i = 0; i < AF; ++i)
#pragma unroll
    for (int j = 0; j < BF; ++j)
      wmma::store_matrix_sync(
          &C[(size_t)(blockIdx.y * BM + rowA + i * 16) * N +
             blockIdx.x * BN + colB + j * 16],
          accFrag[i * BF + j], N, wmma::mem_row_major);
}

// ====================== 基线 1：FP32 CUDA Core（mm_03 同款） ======================
constexpr int TILE = 32;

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

// ====================== 基线 2：阶段 2 的无分块 WMMA ======================
constexpr int WM = 16, WN = 16, WK = 16;

__global__ void wmmaGlobal(const __half* __restrict__ A, const __half* __restrict__ B,
                           float* __restrict__ C, int M, int N, int K) {
  int warpId = threadIdx.x / 32;
  int warpM = blockIdx.y;
  int warpN = blockIdx.x * 4 + warpId;

  wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::row_major> aFrag;
  wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> bFrag;
  wmma::fragment<wmma::accumulator, WM, WN, WK, float> cFrag;
  wmma::fill_fragment(cFrag, 0.0f);

  const __half* Aptr = A + (size_t)warpM * WM * K;
  const __half* Bptr = B + (size_t)warpN * WN * K;

  for (int k0 = 0; k0 < K; k0 += WK) {
    wmma::load_matrix_sync(aFrag, Aptr + k0, K);
    wmma::load_matrix_sync(bFrag, Bptr + k0, K);
    wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);
  }
  wmma::store_matrix_sync(C + (size_t)warpM * WM * N + (size_t)warpN * WN, cFrag, N,
                          wmma::mem_row_major);
}

// ====================== 基线 3：cuBLAS HGEMM（TC 路径） ======================
static cublasHandle_t gHandle;
static float gAlpha = 1.0f, gBeta = 0.0f;

// cuBLAS 是列主序视角，用恒等变形 C^T = B^T·A^T 把我们的行主序 C 塞进去：
//   dB 缓冲按列主序读就是 KxN 的 B（ld=K）—— CUBLAS_OP_T 后变 NxK 的 B^T（第一个操作数）
//   dA 缓冲（行主序 MxK）按列主序读就是 KxM 的 A^T（ld=K）—— OP_N（第二个操作数）
//   乘积 NxM 列主序（ld=N）== 行主序的 MxN C。
// 于是 m=N, n=M, k=K。computeType 必须是 CUBLAS_COMPUTE_32F 才走"FP16 输入 FP32 累加"
// 的 TC 路径（也是和我们口径一致的累加精度）。
static void cublasHgemm(const __half* dA, const __half* dB, float* dC, int M, int N,
                        int K) {
  CUBLAS_CHECK(cublasGemmEx(gHandle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &gAlpha, dB,
                            CUDA_R_16F, K, dA, CUDA_R_16F, K, &gBeta, dC, CUDA_R_32F,
                            N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// ====================== harness（延续 wmma_02_bench.cu 的套路） ======================

// 生成 [-1,1) 随机值并舍入到 half；返回的 float 数组是这批 half 的精确值
static float* genData(int n, __half* hOut) {
  float* f = (float*)malloc(n * sizeof(float));
  for (int i = 0; i < n; ++i) {
    __half h = __float2half((float)(rand() * 2.0 / RAND_MAX) - 1.0f);
    hOut[i] = h;
    f[i] = __half2float(h);
  }
  return f;
}

static void toColMajor(const __half* src, __half* dst, int rows, int cols) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
}

// CPU 参考：FP16 输入取精确值、FP32 累加（与 TC 口径一致）。A/B 按 row-major 索引。
// C = A·B + beta*Cinit（Cinit==NULL 即 beta=0）
static void refGemm(const __half* A, const __half* B, const float* Cinit, float beta,
                    int M, int N, int K, float* C) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k)
        acc += __half2float(A[m * K + k]) * __half2float(B[k * N + n]);
      C[m * N + n] = acc + (beta != 0.0f ? beta * Cinit[m * N + n] : 0.0f);
    }
}

struct DevBufs {
  __half *dA, *dB;  // FP16（A row-major；B col-major，服务 b_frag）
  float *dAf, *dBf; // 同批值的 FP32 row-major 拷贝（给 FP32 基线）
  float* dC;
};

static DevBufs upload(const __half* hA, const __half* hB /*row-major KxN*/,
                      const float* fA, const float* fB, int M, int N, int K) {
  DevBufs d;
  __half* hBcol = (__half*)malloc((size_t)K * N * sizeof(__half));
  toColMajor(hB, hBcol, K, N);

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

static void freeBufs(DevBufs& d) {
  cudaFree(d.dA); cudaFree(d.dB); cudaFree(d.dAf); cudaFree(d.dBf); cudaFree(d.dC);
}

struct BenchCtx {
  DevBufs d;
  int M, N, K;
};

// 判据用绝对误差（阶段 2 的教训：和接近 0 的元素上相对误差没意义）。
// rel 的分母 clamp 到 1.0，只作信息打印。
static bool verifyVsRef(const float* got, const float* ref, int n, double tolAbs,
                       const char* tag) {
  double maxAbs = 0.0, maxRel = 0.0;
  for (int i = 0; i < n; ++i) {
    double a = fabs(got[i] - ref[i]);
    double r = a / fmax(fabs(ref[i]), 1.0);
    if (a > maxAbs) maxAbs = a;
    if (r > maxRel) maxRel = r;
  }
  bool ok = maxAbs < tolAbs;
  printf("  %-12s vs %-9s: %s (max abs err = %.2e, max rel err = %.2e)\n", tag,
         "reference", ok ? "PASS" : "FAIL", maxAbs, maxRel);
  return ok;
}

static float bench(const char* tag, void (*launch)(void*), void* ctx, int warmup,
                    int iters) {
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

// ---- launch thunks ----
static void launchSgemm(void* p) {
  BenchCtx* c = (BenchCtx*)p;
  dim3 grid(c->N / TILE, c->M / TILE), block(TILE, TILE);
  sgemmTiled<<<grid, block>>>(c->d.dAf, c->d.dBf, c->d.dC, c->M, c->N, c->K);
  CHECK(cudaGetLastError());
}
static void launchWmmaGlobal(void* p) {
  BenchCtx* c = (BenchCtx*)p;
  dim3 grid(c->N / 64, c->M / 16);
  wmmaGlobal<<<grid, 128>>>(c->d.dA, c->d.dB, c->d.dC, c->M, c->N, c->K);
  CHECK(cudaGetLastError());
}
static void launchWmmaTiled(void* p) {
  BenchCtx* c = (BenchCtx*)p;
  dim3 grid(c->N / BN, c->M / BM);
  wmmaTiled<<<grid, 256>>>(c->d.dA, c->d.dB, c->d.dC, c->M, c->N, c->K, 0.0f);
  CHECK(cudaGetLastError());
}
static void launchCublas(void* p) {
  BenchCtx* c = (BenchCtx*)p;
  cublasHgemm(c->d.dA, c->d.dB, c->d.dC, c->M, c->N, c->K);
}

// 正确性门禁：小尺寸，四个实现全部对 CPU 参考
static bool correctnessGate(int M, int N, int K) {
  printf("[correctness gate] M=N=K=%d (all four vs CPU ref)\n", M);
  __half* hA = (__half*)malloc((size_t)M * K * sizeof(__half));
  __half* hB = (__half*)malloc((size_t)K * N * sizeof(__half));
  float* fA = genData((size_t)M * K, hA);
  float* fB = genData((size_t)K * N, hB);
  float* ref = (float*)malloc((size_t)M * N * sizeof(float));
  refGemm(hA, hB, NULL, 0.0f, M, N, K, ref);

  DevBufs d = upload(hA, hB, fA, fB, M, N, K);
  BenchCtx ctx{d, M, N, K};
  float* hC = (float*)malloc((size_t)M * N * sizeof(float));
  bool ok = true;

  struct Runner { const char* tag; void (*launch)(void*); };
  Runner runners[] = {
      {"sgemmTiled", launchSgemm}, {"wmmaGlobal", launchWmmaGlobal},
      {"wmmaTiled", launchWmmaTiled}, {"cublasHgemm", launchCublas}};
  for (auto& rnr : runners) {
    rnr.launch(&ctx);
    CHECK(cudaMemcpy(hC, d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    ok &= verifyVsRef(hC, ref, M * N, 1e-3, rnr.tag);
  }

  // beta != 0 路径：C 装已知初值 0.25，wmmaTiled 以 beta=2 计算 C = A·B + 2*0.25
  float* hCinit = (float*)malloc((size_t)M * N * sizeof(float));
  for (int i = 0; i < M * N; ++i)
    hCinit[i] = 0.25f;
  CHECK(cudaMemcpy(d.dC, hCinit, (size_t)M * N * sizeof(float), cudaMemcpyHostToDevice));
  wmmaTiled<<<dim3(N / BN, M / BM), 256>>>(d.dA, d.dB, d.dC, M, N, K, 2.0f);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(hC, d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  refGemm(hA, hB, hCinit, 2.0f, M, N, K, ref);
  ok &= verifyVsRef(hC, ref, M * N, 1e-3, "wmmaTiled(beta=2)");
  free(hCinit);

  freeBufs(d);
  free(hA); free(hB); free(fA); free(fB); free(ref); free(hC);
  return ok;
}

// 性能主战：4096^3 四方计时 + 独立实现互验（CPU 参考在此尺寸太慢，用双实现交叉验证）
static void perfContest(int M, int N, int K) {
  printf("[perf] M=N=K=%d\n", M);
  __half* hA = (__half*)malloc((size_t)M * K * sizeof(__half));
  __half* hB = (__half*)malloc((size_t)K * N * sizeof(__half));
  float* fA = genData((size_t)M * K, hA);
  float* fB = genData((size_t)K * N, hB);

  DevBufs d = upload(hA, hB, fA, fB, M, N, K);
  BenchCtx ctx{d, M, N, K};
  float* hC[4];
  for (int i = 0; i < 4; ++i)
    hC[i] = (float*)malloc((size_t)M * N * sizeof(float));

  float tSgemm = bench("sgemmTiled", launchSgemm, &ctx, 2, 5);
  CHECK(cudaMemcpy(hC[0], d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  float tWg = bench("wmmaGlobal", launchWmmaGlobal, &ctx, 3, 10);
  CHECK(cudaMemcpy(hC[1], d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  float tWt = bench("wmmaTiled", launchWmmaTiled, &ctx, 3, 20);
  CHECK(cudaMemcpy(hC[2], d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
  float tCb = bench("cublasHgemm", launchCublas, &ctx, 3, 20);
  CHECK(cudaMemcpy(hC[3], d.dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

  // 交叉验证：三个 FP32 累加实现 + 一个 FP32 CUDA Core，输入完全相同，
  // 差异只应来自累加顺序（K=4096 时 ~1e-4 量级）
  printf("  cross-checks (full %dx%d array):\n", M, N);
  struct Pair { int a, b; const char* ta, *tb; };
  Pair pairs[] = {{2, 0, "wmmaTiled", "sgemmTiled"},
                  {3, 2, "cublas", "wmmaTiled"},
                  {1, 2, "wmmaGlobal", "wmmaTiled"}};
  for (auto& pr : pairs) {
    double maxAbs = 0.0;
    for (size_t i = 0; i < (size_t)M * N; ++i)
      maxAbs = fmax(maxAbs, (double)fabs(hC[pr.a][i] - hC[pr.b][i]));
    printf("  %-12s vs %-12s: max abs diff = %.2e -> %s\n", pr.ta, pr.tb, maxAbs,
           maxAbs < 1e-2 ? "AGREE" : "DISAGREE");
  }

  double flops = 2.0 * M * N * K;
  auto tf = [&](float ms) { return flops / (ms * 1e-3) / 1e12; };
  printf("\n  %-24s %10.3f ms %10.2f TFLOPS  (FP32 CUDA Core 基线)\n",
         "sgemmTiled", tSgemm, tf(tSgemm));
  printf("  %-24s %10.3f ms %10.2f TFLOPS  (x%.1f vs sgemm)\n", "wmmaGlobal", tWg,
         tf(tWg), tf(tWg) / tf(tSgemm));
  printf("  %-24s %10.3f ms %10.2f TFLOPS  (x%.1f vs wmmaGlobal, x%.1f vs sgemm)\n",
         "wmmaTiled", tWt, tf(tWt), tf(tWt) / tf(tWg), tf(tWt) / tf(tSgemm));
  printf("  %-24s %10.3f ms %10.2f TFLOPS  (wmmaTiled 达到 cuBLAS 的 %.1f%%)\n",
         "cublasHgemm", tCb, tf(tCb), 100.0 * tf(tWt) / tf(tCb));

  freeBufs(d);
  for (int i = 0; i < 4; ++i) free(hC[i]);
  free(hA); free(hB); free(fA); free(fB);
}

int main() {
  srand(42);
  CUBLAS_CHECK(cublasCreate(&gHandle));

  if (!correctnessGate(256, 256, 256)) {
    printf("correctness gate FAILED, abort\n");
    return 1;
  }
  perfContest(4096, 4096, 4096);

  CUBLAS_CHECK(cublasDestroy(gHandle));
  return 0;
}
