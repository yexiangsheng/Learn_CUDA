// 阶段 2 实战：WMMA 最小 Tensor Core GEMM
//
// 2.1  wmma_16x16x16 : 单 warp（32 线程协同）一次 mma_sync 算出 C(16x16)
// 2.2  wmma_16x16xK  : K 维外循环，acc_frag 只清零一次、跨迭代累加
//
// 布局约定（经典 TN 组合，注意：fragment 的 layout 模板参数描述的是
// "源数据在内存里的排布"，不是数学上的转置）：
//   A: row-major   A(m,k) = a[m*K + k]   （一行 K 个元素连续）
//   B: col-major   B(k,n) = b[n*K + k]   （一列 K 个元素连续）
//   C: row-major
//   两者都让"内积维 K"在内存里连续。
//
// 构建：nvcc -arch=sm_120 -O3 wmma_01.cu -o wmma_01

#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define CHECK(call)                                                          \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s @ %s:%d\n", cudaGetErrorString(err),    \
              __FILE__, __LINE__);                                           \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// WMMA 对 FP16 支持的三个 shape：16x16x16 / 8x32x16 / 32x8x16（TF32 则是 16x16x8）
constexpr int WM = 16; // M
constexpr int WN = 16; // N
constexpr int WK = 16; // K（单次 mma 的 k 宽度）

// ---------------- 实战 2.1 ----------------
// 一个 warp 算一个 16x16 输出 tile。所有 wmma::* 调用都是 warp 集体操作：
// 32 个线程必须全部走到同一条调用，不允许分支发散。
__global__ void wmma_16x16x16(const __half* A, const __half* B, float* C) {
  // fragment = "寄存器里的矩阵 tile"：整个 warp 合起来覆盖 16x16x16，
  // 但每个线程只持有其中一小撮元素（具体到线程的映射由硬件规定，阶段 4 再挖）。
  // 模板参数：角色 / m, n, k / 数据类型 / [仅 A、B] 源数据内存布局
  wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::row_major> aFrag;
  wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> bFrag;
  wmma::fragment<wmma::accumulator, WM, WN, WK, float> cFrag; // FP32 累加器

  if (threadIdx.x == 0) // 顺带量一下每线程的 fragment 开销（阶段 4 的伏笔）
    // 注意：device 端 printf 不认 %zu，这里转 unsigned 用 %u
    printf("[per-thread fragment size] aFrag=%uB bFrag=%uB cFrag=%uB\n",
           (unsigned)sizeof(aFrag), (unsigned)sizeof(bFrag),
           (unsigned)sizeof(cFrag));

  wmma::fill_fragment(cFrag, 0.0f);           // 累加器清零（只做一次）
  wmma::load_matrix_sync(aFrag, A, WK);        // ldm 单位是"元素数"不是字节！
  wmma::load_matrix_sync(bFrag, B, WK);        // col-major 的 ldm = 行数 K
  wmma::mma_sync(cFrag, aFrag, bFrag, cFrag); // cFrag = aFrag * bFrag + cFrag
  wmma::store_matrix_sync(C, cFrag, WM, wmma::mem_row_major);
}

// ---------------- 实战 2.2 ----------------
// C(16x16) = A(16xK) * B(Kx16)，K 为 16 的倍数
__global__ void wmma_16x16xK(const __half* A, const __half* B, float* C, int K) {
  wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::row_major> aFrag;
  wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::col_major> bFrag;
  wmma::fragment<wmma::accumulator, WM, WN, WK, float> cFrag;

  wmma::fill_fragment(cFrag, 0.0f); // 在 K 循环【外】清零——放进循环里就只剩最后一块了
  for (int k0 = 0; k0 < K; k0 += WK) {
    wmma::load_matrix_sync(aFrag, A + k0, K); // A row-major：沿行前进 k0
    wmma::load_matrix_sync(bFrag, B + k0, K); // B col-major：沿列方向前进 k0
    wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);
  }
  wmma::store_matrix_sync(C, cFrag, WM, wmma::mem_row_major);
}

// ---------------- host 侧：参考实现与校验 ----------------

static void initHalf(__half* h, int n) {
  for (int i = 0; i < n; ++i)
    h[i] = __float2half((float)(rand() * 2.0 / RAND_MAX) - 1.0f); // [-1, 1)
}

// CPU 参考实现：注意它读的必须就是那批 half 值（先舍入到 half 再转 float 参与计算），
// 这样和 Tensor Core 的"FP16 输入、FP32 累加"口径一致
static void refGemm(const __half* A, const __half* B, int K, float* C) {
  for (int m = 0; m < WM; ++m)
    for (int n = 0; n < WN; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k)
        acc += __half2float(A[m * K + k]) * __half2float(B[n * K + k]);
      C[m * WN + n] = acc;
    }
}

static bool verify(const float* got, const float* ref, const char* tag) {
  double maxErr = 0.0;
  for (int i = 0; i < WM * WN; ++i) {
    double e = fabs(got[i] - ref[i]);
    if (e > maxErr) maxErr = e;
  }
  bool ok = maxErr < 1e-2; // FP16 乘积在 FP32 里精确，误差只来自累加顺序，通常 ~1e-4
  printf("%s: %s (max abs err = %g)\n", tag, ok ? "PASS" : "FAIL", maxErr);
  return ok;
}

// 一次完整流程：分配 -> 初始化 -> 上传 -> 跑 kernel -> 下载 -> 对答案
static void runOnce(int K, bool useKLoop) {
  const size_t szA = WM * K * sizeof(__half);
  const size_t szB = K * WN * sizeof(__half);
  const size_t szC = WM * WN * sizeof(float);

  __half *hA = ( __half*)malloc(szA), *hB = (__half*)malloc(szB);
  float  *hC = (float*)malloc(szC),  *ref = (float*)malloc(szC);
  initHalf(hA, WM * K);
  initHalf(hB, K * WN);
  refGemm(hA, hB, K, ref);

  __half *dA, *dB;
  float* dC;
  CHECK(cudaMalloc(&dA, szA));
  CHECK(cudaMalloc(&dB, szB));
  CHECK(cudaMalloc(&dC, szC));
  CHECK(cudaMemcpy(dA, hA, szA, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dB, hB, szB, cudaMemcpyHostToDevice));

  if (useKLoop)
    wmma_16x16xK<<<1, 32>>>(dA, dB, dC, K);       // 2.2
  else
    wmma_16x16x16<<<1, 32>>>(dA, dB, dC);         // 2.1
  CHECK(cudaGetLastError());

  CHECK(cudaMemcpy(hC, dC, szC, cudaMemcpyDeviceToHost));
  char tag[64];
  snprintf(tag, sizeof(tag), "16x16x%d %s", K, useKLoop ? "(K-loop)" : "(single mma)");
  verify(hC, ref, tag);

  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  free(hA); free(hB); free(hC); free(ref);
}

int main() {
  srand(42);
  runOnce(16, false); // 实战 2.1：单次 mma_sync
  runOnce(64, true);  // 实战 2.2：K=64，4 轮循环累加
  return 0;
}
