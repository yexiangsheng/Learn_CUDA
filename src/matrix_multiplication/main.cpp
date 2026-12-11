// main.cpp —— matrix multiplication 系列的"全量"测试驱动: 一份代码测 naive.cuh
//   的 sgemm_01、mm_03.cuh 的 tile 版, 以后 GMem Coalescing / SMEM Caching /
//   1D Blocking / 2D Blocking / ... (README 的路线图) 每写完一个就挂进
//   VERSIONS 表 (手法同 main1.cpp / main_transpose.cpp, 详见那两个文件的头
//   注释; 这里只记 GEMM 特有的部分)。
//
//   与 reduce/transpose 系列不同, 这里的 kernel 名与签名各不相同:
//       __global__ void sgemm_01(..., int M, int N, int K, float alpha, float beta)
//       __global__ void mm(..., int M, int N, int K)
//   不会撞名, 所以不用 namespace 包, 直接 #include; 各版的差异 (block 形状、
//   alpha/beta 取值) 在启动器里抹平, 统一成同一个 LaunchFn 进版本表。
//
//   测试约定: C(MxN) = A(MxK) * B(KxN), 行主序。sgemm_01 的 alpha/beta 固定
//   取 1/0, 只测纯乘路径 (beta=0 时 kernel 仍会读 C[row*N+col], 所以每轮校
//   验前先把 d_C 清零, 免得垃圾值里混进 inf/NaN 被 0*NaN 带进结果)。
//
//   GEMM 是计算型负载: 2*M*N*K FLOPs, 数据只有 O(MN+MK+KN) 字节, 所以:
//     - 性能指标是 TFLOPS = 2*M*N*K / 时间 (不是带宽);
//     - 校验用相对容差: float 顺序累加 K 次, 误差 ~ sqrt(K)*eps 量级;
//       CPU 参考用 double 累加, 参考值自己不能先带误差。
//
//   加新版本三步:
//     1. #include "xxx.cuh"
//     2. launch_xxx: block 形状 / 动态共享内存字节数 / alpha-beta 写死在启动器里
//     3. VERSIONS 表加一行
//
// 运行: make run                     (默认全量, 512x512x512)
//       make run ARGS="1024 1024 1024"
//       make run ARGS="mm_03 1024 1024 1024"    (只测 mm_03)
//       make run ARGS="naive 512 512 512 1"   (只测 naive, 计时 1 次)
//   ncu 单核分析: 第 1 个参数传版本名, 一次只跑一个 kernel (见 Makefile 的
//   ncu target):
//       make ncu ARGS="mm_03 1024 1024 1024 1"
//       根 Makefile 的 SRCS 要指向本文件 (路径限定, 与根目录 reduce 用的
//       main.cpp 区分):
//         SRCS := src/matrix_multiplication/main.cpp naive.cuh mm_03.cuh

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "macro.h" // CHECK 宏 (include/)

#include "01_naive.cuh"
#include "02_gemm_coalescing.cuh"
#include "03_smem_cache_blocking.cuh"
#include "04_1D_blocktiling.cuh"
#include "05_2D_blocktiling.cuh"
#include "06_vertorize.cuh"
// #include "mm_03.cuh"  // <- 暂时移除, 需要时取消注释并把表项/启动器一起恢复
// #include "global_memory_coalescing.cuh"  // <- 还没写完 (内层用了未定义的
//   k、tile 搬运循环体是空的), 写完再挂进表里

// ---- 每个版本一个启动器, 统一签名, 存进下面的表里让 main 循环 ----
using LaunchFn = void (*)(const float* A, const float* B, float* C,
    int M, int N, int K);

// sgemm_01: 最朴素的每线程一输出。16x16 = 256 线程的经典方 block;
// alpha/beta 固定 1/0 (见文件头注释)
static void launch_naive(const float* A, const float* B, float* C,
    int M, int N, int K)
{
  const dim3 block(16, 16);
  const dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  sgemm_01<<<grid, block>>>(A, B, C, M, N, K, 1.0f, 0.0f);
}

// sgemm_02: 占位版本, 目前实现与 sgemm_01 逐字相同, 全局读合并还没做
// (A 的行读本来就连续, 待优化的是 B 的 stride-N 列访问); block 形状同 naive
static void launch_gemm_coalescing(const float* A, const float* B, float* C,
    int M, int N, int K)
{
  const dim3 block(16, 16);
  const dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  sgemm_02<<<grid, block>>>(A, B, C, M, N, K, 1.0f, 0.0f);
}

// sgemm_03: BLOCKSIZE x BLOCKSIZE 的 tile 先搬 shared 再算点积。block 是 1D
// 的 BLOCKSIZE^2 个线程 (threadIdx.x 折成 tile 内行/列), 静态共享内存不用传
// smem; 模板参数在启动器里写死 16 (256 线程/block, 与 naive/02 同规模)
static void launch_smem(const float* A, const float* B, float* C,
    int M, int N, int K)
{
  constexpr uint32_t BLOCK = 16;
  const dim3 block(BLOCK * BLOCK);
  const dim3 grid((N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);
  sgemm_03<BLOCK><<<grid, block>>>(A, B, C, M, N, K, 1.0f, 0.0f);
}

// sgemm_04: 1D block tiling。block 是 1D 的 BM*BN/TM 个线程: 每个线程负责
// tile 内一列竖条, 算 TM 个输出元素 (点积循环里 Bs 值存寄存器复用 TM 次)。
// 模板参数受 kernel 里的 assert 约束: BM*BK == BN*BK == blockDim.x,
// 即 BK == BN/TM (64/64/8/8 自洽)
static void launch_1d_blocktiling(const float* A, const float* B, float* C,
    int M, int N, int K)
{
  constexpr uint32_t BM = 64, BN = 64, BK = 8, TM = 8;
  const dim3 block(BM * BN / TM);
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  sgemm_04<BM, BN, BK, TM><<<grid, block>>>(A, B, C, M, N, K, 1.0f, 0.0f);
}

// sgemm_05: 2D block tiling。block 是 1D 的 BM*BN/(TM*TN) 个线程: 每个线程
// 负责 tile 内 TMxTN 的一小块, A/B 各用一套搬运索引 (strideA/strideB) 协作搬
// 进 shared, 点积循环里 A/B 值都先入寄存器做 64 次 FMA。模板参数受 kernel 里
// 的 assert 约束: numThreadBlocktile == blockDim.x (64/64/8/8/8 自洽)
static void launch_2d_blocktiling(const float* A, const float* B, float* C,
    int M, int N, int K)
{
  constexpr uint32_t BM = 64, BN = 64, BK = 8, TM = 8, TN = 8;
  const dim3 block(BM * BN / (TM * TN));
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  sgemm_05<BM, BN, BK, TM, TN><<<grid, block>>>(A, B, C, M, N, K, 1.0f, 0.0f);
}

// sgemm_06: 2D block tiling + float4 向量化搬运。A/B tile 搬运、C 写回都是
// float4 (搬运指令数 /4); A 存 shared 时转置成 As[k][m] 布局, 计算阶段读
// As/Bs 都 stride-1 无 bank conflict。模板参数同 05 的 assert:
// numThreadBlocktile == blockDim.x (64/64/8/8/8 自洽); 另需 BK/BN/TN 是 4 的
// 倍数 (float4 对齐)
static void launch_vectorize(const float* A, const float* B, float* C,
    int M, int N, int K)
{
  constexpr uint32_t BM = 64, BN = 64, BK = 8, TM = 8, TN = 8;
  const dim3 block(BM * BN / (TM * TN));
  const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  sgemm_06<BM, BN, BK, TM, TN><<<grid, block>>>(A, B, C, M, N, K, 1.0f, 0.0f);
}

// mm_03: 共享内存 tile 版。TILE 是 .cuh 里的编译期常量 32, block 必须跟着
// 是 32x32, 不然搬运阶段的索引对不上; 静态共享内存, 启动时不用传 smem
// (暂时移除, 与上面的 include 一起取消注释即可恢复)
// static void launch_mm03(const float* A, const float* B, float* C,
//     int M, int N, int K)
// {
//   const dim3 block(32, 32);
//   const dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
//   mm<<<grid, block>>>(A, B, C, M, N, K);
// }

// ---- 版本表: main 按表逐个"校验 + 计时" ----
struct Version {
  const char* name;
  LaunchFn launch;
  double tol;       // 相对容差 (vs CPU double 参考)
  const char* note; // 这一版相对上一版改了什么
};

static const Version VERSIONS[] = {
  { "naive", launch_naive, 1e-4,
      "每线程算一个 C 元素: K 次乘加全部直吃全局内存, A/B 的读都跨行 stride, 缓存行大量浪费" },
  { "gemm_coalescing", launch_gemm_coalescing, 1e-4,
      "占位: 当前与 naive 逐字相同, 尚未实现全局读合并 (待优化 B 的 stride-N 列访问)" },
  { "smem", launch_smem, 1e-4,
      "16x16 tile 先搬 shared 再算点积: 计算全吃 shared, 但搬运阶段 B 按 stride-N 读" },
  { "blocktiling_1d", launch_1d_blocktiling, 1e-4,
      "64x64 tile + 每线程算 TM=8 个元素 (竖条): Bs 值寄存器复用 8 次, 搬运时 B 也合并读; 注意无边界守卫, 需 M/N 被 64、K 被 8 整除" },
  { "blocktiling_2d", launch_2d_blocktiling, 1e-4,
      "64x64 tile + 每线程算 TMxTN=8x8 个元素: A/B 各用一套搬运索引协作进 shared, 计算阶段 A/B 值都入寄存器; 需 M/N 被 64、K 被 8 整除" },
  { "vectorize", launch_vectorize, 1e-4,
      "blocktiling_2d + float4 向量化: A/B 搬运、C 写回全用 float4 (搬运指令 /4), A 存 shared 转置让计算读 stride-1 无 bank conflict; 需 M/N 被 64、K 被 8 整除" },
  // { "mm_03", launch_mm03, 1e-4,   // <- 暂时移除
  //     "32x32 tile 先搬进共享内存: 计算阶段全吃 shared; 但搬运时 B 按 stride-N 读, 全局读不合并" },
  // 新版本照这样加:
  // { "gmem_coalescing", launch_gmem, 1e-4, "..." },
};

int main(int argc, char* argv[])
{
  // 第 1 个参数若不是数字, 当作版本选择器: 只测这一个 kernel。
  // ncu 单核分析就靠它 —— 全程只有目标 kernel (+ 一次 memset/拷贝) 被启动,
  // 不用在报告里两个 kernel 混在一起, 也不用 -k 过滤
  int sel = -1; // -1 = 全量
  int argShift = 1;
  if (argc > 1 && !isdigit((unsigned char)argv[1][0])) {
    const int nver = (int)(sizeof(VERSIONS) / sizeof(VERSIONS[0]));
    for (int v = 0; v < nver; ++v)
      if (strcmp(argv[1], VERSIONS[v].name) == 0)
        sel = v;
    if (sel < 0) {
      fprintf(stderr, "未知版本名 '%s', 可用:", argv[1]);
      for (int v = 0; v < nver; ++v)
        fprintf(stderr, " %s", VERSIONS[v].name);
      fprintf(stderr, "\n");
      return 1;
    }
    argShift = 2;
  }
  const int M = argc > argShift ? atoi(argv[argShift]) : 512;              // A 的行数
  const int N = argc > argShift + 1 ? atoi(argv[argShift + 1]) : 512;      // B 的列数
  const int K = argc > argShift + 2 ? atoi(argv[argShift + 2]) : 512;      // 内维长度
  const int REPEAT = argc > argShift + 3 ? atoi(argv[argShift + 3]) : 100; // 计时次数 (ncu 下传 1)
  if (M < 1 || N < 1 || K < 1 || REPEAT < 1) {
    fprintf(stderr, "M, N, K, REPEAT 须 >= 1 ([版本名] M N K [REPEAT], 默认全量 512 512 512 100)\n");
    return 1;
  }
  const size_t numelA = (size_t)M * K;
  const size_t numelB = (size_t)K * N;
  const size_t numelC = (size_t)M * N;
  const int NVERSIONS = (int)(sizeof(VERSIONS) / sizeof(VERSIONS[0]));

  // ---- host: 固定种子的 [0,1) 随机输入 + CPU double 参考 ----
  float* h_A = (float*)malloc(numelA * sizeof(float));
  float* h_B = (float*)malloc(numelB * sizeof(float));
  srand(42);
  for (size_t i = 0; i < numelA; ++i)
    h_A[i] = rand() / (float)RAND_MAX;
  for (size_t i = 0; i < numelB; ++i)
    h_B[i] = rand() / (float)RAND_MAX;

  // CPU 参考答案用 double 累加: 参考值自己不能先带误差。
  // 循环按行主序排 (r 外层, k 次外层, c 内层): B 的 k 行和 C 的 r 行都是
  // stride-1, 512^3 单线程也只要零点几秒
  double* h_ref = (double*)calloc(numelC, sizeof(double));
  for (int r = 0; r < M; ++r)
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < N; ++c)
        h_ref[(size_t)r * N + c] += (double)h_A[(size_t)r * K + k] * h_B[(size_t)k * N + c];

  // ---- device ----
  float *d_A, *d_B, *d_C;
  CHECK(cudaMalloc(&d_A, numelA * sizeof(float)));
  CHECK(cudaMalloc(&d_B, numelB * sizeof(float)));
  CHECK(cudaMalloc(&d_C, numelC * sizeof(float)));
  CHECK(cudaMemcpy(d_A, h_A, numelA * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_B, h_B, numelB * sizeof(float), cudaMemcpyHostToDevice));
  float* h_C = (float*)malloc(numelC * sizeof(float));

  cudaEvent_t beg, end;
  CHECK(cudaEventCreate(&beg));
  CHECK(cudaEventCreate(&end));

  printf("M = %d, N = %d, K = %d  (计算量 %.1f GFLOP, REPEAT = %d)%s\n\n",
      M, N, K, 2.0 * M * N * K / 1e9, REPEAT, sel >= 0 ? "  [单版本]" : "");
  printf("%-12s %11s %10s %10s   %s\n",
      "version", "max rel err", "ms/iter", "TFLOPS", "result");
  printf("--------------------------------------------------------------\n");

  int nfail = 0; // 各版本失败数 (决定退出码)
  for (int v = 0; v < NVERSIONS; ++v) {
    if (sel >= 0 && v != sel)
      continue; // 指定版本名时跳过其余版本
    const Version& ver = VERSIONS[v];

    // ---- 校验: 先清零 d_C (beta=0 时 sgemm_01 仍会读 C, 见文件头注释) ----
    CHECK(cudaMemset(d_C, 0, numelC * sizeof(float)));
    ver.launch(d_A, d_B, d_C, M, N, K);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_C, d_C, numelC * sizeof(float), cudaMemcpyDeviceToHost));

    // 判定写成 "!(diff <= 容差)": 若结果读出 NaN, NaN 参与的大小比较全是
    // false, 只有这种写法能稳定地把 NaN 判 FAIL (main1.cpp 里踩过的坑)
    size_t mismatches = 0;
    double max_diff = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < numelC; ++i) {
      const double diff = fabs((double)h_C[i] - h_ref[i]);
      const double ar = fabs(h_ref[i]);
      if (!(diff <= max_diff))
        max_diff = diff;
      if (!(ar <= max_ref))
        max_ref = ar;
      if (!(diff <= ver.tol * fmax(ar, 1.0)))
        ++mismatches;
    }
    if (mismatches != 0)
      ++nfail;
    const double rel_err = max_diff / fmax(max_ref, 1.0);

    // ---- 计时: 校验那次启动已经预热, 这里取 REPEAT 次平均 ----
    CHECK(cudaEventRecord(beg));
    for (int r = 0; r < REPEAT; ++r)
      ver.launch(d_A, d_B, d_C, M, N, K);
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, beg, end));
    ms /= REPEAT;

    // 计算型负载: 2*M*N*K FLOPs; ms/iter 换算成 TFLOP/s = flops / (ms * 1e9)
    const double flops = 2.0 * M * N * K;
    printf("%-12s %11.3e %10.4f %10.2f   %s\n",
        ver.name, rel_err, ms, flops / (ms * 1e9),
        mismatches == 0 ? "[OK]" : "[FAIL]");
  }

  if (sel < 0) {
    printf("\n各版本相对上一版改了什么:\n");
    for (int v = 0; v < NVERSIONS; ++v)
      printf("  %-12s %s\n", VERSIONS[v].name, VERSIONS[v].note);
  }

  if (nfail == 0)
    printf("\n[OK]   全部 %d 个版本通过\n", sel >= 0 ? 1 : NVERSIONS);
  else
    printf("\n[FAIL] 有 %d 个版本没过\n", nfail);

  CHECK(cudaFree(d_A));
  CHECK(cudaFree(d_B));
  CHECK(cudaFree(d_C));
  free(h_A);
  free(h_B);
  free(h_C);
  free(h_ref);
  return nfail ? 1 : 0;
}
