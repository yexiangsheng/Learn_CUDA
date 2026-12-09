// main_transpose.cpp —— transpose 系列的"全量"测试驱动: 一份代码测 transpose_01,
//   transpose_02, ... (手法与 main1.cpp 相同: 同名 kernel 包 namespace 解决
//   重定义, 详见 main1.cpp 头注释; 这里只记 transpose 特有的部分)
//
//   各版本 kernel 同名同签名:
//       __global__ void transpose(const float* input, float* output,
//                                 uint32_t M, uint32_t N)
//   输入 M x N 矩阵, 输出 N x M 转置。
//
//   transpose 是纯搬运负载: 读 M*N 个 float、写 M*N 个 float, 一个算术运算都
//   没有, 所以:
//     - 校验是逐元素精确比对 (bit-exact), 不用容差;
//     - 性能指标是有效带宽 = 2*M*N*sizeof(float) / 时间。
//
//   加新版本三步:
//     1. namespace v0X { #include "transpose_0X.cuh" }  (X 顺延编号)
//     2. launch_v0X: 本版 kernel 的 block 形状和动态共享内存字节数写死在这里
//        (各版对 s_data 的布局假设不同, 见 launch_v01 的注释)
//     3. VERSIONS 表加一行
//
// 运行: make run                     (默认 1024x1024)
//       make run ARGS="2048 4096"    (ARGS = 行数 M, 列数 N)
//       根 Makefile 的 SRCS 要指向本文件: SRCS := main_transpose.cpp transpose_01.cuh
//       测回 reduce 系列时改回:         SRCS := main1.cpp reduce_07.cuh

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "macro.h"  // CHECK 宏 (include/)

// 系统头在上面已全部 include, 嵌进 namespace 的那些 #include 全是空展开。
// 注意 #include 必须单独顶一行: 预处理指令的 # 前面不能有 '{'
namespace v01 {
#include "transpose_01.cuh"
}  // namespace v01
// namespace v02 { #include "transpose_02.cuh" }  // <- 新版本照这样加
// namespace v03 { #include "transpose_03.cuh" }

// ---- 每个版本一个启动器, 统一签名, 存进下面的表里让 main 循环 ----
using LaunchFn = void (*)(const float* in, float* out, uint32_t M, uint32_t N);

static void launch_v01(const float* in, float* out, uint32_t M, uint32_t N)
{
  const dim3 block(32, 32); // 1024 线程, 经典方 tile (读写索引 ty*TILE+tx / tx*TILE+ty 才对齐)
  const dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
  // 动态共享内存大小取决于 kernel 里 s_data 的用法。tile 版
  // s_data[threadIdx.y*blockDim.x+threadIdx.x] 一块装 TILE x TILE 个 float;
  // 若改成整行带暂存 s_data[threadIdx.y*N+col], 这里是 blockDim.y * N 个 float
  const int smem = (int)(block.x * block.y * sizeof(float));
  v01::transpose<<<grid, block, smem>>>(in, out, M, N);
}

// ---- 版本表: main 按表逐个"校验 + 计时" ----
struct Version {
  const char* name;
  LaunchFn    launch;
  const char* note; // 这一版相对上一版改了什么
};

static const Version VERSIONS[] = {
  { "transpose_01", launch_v01,
    "共享内存 tile 版: 全局读写都合并; 但转置读出 s_data[tx*32+ty] 时 32 线程撞同一 bank -> 32-way bank conflict" },
  // 新版本照这样加:
  // { "transpose_02", launch_v02, "..." },
};

int main(int argc, char* argv[])
{
  const uint32_t M = argc > 1 ? atoi(argv[1]) : 1024; // 行数
  const uint32_t N = argc > 2 ? atoi(argv[2]) : 1024; // 列数
  if (M < 1 || N < 1) {
    fprintf(stderr, "M, N 须 >= 1 (ARGS=\"M N\", 默认 1024 1024)\n");
    return 1;
  }
  const size_t numel = (size_t)M * N;
  const int NVERSIONS = (int)(sizeof(VERSIONS) / sizeof(VERSIONS[0]));

  // ---- host: 固定种子的随机输入 + CPU 转置参考 ----
  float* h_in = (float*)malloc(numel * sizeof(float));
  srand(42);
  for (size_t i = 0; i < numel; ++i)
    h_in[i] = rand() / (float)RAND_MAX;

  float* h_ref = (float*)malloc(numel * sizeof(float)); // CPU 转置参考
  for (uint32_t r = 0; r < M; ++r)
    for (uint32_t c = 0; c < N; ++c)
      h_ref[(size_t)c * M + r] = h_in[(size_t)r * N + c];

  // ---- device ----
  float *d_in, *d_out;
  CHECK(cudaMalloc(&d_in, numel * sizeof(float)));
  CHECK(cudaMalloc(&d_out, numel * sizeof(float)));
  CHECK(cudaMemcpy(d_in, h_in, numel * sizeof(float), cudaMemcpyHostToDevice));
  float* h_out = (float*)malloc(numel * sizeof(float));

  cudaEvent_t beg, end;
  CHECK(cudaEventCreate(&beg));
  CHECK(cudaEventCreate(&end));
  const int REPEAT = 100;

  printf("M = %u, N = %u (读 %.1f MB, 写 %.1f MB)\n\n",
      M, N, numel * 4.0 / 1024 / 1024, numel * 4.0 / 1024 / 1024);
  printf("%-12s %11s %10s %10s   %s\n",
      "version", "mismatch", "ms/iter", "GB/s", "result");
  printf("--------------------------------------------------------------\n");

  int nfail = 0; // 各版本失败数 (决定退出码)
  for (int v = 0; v < NVERSIONS; ++v)
  {
    const Version& ver = VERSIONS[v];

    // ---- 校验: 转置是纯覆盖写, 不用先清零 ----
    ver.launch(d_in, d_out, M, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_out, d_out, numel * sizeof(float), cudaMemcpyDeviceToHost));

    size_t mismatches = 0;
    for (size_t i = 0; i < numel; ++i)
      if (h_out[i] != h_ref[i]) ++mismatches;
    if (mismatches != 0) ++nfail;

    // ---- 计时: 校验那次启动已经预热, 这里取 REPEAT 次平均 ----
    CHECK(cudaEventRecord(beg));
    for (int r = 0; r < REPEAT; ++r)
      ver.launch(d_in, d_out, M, N);
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, beg, end));
    ms /= REPEAT;

    // 纯搬运: 读 numel + 写 numel 个 float -> 有效带宽
    const double bytes = 2.0 * numel * sizeof(float);
    printf("%-12s %11zu %10.4f %10.2f   %s\n",
        ver.name, mismatches, ms, bytes / (ms * 1e6),
        mismatches == 0 ? "[OK]" : "[FAIL]");
  }

  printf("\n各版本相对上一版改了什么:\n");
  for (int v = 0; v < NVERSIONS; ++v)
    printf("  %-12s %s\n", VERSIONS[v].name, VERSIONS[v].note);

  if (nfail == 0)
    printf("\n[OK]   全部 %d 个版本通过\n", NVERSIONS);
  else
    printf("\n[FAIL] 有 %d 个版本没过\n", nfail);

  CHECK(cudaFree(d_in));
  CHECK(cudaFree(d_out));
  free(h_in);
  free(h_ref);
  free(h_out);
  return nfail ? 1 : 0;
}
