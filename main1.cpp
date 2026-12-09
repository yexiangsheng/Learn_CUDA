// main1.cpp —— reduce 系列的"全量"测试驱动: 一份代码测 reduce_01 ~ reduce_07,
//   不用一个 kernel 配一个 main。
//
//   麻烦在: 六个 .cuh 里的 kernel 都叫 reduce() —— v01~v03 签名完全相同,
//   v04/v05 连模板签名 (template<const int blockSize>) 都相同, 全部 #include
//   进一个编译单元必然重定义。解决: 每个版本包进自己的 namespace:
//       namespace v01 { #include "reduce_01.cuh" }   ...
//   启动时写 v02::reduce / v04::reduce<256>。
//   各 .cuh 开头的 <cstdint>/<cuda_runtime.h> 有 include guard, 嵌在 namespace
//   里只会空展开 —— 前提是本文件先把系统头全 include 完 (下面就是这么排的)。
//
//   七个版本的脉络 (Mark Harris 的经典归约优化路线):
//     01  最朴素的正确版: 每线程一个 atomicAdd —— 靠硬件串行化保证正确,
//         代价是所有线程在同一个地址上排队 (原先那个用未初始化本地数组的
//         错误尝试, 逐条标注后以注释保留在 reduce_01.cuh 里当反面教材)
//     02  共享内存 + 交错寻址: if (tid % (2s) == 0) —— 分支发散
//     03  共享内存 + 步长寻址: idx = tid * 2s —— 发发散了, 换来 bank conflict
//     04  顺序寻址: s 从 blockDim/2 往下折半, 线程永远连续
//     05  装载时先加一份: 每线程吃 2 个元素, 全局带宽压力减半
//     06  05 + 尾部 warp 展开: template blockSize + warpReduce
//     07  级联收官: 每线程 K=v07::K 个元素 (05 的 2 推广) + 4 路 ILP 累加器;
//         收尾换 __shfl_down_sync —— volatile 退役, threads<=32 也不用 smem 翻倍
//
//   模板版本 (04~06) 的 blockSize 是编译期常量 (kernel 里 if (blockSize >= 512)
//   这类分支才能按块大小裁剪), host 端得像 CUDA Sample (reduction.cpp) 那样用
//   switch 把"运行时的 threads"派发成"编译期的模板实参", 见 DISPATCH_REDUCE。
//
// 运行: make run                      (默认 N=1048576, threads=256)
//       make run ARGS="1048576 512"   (threads: 2~512 的 2 的幂, N >= 2*threads)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>

#include "macro.h"  // CHECK 宏 (include/)

// 系统头在上面已全部 include, 嵌进 namespace 的那些 #include 全是空展开。
// 注意 #include 必须单独顶一行: 预处理指令的 # 前面不能有 '{'
namespace v01 {
#include "reduce_01.cuh"
}  // namespace v01
namespace v02 {
#include "reduce_02.cuh"
}  // namespace v02
namespace v03 {
#include "reduce_03.cuh"
}  // namespace v03
namespace v04 {
#include "reduce_04.cuh"
}  // namespace v04
namespace v05 {
#include "reduce_05.cuh"
}  // namespace v05
namespace v06 {
#include "reduce_06.cuh"
}  // namespace v06
namespace v07 {
#include "reduce_07.cuh"
}  // namespace v07

// ---- 每个版本一个启动器, 统一签名, 存进下面的表里让 main 循环 ----
using LaunchFn = void (*)(int blocks, int threads, float* in, float* out);

// v01: 每线程一个 atomicAdd —— 不用共享内存 (smem 传 0), 不用模板派发
static void launch_v01(int blocks, int threads, float* in, float* out)
{
  v01::reduce<<<blocks, threads, 0>>>(in, out);
}

// v02/v03: 非模板, 任意线程数直接启动; 动态共享内存给 extern __shared__ s_data[]
static void launch_v02(int blocks, int threads, float* in, float* out)
{
  v02::reduce<<<blocks, threads, threads * sizeof(float)>>>(in, out);
}

static void launch_v03(int blocks, int threads, float* in, float* out)
{
  v03::reduce<<<blocks, threads, threads * sizeof(float)>>>(in, out);
}

// 模板版本共用的 dispatch: 把"运行时的 threads"派发成"编译期的模板实参"
// (CUDA Sample reduction.cpp 的经典写法)。三个模板版本结构一模一样, 用宏把
// 命名空间参数化, 免得同一张 switch 抄三遍。调用方须有 blocks/threads/smem/
// in/out 这几个名字在作用域里。
#define DISPATCH_REDUCE(NS)                                                   \
  do {                                                                        \
    switch (threads) {                                                        \
    case 512: NS::reduce<512><<<blocks, threads, smem>>>(in, out); break;     \
    case 256: NS::reduce<256><<<blocks, threads, smem>>>(in, out); break;     \
    case 128: NS::reduce<128><<<blocks, threads, smem>>>(in, out); break;     \
    case  64: NS::reduce< 64><<<blocks, threads, smem>>>(in, out); break;     \
    case  32: NS::reduce< 32><<<blocks, threads, smem>>>(in, out); break;     \
    case  16: NS::reduce< 16><<<blocks, threads, smem>>>(in, out); break;     \
    case   8: NS::reduce<  8><<<blocks, threads, smem>>>(in, out); break;     \
    case   4: NS::reduce<  4><<<blocks, threads, smem>>>(in, out); break;     \
    case   2: NS::reduce<  2><<<blocks, threads, smem>>>(in, out); break;     \
    case   1: NS::reduce<  1><<<blocks, threads, smem>>>(in, out); break;     \
    default:                                                                  \
      fprintf(stderr, "%s: threads = %d 没有对应模板实例 (须为 2 的幂)\n",     \
              #NS, threads);                                                  \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

static void launch_v04(int blocks, int threads, float* in, float* out)
{
  const int smem = threads * sizeof(float);
  DISPATCH_REDUCE(v04);
}

// v05: 每线程吃 2 个元素 (blocks 由 main 按 2*threads 算好), 共享内存不变
static void launch_v05(int blocks, int threads, float* in, float* out)
{
  const int smem = threads * sizeof(float);
  DISPATCH_REDUCE(v05);
}

// v06: threads <= 32 时 warpReduce 会摸到 s_data[tid+32], 共享内存翻倍防越界
//      (CUDA Sample 同款处理)
static void launch_v06(int blocks, int threads, float* in, float* out)
{
  const int smem = (threads <= 32) ? 2 * threads * sizeof(float)
                                   : threads * sizeof(float);
  DISPATCH_REDUCE(v06);
}

// v07: 纯 shuffle 收尾 —— s=32 那步折进 __shfl_down_sync, 不再摸
//      s_data[tid+32], 所以 threads<=32 也不需要 v06 那样把共享内存翻倍
static void launch_v07(int blocks, int threads, float* in, float* out)
{
  const int smem = threads * sizeof(float);
  DISPATCH_REDUCE(v07);
}

// ---- 版本表: main 按表逐个"校验 + 计时" ----
struct Version {
  const char* name;
  LaunchFn    launch;
  int         elems_per_thread; // 每线程消耗的输入元素数 (v05/06 是 2)
  double      tol;              // 相对容差 (v01 放宽, 原因见下)
  const char* note;             // 这一版相对上一版改了什么
};

// v01 的容差放宽到 1e-3: atomicAdd 实质是"硬件定的某种串行序"浮点累加,
// 误差 ~ sqrt(N)*eps (N=1M 时 ~1e-5 量级); 后面的树形版本按树序加,
// 误差 ~ log2(N)*eps (1e-9 量级) —— 表格的 rel err 列会直观显示这个差别。
static const Version VERSIONS[7] = {
  { "reduce_01", launch_v01, 1, 1e-3,
    "每线程一个 atomicAdd: 最朴素的正确版, 所有线程在同一个地址上串行排队" },
  { "reduce_02", launch_v02, 1, 1e-4,
    "共享内存 + 交错寻址 (tid % 2s == 0): 分支发散" },
  { "reduce_03", launch_v03, 1, 1e-4,
    "共享内存 + 步长寻址 (idx = tid*2s): 发发散了, 但换来 bank conflict" },
  { "reduce_04", launch_v04, 1, 1e-4,
    "顺序寻址 (s 从 blockDim/2 折半): 发散和冲突都消灭" },
  { "reduce_05", launch_v05, 2, 1e-4,
    "装载时先加一份: 每线程 2 个元素, 全局带宽压力减半" },
  { "reduce_06", launch_v06, 2, 1e-4,
    "05 + 尾部 warp 展开 (template blockSize + warpReduce)" },
  { "reduce_07", launch_v07, (int)v07::K, 1e-4,
    "级联: 每线程 K=8 个元素 + 4 路 ILP 累加器; shuffle 收尾 (volatile 与 smem 翻倍退役)" },
};

int main(int argc, char* argv[])
{
  const int N = argc > 1 ? atoi(argv[1]) : (1 << 20); // 元素个数
  const int THREADS = argc > 2 ? atoi(argv[2]) : 256; // 单 block 线程数

  // blocks = N / (elems_per_thread * threads) 要 >= 1: N 的下限取决于
  // 版本表里最"贪吃"的版本(目前是 v07 的 K)
  int maxEPT = 1;
  for (const Version& ver : VERSIONS)
    if (ver.elems_per_thread > maxEPT) maxEPT = ver.elems_per_thread;
  if (N < maxEPT * THREADS) {
    fprintf(stderr, "N = %d 太小: 要 N >= maxEPT*threads = %d\n", N, maxEPT * THREADS);
    return 1;
  }
  // 模板版本的 switch 只实例化 2 的幂; v03 在 threads=1 时 s_data[1] 会越界
  if (THREADS < 2 || THREADS > 512 || (THREADS & (THREADS - 1)) != 0) {
    fprintf(stderr, "threads = %d: 须为 2~512 的 2 的幂\n", THREADS);
    return 1;
  }

  // ---- host: 固定种子的 [0,1) 随机输入 ----
  float* h_in = (float*)malloc(N * sizeof(float));
  srand(42);
  for (int i = 0; i < N; ++i)
    h_in[i] = rand() / (float)RAND_MAX;

  // CPU 参考答案用 double 累加: 参考值自己不能先带误差
  double ref = 0.0;
  for (int i = 0; i < N; ++i)
    ref += h_in[i];

  // ---- device: 输出按最大块数开 (v01~v04 要 N/THREADS 个, v05/06 减半) ----
  const int maxBlocks = N / THREADS;
  float* h_out = (float*)malloc(maxBlocks * sizeof(float));
  float *d_in, *d_out;
  CHECK(cudaMalloc(&d_in, N * sizeof(float)));
  CHECK(cudaMalloc(&d_out, maxBlocks * sizeof(float)));
  CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

  cudaEvent_t beg, end;
  CHECK(cudaEventCreate(&beg));
  CHECK(cudaEventCreate(&end));
  const int REPEAT = 100;

  printf("N = %d (%.1f MB), threads/block = %d\n\n",
      N, N * 4.0 / 1024 / 1024, THREADS);
  printf("%-10s %7s %11s %10s %10s   %s\n",
      "version", "blocks", "rel err", "ms/iter", "GB/s", "result");
  printf("------------------------------------------------------------------------\n");

  int nfail = 0; // 七个版本的失败数 (决定退出码)
  for (int v = 0; v < 7; ++v)
  {
    const Version& ver = VERSIONS[v];
    const int threads = THREADS;
    const int blocks = N / (ver.elems_per_thread * THREADS);
    const long long covered = (long long)blocks * ver.elems_per_thread * threads;

    // ---- 校验 ----
    CHECK(cudaMemset(d_out, 0, blocks * sizeof(float))); // v01 的 atomicAdd 是累加式, 必须先清零
    ver.launch(blocks, threads, d_in, d_out);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_out, d_out, blocks * sizeof(float), cudaMemcpyDeviceToHost));

    // 每块部分和折叠成全局和; 没被 GPU 覆盖的尾巴 (v01 只吃一小口) CPU 补
    double gpu_sum = 0.0;
    for (int b = 0; b < blocks; ++b)
      gpu_sum += h_out[b];
    for (long long k = covered; k < N; ++k)
      gpu_sum += h_in[k];

    const double diff = fabs(gpu_sum - ref);
    // 判定写成 "<= 容差": 若结果读出 NaN, NaN 参与的大小比较全是 false,
    // 只有这种写法能稳定地把 NaN 判 FAIL (旧的错误 v01 真读出过 NaN)
    const bool ok = diff <= ver.tol * fmax(fabs(ref), 1.0);
    const double rel_err = (ref != 0.0) ? diff / fabs(ref) : diff;
    if (!ok) ++nfail;

    // ---- 计时: 校验那次启动已经预热, 这里取 REPEAT 次平均 ----
    CHECK(cudaEventRecord(beg));
    for (int r = 0; r < REPEAT; ++r)
      ver.launch(blocks, threads, d_in, d_out);
    CHECK(cudaEventRecord(end));
    CHECK(cudaEventSynchronize(end));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, beg, end));
    ms /= REPEAT;

    // 纯搬运型负载: 读 covered 个 float, 写 blocks 个部分和 -> 有效带宽
    const double bytes = (double)(covered + blocks) * sizeof(float);
    printf("%-10s %7d %11.3e %10.4f %10.2f   %s\n",
        ver.name, blocks, rel_err, ms, bytes / (ms * 1e6),
        ok ? "[OK]" : "[FAIL]");
  }

  printf("\n各版本相对上一版改了什么:\n");
  for (int v = 0; v < 7; ++v)
    printf("  %-10s %s\n", VERSIONS[v].name, VERSIONS[v].note);

  if (nfail == 0)
    printf("\n[OK]   reduce_01 ~ reduce_07 全部通过\n");
  else
    printf("\n[FAIL] 有 %d 个版本没过\n", nfail);

  CHECK(cudaFree(d_in));
  CHECK(cudaFree(d_out));
  free(h_in);
  free(h_out);
  return nfail ? 1 : 0;
}
