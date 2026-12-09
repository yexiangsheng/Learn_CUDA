// main.cpp —— reduce 系列的测试驱动: 只负责"启动代码"
//   分配显存 / 造数据 / 启动 kernel / 对答案 / 计时。
//   kernel 本体由下面的 #include 引入(单编译单元), 签名改动不用同步任何原型;
//   换测别的 kernel: 只改 Makefile 里的 SRCS 一行(文件名以 -DKERNEL_HDR 注入),
//   本文件不用动 —— 前提: 同系列 kernel 名与签名保持一致(如都叫 reduce)。
//
// 运行: make run                  (默认 N=256, threads=256)
//       make run ARGS="1048576"   (小 N 是启动延迟主导, 大 N 才看得到带宽)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "macro.h"  // CHECK 宏 (include/)
#include KERNEL_HDR // <- 被测 kernel, 文件名由 Makefile 的 SRCS 决定

int main(int argc, char* argv[])
{
  const int N = argc > 1 ? atoi(argv[1]) : 256;       // 元素个数
  const int THREADS = argc > 2 ? atoi(argv[2]) : 256; // 单 block 线程数
  // 启动配置第三个参数: 动态共享内存字节数, 给 extern __shared__ float data[] 用;
  // kernel 暂时不用也不影响
  const int SHARED = THREADS * sizeof(float);

  // ---- host: 固定种子的 [0,1) 随机输入 ----
  float* h_in = (float*)malloc(N * sizeof(float));
  srand(42);
  for (int i = 0; i < N; ++i)
    h_in[i] = rand() / (float)RAND_MAX;

  // CPU 参考答案用 double 累加: 参考值自己不能先带误差
  double ref = 0.0;
  for (int i = 0; i < N; ++i)
    ref += h_in[i];

  // ---- device ----
  float *d_in, *d_out;
  CHECK(cudaMalloc(&d_in, N * sizeof(float)));
  CHECK(cudaMalloc(&d_out, sizeof(float)));
  CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_out, 0, sizeof(float))); // 若 kernel 是累加式的, 需要先清零

  // ---- 启动并校验 ----
  reduce<256><<<1, THREADS, SHARED>>>(d_in, d_out);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  float h_out = 0.0f;
  CHECK(cudaMemcpy(&h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));

  // Benchmark
  const double diff = fabs((double)h_out - ref);
  const double rel_err = (ref != 0.0) ? diff / fabs(ref) : diff;

  printf("N = %d, threads/block = %d\n", N, THREADS);
  printf("cpu ref : %.6f\ngpu out : %.6f\ndiff    : %.3e (rel err %.3e)\n",
      ref, h_out, diff, rel_err);

  if (rel_err > 1e-4) {
    printf("[FAIL] reduce\n");
    return 1;
  }
  printf("[OK]   reduce passed\n");

  // ---- 计时: 上面那次启动已经预热, 这里取 REPEAT 次平均 ----
  cudaEvent_t beg, end;
  CHECK(cudaEventCreate(&beg));
  CHECK(cudaEventCreate(&end));
  const int REPEAT = 100;

  CHECK(cudaEventRecord(beg));
  for (int i = 0; i < REPEAT; ++i)
    reduce<256><<<1, THREADS, SHARED>>>(d_in, d_out);
  CHECK(cudaEventRecord(end));
  CHECK(cudaEventSynchronize(end));
  CHECK(cudaGetLastError());

  float ms;
  CHECK(cudaEventElapsedTime(&ms, beg, end));
  ms /= REPEAT;

  // 归约是纯搬运型负载: 读 N 个 float, 写 1 个 → 有效带宽 = 字节数 / 时间
  const double bytes = (double)N * sizeof(float) + sizeof(float);
  printf("time    : %.4f ms/iter, %.2f GB/s\n", ms, bytes / (ms * 1e6));

  CHECK(cudaFree(d_in));
  CHECK(cudaFree(d_out));
  free(h_in);
  return 0;
}
