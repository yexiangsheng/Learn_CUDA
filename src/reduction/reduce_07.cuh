#include <cstdint>
#include <cuda_runtime.h>

// reduce_07 —— 系列收官: 算法级联 + 4 路 ILP + warp shuffle 收尾。
// 相对 06 的三处升级:
//   1. 级联(05 的 K=2 推广): 每线程串行吃 K 个元素再进树 —— Brent 定理 /
//      algorithm cascading 的落地版, 阶段 A 零同步, load 延迟被 K 个加法摊薄。
//   2. 4 个独立累加器: 每笔 load 在途时其余三路照常推进, 单线程内自带
//      内存级并行, 掩盖全局访问延迟(讲义 "push it even further" 的实践)。
//   3. 树的收尾不再借道共享内存(06 的 volatile 技巧): s=32 折进
//      __shfl_down_sync, warp 0 全程寄存器 —— 顺带消灭 C++20 弃用告警,
//      threads<=32 也不再需要把 smem 翻倍(launch_v06 的补丁退役)。
//
// 下标约定(与 main1.cpp 的版本表对齐): block 拿连续的 blockSize*K 个元素,
// 线程 t 在段内按 stride=blockSize 取数 → 相邻 lane 地址相邻, 合并访问不丢。
// main1.cpp 用 v07::K 算 blocks(N/(K*threads)), 这里改 K 两边自动同步。

constexpr uint32_t K = 8; // 每线程串行累加的元素数: 平台相关, 扫 {4,8,16,32} 找最优
static_assert(K % 4 == 0, "4 路累加器要求 K 是 4 的倍数");

template <uint32_t blockSize>
__global__ void reduce(const float *__restrict__ input, float *output)
{
  const uint32_t tid = threadIdx.x;
  const uint32_t base = blockSize * K * blockIdx.x + threadIdx.x;

  // ---- 阶段 A: 线程内串行归约(级联) ----
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (uint32_t k = 0; k < K; k += 4)
  {
    a0 += input[base + (k + 0) * blockSize];
    a1 += input[base + (k + 1) * blockSize];
    a2 += input[base + (k + 2) * blockSize];
    a3 += input[base + (k + 3) * blockSize];
  }
  const float sum = (a0 + a1) + (a2 + a3);

  // ---- 阶段 B: block 内树形归约 ----
  // 每线程只写一次共享内存: lane 连续 → 天然无 bank conflict。
  extern __shared__ float s_data[];
  s_data[tid] = sum;
  __syncthreads();

  // 跨 warp 的层级靠共享内存 + __syncthreads; if constexpr 让非本块大小的
  // 层级整段编译期裁掉(06 的 runtime if 做不到这一点)。
  if constexpr (blockSize >= 512)
  {
    if (tid < 256)
      s_data[tid] += s_data[tid + 256];
    __syncthreads();
  }
  if constexpr (blockSize >= 256)
  {
    if (tid < 128)
      s_data[tid] += s_data[tid + 128];
    __syncthreads();
  }
  if constexpr (blockSize >= 128)
  {
    if (tid < 64)
      s_data[tid] += s_data[tid + 64];
    __syncthreads();
  }

  // 64 → 1: warp 0 收尾。s=32 这步直接折进 shuffle, 之后全程寄存器。
  if (tid < 32)
  {
    float v = s_data[tid];
    if constexpr (blockSize > 32)
      v += s_data[tid + 32];

    // shuffle 的 mask 必须精确等于"参与这步的 lane": threads < 32 时整个
    // warp 只有一段活跃, 全 1 mask 反而是未定义行为。折半也从实际宽度起步。
    constexpr uint32_t nWarp = (blockSize < 32) ? blockSize : 32;
    constexpr uint32_t mask = (blockSize < 32) ? ((1u << blockSize) - 1u) : 0xffffffffu;
#pragma unroll
    for (uint32_t off = nWarp / 2; off > 0; off >>= 1)
      v += __shfl_down_sync(mask, v, off);

    if (tid == 0)
      output[blockIdx.x] = v;
  }
}
