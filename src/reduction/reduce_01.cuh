#include <cstdint>
#include <cuda_runtime.h>

// ---- 原始版本 (最初的错误尝试, 逐条标注保留) ----
// __global__ void reduce(const float* __restrict__ input, float* output)
// {
//   uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;
//   float data[256];                     // (1) 本地数组是"每线程私有"的, 落在 local
//                                        //     memory (慢); (2) 没初始化就 +=
//   for (uint32_t s = 1; s < 256; s *= 2) {
//     if (tid % 2 == 0)                  // (3) 条件与 s 无关, 应为 tid % (2*s)
//       data[tid] += input[tid+s];       // (4) 用全局 tid 索引私有数组 -> 越界;
//   }                                    //     且部分和从没写回, 树根本没在"长"
//   __syncthreads();                     // (5) __syncthreads 同步不了私有数组
//   output[0] += data[0];                // (6) 所有 block 竞写同一个 output[0]
// }
// 教训: 归约的每一步都是"跨线程交换数据", 私有数组做不到 ——
//       要么上共享内存 (见 reduce_02), 要么把交换交给硬件串行化:

// ---- 能跑的正确版: 每线程把自己的元素原子加到全局和上 ----
// "求和不就是把数一个个加起来嘛" —— 最朴素的第一版, 全靠 atomicAdd 的
// 硬件串行化保证正确。代价: 所有线程在同一个地址上排队, 带宽惨不忍睹
// (见 main1.cpp 表格里它一行的 GB/s)。
// 浮点注意: 加法顺序由硬件决定, 实质是某种串行序, 误差 ~ sqrt(N)*eps,
// 远大于后面树形版本的 ~ log2(N)*eps —— 所以容差单独放宽 (见 main1.cpp)。
__global__ void reduce(const float *__restrict__ input, float *output)
{
  uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  atomicAdd(output, input[i]);
}
