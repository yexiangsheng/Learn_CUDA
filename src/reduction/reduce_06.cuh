#include <cstdint>
#include <cuda_runtime.h>

  template <uint32_t blockSize>
__device__ __forceinline__ void warpReduce(volatile float *s_data, uint32_t tid)
{
  // volatile 复合赋值 (+=) 在 C++20 起弃用, 拆成 读+写 两步, 语义不变:
  // 两次 volatile 读 + 一次 volatile 写, 顺序保证和原来完全一致。
  if (blockSize >= 64)
    s_data[tid] = s_data[tid] + s_data[tid + 32];
  if (blockSize >= 32)
    s_data[tid] = s_data[tid] + s_data[tid + 16];
  if (blockSize >= 16)
    s_data[tid] = s_data[tid] + s_data[tid + 8];
  if (blockSize >= 8)
    s_data[tid] = s_data[tid] + s_data[tid + 4];
  if (blockSize >= 4)
    s_data[tid] = s_data[tid] + s_data[tid + 2];
  if (blockSize >= 2)
    s_data[tid] = s_data[tid] + s_data[tid + 1];
}

  template <uint32_t blockSize>
__global__ void reduce(const float *__restrict__ input, float *output)
{
  // ------ version 02 --------
  uint32_t tid = threadIdx.x;
  uint32_t i = (blockDim.x * 2) * blockIdx.x + threadIdx.x;
  extern __shared__ float s_data[];
  s_data[tid] = input[i] + input[i + blockDim.x];
  __syncthreads();
  // ------ version 02 --------

  // decomposing computation: 展开版 (reduce5)。
  // 注意不能和"for(s=blockDim.x/2;s>32)"的循环版并存: 循环先把 s_data 折到 64,
  // 展开段再把过期的 s_data[tid+128/256] 加回来, 结果会成倍偏大。
  if constexpr (blockSize >= 512)
  {
    if (tid < 256)
    {
      s_data[tid] += s_data[tid + 256];
    }
    __syncthreads();
  }
  if constexpr (blockSize >= 256)
  {
    if (tid < 128)
    {
      s_data[tid] += s_data[tid + 128];
    }
    __syncthreads();
  }
  if constexpr (blockSize >= 128)
  {
    if (tid < 64)
    {
      s_data[tid] += s_data[tid + 64];
    }
    __syncthreads();
  }
  // must todo: reduce output in CPU or GPU kernel
  if (tid < 32)
  {
    warpReduce<blockSize>(s_data, tid);
  }

  // write result for this block to global mem
  if (tid == 0)
  {
    output[blockIdx.x] = s_data[0];
  }
}
