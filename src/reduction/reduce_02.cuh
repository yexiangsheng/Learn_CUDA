#include <cstdint>
#include <cuda_runtime.h>
#define size 256

__global__ void reduce(const float *__restrict__ input, float *output)
{
  //// ----- version 01 ---------
  //// thread ID in a block
  // uint32_t tid = blockDim.x * blockIdx.x + threadIdx.x;

  //// memory in shared memory
  // extern __shared__ float s_data[];

  //// move data in global mem into shared mem
  // s_data[tid] = input[tid];
  //__syncthreads();
  //// ------ version 01 ---------

  // ------ version 02 --------
  uint32_t tid = threadIdx.x;
  uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  extern __shared__ float s_data[];
  s_data[tid] = input[i];
  __syncthreads();
  // ------ version 02 --------
  // choose v2: shared mem is accessible by all threads in a block.

  // decomposing computation
  for (uint32_t s = 1; s < blockDim.x; s *= 2)
  {
    if (tid % (2 * s) == 0)
    {
      s_data[tid] += s_data[tid + s];
    }
    __syncthreads();
  }

  // write result for this block to global mem
  // must todo: reduce output in CPU or GPU kernel
  if (tid == 0)
  {
    output[blockIdx.x] = s_data[0];
  }
}
