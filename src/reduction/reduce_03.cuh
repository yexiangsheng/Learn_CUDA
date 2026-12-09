#include <cstdint>
#include <cuda_runtime.h>

__global__ void reduce(const float *__restrict__ input, float *output)
{
  // ------ version 02 --------
  uint32_t tid = threadIdx.x;
  uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  extern __shared__ float s_data[];
  s_data[tid] = input[i];
  __syncthreads();
  // ------ version 02 --------

  // decomposing computation
  for (uint32_t s = 1; s < blockDim.x; s *= 2)
  {
    uint32_t idx = tid * 2 * s;
    if (idx < blockDim.x)
    {
      s_data[idx] += s_data[idx + s];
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
