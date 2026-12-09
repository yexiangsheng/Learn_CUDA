#include <cstdint>
#include <cuda_runtime.h>

  template<const int blockSize>
__global__ void reduce(const float *__restrict__ input, float *output)
{
  // ------ version 02 --------
  uint32_t tid = threadIdx.x;
  uint32_t i = (blockDim.x*2) * blockIdx.x + threadIdx.x;
  extern __shared__ float s_data[];
  s_data[tid] = input[i] + input[i+blockDim.x];
  __syncthreads();
  // ------ version 02 --------

  // decomposing computation
  for(uint32_t s=blockDim.x/2;s>0;s>>=1){
    if(tid < s){
      s_data[tid] += s_data[tid+s];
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
