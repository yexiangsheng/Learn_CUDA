#ifndef __VEC_ADD_01__
#define __VEC_ADD_01__

__global__ void vec_add(const float* __restrict__ arr, float output, int size){
  int i = blockDim.x * blockIdx.x + threadIdx.x;

  if(i < N){
  }
}

#endif
