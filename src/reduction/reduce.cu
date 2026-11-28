#ifndef __REDUCE__01__
#define __REDUCE__01__

__global__ void reduce(const float* __restrict__ input, float output, ont size){
  int i = blockDim.x * blockIdx.x + threadIdx.x;

  if(i < size){
    for(int ){
    }
  }
}

#endif
