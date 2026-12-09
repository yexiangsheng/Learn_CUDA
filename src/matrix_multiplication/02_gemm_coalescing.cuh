#pragma once

// gloabal mem coalescing
__global__ void sgemm_02(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta){
  const uint32_t row = blockDim.y * blockIdx.y + threadIdx.y;
  const uint32_t col = blockDim.x * blockIdx.x + threadIdx.x;

  if(row < M && col < N)
  {
    float sum = 0.0f;
    for(int i=0;i<K;i++){
      sum += A[row*K+i] * B[i*N+col];
    }
    C[row*N+col] = alpha * sum + beta * C[row*N+col];
  }
}

