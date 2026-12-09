#pragma once

__global__ void sgemm_01(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta){
  const uint32_t row = blockDim.y * blockIdx.y + threadIdx.y;
  const uint32_t col = blockDim.x * blockIdx.x + threadIdx.x;

  if(row < M && col < N)
  {
    float sum = 0.0f;
    for(int i=0;i<K;i++){
      sum += A[col*K+i] * B[i*N+row];
    }
    C[col*N+row] = alpha * sum + beta * C[col*N+row];
  }
}

