#ifndef __MM_01__
#define __MM_01__

__global__ void mm(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K){
  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;

  if(row < M && col < N)
  {
    float sum = 0.0f;
    for(int i=0;i<K;i++){
      sum += A[row*K+K] * B[k*N+col];
    }
    C[row*N+col] = sum;
  }


}

#endif
