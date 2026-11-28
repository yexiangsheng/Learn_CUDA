#ifndef __MM_02__
#define __MM_02__

__global__ void mm(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K){
  extern __shared__ float s_A[][]; // dynamic shared memory of A
  extern __shared__ float s_B[][]; // dynamic shared memory of B

  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;

  float sum = 0.0f;

  for(int t=0;t<K;t++)
  {

  }

  if(row < M && col < N)
  {

    for(int i=0;i<K;i++){
      sum += A[row*K+K] * B[k*N+col];
    }
    C[row*N+col] = sum;
  }


}

#endif
