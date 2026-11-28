#ifndef __MM_03__
#define __MM_03__

#define TILE 32

__global__ void mm(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K){
  __shared__ float sA[TILE][TILE];
  __shared__ float sB[TILE][TILE];

  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;

  float sum = 0.0f;
  int numTiles = (K + TILE - 1) / TILE;

  for(int t = 0; t < numTiles; t++){
    // 搬运阶段:每个线程搬 1 个 A 元素 + 1 个 B 元素,越界补 0
    int aCol = t * TILE + threadIdx.x;
    int bRow = t * TILE + threadIdx.y;
    sA[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
    sB[threadIdx.y][threadIdx.x] = (col < N && bRow < K) ? B[bRow * N + col] : 0.0f;

    __syncthreads();

    // 计算阶段:一个 32x32 小块乘,2*TILE^3 FLOPs 全部来自 shared
    #pragma unroll
    for(int i = 0; i < TILE; i++){
      sum += sA[threadIdx.y][i] * sB[i][threadIdx.x];
    }

    __syncthreads();
  }

  if(row < M && col < N)
    C[row * N + col] = sum;
}

#endif
