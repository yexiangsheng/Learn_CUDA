#pragma once


// shared mem coalescing
template<const uint32_t BLOCKSIZE>
__global__ void sgemm_03(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta){
  // the inner-idx row && col that we're accessing in this thread
  const uint32_t inner_idx_row = threadIdx.x / BLOCKSIZE;
  const uint32_t inner_idx_col = threadIdx.x % BLOCKSIZE;

  // the global row && col of this thread's output element (边界判断用)
  const uint32_t row = BLOCKSIZE * blockIdx.y + inner_idx_row;
  const uint32_t col = BLOCKSIZE * blockIdx.x + inner_idx_col;

  // the outer-pointer A, B and C
  A += K * BLOCKSIZE * blockIdx.y;
  B += BLOCKSIZE * blockIdx.x;
  C += BLOCKSIZE * blockIdx.x + BLOCKSIZE * N * blockIdx.y;

  __shared__ float As[BLOCKSIZE*BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE*BLOCKSIZE];

  // sum 必须声明在外层循环外: 每轮 bkIdx 的 tile 点积要累加进同一个 sum
  float sum = 0.0f;

  // outer-loop: stride=BLOCKSIZE
  for(int bkIdx=0;bkIdx<K;bkIdx+=BLOCKSIZE)
  {
    // 边界 tile 越界补 0 (与 mm_03 同款处理)
    As[inner_idx_row* BLOCKSIZE + inner_idx_col] = (row < M && bkIdx + inner_idx_col < K) ? A[inner_idx_row* K + inner_idx_col] : 0.0f;
    Bs[inner_idx_row* BLOCKSIZE + inner_idx_col] = (bkIdx + inner_idx_row < K && col < N) ? B[inner_idx_row* N + inner_idx_col] : 0.0f;

    __syncthreads();
    // goto next block
    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    // inner-loop: stride=1
    //             execute the dotproduct in shared mem
    for(int dotIdx=0;dotIdx<BLOCKSIZE;dotIdx++)
    {
      sum += As[inner_idx_row * BLOCKSIZE + dotIdx] * Bs[dotIdx * BLOCKSIZE + inner_idx_col];
    }
    // need to sync again at the end, to avoid faster threads
    // fetching the next block into the cache before slower threads are done
    __syncthreads();

  }
  if(row < M && col < N)
    C[inner_idx_row * N + inner_idx_col] = alpha * sum + beta * C[inner_idx_row * N + inner_idx_col];

}
