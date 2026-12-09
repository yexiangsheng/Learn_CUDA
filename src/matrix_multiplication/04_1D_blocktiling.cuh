#pragma once

#include <assert.h> // 设备端 assert (BM*BK == BN*BK == blockDim.x 的约束检查)

// 1D block tiling: 每线程算 TM 个输出元素 (tile 内同列竖条), 搬运与计算用两套索引
template<const uint32_t BM,const uint32_t BN,const uint32_t BK,const uint32_t TM>
__global__ void sgemm_04(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta){
  // the inner-idx row && col that we're accessing in this thread
  const uint32_t inner_A_row = threadIdx.x / BK;
  const uint32_t inner_A_col = threadIdx.x % BK;
  const uint32_t inner_B_row = threadIdx.x / BN;
  const uint32_t inner_B_col = threadIdx.x % BN;
  const uint32_t inner_C_row = threadIdx.x / BN;
  const uint32_t inner_C_col = threadIdx.x % BN;

  // the outer-pointer A, B and C
  A += K * BM * blockIdx.y;
  B += BN * blockIdx.x;
  C += BN * blockIdx.x + BM * N * blockIdx.y;

  __shared__ float As[BM*BK];
  __shared__ float Bs[BK*BN];
  // allocate thread-local cache for results in regsterfile.
  float threadResults[TM] = {0.0};

  // BLOCKSIZE must equal to blockDim
  assert(BM*BK == blockDim.x);
  assert(BN*BK == blockDim.x);

  // outer-loop: stride=BK
  for(int bkIdx=0; bkIdx<K; bkIdx+=BK)
  {
    As[inner_A_row * BK + inner_A_col] = A[inner_A_row * K + inner_A_col];
    Bs[inner_B_row * BN + inner_B_col] = B[inner_B_row * N + inner_B_col];
    __syncthreads();

    // goto next block
    A += BK;
    B += BK * N;

    // inner-loop: stride=1
    //             execute the dotproduct in shared mem
    // cross product:why choose cross rather dotproduct?
    // cross product can reduce FMA count
    for(int crossIdx=0; crossIdx<BK; crossIdx++)
    {
      float Btmp = Bs[crossIdx * BN + inner_C_col];
      for(uint32_t resIdx=0; resIdx<TM; resIdx++){
        threadResults[resIdx] +=
          As[(inner_C_row * TM + resIdx) * BK + crossIdx] * Btmp;
      }
    }
    // need to sync again at the end, to avoid faster threads
    // fetching the next block into the cache before slower threads are done
    __syncthreads();

  }

  for(uint32_t resIdx=0; resIdx<TM; resIdx++){
    C[(inner_C_row * TM + resIdx) * N + inner_C_col] =
      alpha * threadResults[resIdx] +
      beta * C[(inner_C_row * TM + resIdx) * N + inner_C_col];
  }
}
