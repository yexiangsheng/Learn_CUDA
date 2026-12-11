#pragma once

#include <assert.h> // 设备端 assert (numThreadBlocktile == blockDim.x 的约束检查)

// 2D blocktiling
template<const uint32_t BM,const uint32_t BN,const uint32_t BK,const uint32_t TM,const uint32_t TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN), 1) sgemm_06(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta){

  // total results and thread in C matrix.
  const uint32_t totalResBlocktile = BM * BN;
  const uint32_t numThreadBlocktile = totalResBlocktile / (TM * TN);

  // the inner-idx row && col and stride that we're accessing in this thread
  const uint32_t inner_A_row = threadIdx.x / BK;
  const uint32_t inner_A_col = threadIdx.x % BK;
  const uint32_t strideA = numThreadBlocktile / BK;
  const uint32_t inner_B_row = threadIdx.x / BN;
  const uint32_t inner_B_col = threadIdx.x % BN;
  const uint32_t strideB = numThreadBlocktile / BN;
  // BN/TN are the number of threads to span a column.
  const uint32_t inner_C_row = threadIdx.x / (BN/TN);
  const uint32_t inner_C_col = threadIdx.x % (BN/TN);

  // the outer-pointer A, B and C
  A += K * BM * blockIdx.y;
  B += BN * blockIdx.x;
  C += BN * blockIdx.x + BM * N * blockIdx.y;

  // A and B in smem
  __shared__ float As[BM*BK];
  __shared__ float Bs[BK*BN];
  // allocate thread-local cache for results in regsterfile.
  float threadResults[TM*TN] = { 0.0f };
  // register caches foe As and Bs
  float regM[TM] = { 0.0f };
  float regN[TN] = { 0.0f };

  // BLOCKSIZE must equal to blockDim
  assert(numThreadBlocktile == blockDim.x);

  // outer-loop: stride=BK
  for(int bkIdx=0; bkIdx<K; bkIdx+=BK)
  {
    for(uint32_t loadOffset=0; loadOffset<BM; loadOffset+=strideA){
      As[(inner_A_row + loadOffset) * BK + inner_A_col] = A[(inner_A_row + loadOffset) * K + inner_A_col];
    }
    for(uint32_t loadOffset=0; loadOffset<BK; loadOffset+=strideB){
      Bs[(inner_B_row + loadOffset) * BN + inner_B_col] = B[(inner_B_row + loadOffset) * N + inner_B_col];
    }


    __syncthreads();

    // advance blocktile
    A += BK;    // move BK col to right
    B += BK * N;// move BK row to down

    // inner-loop: stride=1
    //             execute the dotproduct in shared mem
    // cross product:why choose cross rather dotproduct?
    // cross product can reduce FMA count
    // calculate per-thread results
    for(uint32_t crossIdx=0; crossIdx < BK; crossIdx++){
      // block uinto registers
      for(uint32_t i = 0; i < TM; ++i){
        regM[i] = As[(inner_C_row * TM + i) * BK + crossIdx];
      }
      for(uint32_t i = 0; i < TN; ++i){
        regN[i] = Bs[crossIdx * BN + inner_C_col * TN + i];
      }

      for(uint32_t resIdxM = 0; resIdxM < TM; ++resIdxM){
        for(uint32_t resIdxN = 0 ; resIdxN < TN; ++resIdxN){
          threadResults[resIdxM * TN + resIdxN] +=
            regM[resIdxM] * regN[resIdxN];
        }
      }
    }
    // need to sync again at the end, to avoid faster threads
    // fetching the next block into the cache before slower threads are done
    __syncthreads();

  }

  // write out the results
  for(uint32_t resIdxM = 0; resIdxM < TM; ++resIdxM){
    for(uint32_t resIdxN = 0; resIdxN < TN; ++resIdxN){
      C[(inner_C_row * TM + resIdxM) * N + inner_C_col * TN + resIdxN] =
        alpha * threadResults[resIdxM * TN + resIdxN] +
        beta * C[(inner_C_row * TM + resIdxM) * N + inner_C_col * TN + resIdxN];
    }
  }
}
