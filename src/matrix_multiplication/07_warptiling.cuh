#pragma once

#include <assert.h> // 设备端 assert (numThreadBlocktile == blockDim.x 的约束检查)

// 2D blocktiling + float4 向量化: A/B tile 搬运与 C 写回都用 float4 (搬运指令数
// /4)。A 存 shared 时顺手转置成 As[k][m] 布局 (k 是内维), 计算阶段固定 k 读
// As/Bs 都是 stride-1, 无 bank conflict。约束: BM*BN/(TM*TN) == blockDim.x,
// 且 BK/BN/TN 是 4 的倍数 (float4 一次 4 个 float)
//
namespace wt{
  template<const uint32_t BM,const uint32_t BN,const uint32_t BK,const uint32_t WM,const uint32_t WN,const uint32_t WHIGH,const uint32_t WWIDTH,const uint32_t TM,const uint32_t TN>
    __device__ void load_form_gmem(){
    }

  template<const uint32_t BM,const uint32_t BN,const uint32_t BK,const uint32_t WM,const uint32_t WN,const uint32_t WHIGH,const uint32_t WWIDTH,const uint32_t TM,const uint32_t TN>
    __device__ void process_from_smem(){
    }

  template<const uint32_t BM,const uint32_t BN,const uint32_t BK,const uint32_t WM,const uint32_t WN,const uint32_t WHIGH,const uint32_t WWIDTH,const uint32_t TM,const uint32_t TN>
    __global__ void __launch_bounds__((BM * BN) / (TM * TN), 1) sgemm_07(const float* __restrict__ A,const float* __restrict__ B, float* __restrict__ C, int M, int N, int K, float alpha, float beta){

      // total results and thread in C matrix.
      const uint32_t totalResBlocktile = BM * BN;
      const uint32_t numThreadBlocktile = totalResBlocktile / (TM * TN);

      // the inner-idx row && col and stride that we're accessing in this thread
      // (float4 版本: 列索引以 float4 为单位, 一行 BK/BN 个 float = BK/4 / BN/4 个
      //  float4, 转成元素地址时再 *4)
      const uint32_t inner_A_row = threadIdx.x / (BK / 4);
      const uint32_t inner_A_col = threadIdx.x % (BK / 4);
      const uint32_t strideA = numThreadBlocktile / (BK / 4);
      const uint32_t inner_B_row = threadIdx.x / (BN / 4);
      const uint32_t inner_B_col = threadIdx.x % (BN / 4);
      const uint32_t strideB = numThreadBlocktile / (BN / 4);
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
        // A: float4 一次读 4 个 float, 转置写进 As[k*BM + m] (k 变行, m 变列)
        for(uint32_t loadOffset=0; loadOffset<BM; loadOffset+=strideA){
          float4 tmp =
            reinterpret_cast<const float4*>(&A[(inner_A_row + loadOffset) * K + inner_A_col * 4])[0];
          As[(inner_A_col * 4 + 0) * BM + inner_A_row + loadOffset] = tmp.x;
          As[(inner_A_col * 4 + 1) * BM + inner_A_row + loadOffset] = tmp.y;
          As[(inner_A_col * 4 + 2) * BM + inner_A_row + loadOffset] = tmp.z;
          As[(inner_A_col * 4 + 3) * BM + inner_A_row + loadOffset] = tmp.w;
        }
        // B: 行主序原样 float4 搬进 Bs (计算阶段读 Bs 本来就是 stride-1, 不用转置)
        for(uint32_t loadOffset=0; loadOffset<BK; loadOffset+=strideB){
          reinterpret_cast<float4*>(&Bs[(inner_B_row + loadOffset) * BN + inner_B_col * 4])[0] =
            reinterpret_cast<const float4*>(&B[(inner_B_row + loadOffset) * N + inner_B_col * 4])[0];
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
            // As 是转置布局 [k][m]: 固定 crossIdx 读一整行, stride-1
            regM[i] = As[crossIdx * BM + inner_C_row * TM + i];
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
        for(uint32_t resIdxN = 0; resIdxN < TN; resIdxN += 4){
          // load C vector into registers
          float4 tmp = reinterpret_cast<float4*>(
              &C[(inner_C_row * TM + resIdxM) * N + inner_C_col * TN + resIdxN])[0];

          tmp.x = alpha * threadResults[resIdxM * TN + resIdxN + 0] + beta * tmp.x;
          tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
          tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
          tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;

          // write back
          reinterpret_cast<float4*>(&C[(inner_C_row * TM + resIdxM) * N + inner_C_col * TN + resIdxN])[0] = tmp;
        }
      }
    }

}
