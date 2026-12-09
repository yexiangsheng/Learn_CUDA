#include<cstdint>
#include<mma.h>

using namespace nvcuda
#define CEIL_DIV(M,N) (((M)+(N)-1)/(N))

constexpr uint16_t maxThreadPerBlock = 256;
constexpr uint16_t minBlockPerGrid = 1;
constexpr uint16_t M = 32;
constexpr uint16_t N = 32;
constexpr uint16_t K = 16;

  template<const uint16_t BM,const uint16_t BN,const uint16_t BK>
__global__ __launch_bounds__(maxThreadPerBlock,minBlockPerGrid) void gemm_no_tc(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C)
{


}

  template<const uint16_t BM,const uint16_t BN,const uint16_t BK>
__global__ void __launch_bound__(maxThreadPerBlock,minBlockPerGrid) gemm_with_tc(const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C)
{

}

template<bool >
void launch_kernel(){
}

int main()
{
  uint16_t threadPerBlock = 256;
  uint16_t blocPerGrid = 1;

  dim3 grid();
  dim3 block();

  float* A = nullptr;
  float* B = nullptr;
  float* C = nullptr;

  cudaMallocHost(&A,sizeof(float)*M);
  cudaMallocHost(&B,sizeof(float)*M);
  cudaMallocHost(&C,sizeof(float)*M);

  gemm_no_tc<<<>>>();
  gemm_with_tc<<<>>>();
}
