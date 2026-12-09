#include<mma.h>
using namespace nvcuda

constexpr int WM = 16;
constexpr int WN = 16;
constexpr int WK = 16;


__global__ void wmma_16x16xK(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int K){
  wmma::fragment<wmma::matrix_a,WM,WN,WK,__half,wmma::row_major> aFrag;
  wmma::fragment<wmma::matrix_a,WM,WN,WK,__half,wmma::col_major> bFrag;
  wmma::fragment<wmma_accumulator,WM,WN,WK,float> cFrag;

  wmma::fill_fragment(cFrag,0.0f);
  for(int s=0;s<K;s+=WK){
    wmma::load_matrix_sync(aFrag, A+s, K);
    wmma::load_matrix_sync(bFrag, B+s, K);
    wmma::mma_sync(cFrag,aFrag,bFrag,cFrag);
  }

  wmma::store_matrix_sync(C,cFrag,WM,wmma::mem_row_major);
}

__global__ void wmma_16x16x16(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C){
  wmma::fragment<wmma::matrix_a,WM,WN,WK,__half,wmma::row_major> aFrag;
  wmma::fragment<wmma::matrix_a,WM,WN,WK,__half,wmma::col_major> bFrag;
  wmma::fragment<wmma_accumulator,WM,WN,WK,float> cFrag;

  wmma::fill_fragment(cFrag,0.0f);
  wmma::load_matrix_sync(aFrag, A, K); // A row_major
  wmma::load_matrix_sync(bFrag, B, K); // B col_major
  wmma::mma_sync(cFrag,aFrag,bFrag,cFrag);

  wmma::store_matrix_sync(C,cFrag,WM,wmma::mem_row_major);
}
