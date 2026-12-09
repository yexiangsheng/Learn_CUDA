__global__ void transpose(const float* __restrict__ input, float* __restrict__ output, uint32_t M, uint32_t N)
{
  uint32_t row = blockDim.y * blockIdx.y + threadIdx.y;
  uint32_t col = blockDim.x * blockIdx.x + threadIdx.x;

  extern __shared__ float s_data[];

  // 写: 按 tile 局部坐标进共享内存 (原稿按全局 row*N+col 索引, blockIdx.y>0 时越界)
  if(row < M && col < N)
    s_data[threadIdx.y * blockDim.x + threadIdx.x] = input[row*N+col];

  // 边界块的某些线程没进上面的 if, 屏障必须放外面, 否则死锁
  __syncthreads();

  // 读: 输出位置要 threadIdx 和 blockIdx 一起对调 —— 入(row,col) 的转置落点是
  // 出(row2,col2) = (blockIdx.x*T+threadIdx.y, blockIdx.y*T+threadIdx.x),
  // 只换 threadIdx 会把数据写回本 block 正下方的 tile, 等于没转置
  uint32_t row2 = blockDim.y * blockIdx.x + threadIdx.y;
  uint32_t col2 = blockDim.x * blockIdx.y + threadIdx.x;
  if(row2 < N && col2 < M)
    output[row2*M+col2] = s_data[threadIdx.x * blockDim.y + threadIdx.y];
}
