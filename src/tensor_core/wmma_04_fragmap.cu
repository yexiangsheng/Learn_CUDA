// 阶段 4 实战 4.1：探明 fragment 的线程-元素映射（探针法）
//
// fragment 的物理本质：每个线程名下的几个 32 位寄存器。warp 算一个 16x16x16
// tile 时，A/B 各 256 个 half 不在"别处"，而是切成 32 份、每线程攥一份在寄存器里。
// MMA 单元的操作数路由是【硬连线】的：HMMA 一执行，硬件认定 lane t 的第 i 号
// 寄存器"必须"是某个特定元素——放错不报错、只算错。load_matrix_sync 的全部工作
// 就是把数据摆成 MMA 单元点名要的花色。本文件把这副牌摊在桌上看。
//
// 为什么用探针而不是背文档：Volta 的官方映射图（CUDA 9 博客）在 sm_120 上未必
// 成立——阶段 2 已量出 a/b frag 占 32B/线程（16 half），是文档 8 half 的两倍。
// 多出的一半是什么？三个假设，跑一次裁决：
//   H1  8 个有效映射 + 8 个 storage 富余（load 根本不写后一半槽位）
//   H2  每个元素被复制两份（两条原子 MMA 各要一份 -> 直方图"2次=256"）
//   H3  映射整个换形（网格形状和 Volta 图完全不同）
//
// 三台探针（mma 接口不对称，所以两种探法互为镜像）：
//   probeA / probeB : a/b fragment 只有 load、没有 store -> 正向读出。
//     给 16x16 tile 每个元素发身份证（值 = 行*16+列），load 后每线程把所有槽位
//     （含富余区）倒进 probe 数组，host 反解"谁拿了谁"。
//     load 前先戳"未触碰标记"（2000+i）：load 后标记仍存活 = load 从没写过该槽
//     （H1 的直接证据）。
//   probeAcc : acc 的映射用 store 探 -> 反向戳记。往每个槽位塞房牌号
//     tid*100+slot，store 写回 16x16，看每个牌号落在哪个格子。
//     （计划原文"往 a_frag 塞值再 store"编译不过：a/b 没有 store 接口，故改此法）
//
// 产出：三张 16x16 所有权图。格子里 "t5.3" = 线程 5 的槽位 3 持有该元素。
// 作业：把 probeA 的 row_major 改成 col_major 再跑一遍，对比两张图——
// layout 模板参数的物理意义就藏在这两张图的差别里。
//
// 构建：/usr/local/cuda/bin/nvcc -arch=sm_120 -O3 wmma_04_fragmap.cu -o wmma_04_fragmap

#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

#define CHECK(call)                                                          \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s @ %s:%d\n", cudaGetErrorString(err),   \
              __FILE__, __LINE__);                                           \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// ============================ 三台探针 ============================

// A 操作数（16x16x16, row_major，同 wmmaTiled 里 aFrag 的声明）。
// 内存里 A[r][c] 的值 = r*16+c，元素自带身份证。
__global__ void probeA(const __half* A, float* probe, int* info) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> f;
  enum { E = f.num_elements, SE = f.num_storage_elements };
#pragma unroll
  for (int i = 0; i < SE; ++i) // 先戳标记：若 load 不写某些槽位，标记会在那存活
    f.x[i] = __float2half((float)(2000 + i));
  wmma::load_matrix_sync(f, A, 16);
#pragma unroll
  for (int i = 0; i < SE; ++i) // 全部倒出来（含 storage 富余区）——证据都在这
    probe[threadIdx.x * SE + i] = __half2float(f.x[i]);
  if (threadIdx.x == 0) {
    info[0] = E;
    info[1] = SE;
    info[2] = (int)sizeof(f);
  }
}

// B 操作数（16x16x16, col_major，同 wmmaTiled 里 bFrag 的声明）。
// B 的形状是 k x n；元素 (k,n) 的身份证 = k*16+n。
// col_major + ldm=16 => 元素 (k,n) 位于内存 hB[n*16 + k]（host 端按此摆放）。
__global__ void probeB(const __half* B, float* probe, int* info) {
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> f;
  enum { E = f.num_elements, SE = f.num_storage_elements };
#pragma unroll
  for (int i = 0; i < SE; ++i)
    f.x[i] = __float2half((float)(2000 + i));
  wmma::load_matrix_sync(f, B, 16);
#pragma unroll
  for (int i = 0; i < SE; ++i)
    probe[threadIdx.x * SE + i] = __half2float(f.x[i]);
  if (threadIdx.x == 0) {
    info[0] = E;
    info[1] = SE;
    info[2] = (int)sizeof(f);
  }
}

// acc 戳记：往每个槽位（含富余区）塞房牌号 tid*100+slot，store 写回 16x16。
// host 端看每个房牌号落在哪个 (r,c) —— 即 acc 槽位与输出格子的对应关系。
__global__ void probeAcc(float* C, int* info) {
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> f;
  enum { E = f.num_elements, SE = f.num_storage_elements };
#pragma unroll
  for (int i = 0; i < SE; ++i)
    f.x[i] = (float)(threadIdx.x * 100 + i);
  wmma::store_matrix_sync(C, f, 16, wmma::mem_row_major);
  if (threadIdx.x == 0) {
    info[0] = E;
    info[1] = SE;
    info[2] = (int)sizeof(f);
  }
}

// ============================ host 端解码 ============================

// probe: [32][SE]。三类值：
//   合法身份证 [0,256) / 未触碰标记 [1024,2048)（= 探针戳的 2000+i） / 其它 = 垃圾
static void dumpAB(const char* tag, const float* probe, int SE) {
  printf("\n----- %s：16x16 所有权图（t线程.槽位 持有该元素）-----\n", tag);

  int cnt[256];      // 每个元素被几个槽位持有
  char cell[256][40]; // 每个元素的持有者列表
  for (int i = 0; i < 256; ++i) {
    cnt[i] = 0;
    cell[i][0] = '\0';
  }
  int validCnt = 0, markCnt = 0, junkCnt = 0;

  for (int tid = 0; tid < 32; ++tid)
    for (int s = 0; s < SE; ++s) {
      float v = probe[tid * SE + s];
      int id = (int)(v + 0.5f);
      if (v >= 0.f && v <= 255.f && (float)id == v) { // 合法身份证
        char buf[12];
        snprintf(buf, sizeof(buf), "t%d.%d ", tid, s);
        if ((int)strlen(cell[id]) + (int)strlen(buf) < (int)sizeof(cell[0]))
          strcat(cell[id], buf);
        cnt[id]++;
        validCnt++;
      } else if (v >= 1024.f && v < 2048.f) { // 未触碰标记还活着
        markCnt++;
      } else {
        junkCnt++;
      }
    }

  int hist[5] = {0, 0, 0, 0, 0};
  for (int i = 0; i < 256; ++i)
    hist[cnt[i] < 5 ? cnt[i] : 4]++;
  printf("256 个元素各被持有几次：0次=%d 1次=%d 2次=%d 3次=%d 4次+=%d\n", hist[0],
         hist[1], hist[2], hist[3], hist[4]);
  printf("槽位分类：合法身份证 %d / 未触碰标记 %d / 垃圾 %d （共 %d 槽位）\n",
         validCnt, markCnt, junkCnt, 32 * SE);

  printf("    |");
  for (int c = 0; c < 16; ++c) printf("%-7d", c);
  printf("\n");
  for (int r = 0; r < 16; ++r) {
    printf("%3d |", r);
    for (int c = 0; c < 16; ++c) printf("%-7s", cell[r * 16 + c]);
    printf("\n");
  }
}

static void dumpAcc(const float* C, int SE) {
  printf("\n----- acc_frag：戳记落点图（C 的格子写着哪个 t线程.槽位）-----\n");
  int slotCnt[32] = {0};
  printf("    |");
  for (int c = 0; c < 16; ++c) printf("%-7d", c);
  printf("\n");
  for (int r = 0; r < 16; ++r) {
    printf("%3d |", r);
    for (int c = 0; c < 16; ++c) {
      float v = C[r * 16 + c];
      int code = (int)(v + 0.5f);
      char buf[8] = "?";
      if (v >= -0.5f && code >= 0 && code < 3200 && (float)code == v) {
        snprintf(buf, sizeof(buf), "t%d.%d", code / 100, code % 100);
        if (code % 100 < 32) slotCnt[code % 100]++;
      }
      printf("%-7s", buf);
    }
    printf("\n");
  }
  // 每个被 mma/store 真正使用的槽位应出现 32 次（32 线程各一次）
  printf("各槽位出现次数（>0 的槽数 = acc 实际用的槽数）：");
  for (int s = 0; s < SE && s < 32; ++s) printf(" s%d:%d", s, slotCnt[s]);
  printf("\n");
}

int main() {
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

  // 探针数据：身份证 = 行*16+列
  __half hA[256]; // A[r][c] = r*16+c
  __half hB[256]; // col-major 摆放：元素 (k,n) 位于 hB[n*16+k]，值 = k*16+n
  for (int k = 0; k < 16; ++k)
    for (int n = 0; n < 16; ++n) {
      hA[k * 16 + n] = __float2half((float)(k * 16 + n));
      hB[n * 16 + k] = __float2half((float)(k * 16 + n));
    }

  __half *dAB;
  float *dProbe, *dC;
  int* dInfo;
  CHECK(cudaMalloc(&dAB, sizeof(hA)));
  CHECK(cudaMalloc(&dProbe, 32 * 32 * sizeof(float))); // 槽位上限按 32 预留
  CHECK(cudaMalloc(&dC, 256 * sizeof(float)));
  CHECK(cudaMalloc(&dInfo, 3 * sizeof(int)));

  float probe[32 * 32], C[256];
  int info[3];

  // ---- a_frag ----
  CHECK(cudaMemcpy(dAB, hA, sizeof(hA), cudaMemcpyHostToDevice));
  probeA<<<1, 32>>>(dAB, dProbe, dInfo);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(probe, dProbe, sizeof(probe), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(info, dInfo, sizeof(info), cudaMemcpyDeviceToHost));
  printf("\n===== a_frag：matrix_a, 16x16x16, row_major =====\n");
  printf("num_elements=%d  num_storage_elements=%d  sizeof=%d B/线程\n", info[0],
         info[1], info[2]);
  dumpAB("a_frag", probe, info[1]);

  // ---- b_frag ----
  CHECK(cudaMemcpy(dAB, hB, sizeof(hB), cudaMemcpyHostToDevice));
  probeB<<<1, 32>>>(dAB, dProbe, dInfo);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(probe, dProbe, sizeof(probe), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(info, dInfo, sizeof(info), cudaMemcpyDeviceToHost));
  printf("\n===== b_frag：matrix_b, 16x16x16, col_major =====\n");
  printf("num_elements=%d  num_storage_elements=%d  sizeof=%d B/线程\n", info[0],
         info[1], info[2]);
  dumpAB("b_frag (行=k 列=n)", probe, info[1]);

  // ---- acc ----
  probeAcc<<<1, 32>>>(dC, dInfo);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(C, dC, sizeof(C), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(info, dInfo, sizeof(info), cudaMemcpyDeviceToHost));
  printf("\n===== acc_frag：accumulator, 16x16x16, float =====\n");
  printf("num_elements=%d  num_storage_elements=%d  sizeof=%d B/线程\n", info[0],
         info[1], info[2]);
  dumpAcc(C, info[1]);

  cudaFree(dAB);
  cudaFree(dProbe);
  cudaFree(dC);
  cudaFree(dInfo);
  return 0;
}
