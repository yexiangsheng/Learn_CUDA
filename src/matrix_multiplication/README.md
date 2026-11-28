# How to Optimize a SGEMM

## How to judge a CUDA kernel's performance.
* FLOP = Floating-point Operation - One arithmetic operation(add, multiply,etc.) on floating-point data. Note it's a  count of work.
* GFLOP = 10^9 FLOPs - a uint of total work a problem requires.
* GFLOPS = GFLOP per second - a uint of throughput.

## Naive Implementation



## GMEM Coalesing
## SMEM Caching
## 1D Blocking
## 2D Blocking
## Vectorized Mem Access
## Autotuning
## Warpting
## cuBLAS


