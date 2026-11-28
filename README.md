# Learn_CUDA
练习CUDA
# 文件结构
## 首先要了解我的GPU的硬件性能
~~~bash
./build/device_prop | nvim -
~~~
* 我的GPU属性数据放在device_prop.txt中.
* 1.核心算例和并发能力
(036) Multiprocessors, (128) CUDA Cores/MP:    4608 CUDA Cores
SM count = 36; CUDA Core count per SM = 128; Total CUDA Core count = 36 * 128; 建议：grid数目最好是SM数目的倍数.


## Reduction
* reduce_01.cu:
## Matrix Multiplication
* mm_01.cu:

