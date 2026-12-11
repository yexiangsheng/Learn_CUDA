# main —— 单文件 CUDA 构建: kernel 由 main.cpp 里的 #include 引入 (单编译单元),
# 所以依赖跟踪交给 -MMD 生成的 main.d, 不用手列 .cuh
#
# 规范化要点:
#   all        默认目标 (第一个规则), 不用拿产物名当入口
#   $@ / $<    自动变量: 目标名 / 第一个依赖, 文件名只写一遍
#   $(RM)      clean 用 make 内建变量
#   ?=         可被命令行/环境覆盖 (make ARCH=sm_90), := 是本地写死
#   .PHONY     声明伪目标, 目录里真出现叫 clean 的文件也不会撞车
#
# 用法:
#   make                                    # 编译
#   make run                                # 跑 (默认全量 512x512x512)
#   make run ARGS="mm_03 1024 1024 1024 1"  # 只测 mm_03
#   make ncu ARGS="mm_03 1024 1024 1024 1"  # ncu 单核分析 (锁基准频率)
#   make clean
#
# 换架构 / 接管编译选项:
#   make ARCH=sm_90
#   make NVFLAGS="-x cu -O3 -gencode=arch=compute_120,code=sm_120 -I../../include"

TARGET := main
SRC    := main.cpp 01_naive.cuh 02_gemm_coalescing.cuh 03_smem_cache_blocking.cuh \
          04_1D_blocktiling.cuh 05_2D_blocktiling.cuh 06_vertorize.cuh

# nvcc 不在 PATH, 回退到标准安装位置; sm_120 = RTX 5070 Laptop
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
NCU  ?= $(shell command -v ncu 2>/dev/null || echo /usr/local/cuda/bin/ncu)
ARCH ?= compute_120
CODE ?= sm_120
BUUIL_DIR ?= ./build

# -x cu     : .cpp 后缀会被 nvcc 当纯 C++ 编译, 不认识 <<<>>>; 强制按 CUDA 编译
# -lineinfo : ncu 的 source view 能对应到源码行号
# -MMD -MP  : 编译时顺带生成 $(TARGET).d, 记录 #include 的实际展开结果 (kernel
#             .cuh、macro.h 全在里面), 改哪个重编哪个; -MP 给每个头文件补空
#             规则, 删除头文件后 make 不会卡死
NVFLAGS ?= -x cu -std=c++20 -O3 -lineinfo -MMD -MP \
					 -gencode=arch=$(ARCH),code=$(CODE) \
					 -I../../include

all: $(BUUIL_DIR)/$(TARGET)

# Makefile 也是依赖: 改编译选项/依赖列表后源文件时间戳没变, 不加这条旧的
# 二进制会假装"最新" (根 Makefile 同款处理)
$(BUUIL_DIR)/$(TARGET): $(SRC) Makefile
	$(NVCC) $(NVFLAGS) -o $@ $<

# -o 指到 $(BUUIL_DIR) 后 nvcc -MMD 生成的 .d 也落在那里, include 要跟着走;
# 首次构建还没有时静默跳过 (-include 的前缀 -)
-include $(BUUIL_DIR)/$(TARGET).d

run: $(BUUIL_DIR)/$(TARGET)
	./$(BUUIL_DIR)/$(TARGET) $(ARGS)

# 单核分析; --clock-control base 锁基准频率, 不然时钟浮动会污染不同实现的对比。
# 附加选项走 NCU_FLAGS: make ncu NCU_FLAGS="-k mm --launch-count 1" ARGS="..."
ncu: $(BUUIL_DIR)/$(TARGET)
	$(NCU) --clock-control base $(NCU_FLAGS) ./$(BUUIL_DIR)/$(TARGET) $(ARGS)

clean:
	$(RM) $(BUUIL_DIR)/$(TARGET) $(BUUIL_DIR)/$(TARGET).d

.PHONY: all run ncu clean
