#Build main.cpp (single translation unit: the kernel under test is pulled
# in by #include inside main.cpp). The binary goes to build/<topic>/<TARGET>,
# where <topic> is the src/*/ folder that SRCS refers to. SRCS lists:
#   - main.cpp          : the compilation unit passed to nvcc
#   - reduce_01.cuh     : the kernel it #includes — NOT compiled separately,
#                         it only marks the topic (-> build/reduction/) and
#                         is a rebuild dependency. The FIRST header in SRCS
#                         is injected as -DKERNEL_HDR, so main.cpp just does
#                         `#include KERNEL_HDR` and never needs editing.
# Usage:
#   make            # build build/<topic>/<TARGET>
#   make run        # run it, e.g. make run ARGS="1024"
#   make debug      # rebuild with -G (device debug info, very slow, debugging only)
#   make V=1        # also print ptxas register/smem usage per kernel
#   make clean      # rm -rf build/
# Override: make TOPIC=reduction TARGET=reduce SRCS="main.cpp reduce_01.cuh"
# Profile with nsys (reports land in build/<topic>/):
#   make NSYS=1 ARGS="1048576" run   -> ./build/<topic>/<TARGET> under nsys,
#                                     writes <TARGET>.nsys-rep next to the binary
#   Tool not on PATH? add NSYS_TOOL=/path/to/nsys to the make invocation

# Prefer nvcc on PATH, fall back to the standard toolkit location
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
# nsys for `make NSYS=1 run`; NSYS=1 is just the on-switch, the path lives here
NSYS_TOOL ?= $(shell command -v nsys 2>/dev/null || echo /usr/local/cuda/bin/nsys)

# "全量"驱动: 一份代码测同系列所有同名 kernel (各自包 namespace 后显式
# #include, 不走 KERNEL_HDR 注入), 所以各 .cuh 全列进来 —— 都只当重编译依赖,
# 真正进 nvcc 命令行的编译单元仍然只有驱动那个 .cpp。
#   main1.cpp                            测 reduce_01~07
#   main_transpose.cpp                   测 transpose_01~...
#   src/matrix_multiplication/main.cpp   测 mm 系列 (路径限定: 根目录还有个
#                                        reduce 用的 main.cpp, 不限定会撞名)
TARGET := mm
SRCS   := src/matrix_multiplication/main.cpp 01_naive.cuh 02_gemm_coalescing.cuh \
          03_smem_cache_blocking.cuh 04_1D_blocktiling.cuh

# RTX 5070 Laptop = compute capability 12.0
ARCH ?= sm_120
COMPUTE := $(subst sm_,compute_,$(ARCH))

# Fat binary: native SASS for this GPU + PTX for forward compatibility
GENCODE := -gencode=arch=$(COMPUTE),code=$(ARCH) \
					 -gencode=arch=$(COMPUTE),code=$(COMPUTE)

# Header search paths: include/ (macro.h), src/ and each src/<topic>/
# so both #include "macro.h" and #include "naive.cuh" resolve.
INCLUDE_DIRS := include src $(wildcard src/*/)

NV_FLAGS := -x cu -std=c++20 -O3 $(GENCODE) -lineinfo \
						$(addprefix -I,$(INCLUDE_DIRS))

# Bare filenames in SRCS are looked up under src/*/ automatically:
# "reduce_01.cuh" -> src/reduction/reduce_01.cuh
resolve_src = $(if $(wildcard $(1)),$(1),$(firstword $(wildcard src/*/$(notdir $(1)))))
SRCS_RESOLVED := $(strip $(foreach f,$(SRCS),$(call resolve_src,$(f))))

MISSING := $(strip $(foreach f,$(SRCS),$(if $(call resolve_src,$(f)),,$(f))))
ifneq ($(MISSING),)
	$(error source file(s) not found in . or src/*/ : $(MISSING))
endif

# Only real compilation units go on the nvcc command line. Headers (.cuh/.h)
# listed in SRCS are #include'd by main.cpp — compiling them again would
# define the same kernels twice and fail at link time.
COMPILE_SRCS := $(filter %.cpp %.cc %.cxx %.cu,$(SRCS_RESOLVED))
ifeq ($(strip $(COMPILE_SRCS)),)
	$(error SRCS lists no compilation unit (.cpp/.cu): $(SRCS))
endif

# Kernel under test = the first header listed in SRCS. Injected as
# -DKERNEL_HDR='"<name>"' (quotes kept for the preprocessor: #include KERNEL_HDR
# needs a string literal after expansion). main.cpp stays untouched — switching
# experiments is a one-line SRCS edit.
KERNEL_HDR := $(firstword $(filter %.cuh %.h,$(SRCS_RESOLVED)))
ifeq ($(filter main.cpp,$(SRCS)),main.cpp)
	ifeq ($(KERNEL_HDR),)
	$(error SRCS must also list the header main.cpp includes, e.g. SRCS := main.cpp reduce_02.cuh)
endif
endif
ifneq ($(KERNEL_HDR),)
	NV_FLAGS += -DKERNEL_HDR='"$(notdir $(KERNEL_HDR))"'
endif

# <topic> = the src/*/ folder the resolved sources belong to
SRC_TOPICS := $(sort $(filter-out ./,$(foreach s,$(SRCS_RESOLVED),$(patsubst src/%/,%,$(dir $(s))))))
TOPIC ?= $(firstword $(SRC_TOPICS))
BUILD_DIR := build/$(TOPIC)
BIN := $(BUILD_DIR)/$(TARGET)

# Any header change triggers a rebuild
HEADERS := $(shell find src include -maxdepth 3 \( -name '*.cuh' -o -name '*.h' \) 2>/dev/null)

ifeq ($(V),1)
	NV_FLAGS += --ptxas-options=-v
endif

.PHONY: all run debug clean

all: $(BIN)

# Makefile is a dependency too: switching the experiment only edits SRCS here
# (-> changes the KERNEL_HDR define), and no source timestamp changes, so
# without this the stale binary would look "up to date".
$(BIN): $(SRCS_RESOLVED) $(HEADERS) Makefile
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NV_FLAGS) -o $@ $(COMPILE_SRCS)

# Conditionals inside a rule must start at column 0: after `run:` every
# TAB-prefixed line becomes a shell command, so a tabbed `ifdef` would never
# be parsed as a conditional (-> "extraneous 'else'").
run: $(BIN)
ifdef NSYS
	$(NSYS_TOOL) profile -t cuda --stats=true -o $(BIN) $(BIN) $(ARGS)
else
	$(BIN) $(ARGS)
endif

debug:
	@rm -f $(BIN)
	@$(MAKE) NV_FLAGS="$(NV_FLAGS) -G -g -O0" $(BIN)

clean:
	rm -rf build
