# Makefile
SRC := $()
INCLUD :=

# Compile flags
NVCC = nvcc
NV_FLAGS = -gencode=compute=compute_120,code=sm_120 -gencode=compute=compute_120,code=compute_120

# Target

