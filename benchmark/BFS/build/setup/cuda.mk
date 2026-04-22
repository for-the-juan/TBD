# cuda.mk
ROOT := ../../..
include $(ROOT)/config.mk

TOPdir       = ..
SRCdir       = $(TOPdir)/src
INCdir       = $(TOPdir)/src
BINdir       = $(TOPdir)/bin

# NVCC = /usr/local/cuda-12.8/bin/nvcc

# /usr/local/gcc-12.2/bin/gcc
# GENCODE_FLAGS = -gencode arch=compute_80,code=sm_80

# NVCC_FLAGS = -O3 -w -arch=compute_80 -code=sm_80 $(GENCODE_FLAGS)
NVCC_FLAGS = -O3 -w $(BASE_NVCC_FLAGS)

CUDA_FLAGS = $(NVCC_FLAGS) -I$(INCdir) -I${CUDA_PATH}/include
# CFLAGS += $(CUDA_FLAGS)

CUDA_LIBS = -L${CUDA_PATH}/lib64 -lcuda -lcusparse -lcudart -lnvJitLink


CC = g++
CXX = g++

BFS_OPTS     = # -DSPMV_VERIFY #-DSPMV_DEBUG
BFS_DEFS     = $(BFS_OPTS) $(BFS_INCLUDES)


CXXFLAGS    += $(BFS_DEFS) -O3 -Wall -Wno-unused-result -Wno-unused-variable -Wno-write-strings -Wno-sign-compare -std=c++11
CFLAGS      = $(CXXFLAGS)



BFS_LIBS = $(CUDA_LIBS)

TARGETS = bfs_cuda

MASM = -masm=intel
