# -------------------------------------------------------------------------
# Makefile for PIC versions (TC, CC, Baseline) with build variants
# -------------------------------------------------------------------------
# =========[ Configurable Settings ]=========
ROOT := ../..
include $(ROOT)/config.mk

# CUDA_HOME       := /usr/local/cuda-12.8
INCLUDES        := -I$(CUDA_PATH)/include

HOST_COMPILER   := g++
# NVCC            := $(CUDA_PATH)/bin/nvcc
LDFLAGS         := -L$(CUDA_PATH)/lib64

# Directory for object files
OBJ_DIR         := bin

# Ensure OBJ_DIR exists at parse time
$(shell mkdir -p $(OBJ_DIR))

# -------------------------------------------------------------------------
# Common compile flags
# -------------------------------------------------------------------------
FLAGS_COMMON    := $(BASE_NVCC_FLAGS)  -Xcompiler=-fPIC -O3 --expt-relaxed-constexpr -maxrregcount=95

# Variant-specific defines
FLAGS_TC        := $(FLAGS_COMMON) -DTENSORCORE
FLAGS_CC        := $(FLAGS_COMMON) -DCUDACORE
FLAGS_BASELINE  := $(FLAGS_COMMON) -DBASELINE

# -------------------------------------------------------------------------
# Build-variant suffixes: power / error / perf
# -------------------------------------------------------------------------
SUFFIX      :=
EXTRA_DEFS  :=

ifeq ($(filter power,$(MAKECMDGOALS)),power)
  EXTRA_DEFS += -DPOWER
  SUFFIX      := _power
endif

ifeq ($(filter error,$(MAKECMDGOALS)),error)
  EXTRA_DEFS += -DPRECISION
  SUFFIX      := _error
endif

ifeq ($(filter perf,$(MAKECMDGOALS)),perf)
  SUFFIX      := _perf
endif

# -------------------------------------------------------------------------
# Object files for each variant (in bin/)
# -------------------------------------------------------------------------
TC_OBJS    := $(OBJ_DIR)/main_tc$(SUFFIX).o      $(OBJ_DIR)/kernel_tc$(SUFFIX).o
CC_OBJS    := $(OBJ_DIR)/main_cc$(SUFFIX).o      $(OBJ_DIR)/kernel_cc$(SUFFIX).o
BASE_OBJS  := $(OBJ_DIR)/main_baseline$(SUFFIX).o $(OBJ_DIR)/kernel_baseline$(SUFFIX).o

# -------------------------------------------------------------------------
# Phony targets
# -------------------------------------------------------------------------
.PHONY: all power error perf clean

# Default: build all three flavors
all: pic_tc$(SUFFIX) pic_cc$(SUFFIX) pic_baseline$(SUFFIX)

# Alias for variants
power: all
error: all
perf:  all

# -------------------------------------------------------------------------
# Tensor Core variant
# -------------------------------------------------------------------------
pic_tc$(SUFFIX): $(TC_OBJS)
	$(NVCC) -ccbin=$(HOST_COMPILER) $(TC_OBJS) $(FLAGS_TC) $(EXTRA_DEFS) -o $@ $(LDFLAGS)

$(OBJ_DIR)/main_tc$(SUFFIX).o: src/main.cpp
	$(NVCC) -ccbin=$(HOST_COMPILER) $(FLAGS_TC) $(EXTRA_DEFS) -c $< -o $@ $(INCLUDES)

$(OBJ_DIR)/kernel_tc$(SUFFIX).o: src/kernelcell.cu
	$(NVCC) -ccbin=$(HOST_COMPILER) $(FLAGS_TC) $(EXTRA_DEFS) -c $< -o $@ $(INCLUDES)

# -------------------------------------------------------------------------
# CUDA Core variant
# -------------------------------------------------------------------------
pic_cc$(SUFFIX): $(CC_OBJS)
	$(NVCC) -ccbin=$(HOST_COMPILER) $(CC_OBJS) $(FLAGS_CC) $(EXTRA_DEFS) -o $@ $(LDFLAGS)

$(OBJ_DIR)/main_cc$(SUFFIX).o: src/main.cpp
	$(NVCC) -ccbin=$(HOST_COMPILER) $(FLAGS_CC) $(EXTRA_DEFS) -c $< -o $@ $(INCLUDES)

$(OBJ_DIR)/kernel_cc$(SUFFIX).o: src/kernelcell.cu
	$(NVCC) -ccbin=$(HOST_COMPILER) $(FLAGS_CC) $(EXTRA_DEFS) -c $< -o $@ $(INCLUDES)

# -------------------------------------------------------------------------
# Baseline variant
# -------------------------------------------------------------------------
pic_baseline$(SUFFIX): $(BASE_OBJS)
	$(NVCC) -ccbin=$(HOST_COMPILER) $(BASE_OBJS) $(FLAGS_BASELINE) $(EXTRA_DEFS) -o $@ $(LDFLAGS)

$(OBJ_DIR)/main_baseline$(SUFFIX).o: src/main.cpp
	$(NVCC) -ccbin=$(HOST_COMPILER) $(FLAGS_BASELINE) $(EXTRA_DEFS) -c $< -o $@ $(INCLUDES)

$(OBJ_DIR)/kernel_baseline$(SUFFIX).o: src/kernelcell.cu
	$(NVCC) -ccbin=$(HOST_COMPILER) $(FLAGS_BASELINE) $(EXTRA_DEFS) -c $< -o $@ $(INCLUDES)

# -------------------------------------------------------------------------
# Clean up
# -------------------------------------------------------------------------
clean:
	rm -rf $(OBJ_DIR)/*.o pic_tc* pic_cc* pic_baseline*
