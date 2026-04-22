# Unified Makefile for GEMM baseline and tc_cc on NVIDIA A100 (sm_80) with CUDA 12.8

# =========[ Configurable Settings ]=========
ROOT := ../..
include $(ROOT)/config.mk

# =========[ Common Includes & Flags ]=========
INC_DIR        := ./common
SAMPLE_INC_DIR := $(cuda_path)/samples/common/inc

COMMON_FLAGS := -std=c++17 --extended-lambda \
                $(BASE_NVCC_FLAGS) \
                -Xcompiler -fopenmp 

NVCC_FLAGS := $(COMMON_FLAGS)

# =========[ Tile Parameters (tc_cc only) ]=========
M_TILES ?= 8
N_TILES ?= 8
K_TILES ?= 16

NVCC_DEFS := -DM_TILES=$(M_TILES) -DN_TILES=$(N_TILES) -DK_TILES=$(K_TILES)

# =========[ Target Definitions ]=========
TARGETS := gemm_baseline gemm_tc_cc
SRC_gemm_baseline := src/gemm_baseline.cu
SRC_gemm_tc_cc    := src/gemm_tc_cc.cu

# Default suffix
SUFFIX := _perf

# =========[ Mode-specific Settings ]=========
ifeq ($(filter power,$(MAKECMDGOALS)),power)
    NVCC_FLAGS += -DPOWER
    SUFFIX := _power
endif

ifeq ($(filter error,$(MAKECMDGOALS)),error)
    NVCC_FLAGS += -DPRECISION
    SUFFIX := _error
endif

# =========[ Phony Targets ]=========
.PHONY: all perf power error clean

# =========[ Aliases ]=========
perf: all
power: all
error: all

# =========[ Build All Targets ]=========
all: $(addsuffix $(SUFFIX),$(TARGETS))

# =========[ Compilation Rules ]=========
gemm_baseline$(SUFFIX): $(SRC_gemm_baseline)
	$(NVCC) $(NVCC_FLAGS) -I$(INC_DIR) $< -o $@

gemm_tc_cc$(SUFFIX): $(SRC_gemm_tc_cc)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_DEFS) -I$(INC_DIR) $< -o $@

# =========[ Clean ]=========
clean:
	rm -rf gemm_baseline_* gemm_tc_cc_*