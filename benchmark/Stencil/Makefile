# Makefile for LoRAStencil (2D, 3D, 2d5pt_star, 3d7pt_star) with build variants

ROOT := ../..
include $(ROOT)/config.mk

# -----------------------------------------------------------------------------
# User-adjustable settings
# -----------------------------------------------------------------------------

CUDA_INCS    := -I$(CUDA_PATH)/include
CUDA_LIBS    := -L$(CUDA_PATH)/lib64 -lcudart
COMMON_FLAGS := -O3 -lineinfo --use_fast_math $(BASE_NVCC_FLAGS) --ptxas-options=-v

# Default dimensions for 2d5pt_star and 3d7pt_star
DIM_M ?= 1024
DIM_N ?= 1024
DIM_L ?= 256

# Build-Suffix and extra definitions
SUFFIX :=
EXTRA_DEFS :=

# Detect variant goals
ifeq ($(filter power,$(MAKECMDGOALS)),power)
  EXTRA_DEFS += -DPOWER
  SUFFIX := _power
endif
ifeq ($(filter error,$(MAKECMDGOALS)),error)
  EXTRA_DEFS += -DPRECISION -DCHECK_ERROR
  SUFFIX := _error
endif
ifeq ($(filter perf,$(MAKECMDGOALS)),perf)
  SUFFIX := _perf
endif

# -----------------------------------------------------------------------------
# Targets
# -----------------------------------------------------------------------------
TARGETS := stencil_2d stencil_3d baseline_2d baseline_3d
.PHONY: all power error perf clean
all: $(TARGETS)
power: all
error: all
perf: all

# ------------------ 2D stencil ------------------
stencil_2d: src/2d/main.cu src/2d/gpu.cu src/2d/2d_utils.h
	$(NVCC) $(COMMON_FLAGS) $(CUDA_INCS) $(EXTRA_DEFS) \
		-o $@$(SUFFIX) \
		src/2d/main.cu src/2d/gpu.cu \
		$(CUDA_LIBS)

# ------------------ 3D stencil ------------------
stencil_3d: src/3d/main.cu src/3d/gpu_box.cu src/3d/gpu_star.cu src/3d/3d_utils.h
	$(NVCC) $(COMMON_FLAGS) $(CUDA_INCS) $(EXTRA_DEFS) \
		-o $@$(SUFFIX) \
		src/3d/main.cu src/3d/gpu_box.cu src/3d/gpu_star.cu \
		$(CUDA_LIBS)

# ------------------ 2d5pt_star (baseline_2d) ------------------
baseline_2d: src/2d5pt_star/2d5pt_star.cu src/2d5pt_star/common.hpp
# 	$(NVCC) -maxrregcount=128 -arch=sm_80 -O3 -ccbin=g++ -std=c++11 
	$(NVCC) -maxrregcount=128 $(BASE_NVCC_FLAGS) -O3 -ccbin=g++ -std=c++11 \
		-Xcompiler "-fPIC -fopenmp -O3 -fno-strict-aliasing" --use_fast_math -Xptxas "-dlcm=cg" \
		-DDIM_M=$(DIM_M) -DDIM_N=$(DIM_N) $(EXTRA_DEFS) \
		-I$(CUDA_PATH)/include $(CUDA_LIBS) \
		-o $@$(SUFFIX) \
		src/2d5pt_star/2d5pt_star.cu

# ------------------ 3d7pt_star (baseline_3d) ------------------
baseline_3d: src/3d7pt_star/3d7pt_star.cu src/3d7pt_star/common.hpp
# 	$(NVCC) -maxrregcount=128 -arch=sm_80 -O3 -ccbin=g++ -std=c++11 
	$(NVCC) -maxrregcount=128 $(BASE_NVCC_FLAGS) -O3 -ccbin=g++ -std=c++11 \
		-Xcompiler "-fPIC -fopenmp -O3 -fno-strict-aliasing" --use_fast_math -Xptxas "-dlcm=cg" \
		-DDIM_L=$(DIM_L) -DDIM_M=$(DIM_M) -DDIM_N=$(DIM_N) $(EXTRA_DEFS) \
		-I$(CUDA_PATH)/include $(CUDA_LIBS) \
		-o $@$(SUFFIX) \
		src/3d7pt_star/3d7pt_star.cu

# -----------------------------------------------------------------------------
# Clean up
# -----------------------------------------------------------------------------
clean:
	rm -f baseline_2d* baseline_3d* stencil_2d* stencil_3d*
