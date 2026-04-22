# -------------------------------------------------------------------------
# Makefile for reduction variants and reduction_baseline with build variants
# -------------------------------------------------------------------------
ROOT := ../..
include $(ROOT)/config.mk

NVCC_FLAGS      := -std=c++11 -lineinfo \
					      $(BASE_NVCC_FLAGS) \
                -I$(INC_DIR) \
                -lcublas -lcusparse -lnvidia-ml
                -Xcompiler=-fPIC -Xlinker=-no-pie

# -------------------------------------------------------------------------
# Fixed parameters for reduction_baseline; ITEMS_THREAD must be passed in
# -------------------------------------------------------------------------
THREADS_BLOCK   := 64
BLOCK_WARPs     := 2
ITEMS_THREAD    ?= 1

# -------------------------------------------------------------------------
# Directories
# -------------------------------------------------------------------------
SRC_DIR         := src
OBJ_DIR         := bin
INC_DIR         := include

# Ensure OBJ_DIR exists
$(shell mkdir -p $(OBJ_DIR))

# -------------------------------------------------------------------------
# Build suffix and extra definitions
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
# Phony targets
# -------------------------------------------------------------------------
.PHONY: all power error perf clean
power: all
error: all
perf: all

# Default: build all reduction executables and reduction_baseline
all: reduction_tc reduction_cce reduction_cc reduction_baseline

# -------------------------------------------------------------------------
# reduction executables
# -------------------------------------------------------------------------
reduction_tc: $(OBJ_DIR)/reduction_64n_tc.o $(OBJ_DIR)/kernel_64n_tc.o
	$(NVCC) $(NVCC_FLAGS) $(EXTRA_DEFS) $^ -o $@$(SUFFIX) -DTC

reduction_cce: $(OBJ_DIR)/reduction_64n_cce.o $(OBJ_DIR)/kernel_64n_cce.o
	$(NVCC) $(NVCC_FLAGS) $(EXTRA_DEFS) $^ -o $@$(SUFFIX) -DCCE

reduction_cc: $(OBJ_DIR)/reduction_64n_cc.o $(OBJ_DIR)/kernel_64n_cc.o
	$(NVCC) $(NVCC_FLAGS) $(EXTRA_DEFS) $^ -o $@$(SUFFIX) -DCC

# -------------------------------------------------------------------------
# reduction_baseline target
# -------------------------------------------------------------------------
reduction_baseline: $(SRC_DIR)/reduction_baseline.cu
	$(NVCC) $(NVCC_FLAGS) $(EXTRA_DEFS) -o $@$(SUFFIX) $< \
	    -DTHREADS_BLOCK=$(THREADS_BLOCK) \
	    -DBLOCK_WARPs=$(BLOCK_WARPs) \
	    -DITEMS_THREAD=$(ITEMS_THREAD) \
		-DBASELINE

# -------------------------------------------------------------------------
# Compile .cpp and .cu into OBJ_DIR
# -------------------------------------------------------------------------
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(NVCC) $(NVCC_FLAGS) $(EXTRA_DEFS) -x c++ -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cu
	$(NVCC) $(NVCC_FLAGS) $(EXTRA_DEFS) -x cu  -c $< -o $@

# -------------------------------------------------------------------------
# Clean up
# -------------------------------------------------------------------------
clean:
	rm -f $(OBJ_DIR)/*.o \
           reduction_tc* reduction_cce* reduction_cc* reduction_baseline*
