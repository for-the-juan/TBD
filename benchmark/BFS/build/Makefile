# by default, "arch" is cuda
arch ?= cuda
SRC_PATH := BFS_SRC_PATH

setup_file := setup/$(arch).mk
include $(setup_file)

COMMON_SRC := $(SRCdir)/mytimer.c  $(SRCdir)/utils.c \
              $(SRCdir)/sorting_utils.c \
              $(SRCdir)/sparse_matrix.c

COMMON_OBJ_BASE := $(COMMON_SRC:$(SRCdir)/%.c=bin/%.o)

# Per-variant report_results
REPORT_TC_OBJ  := bin/report_results_tc.o
REPORT_CC_OBJ  := bin/report_results_cc.o
REPORT_CCE_OBJ := bin/report_results_cce.o

# CUDA source files renamed
CUDA_SRC     := $(SRCdir)/main_tc.cu
CUDA_SRC_CC  := $(SRCdir)/main_cc.cu
CUDA_SRC_GPU := $(SRCdir)/main_cce.cu

CUDA_OBJ     := $(CUDA_SRC:$(SRCdir)/%.cu=bin/%.o)
CUDA_OBJ_CC  := $(CUDA_SRC_CC:$(SRCdir)/%.cu=bin/%.o)
CUDA_OBJ_GPU := $(CUDA_SRC_GPU:$(SRCdir)/%.cu=bin/%.o)

# Build-suffix and extra definitions
SUFFIX      :=
EXTRA_DEFS  :=

ifeq ($(filter power,$(MAKECMDGOALS)),power)
  EXTRA_DEFS += -DPOWER
  SUFFIX      := _power
endif

ifeq ($(filter perf,$(MAKECMDGOALS)),perf)
  SUFFIX      := _perf
endif

# Phony targets
.PHONY: all power perf objclean clean
power: all
perf: all
all: bfs_tc bfs_cc bfs_cce

# Compile common C sources
bin/%.o: $(SRCdir)/%.c
	$(CC) $(CFLAGS) -fopenmp -c $< -o $@

bin/report_results_tc.o: $(SRCdir)/report_results.c
	$(CC) $(CFLAGS) -fopenmp -DTC $(EXTRA_DEFS) -c $< -o $@

bin/report_results_cc.o: $(SRCdir)/report_results.c
	$(CC) $(CFLAGS) -fopenmp -DCC $(EXTRA_DEFS) -c $< -o $@

bin/report_results_cce.o: $(SRCdir)/report_results.c
	$(CC) $(CFLAGS) -fopenmp -DCCE $(EXTRA_DEFS) -c $< -o $@

# Compile CUDA sources for each variant
bin/%.o: $(SRCdir)/%.cu
	$(NVCC) $(CUDA_FLAGS) $(EXTRA_DEFS) -Xcompiler -fopenmp -c $< -o $@


# Link variants
bfs_tc: objclean $(COMMON_OBJ_BASE) $(REPORT_TC_OBJ) $(CUDA_OBJ)
	$(NVCC) $(CUDA_FLAGS) $(EXTRA_DEFS) -o bin/$@$(SUFFIX) $(COMMON_OBJ_BASE) $(REPORT_TC_OBJ) $(CUDA_OBJ) -Xcompiler -fopenmp $(BFS_LIBS)

bfs_cc: objclean $(COMMON_OBJ_BASE) $(REPORT_CC_OBJ) $(CUDA_OBJ_CC)
	$(NVCC) $(CUDA_FLAGS) $(EXTRA_DEFS) -o bin/$@$(SUFFIX) $(COMMON_OBJ_BASE) $(REPORT_CC_OBJ) $(CUDA_OBJ_CC) -Xcompiler -fopenmp $(BFS_LIBS)

bfs_cce: objclean $(COMMON_OBJ_BASE) $(REPORT_CCE_OBJ) $(CUDA_OBJ_GPU)
	$(NVCC) $(CUDA_FLAGS) $(EXTRA_DEFS) -o bin/$@$(SUFFIX) $(COMMON_OBJ_BASE) $(REPORT_CCE_OBJ) $(CUDA_OBJ_GPU) -Xcompiler -fopenmp $(BFS_LIBS)

# Remove object files only
objclean:
	rm -f bin/*.o

# Full clean
clean:
	# rm -f bin/bfs_tc* bin/bfs_cc* bin/bfs_cce*
	# rm -f bin/*.o
	# rm -f bin/*.cu.o
	rm -rf bin/*
