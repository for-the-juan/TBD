ROOT := ../..
include $(ROOT)/config.mk

#compilers

# NVCC=/usr/local/cuda-12.0/bin/nvcc
# NVCC=/usr/local/cuda-12.8/bin/nvcc

NVCC_FLAGS = -O3 -ccbin gcc -m64 $(BASE_NVCC_FLAGS)

# #ENVIRONMENT_PARAMETERS
# CUDA_INSTALL_PATH = /usr/local/cuda-12.8
# -I$(CUDA_INSTALL_PATH)/include

#includes
INCLUDES = -I../GEMM/common/

CUDA_LIBS = -lcusparse -lcublas
LIBS =  -lm -lineinfo $(CUDA_LIBS)

#options
OPTIONS = -Xcompiler -fopenmp

ifeq ($(filter power,$(MAKECMDGOALS)),power)
    NVCC_FLAGS += -DPOWER
	SUFFIX = _power
endif

ifeq ($(filter error,$(MAKECMDGOALS)),error)
    NVCC_FLAGS += -DPRECISION
	SUFFIX = _error
endif

ifeq ($(filter perf,$(MAKECMDGOALS)),perf)
	SUFFIX = _perf
endif
.PHONY: all perf power error clean
power: all
error:all
perf:all
all: spgemm_baseline spgemm_tc spgemm_cc spgemm_cce

spgemm_baseline:
	$(NVCC) $(NVCC_FLAGS) src/AmgT_spgemm_test.cu -o spgemm_baseline$(SUFFIX) $(INCLUDES) $(OPTIONS) $(LIBS) -DSPGEMM_CUSPARSE
spgemm_tc:
	$(NVCC) $(NVCC_FLAGS) src/AmgT_spgemm_test.cu -o spgemm_tc$(SUFFIX) $(INCLUDES) $(OPTIONS) $(LIBS) -DTC
spgemm_cc:
	$(NVCC) $(NVCC_FLAGS) src/AmgT_spgemm_test.cu -o spgemm_cc$(SUFFIX) $(INCLUDES) $(OPTIONS) $(LIBS) -DCC
spgemm_cce:
	$(NVCC) $(NVCC_FLAGS) src/AmgT_spgemm_test.cu -o spgemm_cce$(SUFFIX) $(INCLUDES) $(OPTIONS) $(LIBS) -DCCE

clean:
	rm -f spgemm_baseline_* spgemm_tc_* spgemm_cc_* spgemm_cce_*