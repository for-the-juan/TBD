ROOT := ../..
include $(ROOT)/config.mk

NVCC_FLAGS = -O3 -m64 $(BASE_NVCC_FLAGS)

# #ENVIRONMENT_PARAMETERS
# CUDA_INSTALL_PATH = /usr/local/cuda-12.0

CUDA_LIBS = -lcusparse -lcublas -lnvidia-ml -lpthread
LIBS =  -lineinfo $(CUDA_LIBS)

#options
OPTIONS = -Xcompiler -fopenmp-simd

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

.PHONY: all cce tc cc baseline clean power error perf

power: all
error: all
perf: all

all: cce tc cc baseline

cce:
	$(NVCC) $(NVCC_FLAGS) src/main_cce.cu -o spmv_cce$(SUFFIX)  -D f64 $(OPTIONS) $(LIBS) 

tc:
	$(NVCC) $(NVCC_FLAGS) src/main_tc.cu -o spmv_tc$(SUFFIX)  -D f64 $(OPTIONS) $(LIBS) 

cc:
	$(NVCC) $(NVCC_FLAGS) src/main_cc.cu -o spmv_cc$(SUFFIX)  -D f64 $(OPTIONS) $(LIBS) 

baseline:
	$(NVCC) $(NVCC_FLAGS) src/main_baseline.cu -o spmv_baseline$(SUFFIX)  -D f64 $(OPTIONS) $(LIBS) 



clean: 
	rm -rf spmv_tc*
	rm -rf spmv_cc*
	rm -rf spmv_cce*
	rm -rf spmv_baseline*