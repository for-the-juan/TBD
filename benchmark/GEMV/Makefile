# =========[ Configurable Settings ]=========
ROOT := ../..
include $(ROOT)/config.mk

# #ENVIRONMENT_PARAMETERS
NVCC_FLAGS=-O3 -ccbin gcc -m64 $(BASE_NVCC_FLAGS) 

CUDA_LIBS = -lcusparse -lcublas
LIBS =  -lm -lineinfo $(CUDA_LIBS)

#options
OPTIONS = -Xcompiler -fopenmp

ifeq ($(filter power,$(MAKECMDGOALS)),power)
    NVCC_FLAGS += -DPOWER
endif

ifeq ($(filter error,$(MAKECMDGOALS)),error)
    NVCC_FLAGS += -DPRECISION
endif

error:
	$(NVCC) $(NVCC_FLAGS) main.cu -o gemv_error $(INCLUDES) $(OPTIONS) $(LIBS) 
	
power:
	$(NVCC) $(NVCC_FLAGS) main.cu -o gemv_power $(INCLUDES) $(OPTIONS) $(LIBS) 

perf:
	$(NVCC) $(NVCC_FLAGS) main.cu -o gemv_perf $(INCLUDES) $(OPTIONS) $(LIBS) 

clean:
	rm -rf gemv_error gemv_power gemv_perf