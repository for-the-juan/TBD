# =========[ Configurable Settings ]=========
ROOT := ../..
include $(ROOT)/config.mk

CXXFLAGS := -std=c++17 -lcublas $(BASE_NVCC_FLAGS) -res-usage -lcudart -lcufft -lineinfo -Xcompiler -fopenmp \
            -Ifftw3/include \
            -Lfftw3/lib -lfftw3

ifdef DEBUG
CXXFLAGS += -g -G
endif

ifeq ($(filter power,$(MAKECMDGOALS)),power)
    CXXFLAGS += -DPOWER
endif


.PHONY: all clean power error perf

power: fft_2d_cc_power fft_2d_tc_power fft_2d_baseline_power
error: fft_2d_cc_error fft_2d_tc_error fft_2d_baseline_error
perf:  all
all: fft_2d_cc_perf fft_2d_tc_perf fft_2d_baseline_perf


fft_2d_cc_error: src/accuracy_2d.cpp src/tcfft_doit_half_2d_cc.cpp src/tcfft_half_2d_cc.cu
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DCC

fft_2d_cc_perf: src/speed_2d.cpp src/tcfft_doit_half_2d_cc.cpp src/tcfft_half_2d_cc.cu
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DCC

fft_2d_cc_power: src/speed_2d.cpp src/tcfft_doit_half_2d_cc.cpp src/tcfft_half_2d_cc.cu
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DCC


fft_2d_tc_error: src/accuracy_2d.cpp src/tcfft_doit_half_2d_tc.cpp src/tcfft_half_2d_tc.cu
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DTC

fft_2d_tc_perf: src/speed_2d.cpp src/tcfft_doit_half_2d_tc.cpp src/tcfft_half_2d_tc.cu
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DTC

fft_2d_tc_power: src/speed_2d.cpp src/tcfft_doit_half_2d_tc.cpp src/tcfft_half_2d_tc.cu
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DTC


fft_2d_baseline_error: src/accuracy_2d.cpp src/cufft_doit_half_2d.cpp
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DBASELINE

fft_2d_baseline_perf: src/speed_2d.cpp src/cufft_doit_half_2d.cpp
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DBASELINE

fft_2d_baseline_power: src/speed_2d.cpp src/cufft_doit_half_2d.cpp
	$(NVCC) $^ -o $@ $(CXXFLAGS) -DBASELINE

clean:
	rm -f fft_2d_*
