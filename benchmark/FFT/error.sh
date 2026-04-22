#!/bin/bash
make clean
make error -j
export LD_LIBRARY_PATH=$PWD/fftw3/lib:$LD_LIBRARY_PATH
./fft_2d_baseline_error -b 1 -x 512 -y 512
./fft_2d_tc_error -b 1 -x 512 -y 512
./fft_2d_cc_error -b 1 -x 512 -y 512