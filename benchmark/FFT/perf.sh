#!/bin/bash
make clean
make perf -j

./fft_2d_baseline_perf -b 2048 -x 256 -y 256
./fft_2d_baseline_perf -b 2048 -x 256 -y 512
./fft_2d_baseline_perf -b 2048 -x 256 -y 1024
./fft_2d_baseline_perf -b 2048 -x 512 -y 256
./fft_2d_baseline_perf -b 2048 -x 512 -y 512

./fft_2d_tc_perf -b 2048 -x 256 -y 256
./fft_2d_tc_perf -b 2048 -x 256 -y 512
./fft_2d_tc_perf -b 2048 -x 256 -y 1024
./fft_2d_tc_perf -b 2048 -x 512 -y 256
./fft_2d_tc_perf -b 2048 -x 512 -y 512

./fft_2d_cc_perf -b 2048 -x 256 -y 256
./fft_2d_cc_perf -b 2048 -x 256 -y 512
./fft_2d_cc_perf -b 2048 -x 256 -y 1024
./fft_2d_cc_perf -b 2048 -x 512 -y 256
./fft_2d_cc_perf -b 2048 -x 512 -y 512