#!/bin/bash
make clean
make power -j
./fft_2d_baseline_power -b 2048 -x 512 -y 512
./fft_2d_tc_power -b 2048 -x 512 -y 512
./fft_2d_cc_power -b 2048 -x 512 -y 512