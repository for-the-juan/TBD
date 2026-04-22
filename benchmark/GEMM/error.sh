#!/bin/bash
make clean
# make M_TILES=512 N_TILES=512 K_TILES=1024 error

# ./gemm_baseline_error 4096 4096 4096
# ./gemm_tc_cc_error --kernel 2

make error M_TILES=32 N_TILES=32 K_TILES=64
./gemm_baseline_error 256 256 256
./gemm_tc_cc_error --kernel 2
