#!/bin/bash
make clean
make power M_TILES=512 N_TILES=512 K_TILES=1024

./gemm_baseline_power 4096 4096 4096
./gemm_tc_cc_power --kernel 2
