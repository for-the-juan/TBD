#!/bin/bash
make clean
make perf M_TILES=32 N_TILES=32 K_TILES=64
./gemm_baseline_perf 256 256 256
./gemm_tc_cc_perf --kernel 2

make clean
make perf M_TILES=64 N_TILES=64 K_TILES=128
./gemm_baseline_perf 512 512 512
./gemm_tc_cc_perf --kernel 2

make clean
make perf M_TILES=128 N_TILES=128 K_TILES=256
./gemm_baseline_perf 1024 1024 1024
./gemm_tc_cc_perf --kernel 2

make clean
make perf M_TILES=256 N_TILES=256 K_TILES=512
./gemm_baseline_perf 2048 2048 2048
./gemm_tc_cc_perf --kernel 2

make clean
make perf M_TILES=512 N_TILES=512 K_TILES=1024
./gemm_baseline_perf 4096 4096 4096
./gemm_tc_cc_perf --kernel 2
