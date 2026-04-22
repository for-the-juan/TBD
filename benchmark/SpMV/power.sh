#!/bin/bash
make clean
make power -j
./spmv_baseline_power ./../../input/spgemm_spmv/bcsstk39.mtx
./spmv_tc_power ./../../input/spgemm_spmv/bcsstk39.mtx
./spmv_cc_power ./../../input/spgemm_spmv/bcsstk39.mtx
./spmv_cce_power ./../../input/spgemm_spmv/bcsstk39.mtx


