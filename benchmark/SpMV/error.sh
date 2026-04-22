#!/bin/bash
make clean
make error -j

./spmv_baseline_error ./../../input/spgemm_spmv/bcsstk39.mtx
./spmv_tc_error ./../../input/spgemm_spmv/bcsstk39.mtx
./spmv_cc_error ./../../input/spgemm_spmv/bcsstk39.mtx
./spmv_cce_error ./../../input/spgemm_spmv/bcsstk39.mtx
