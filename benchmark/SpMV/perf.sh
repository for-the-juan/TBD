#!/bin/bash
make clean
make perf -j

./spmv_baseline_perf ./../../input/spgemm_spmv/spmsrtls.mtx
./spmv_baseline_perf ./../../input/spgemm_spmv/Chevron1.mtx
./spmv_baseline_perf ./../../input/spgemm_spmv/raefsky3.mtx
./spmv_baseline_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx
./spmv_baseline_perf ./../../input/spgemm_spmv/bcsstk39.mtx

./spmv_tc_perf ./../../input/spgemm_spmv/spmsrtls.mtx
./spmv_tc_perf ./../../input/spgemm_spmv/Chevron1.mtx
./spmv_tc_perf ./../../input/spgemm_spmv/raefsky3.mtx
./spmv_tc_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx
./spmv_tc_perf ./../../input/spgemm_spmv/bcsstk39.mtx

./spmv_cc_perf ./../../input/spgemm_spmv/spmsrtls.mtx
./spmv_cc_perf ./../../input/spgemm_spmv/Chevron1.mtx
./spmv_cc_perf ./../../input/spgemm_spmv/raefsky3.mtx
./spmv_cc_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx
./spmv_cc_perf ./../../input/spgemm_spmv/bcsstk39.mtx

./spmv_cce_perf ./../../input/spgemm_spmv/spmsrtls.mtx
./spmv_cce_perf ./../../input/spgemm_spmv/Chevron1.mtx
./spmv_cce_perf ./../../input/spgemm_spmv/raefsky3.mtx
./spmv_cce_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx
./spmv_cce_perf ./../../input/spgemm_spmv/bcsstk39.mtx
