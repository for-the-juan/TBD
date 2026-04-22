#!/bin/bash
make clean
make perf -j

./spgemm_baseline_perf ./../../input/spgemm_spmv/spmsrtls.mtx 0
./spgemm_baseline_perf ./../../input/spgemm_spmv/Chevron1.mtx 0
./spgemm_baseline_perf ./../../input/spgemm_spmv/raefsky3.mtx 0
./spgemm_baseline_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx 0
./spgemm_baseline_perf ./../../input/spgemm_spmv/bcsstk39.mtx 0

./spgemm_tc_perf ./../../input/spgemm_spmv/spmsrtls.mtx 0
./spgemm_tc_perf ./../../input/spgemm_spmv/Chevron1.mtx 0
./spgemm_tc_perf ./../../input/spgemm_spmv/raefsky3.mtx 0
./spgemm_tc_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx 0
./spgemm_tc_perf ./../../input/spgemm_spmv/bcsstk39.mtx 0

./spgemm_cc_perf ./../../input/spgemm_spmv/spmsrtls.mtx 0
./spgemm_cc_perf ./../../input/spgemm_spmv/Chevron1.mtx 0
./spgemm_cc_perf ./../../input/spgemm_spmv/raefsky3.mtx 0
./spgemm_cc_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx 0
./spgemm_cc_perf ./../../input/spgemm_spmv/bcsstk39.mtx 0

./spgemm_cce_perf ./../../input/spgemm_spmv/spmsrtls.mtx 0
./spgemm_cce_perf ./../../input/spgemm_spmv/Chevron1.mtx 0
./spgemm_cce_perf ./../../input/spgemm_spmv/raefsky3.mtx 0
./spgemm_cce_perf ./../../input/spgemm_spmv/conf5_4-8x8-10.mtx 0
./spgemm_cce_perf ./../../input/spgemm_spmv/bcsstk39.mtx 0


