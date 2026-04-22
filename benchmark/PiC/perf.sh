#!/bin/bash
make clean
make perf

./pic_baseline_perf 65536
./pic_baseline_perf 131072
./pic_baseline_perf 262144
./pic_baseline_perf 524288
./pic_baseline_perf 1048576

./pic_cc_perf 65536
./pic_cc_perf 131072
./pic_cc_perf 262144
./pic_cc_perf 524288
./pic_cc_perf 1048576

./pic_tc_perf 65536
./pic_tc_perf 131072
./pic_tc_perf 262144
./pic_tc_perf 524288
./pic_tc_perf 1048576