#!/bin/bash
make clean
echo "GEMV compile"
make perf
echo "GEMV run"
./gemv_perf 4096 16
./gemv_perf 4096 32
./gemv_perf 11008 16
./gemv_perf 32000 16
./gemv_perf 40960 16
echo "the results are saved in data/perf_gemv.csv"