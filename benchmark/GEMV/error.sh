#!/bin/bash
make clean
echo "GEMV compile"
make error
echo "GEMV run"
./gemv_error 40960 16
echo "the results are saved in data/error_gemv.csv"