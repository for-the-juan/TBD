#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: sh run_perf.sh [Ampere|Hopper|Blackwell]"
    echo "Example: sh run_perf.sh Ampere"
    exit 1
fi

GPU_NAME=$1

cd ..


# ===== 1-SpMV =====
echo "****   SpMV perf start  ****"
cd benchmark/SpMV
rm -f data/perf_*
sh perf.sh
echo "****   SpMV perf finish  ****"
echo " "

# ===== 2-Reduction =====
echo "****   Reduction perf start  ****"
cd ../../benchmark/Reduction
rm -f data/perf_*
sh perf.sh
echo "****   Reduction perf finish  ****"
echo " "

# ===== 3-Scan =====
echo "****   Scan perf start  ****"
cd ../../benchmark/Scan
rm -f data/perf_*
sh perf.sh
echo "****   Scan perf finish  ****"
echo " "

# ===== 4-FFT =====
echo "****   FFT perf start  ****"
cd ../../benchmark/FFT
rm -f data/perf_*
sh perf.sh
echo "****   FFT perf finish  ****"
echo " "


# ===== merge data & plot figure =====
cd ../../quick_test
python3 merge_perf.py "$GPU_NAME"
python3 perf_draw.py

python3 merge_speedup.py
python3 CCEvsTC.py 
python3 CCvsTC.py
python3 TCvsBase.py
