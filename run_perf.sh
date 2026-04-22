#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: sh run_perf.sh [Ampere|Hopper|Blackwell]"
    echo "Example: sh run_perf.sh Ampere"
    exit 1
fi

GPU_NAME=$1

start=$(date +"%Y-%m-%d %H:%M:%S")
echo "Performance test start time: $start"

# ===== 1-GEMV =====
echo "****   GEMV perf start  ****"
cd benchmark/GEMV
rm -f data/perf_*
sh perf.sh
echo "****   GEMV perf finish  ****"
echo " "

# ===== 2-GEMM =====
echo "****   GEMM perf start  ****"
cd ../../benchmark/GEMM
rm -f data/perf_*
sh perf.sh
echo "****   GEMM perf finish  ****"
echo " "

# ===== 3-SpMV =====
echo "****   SpMV perf start  ****"
cd ../../benchmark/SpMV
rm -f data/perf_*
sh perf.sh
echo "****   SpMV perf finish  ****"
echo " "

# ===== 4-SpGEMM =====
echo "****   SpGEMM perf start  ****"
cd ../../benchmark/SpGEMM
rm -f data/perf_*
sh perf.sh
echo "****   SpGEMM perf finish  ****"
echo " "

# ===== 5-FFT =====
echo "****   FFT perf start  ****"
cd ../../benchmark/FFT
rm -f data/perf_*
sh perf.sh
echo "****   FFT perf finish  ****"
echo " "

# ===== 6-Stencil =====
echo "****   Stencil perf start  ****"
cd ../../benchmark/Stencil
rm -f data/perf_*
sh perf.sh
echo "****   Stencil perf finish  ****"
echo " "

# ===== 7-Reduction =====
echo "****   Reduction perf start  ****"
cd ../../benchmark/Reduction
rm -f data/perf_*
sh perf.sh
echo "****   Reduction perf finish  ****"
echo " "

# ===== 8-Scan =====
echo "****   Scan perf start  ****"
cd ../../benchmark/Scan
rm -f data/perf_*
sh perf.sh
echo "****   Scan perf finish  ****"
echo " "

# ===== 9-BFS =====
echo "****   BFS perf start  ****"
cd ../../benchmark/BFS
rm -f data/perf_*
sh perf.sh
echo "****   BFS perf finish  ****"
echo " "

# ===== 10-PiC =====
echo "****   PiC perf start  ****"
cd ../../benchmark/PiC
rm -f data/perf_*
sh perf.sh
echo "****   PiC perf finish  ****"
echo " "

# ===== merge data & plot figure =====
cd ../../script
python3 merge_perf.py "$GPU_NAME"
python3 perf_draw.py

python3 merge_speedup.py
python3 CCEvsTC.py 
python3 CCvsTC.py
python3 TCvsBase.py

cd ..

end=$(date +"%Y-%m-%d %H:%M:%S")
echo "Performance test end time:   $end"