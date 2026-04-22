#!/bin/bash

start=$(date +"%Y-%m-%d %H:%M:%S")
echo "Error test start time: $start"

# ===== 1-GEMV =====
echo "****   GEMV error start  ****"
cd benchmark/GEMV
rm -f data/error_*
sh error.sh
echo "****   GEMV error finish  ****"
echo " "

# ===== 2-GEMM =====
echo "****   GEMM error start  ****"
cd ../../benchmark/GEMM
rm -f data/error_*
sh error.sh
echo "****   GEMM error finish  ****"
echo " "

# ===== 3-SpMV =====
echo "****   SpMV error start  ****"
cd ../../benchmark/SpMV
rm -f data/error_*
sh error.sh
echo "****   SpMV error finish  ****"
echo " "

# ===== 4-SpGEMM =====
echo "****   SpGEMM error start  ****"
cd ../../benchmark/SpGEMM
rm -f data/error_*
sh error.sh
echo "****   SpGEMM error finish  ****"
echo " "

# ===== 5-FFT =====
echo "****   FFT error start  ****"
cd ../../benchmark/FFT
rm -f data/error_*
sh error.sh
echo "****   FFT error finish  ****"
echo " "

# ===== 6-Stencil =====
echo "****   Stencil error start  ****"
cd ../../benchmark/Stencil
rm -f data/error_*
sh error.sh
echo "****   Stencil error finish  ****"
echo " "

# ===== 7-Reduction =====
echo "****   Reduction error start  ****"
cd ../../benchmark/Reduction
rm -f data/error_*
sh error.sh
echo "****   Reduction error finish  ****"
echo " "

# ===== 8-Scan =====
echo "****   Scan error start  ****"
cd ../../benchmark/Scan
rm -f data/error_*
sh error.sh
echo "****   Scan error finish  ****"
echo " "

# ===== 10-PiC =====
echo "****   PiC error start  ****"
cd ../../benchmark/PiC
rm -f data/error_*
sh error.sh
echo "****   PiC error finish  ****"
echo " "

# ===== merge data & show =====
cd ../../script
python3 merge_error.py 

cd ..

end=$(date +"%Y-%m-%d %H:%M:%S")
echo "Error test end time:   $end"