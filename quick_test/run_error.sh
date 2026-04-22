#!/bin/bash
set -e

cd ..

# ===== 1-SpMV =====
echo "****   SpMV error start  ****"
cd benchmark/SpMV
rm -f data/error_*
sh error.sh
echo "****   SpMV error finish  ****"
echo " "

# ===== 2-Reduction =====
echo "****   Reduction error start  ****"
cd ../../benchmark/Reduction
rm -f data/error_*
sh error.sh
echo "****   Reduction error finish  ****"
echo " "

# ===== 3-Scan =====
echo "****   Scan error start  ****"
cd ../../benchmark/Scan
rm -f data/error_*
sh error.sh
echo "****   Scan error finish  ****"
echo " "

# ===== 4-FFT =====
echo "****   FFT error start  ****"
cd ../../benchmark/FFT
rm -f data/error_*
sh error.sh
echo "****   FFT error finish  ****"
echo " "

# ===== merge data & show =====
cd ../../quick_test
python3 merge_error.py 
