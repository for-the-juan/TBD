# #!/bin/bash
set -e

start=$(date +"%Y-%m-%d %H:%M:%S")
echo "Power test start time: $start"

# ===== 1-GEMV =====
echo "****   GEMV power start  ****"
cd power
./power_monitor GEMV &
MONITOR_PID=$!
cd ../benchmark/GEMV
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   GEMV power finish  ****"
echo

# ===== 2-GEMM =====
echo "****   GEMM power start  ****"
cd power
./power_monitor GEMM &
MONITOR_PID=$!
cd ../benchmark/GEMM
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   GEMM power finish  ****"
echo

# ===== 3-SpMV =====
echo "****   SpMV power start  ****"
cd power
./power_monitor SpMV &
MONITOR_PID=$!
cd ../benchmark/SpMV
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   SpMV power finish  ****"
echo

# ===== 4-SpGEMM =====
echo "****   SpGEMM power start  ****"
cd power
./power_monitor SpGEMM &
MONITOR_PID=$!
cd ../benchmark/SpGEMM
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   SpGEMM power finish  ****"
echo

# ===== 5-FFT =====
echo "****   FFT power start  ****"
cd power
./power_monitor FFT &
MONITOR_PID=$!
cd ../benchmark/FFT
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   FFT power finish  ****"
echo

# ===== 6-Stencil =====
echo "****   Stencil power start  ****"
cd power
./power_monitor Stencil &
MONITOR_PID=$!
cd ../benchmark/Stencil
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   Stencil power finish  ****"
echo

# ===== 7-Reduction =====
echo "****   Reduction power start  ****"
cd power
./power_monitor Reduction &
MONITOR_PID=$!
cd ../benchmark/Reduction
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   Reduction power finish  ****"
echo

# ===== 8-Scan =====
echo "****   Scan power start  ****"
cd power
./power_monitor Scan &
MONITOR_PID=$!
cd ../benchmark/Scan
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   Scan power finish  ****"
echo

# ===== 9-BFS =====
echo "****   BFS power start  ****"
cd power
./power_monitor BFS &
MONITOR_PID=$!
cd ../benchmark/BFS
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   BFS power finish  ****"
echo

# ===== 10-PiC =====
echo "****   PiC power start  ****"
cd power
./power_monitor PiC &
MONITOR_PID=$!
cd ../benchmark/PiC
sh power.sh
kill $MONITOR_PID
cd ../..
echo "****   PiC power finish  ****"
echo

# ===== plot figure =====
cd script
python3 power_draw.py
python3 edp_pro.py
python3 edp_draw.py

cd ..

end=$(date +"%Y-%m-%d %H:%M:%S")
echo "Power test end time:   $end"