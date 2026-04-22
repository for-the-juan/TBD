# #!/bin/bash
set -e

cd ..

# ===== 1-SpMV =====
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

# ===== 2-Reduction =====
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

# ===== 3-Scan =====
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

# ===== 4-FFT =====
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

# ===== figure =====
cd quick_test
python3 power_draw.py
python3 edp_pro.py
python3 edp_draw.py