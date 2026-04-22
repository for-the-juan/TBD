make clean
make ITEMS_THREAD=16 power
./reduction_baseline_power 65536
./reduction_tc_power 1024 65536
./reduction_cc_power 1024 65536
./reduction_cce_power 1024 65536
