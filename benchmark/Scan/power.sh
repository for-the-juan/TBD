make clean
make ITEMS_THREAD=16 power
./prefixsum_baseline_power 65536
./prefixsum_tc_power 1024 65536
./prefixsum_cc_power 1024 65536
./prefixsum_cce_power 1024 65536
