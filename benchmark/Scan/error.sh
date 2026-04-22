make clean
make ITEMS_THREAD=16 error
./prefixsum_baseline_error 65536
./prefixsum_tc_error 1024 65536
./prefixsum_cc_error 1024 65536
./prefixsum_cce_error 1024 65536
