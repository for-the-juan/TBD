make clean
make ITEMS_THREAD=1 perf
./prefixsum_baseline_perf 65536
./prefixsum_tc_perf 64 65536
./prefixsum_cc_perf 64 65536
./prefixsum_cce_perf 64 65536


make clean
make ITEMS_THREAD=2 perf
./prefixsum_baseline_perf 65536
./prefixsum_tc_perf 128 65536
./prefixsum_cc_perf 128 65536
./prefixsum_cce_perf 128 65536


make clean
make ITEMS_THREAD=4 perf
./prefixsum_baseline_perf 65536
./prefixsum_tc_perf 256 65536
./prefixsum_cc_perf 256 65536
./prefixsum_cce_perf 256 65536


make clean
make ITEMS_THREAD=8 perf
./prefixsum_baseline_perf 65536
./prefixsum_tc_perf 512 65536
./prefixsum_cc_perf 512 65536
./prefixsum_cce_perf 512 65536


make clean
make ITEMS_THREAD=16 perf
./prefixsum_baseline_perf 65536
./prefixsum_tc_perf 1024 65536
./prefixsum_cc_perf 1024 65536
./prefixsum_cce_perf 1024 65536
