make clean
make ITEMS_THREAD=1 perf
./reduction_baseline_perf 65536
./reduction_tc_perf 64 65536
./reduction_cc_perf 64 65536
./reduction_cce_perf 64 65536


make clean
make ITEMS_THREAD=2 perf
./reduction_baseline_perf 65536
./reduction_tc_perf 128 65536
./reduction_cc_perf 128 65536
./reduction_cce_perf 128 65536


make clean
make ITEMS_THREAD=4 perf
./reduction_baseline_perf 65536
./reduction_tc_perf 256 65536
./reduction_cc_perf 256 65536
./reduction_cce_perf 256 65536


make clean
make ITEMS_THREAD=8 perf
./reduction_baseline_perf 65536
./reduction_tc_perf 512 65536
./reduction_cc_perf 512 65536
./reduction_cce_perf 512 65536


make clean
make ITEMS_THREAD=16 perf
./reduction_baseline_perf 65536
./reduction_tc_perf 1024 65536
./reduction_cc_perf 1024 65536
./reduction_cce_perf 1024 65536
