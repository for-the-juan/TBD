make clean
make ITEMS_THREAD=16 error
./reduction_baseline_error 65536
./reduction_tc_error 1024 65536
./reduction_cc_error 1024 65536
./reduction_cce_error 1024 65536
