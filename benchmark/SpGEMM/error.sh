make clean
make error -j

./spgemm_baseline_error ./../../input/spgemm_spmv/bcsstk39.mtx 1
./spgemm_tc_error ./../../input/spgemm_spmv/bcsstk39.mtx 1
./spgemm_cc_error ./../../input/spgemm_spmv/bcsstk39.mtx 1
./spgemm_cce_error ./../../input/spgemm_spmv/bcsstk39.mtx 1