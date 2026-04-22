make clean
make power -j

./spgemm_baseline_power ./../../input/spgemm_spmv/raefsky3.mtx 0
./spgemm_tc_power ./../../input/spgemm_spmv/raefsky3.mtx 0
./spgemm_cc_power ./../../input/spgemm_spmv/raefsky3.mtx 0
./spgemm_cce_power ./../../input/spgemm_spmv/raefsky3.mtx 0


