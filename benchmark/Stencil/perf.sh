make clean
make perf DIM_M=1024 DIM_N=1024 -j
./baseline_2d_perf
./stencil_2d_perf star2d1r 1024 1024 1000

make clean
make perf DIM_M=5120 DIM_N=5120 -j
./baseline_2d_perf
./stencil_2d_perf star2d1r 5120 5120 1000

make clean
make perf DIM_M=10240 DIM_N=10240 -j
./baseline_2d_perf
./stencil_2d_perf star2d1r 10240 10240 1000

make clean
make perf DIM_L=256 DIM_M=256 DIM_N=256 -j
./baseline_3d_perf
./stencil_3d_perf star3d1r 256 256 256 1000

make clean
make perf DIM_L=512 DIM_M=512 DIM_N=512 -j
./baseline_3d_perf
./stencil_3d_perf star3d1r 512 512 512 1000