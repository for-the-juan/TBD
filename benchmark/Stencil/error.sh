make clean
make error DIM_M=10240 DIM_N=10240 -j
./baseline_2d_error
./stencil_2d_error star2d1r 10240 10240 1000

