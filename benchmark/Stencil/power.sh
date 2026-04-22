make clean
make power DIM_L=512 DIM_M=512 DIM_N=512
./baseline_3d_power
./stencil_3d_power star3d1r 512 512 512 1000