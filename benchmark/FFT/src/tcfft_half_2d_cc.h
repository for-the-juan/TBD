#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>

struct tcfftHandle
{
    int Nx, Ny, N_batch;
    int radices_x[3] = {16, 16, 2};
    int radices_y[3] = {16, 16, 2};
    int n_radices_x, n_radices_y;
    int mergings[2] = {0, 0};
    void (*layer_0[3])(double2 *, double *, double *);
    void (*layer_1[3])(int, double2 *, double *, double *);
    double *F_real, *F_imag;
    double *F_real_tmp, *F_imag_tmp;
};

void tcfftExec(tcfftHandle plan, double *data);
void tcfftCreate(tcfftHandle *plan, int nx, int ny, int n_batch);
