#include <cuda_runtime.h>
#include <cufft.h>
#include <cufftXt.h>
#include <cstdlib>
#include <cuda_fp16.h>

double *data_host, *data_device;
cufftHandle plan;
int Nx, Ny, N_batch;

void setup_2d(double *data, int nx, int ny, int n_batch)
{
    Nx = nx;
    Ny = ny;
    N_batch = n_batch;

    data_host = (double *)malloc(sizeof(double) * Nx * Ny * N_batch * 2);
    for (int i = 0; i < N_batch; ++i)
        for (int j = 0; j < Nx * Ny; ++j)
        {
            data_host[(j + i * Nx * Ny) * 2 + 0] = ((double)data[0 + j * 2 + i * Nx * Ny * 2]);
            data_host[(j + i * Nx * Ny) * 2 + 1] = ((double)data[1 + j * 2 + i * Nx * Ny * 2]);
        }

    cudaMalloc(&data_device, sizeof(double) * Nx * Ny * N_batch * 2);
    cudaMemcpy(data_device, data_host, sizeof(double) * Nx * Ny * N_batch * 2, cudaMemcpyHostToDevice);
    
    long long p_n[2];
    size_t worksize[1];
    p_n[0] = Nx;
    p_n[1] = Ny;
    cufftCreate(&plan);
    cufftXtMakePlanMany(plan, 2, p_n, NULL, 0, 0, CUDA_C_64F, NULL, 0, 0, CUDA_C_64F, N_batch, worksize, CUDA_C_64F);
}

void doit_2d(int iter)
{
    for (int i = 0; i < iter; ++i)
        cufftXtExec(plan, data_device, data_device, CUFFT_FORWARD);
    cudaDeviceSynchronize(); 
}

void finalize_2d(double *result)
{
    cudaMemcpy(data_host, data_device, sizeof(double) * Nx * Ny * N_batch * 2, cudaMemcpyDeviceToHost);

    for (int i = 0; i < N_batch; ++i)
        for (int j = 0; j < Nx * Ny; ++j)
        {
            result[0 + j * 2 + i * Nx * Ny * 2] = (data_host[(j + i * Nx * Ny) * 2 + 0]);
            result[1 + j * 2 + i * Nx * Ny * 2] = (data_host[(j + i * Nx * Ny) * 2 + 1]);
        }
}