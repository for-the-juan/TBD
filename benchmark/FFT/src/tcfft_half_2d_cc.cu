#include "tcfft_half_2d_cc.h"
using namespace nvcuda;
// const int WARP_SIZE = 32, WMMA_M = 16, WMMA_N = 16, WMMA_K = 16, CONT_SIZE = 32;

__device__ __forceinline__ void load_matrix_a(double *fragA, double *A, int stride, int row, int col)
{
    fragA[0] = A[row * stride + col * 2];
    fragA[1] = A[row * stride + col * 2 + 1];
    fragA[2] = A[(row + 8) * stride + col * 2];
    fragA[3] = A[(row + 8) * stride + col * 2 + 1];
    fragA[4] = A[row * stride + 8 + col * 2];
    fragA[5] = A[row * stride + 8 + col * 2 + 1];
    fragA[6] = A[(row + 8) * stride + 8 + col * 2];
    fragA[7] = A[(row + 8) * stride + 8 + col * 2 + 1];
}

__device__ __forceinline__ void load_matrix_b(double *fragA, double *A, int stride, int row, int col)
{
    fragA[0] = A[row * stride + col * 2];
    fragA[1] = A[row * stride + col * 2 + 1];
    fragA[2] = A[row * stride + 8 + col * 2];
    fragA[3] = A[row * stride + 8 + col * 2 + 1];
    fragA[4] = A[(row + 8) * stride + col * 2];
    fragA[5] = A[(row + 8) * stride + col * 2 + 1];
    fragA[6] = A[(row + 8) * stride + 8 + col * 2];
    fragA[7] = A[(row + 8) * stride + 8 + col * 2 + 1];
}
__device__ __forceinline__ void store_matrix(double *C, double *fragC, int row, int col)
{
    C[row * 16 + col * 2] = fragC[0];
    C[row * 16 + col * 2 + 1] = fragC[1];
    C[(row + 8) * 16 + col * 2] = fragC[2];
    C[(row + 8) * 16 + col * 2 + 1] = fragC[3];
    C[row * 16 + 8 + col * 2] = fragC[4];
    C[row * 16 + 8 + col * 2 + 1] = fragC[5];
    C[(row + 8) * 16 + 8 + col * 2] = fragC[6];
    C[(row + 8) * 16 + 8 + col * 2 + 1] = fragC[7];
}

__device__ __forceinline__
void fp16_16_cuda_gemm_ptx(double *__restrict__ acc, double *__restrict__ frag_a, double *__restrict__ frag_b, int row, int col)
{
// #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        int ridx = row * 4 + i;
        int cidx0 = col * 8 + i;
        int cidx1 = col * 8 + 4 + i;

        // preload a
        double a0 = __shfl_sync(0xffffffff, frag_a[0], ridx);
        double a1 = __shfl_sync(0xffffffff, frag_a[1], ridx);
        double a2 = __shfl_sync(0xffffffff, frag_a[2], ridx);
        double a3 = __shfl_sync(0xffffffff, frag_a[3], ridx);
        double a4 = __shfl_sync(0xffffffff, frag_a[4], ridx);
        double a5 = __shfl_sync(0xffffffff, frag_a[5], ridx);
        double a6 = __shfl_sync(0xffffffff, frag_a[6], ridx);
        double a7 = __shfl_sync(0xffffffff, frag_a[7], ridx);

        // preload b tile0
        double b0 = __shfl_sync(0xffffffff, frag_b[0], cidx0);
        double b1 = __shfl_sync(0xffffffff, frag_b[1], cidx0);
        double b2 = __shfl_sync(0xffffffff, frag_b[2], cidx0);
        double b3 = __shfl_sync(0xffffffff, frag_b[3], cidx0);

        double b0_1 = __shfl_sync(0xffffffff, frag_b[0], cidx1);
        double b1_1 = __shfl_sync(0xffffffff, frag_b[1], cidx1);
        double b2_1 = __shfl_sync(0xffffffff, frag_b[2], cidx1);
        double b3_1 = __shfl_sync(0xffffffff, frag_b[3], cidx1);

        // tile 0: left-up
        acc[0] += a0 * b0 + a1 * b1 + a4 * b2 + a5 * b3;
        acc[1] += a0 * b0_1 + a1 * b1_1 + a4 * b2_1 + a5 * b3_1;

        // tile 1: left-down
        acc[2] += a2 * b0 + a3 * b1 + a6 * b2 + a7 * b3;
        acc[3] += a2 * b0_1 + a3 * b1_1 + a6 * b2_1 + a7 * b3_1;

        // preload b tile2
        double b4 = __shfl_sync(0xffffffff, frag_b[4], cidx0);
        double b5 = __shfl_sync(0xffffffff, frag_b[5], cidx0);
        double b6 = __shfl_sync(0xffffffff, frag_b[6], cidx0);
        double b7 = __shfl_sync(0xffffffff, frag_b[7], cidx0);

        double b4_1 = __shfl_sync(0xffffffff, frag_b[4], cidx1);
        double b5_1 = __shfl_sync(0xffffffff, frag_b[5], cidx1);
        double b6_1 = __shfl_sync(0xffffffff, frag_b[6], cidx1);
        double b7_1 = __shfl_sync(0xffffffff, frag_b[7], cidx1);

        // tile 2: right-up
        acc[4] += a0 * b4 + a1 * b5 + a4 * b6 + a5 * b7;
        acc[5] += a0 * b4_1 + a1 * b5_1 + a4 * b6_1 + a5 * b7_1;

        // tile 3: right-down
        acc[6] += a2 * b4 + a3 * b5 + a6 * b6 + a7 * b7;
        acc[7] += a2 * b4_1 + a3 * b5_1 + a6 * b6_1 + a7 * b7_1;
    }
}

// __device__ __forceinline__ void fp16_16_cuda_gemm_ptx(double *acc, double *frag_a, double *frag_b, int row, int col)
// {
// #pragma unroll
//     for (int i = 0; i < 4; i++)
//     {
//         acc[0] += __shfl_sync(0xffffffff, frag_a[0], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[0], col * 4 * 2 + i);
//         acc[0] += __shfl_sync(0xffffffff, frag_a[1], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[1], col * 4 * 2 + i);
//         acc[0] += __shfl_sync(0xffffffff, frag_a[4], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[2], col * 4 * 2 + i);
//         acc[0] += __shfl_sync(0xffffffff, frag_a[5], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[3], col * 4 * 2 + i);

//         acc[1] += __shfl_sync(0xffffffff, frag_a[0], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[0], col * 4 * 2 + 4 + i);
//         acc[1] += __shfl_sync(0xffffffff, frag_a[1], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[1], col * 4 * 2 + 4 + i);
//         acc[1] += __shfl_sync(0xffffffff, frag_a[4], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[2], col * 4 * 2 + 4 + i);
//         acc[1] += __shfl_sync(0xffffffff, frag_a[5], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[3], col * 4 * 2 + 4 + i);
//     }

// // tile1: left-down
// #pragma unroll
//     for (int i = 0; i < 4; i++)
//     {
//         acc[2] += __shfl_sync(0xffffffff, frag_a[2], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[0], col * 4 * 2 + i);
//         acc[2] += __shfl_sync(0xffffffff, frag_a[3], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[1], col * 4 * 2 + i);
//         acc[2] += __shfl_sync(0xffffffff, frag_a[6], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[2], col * 4 * 2 + i);
//         acc[2] += __shfl_sync(0xffffffff, frag_a[7], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[3], col * 4 * 2 + i);

//         acc[3] += __shfl_sync(0xffffffff, frag_a[2], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[0], col * 4 * 2 + 4 + i);
//         acc[3] += __shfl_sync(0xffffffff, frag_a[3], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[1], col * 4 * 2 + 4 + i);
//         acc[3] += __shfl_sync(0xffffffff, frag_a[6], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[2], col * 4 * 2 + 4 + i);
//         acc[3] += __shfl_sync(0xffffffff, frag_a[7], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[3], col * 4 * 2 + 4 + i);
//     }

// // tile2: right-up
// #pragma unroll
//     for (int i = 0; i < 4; i++)
//     {
//         acc[4] += __shfl_sync(0xffffffff, frag_a[0], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[4], col * 4 * 2 + i);
//         acc[4] += __shfl_sync(0xffffffff, frag_a[1], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[5], col * 4 * 2 + i);
//         acc[4] += __shfl_sync(0xffffffff, frag_a[4], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[6], col * 4 * 2 + i);
//         acc[4] += __shfl_sync(0xffffffff, frag_a[5], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[7], col * 4 * 2 + i);

//         acc[5] += __shfl_sync(0xffffffff, frag_a[0], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[4], col * 4 * 2 + 4 + i);
//         acc[5] += __shfl_sync(0xffffffff, frag_a[1], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[5], col * 4 * 2 + 4 + i);
//         acc[5] += __shfl_sync(0xffffffff, frag_a[4], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[6], col * 4 * 2 + 4 + i);
//         acc[5] += __shfl_sync(0xffffffff, frag_a[5], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[7], col * 4 * 2 + 4 + i);
//     }

// // tile3: right-down
// #pragma unroll
//     for (int i = 0; i < 4; i++)
//     {
//         acc[6] += __shfl_sync(0xffffffff, frag_a[2], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[4], col * 4 * 2 + i);
//         acc[6] += __shfl_sync(0xffffffff, frag_a[3], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[5], col * 4 * 2 + i);
//         acc[6] += __shfl_sync(0xffffffff, frag_a[6], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[6], col * 4 * 2 + i);
//         acc[6] += __shfl_sync(0xffffffff, frag_a[7], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[7], col * 4 * 2 + i);

//         acc[7] += __shfl_sync(0xffffffff, frag_a[2], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[4], col * 4 * 2 + 4 + i);
//         acc[7] += __shfl_sync(0xffffffff, frag_a[3], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[5], col * 4 * 2 + 4 + i);
//         acc[7] += __shfl_sync(0xffffffff, frag_a[6], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[6], col * 4 * 2 + 4 + i);
//         acc[7] += __shfl_sync(0xffffffff, frag_a[7], row * 4 + i) * __shfl_sync(0xffffffff, frag_b[7], col * 4 * 2 + 4 + i);
//     }
// }

__device__ __forceinline__ void complex_mul(double *frag_F_real, double *frag_F_imag, double *frag_in_real,
                                            double *frag_in_imag, double *frag_out_real, double *frag_out_imag, int row, int col)
{
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        frag_out_real[i] = double(0.0);
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        frag_out_imag[i] = double(0.0);
    }
    fp16_16_cuda_gemm_ptx(frag_out_real, frag_F_imag, frag_in_imag, row, col);
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        frag_out_real[i] = -frag_out_real[i];
    }
    fp16_16_cuda_gemm_ptx(frag_out_real, frag_F_real, frag_in_real, row, col);
    fp16_16_cuda_gemm_ptx(frag_out_imag, frag_F_real, frag_in_imag, row, col);
    fp16_16_cuda_gemm_ptx(frag_out_imag, frag_F_imag, frag_in_real, row, col);
}

__device__ __forceinline__ double2 operator+(const double2 &a, const double2 &b)
{
    return {a.x + b.x, a.y + b.y};
}

__device__ __forceinline__ double2 operator-(const double2 &a, const double2 &b)
{
    return {a.x - b.x, a.y - b.y};
}

__device__ __forceinline__ double2 double2_add(double2 a, double2 b)
{
    double2 result;
    result.x = a.x + b.x;
    result.y = a.y + b.y;
    return result;
}

__device__ __forceinline__ double2 double2_sub(double2 a, double2 b)
{
    double2 result;
    result.x = a.x - b.x;
    result.y = a.y - b.y;
    return result;
}

__device__ __host__ inline double2 W_N_K(int N, int K)
{
    double2 t = {cos(2 * M_PI * K / N), -sin(2 * M_PI * K / N)};
    return t;
}

__device__ __host__ inline double2 W_N_K_fp32(int N, int K)
{
    double2 t = {cos(2 * M_PI * K / N), -sin(2 * M_PI * K / N)};
    return t;
}

__device__ inline double2 const cmul(const double2 &a, const double2 &b)
{
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

__device__ inline double2 const cmul_mixed(const double2 &a, const double2 &b)
{
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

__device__ inline void swap(double &a, double &b)
{
    double tmp = a;
    a = b;
    b = tmp;
}

template <int CONT_SIZE, int NUM_WARP>
__global__ void layer_256_0_A100(double2 *in, double *F_real, double *F_imag)
{
    int laneid = (threadIdx.x + threadIdx.y * blockDim.x) % 32;
    int rows = laneid / 4;
    int cols = laneid % 4;
    extern __shared__ double2 smem_in[];
    int t_block = threadIdx.x + threadIdx.y * blockDim.x;
    int block_start = blockIdx.x * 256 * CONT_SIZE;

    double frag_F_real[8], frag_F_imag[8];
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_real;
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_imag;
    load_matrix_a(frag_F_real, F_real, 16, rows, cols);
    load_matrix_a(frag_F_imag, F_imag, 16, rows, cols);
    // wmma::load_matrix_sync(frag_F_real, F_real, 16);
    // wmma::load_matrix_sync(frag_F_imag, F_imag, 16);

    int raw_row = threadIdx.x % 4 * 2;
    int raw_col = threadIdx.x / 4;
    // double2 twiddle_unit = W_N_K(256, raw_col);
#pragma unroll
    for (int i = 0; i < 256 * CONT_SIZE; i += NUM_WARP * 16 * 16)
    {
        double frag_out_real[8], frag_out_imag[8], frag_in_real[8], frag_in_imag[8];
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_real;
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_imag;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_real;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_imag;

        int warp_start = i + threadIdx.y * 256;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 ele = in[block_start + warp_start + row + col * 16];
            // double2 ele = smem_in[warp_start + row + col * 16]; // opt test
            frag_in_real[j] = ele.x;
            frag_in_imag[j] = ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);

        store_matrix((double *)(smem_in + warp_start), frag_out_real, rows, cols);
        store_matrix((double *)(smem_in + warp_start) + 256, frag_out_imag, rows, cols);
        // wmma::store_matrix_sync((double *)(smem_in + warp_start), frag_out_real, 16, wmma::mem_row_major);
        // wmma::store_matrix_sync((double *)(smem_in + warp_start) + 256, frag_out_imag, 16, wmma::mem_row_major);

        load_matrix_b(frag_in_real, (double *)(smem_in + warp_start), 16, rows, cols);
        load_matrix_b(frag_in_imag, (double *)(smem_in + warp_start) + 256, 16, rows, cols);
        // wmma::load_matrix_sync(frag_in_real, (double *)(smem_in + warp_start), 16);
        // wmma::load_matrix_sync(frag_in_imag, (double *)(smem_in + warp_start) + 256, 16);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 in_ele = {frag_in_real[j], frag_in_imag[j]};
            in_ele = cmul(in_ele, W_N_K(256, row * col));
            frag_in_real[j] = in_ele.x;
            frag_in_imag[j] = in_ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);

        // int raw_row = threadIdx.x / 16 * 4 + threadIdx.x % 8 / 4 * 8 + threadIdx.x % 4;
        // raw_col = threadIdx.x % 16 / 8 * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int col = raw_row + j / 4 * 8 + j % 2;
            int row = raw_col + j % 4 / 2 * 8;
            in[block_start + warp_start + row * 16 + col] = {frag_out_real[j], frag_out_imag[j]};
            // smem_in[warp_start + row * 16 + col] = {frag_out_real.x[j], frag_out_imag.x[j]}; //opt test
        }
    }
}

template <int CONT_SIZE, int NUM_WARP>
__global__ void layer_256_1_A100(int step, double2 *in, double *F_real, double *F_imag)
{
    int laneid = (threadIdx.y * blockDim.x + threadIdx.x) % 32;
    int rows = laneid / 4;
    int cols = laneid % 4;
    extern __shared__ double2 smem_in[];
    int t_block = threadIdx.x + threadIdx.y * blockDim.x;
    int block_start = blockIdx.y * step * 256 + blockIdx.x * CONT_SIZE;

    // int b_c_col = threadIdx.x / 16 * 4 + threadIdx.x % 16 / 8 * 8 + threadIdx.x % 4;
    // int glb_col = blockIdx.x * CONT_SIZE + threadIdx.y % 2 * 16 + b_c_col;
    // double2 twiddle_unit = W_N_K(step * 16, glb_col);
    int warp_col = blockIdx.x * CONT_SIZE + threadIdx.y % 2 * 16;

    int raw_row = threadIdx.x % 4 * 2;
    int raw_col = threadIdx.x / 4;

    double2 twiddle_factor;
    double2 twiddle_unit;
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int eid = i * 512 * 8 + threadIdx.y * 512 + threadIdx.x;
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            smem_in[eid] = in[block_start + eid / CONT_SIZE * step + eid % CONT_SIZE];
            eid += 32;
        }
    }

    __syncthreads();

    double frag_F_real[8], frag_F_imag[8];
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_real;
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_imag;
    load_matrix_a(frag_F_real, F_real, 16, rows, cols);
    load_matrix_a(frag_F_imag, F_imag, 16, rows, cols);
    // wmma::load_matrix_sync(frag_F_real, F_real, 16);
    // wmma::load_matrix_sync(frag_F_imag, F_imag, 16);

    double2 twiddle[8];
#pragma unroll
    for (int i_start = 0; i_start < 256 * CONT_SIZE; i_start += NUM_WARP * 256)
    {
        int warp_start = i_start + threadIdx.y / 2 * 512 + threadIdx.y % 2 * 16;
        double frag_out_real[8], frag_out_imag[8], frag_in_real[8], frag_in_imag[8];
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_real;
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_imag;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_real;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_imag;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            int eid = warp_start + row * 32 + col;
            double2 ele = smem_in[eid];
            // ele = cmul(ele, twiddle[j]);
            frag_in_real[j] = ele.x;
            frag_in_imag[j] = ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int col = raw_row + j / 4 * 8 + j % 2;
            int row = raw_col + j % 4 / 2 * 8;
            smem_in[warp_start + row * 32 + col] = {frag_out_real[j], frag_out_imag[j]};
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        twiddle_unit = W_N_K(256, threadIdx.y + i * 8);
        int eid = i * 32 * 8 + threadIdx.y * 32 + threadIdx.x;
        twiddle_factor = {1.0, 0};
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            smem_in[eid] = cmul(smem_in[eid], twiddle_factor);
            eid += 512;
            twiddle_factor = cmul(twiddle_factor, twiddle_unit);
        }
    }

    __syncthreads();
#pragma unroll
    for (int i_start = 0; i_start < CONT_SIZE / NUM_WARP; i_start++)
    {
        int warp_start = i_start * NUM_WARP * 16 + threadIdx.y * 16;
        double frag_out_real[8], frag_out_imag[8], frag_in_real[8], frag_in_imag[8];
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_real;
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_imag;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_real;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_imag;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 ele = smem_in[warp_start + row * 512 + col];
            // ele = cmul(ele, twiddle[j]);
            frag_in_real[j] = ele.x;
            frag_in_imag[j] = ele.y;
            // twiddle[j] = cmul(twiddle[j], twiddle_unit_2[j % 4]);
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int col = raw_row + j / 4 * 8 + j % 2;
            int row = raw_col + j % 4 / 2 * 8;
            smem_in[warp_start + row * 512 + col] = {frag_out_real[j], frag_out_imag[j]};
        }
    }

    __syncthreads();

#pragma unroll
    for (int i = 0; i < 256 * CONT_SIZE; i += NUM_WARP * 32)
    {
        int eid = i + t_block;
        in[block_start + eid / CONT_SIZE * step + eid % CONT_SIZE] = smem_in[eid];
    }
}

template <int CONT_SIZE, int NUM_WARP>
__global__ void layer_512_0_A100(double2 *in, double *F_real, double *F_imag)
{
    int laneid = (threadIdx.y * blockDim.x + threadIdx.x) % 32;
    int rows = laneid / 4;
    int cols = laneid % 4;
    extern __shared__ double2 smem_in[];
    int t_block = threadIdx.x + threadIdx.y * blockDim.x;
    int block_start = blockIdx.x * 512 * CONT_SIZE;

    double frag_F_real[8], frag_F_imag[8];
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_real;
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_imag;
    load_matrix_a(frag_F_real, F_real, 16, rows, cols);
    load_matrix_a(frag_F_imag, F_imag, 16, rows, cols);
    // wmma::load_matrix_sync(frag_F_real, F_real, 16);
    // wmma::load_matrix_sync(frag_F_imag, F_imag, 16);

    int raw_row = threadIdx.x % 4 * 2;
    int raw_col = threadIdx.x / 4;
    double2 twiddle_two = W_N_K(512, t_block);
#pragma unroll
    for (int i = 0; i < 512 * CONT_SIZE; i += NUM_WARP * 16 * 16)
    {
        double frag_out_real[8], frag_out_imag[8], frag_in_real[8], frag_in_imag[8];
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_real;
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_imag;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_real;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_imag;

        int warp_start = i + threadIdx.y * 256;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 ele = in[block_start + warp_start + row + col * 16];
            frag_in_real[j] = ele.x;
            frag_in_imag[j] = ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);

        store_matrix((double *)(smem_in + warp_start), frag_out_real, rows, cols);
        store_matrix((double *)(smem_in + warp_start) + 256, frag_out_imag, rows, cols);
        // wmma::store_matrix_sync((double *)(smem_in + warp_start), frag_out_real, 16, wmma::mem_row_major);
        // wmma::store_matrix_sync((double *)(smem_in + warp_start) + 256, frag_out_imag, 16, wmma::mem_row_major);
        load_matrix_b(frag_in_real, (double *)(smem_in + warp_start), 16, rows, cols);
        load_matrix_b(frag_in_imag, (double *)(smem_in + warp_start) + 256, 16, rows, cols);
        // wmma::load_matrix_sync(frag_in_real, (double *)(smem_in + warp_start), 16);
        // wmma::load_matrix_sync(frag_in_imag, (double *)(smem_in + warp_start) + 256, 16);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 in_ele = {frag_in_real[j], frag_in_imag[j]};
            in_ele = cmul(in_ele, W_N_K(256, row * col));
            frag_in_real[j] = in_ele.x;
            frag_in_imag[j] = in_ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int col = raw_row + j / 4 * 8 + j % 2;
            int row = raw_col + j % 4 / 2 * 8;
            smem_in[warp_start + row * 16 + col] = {frag_out_real[j], frag_out_imag[j]};
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 512 * CONT_SIZE; i += NUM_WARP * 32 * 2)
    {
        int eid = i + t_block;
        double2 ele_0 = smem_in[eid];
        double2 ele_1 = cmul(smem_in[eid + 256], twiddle_two);
        in[block_start + eid] = double2_add(ele_0, ele_1);
        in[block_start + eid + 256] = double2_sub(ele_0, ele_1);
    }
}

template <int CONT_SIZE, int NUM_WARP>
__global__ void layer_512_1_A100(int step, double2 *in, double *F_real, double *F_imag)
{
    int laneid = (threadIdx.y * blockDim.x + threadIdx.x) % 32;
    int rows = laneid / 4;
    int cols = laneid % 4;
    extern __shared__ double2 smem_in[];
    int t_block = threadIdx.x + threadIdx.y * blockDim.x;
    int block_start = blockIdx.y * step * 512 + blockIdx.x * CONT_SIZE;

    // int b_c_col = threadIdx.x / 16 * 4 + threadIdx.x % 16 / 8 * 8 + threadIdx.x % 4;
    // int glb_col = blockIdx.x * CONT_SIZE + b_c_col;
    // double2 twiddle_unit = W_N_K(step * 16, glb_col);

    double frag_F_real[8], frag_F_imag[8];
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_real;
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_imag;
    load_matrix_a(frag_F_real, F_real, 16, rows, cols);
    load_matrix_a(frag_F_imag, F_imag, 16, rows, cols);
    // wmma::load_matrix_sync(frag_F_real, F_real, 16);
    // wmma::load_matrix_sync(frag_F_imag, F_imag, 16);

    int raw_row = threadIdx.x % 4 * 2;
    int raw_col = threadIdx.x / 4;

    double2 twiddle_factor;
    double2 twiddle_unit;
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int eid = i * 512 * 8 + threadIdx.y * 512 + threadIdx.x / 16 * 256 + threadIdx.x % 16;
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            smem_in[eid] = in[block_start + eid / CONT_SIZE * step + eid % CONT_SIZE];
            eid += 16;
        }
    }

    __syncthreads();
#pragma unroll
    for (int i_start = 0; i_start < 512 * CONT_SIZE; i_start += NUM_WARP * 256)
    {
        int warp_start = i_start + threadIdx.y * 256;
        double frag_out_real[8], frag_out_imag[8], frag_in_real[16], frag_in_imag[16];
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_real;
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_imag;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_real;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_imag;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            int eid = warp_start + row * 16 + col;
            double2 ele = smem_in[eid];
            // ele = cmul(ele, twiddle[j]);
            frag_in_real[j] = ele.x;
            frag_in_imag[j] = ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int col = raw_row + j / 4 * 8 + j % 2;
            int row = raw_col + j % 4 / 2 * 8;
            smem_in[warp_start + row * 16 + col] = {frag_out_real[j], frag_out_imag[j]};
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        twiddle_unit = W_N_K(256, threadIdx.y * 2 + threadIdx.x / 16);
        int eid = i * 16 * 16 * 16 + threadIdx.y * 32 + threadIdx.x;
        twiddle_factor = {1.0, 0};
#pragma unroll
        for (int j = 0; j < 16; ++j)
        {
            smem_in[eid] = cmul(smem_in[eid], twiddle_factor);
            eid += 256;
            twiddle_factor = cmul(twiddle_factor, twiddle_unit);
        }
    }

    __syncthreads();
#pragma unroll
    for (int i_start = 0; i_start < 4; i_start++)
    {
        int warp_start = i_start % 2 * NUM_WARP * 16 + i_start / 2 * 256 * CONT_SIZE + threadIdx.y * 16;
        double frag_out_real[8], frag_out_imag[8], frag_in_real[8], frag_in_imag[8];
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_real;
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_imag;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_real;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_imag;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 ele = smem_in[warp_start + row * 256 + col];
            frag_in_real[j] = ele.x;
            frag_in_imag[j] = ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int col = raw_row + j / 4 * 8 + j % 2;
            int row = raw_col + j % 4 / 2 * 8;
            smem_in[warp_start + row * 256 + col] = {frag_out_real[j], frag_out_imag[j]};
        }
    }

    __syncthreads();

    double2 twiddle_unit_2 = W_N_K(512, 256 / CONT_SIZE);
    twiddle_factor = W_N_K(512, t_block / CONT_SIZE);
#pragma unroll
    for (int i = 0; i < 256 * CONT_SIZE; i += NUM_WARP * 32)
    {
        int eid = i + t_block;
        double2 ele_0 = smem_in[eid];
        double2 ele_1 = cmul(smem_in[eid + 256 * CONT_SIZE], twiddle_factor);
        in[block_start + eid / CONT_SIZE * step + eid % CONT_SIZE] = double2_add(ele_0, ele_1);
        eid += 256 * CONT_SIZE;
        in[block_start + eid / CONT_SIZE * step + eid % CONT_SIZE] = double2_sub(ele_0, ele_1);
        twiddle_factor = cmul(twiddle_factor, twiddle_unit_2);
    }
}

template <int CONT_SIZE, int NUM_WARP>
__global__ void layer_1024_0_A100(double2 *in, double *F_real, double *F_imag)
{
    int laneid = (threadIdx.y * blockDim.x + threadIdx.x) % 32;
    int rows = laneid / 4;
    int cols = laneid % 4;
    extern __shared__ double2 smem_in[];
    int t_block = threadIdx.x + threadIdx.y * blockDim.x;
    int block_start = blockIdx.x * 1024 * CONT_SIZE;

    double frag_F_real[8], frag_F_imag[8];
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_real;
    // wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, double, wmma::row_major> frag_F_imag;
    load_matrix_a(frag_F_real, F_real, 16, rows, cols);
    load_matrix_a(frag_F_imag, F_imag, 16, rows, cols);
    // wmma::load_matrix_sync(frag_F_real, F_real, 16);
    // wmma::load_matrix_sync(frag_F_imag, F_imag, 16);

    int raw_row = threadIdx.x % 4 * 2;
    int raw_col = threadIdx.x / 4;
#pragma unroll
    for (int i = 0; i < 1024 * CONT_SIZE; i += NUM_WARP * 16 * 16)
    {
        double frag_out_real[8], frag_out_imag[8], frag_in_real[16], frag_in_imag[16];
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_real;
        // wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, double> frag_out_imag;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_real;
        // wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, double, wmma::col_major> frag_in_imag;

        int warp_start = i + threadIdx.y * 256;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 ele = in[block_start + warp_start + row + col * 16];
            frag_in_real[8 + j] = frag_in_real[j] = ele.x;
            frag_in_imag[8 + j] = frag_in_imag[j] = ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);

        store_matrix((double *)(smem_in + warp_start), frag_out_real, rows, cols);
        store_matrix((double *)(smem_in + warp_start) + 256, frag_out_imag, rows, cols);
        // wmma::store_matrix_sync((double *)(smem_in + warp_start), frag_out_real, 16, wmma::mem_row_major);
        // wmma::store_matrix_sync((double *)(smem_in + warp_start) + 256, frag_out_imag, 16, wmma::mem_row_major);
        load_matrix_b(frag_in_real, (double *)(smem_in + warp_start), 16, rows, cols);
        load_matrix_b(frag_in_imag, (double *)(smem_in + warp_start) + 256, 16, rows, cols);
        // wmma::load_matrix_sync(frag_in_real, (double *)(smem_in + warp_start), 16);
        // wmma::load_matrix_sync(frag_in_imag, (double *)(smem_in + warp_start) + 256, 16);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int row = raw_row + j % 4 / 2 * 8 + j % 2;
            int col = raw_col + j / 4 * 8;
            double2 in_ele = {frag_in_real[j], frag_in_imag[j]};
            in_ele = cmul(in_ele, W_N_K(256, row * col));
            frag_in_real[8 + j] = frag_in_real[j] = in_ele.x;
            frag_in_imag[8 + j] = frag_in_imag[j] = in_ele.y;
        }

        complex_mul(frag_F_real, frag_F_imag, frag_in_real, frag_in_imag, frag_out_real, frag_out_imag, rows, cols);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int col = raw_row + j / 4 * 8 + j % 2;
            int row = raw_col + j % 4 / 2 * 8;
            smem_in[warp_start + row * 16 + col] = {frag_out_real[j], frag_out_imag[j]};
        }
    }

    double2 twiddle_1024_1 = W_N_K(1024, t_block);
    double2 twiddle_1024_2 = cmul(twiddle_1024_1, twiddle_1024_1);
    double2 twiddle_1024_3 = cmul(twiddle_1024_2, twiddle_1024_1);

    __syncthreads();
#pragma unroll
    for (int i = 0; i < 1024 * CONT_SIZE; i += NUM_WARP * 32 * 4)
    {
        int eid = i + t_block;
        double2 ele0 = smem_in[eid];
        double2 ele1 = cmul(smem_in[eid + 256], twiddle_1024_1);
        double2 ele2 = cmul(smem_in[eid + 512], twiddle_1024_2);
        double2 ele3 = cmul(smem_in[eid + 768], twiddle_1024_3);
        in[block_start + eid] = ele0 + ele1 + ele2 + ele3;
        in[block_start + eid + 256] = ele0 + double2({ele1.y, -ele1.x}) - ele2 + double2({-ele3.y, ele3.x});
        in[block_start + eid + 512] = ele0 - ele1 + ele2 - ele3;
        in[block_start + eid + 768] = ele0 + double2({-ele1.y, ele1.x}) - ele2 + double2({ele3.y, -ele3.x});
    }
}

void tcfftExec(tcfftHandle plan, double *data)
{
    const int num_warp = 8;
    const int n_cont[3] = {32, 16, 8};

    int step = 1;
    int RADIX = 1;
    dim3 threads, blocks;

    // V100
    RADIX = plan.Ny;
    threads = {32, num_warp};
    cudaFuncSetAttribute(plan.layer_0[plan.mergings[0]], cudaFuncAttributeMaxDynamicSharedMemorySize, RADIX * sizeof(double2) * n_cont[plan.mergings[0]]);
    plan.layer_0[plan.mergings[0]]<<<plan.Nx * plan.Ny * plan.N_batch / n_cont[plan.mergings[0]] / RADIX, threads, RADIX * sizeof(double2) * n_cont[plan.mergings[0]]>>>((double2 *)data, plan.F_real, plan.F_imag);
    step *= RADIX;

    RADIX = plan.Nx;
    unsigned int x = static_cast<unsigned int>(step / n_cont[plan.mergings[1]]);
    unsigned int y = static_cast<unsigned int>(plan.N_batch * plan.Nx * plan.Ny / step / RADIX);
    blocks = dim3(x, y);
    // blocks = {step / n_cont[plan.mergings[1]], plan.N_batch * plan.Nx * plan.Ny / step / RADIX};
    cudaFuncSetAttribute(plan.layer_1[plan.mergings[1]], cudaFuncAttributeMaxDynamicSharedMemorySize, RADIX * sizeof(double2) * n_cont[plan.mergings[1]]);
    plan.layer_1[plan.mergings[1]]<<<blocks, threads, RADIX * sizeof(double2) * n_cont[plan.mergings[1]]>>>(step, (double2 *)data, plan.F_real, plan.F_imag);
    step *= RADIX;
}

void tcfftCreate(tcfftHandle *plan, int nx, int ny, int n_batch)
{
    plan->Nx = nx;
    plan->Ny = ny;
    plan->N_batch = n_batch;
    // setup functions
    const int num_warp = 8;
    const int n_cont_256 = 32;
    const int n_cont_512 = 16;
    const int n_cont_1024 = 8;
    plan->layer_0[0] = layer_256_0_A100<n_cont_256, num_warp>;
    plan->layer_0[1] = layer_512_0_A100<n_cont_512, num_warp>;
    plan->layer_0[2] = layer_1024_0_A100<n_cont_1024, num_warp>;
    plan->layer_1[0] = layer_256_1_A100<n_cont_256, num_warp>;
    plan->layer_1[1] = layer_512_1_A100<n_cont_512, num_warp>;
    // radices
    switch (nx)
    {
    case 256:
        plan->n_radices_x = 2;
        break;

    case 512:
        plan->n_radices_x = 3;
        plan->mergings[1] = 1;
        break;

    case 1024:
        plan->n_radices_x = 3;
        plan->radices_x[2] = 4;
        plan->mergings[1] = 2;
        break;

    default:
        break;
    }
    switch (ny)
    {
    case 256:
        plan->n_radices_y = 2;
        break;

    case 512:
        plan->n_radices_y = 3;
        plan->mergings[0] = 1;
        break;

    case 1024:
        plan->n_radices_y = 3;
        plan->radices_y[2] = 4;
        plan->mergings[0] = 2;
        break;

    default:
        break;
    }
    // F
    plan->F_real_tmp = (double *)malloc(sizeof(double) * 256);
    plan->F_imag_tmp = (double *)malloc(sizeof(double) * 256);
#pragma omp parallel for
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
        {
            plan->F_real_tmp[16 * i + j] = cos(2 * M_PI * i * j / 16);
            plan->F_imag_tmp[16 * i + j] = -sin(2 * M_PI * i * j / 16);
        }
    cudaMalloc(&plan->F_real, sizeof(double) * 256);
    cudaMemcpy(plan->F_real, plan->F_real_tmp, sizeof(double) * 256, cudaMemcpyHostToDevice);
    cudaMalloc(&plan->F_imag, sizeof(double) * 256);
    cudaMemcpy(plan->F_imag, plan->F_imag_tmp, sizeof(double) * 256, cudaMemcpyHostToDevice);
}