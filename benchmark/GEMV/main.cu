#include <cuda.h>
#include <mma.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>

#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#include <cublas_v2.h>

#define WARP_SIZE 32
#define WARP_NUM_PER_BLOCK 4

#define MMA_M 8
#define MMA_N 8
#define MMA_K 4

void initVec(double *a, int m, int n)
{
    int init = 1325;
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < n; j++)
        {
            init = 3125 * init % 65536;
            a[i * n + j] = (init - 32768.0) / (16384 - 1);
        }
    }
}

void calculate_errors(const double *result, const double *accurate, size_t n, double *max_er, double *avg_er)
{
    if (result == NULL || accurate == NULL)
    {
        printf("Error: Input arrays must not be NULL.\n");
        return;
    }
    if (n == 0)
    {
        printf("Error: Array length must be greater than 0.\n");
        return;
    }

    double max_error = -1.0;
    double sum_relative_error = 0.0;
    double relative_error = 0.0;
    int len = 0;
    for (size_t i = 0; i < n; i++)
    {
        if (accurate[i] == 0)
            continue;
        len++;
        relative_error = result[i] - accurate[i];
        if (relative_error < 0.0)
            relative_error = -relative_error;
        if (relative_error > max_error)
            max_error = relative_error;
        sum_relative_error += relative_error;
    }

    double avg_relative_error = sum_relative_error / len;
    *max_er = max_error;
    *avg_er = avg_relative_error;

    printf("Maximum Absolute Error: %.17g\n", max_error);
    printf("Average Relative Error: %.17g\n", avg_relative_error);
    // FILE *fout;
    // fout = fopen("./data/error_gemv.csv", "a");
    // fprintf(fout, "%.17g,%.17g\n", max_error, avg_relative_error);
    // fclose(fout);
}

void time_log(const char *filename)
{
    char file_path[256];
    snprintf(file_path, sizeof(file_path), "%s.txt", filename);

    FILE *time_file = fopen(file_path, "a");
    if (time_file == NULL)
    {
        fprintf(stderr, "Failed to open time log file: %s\n", file_path);
        return;
    }

    struct timeval tv;
    gettimeofday(&tv, NULL);
    time_t rawtime = tv.tv_sec;
    struct tm *timeinfo = localtime(&rawtime);
    char time_buffer[64];
    strftime(time_buffer, sizeof(time_buffer), "%Y-%m-%d %H:%M:%S", timeinfo);

    fprintf(time_file, "[%s.%06ld]\n", time_buffer, tv.tv_usec);
    fclose(time_file);
}

__device__ __forceinline__ void mma_m8n8k4(double *acc, double &frag_a, double &frag_b)
{
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64"
        " { %0, %1 }, "
        " { %2 }, "
        " { %3 }, "
        " { %0, %1 };"
        : "+d"(acc[0]), "+d"(acc[1]) : "d"(frag_a), "d"(frag_b));
}

__device__ __forceinline__ void fp64_cuda_gemm(double *acc, double &frag_a, double &frag_b, int x, int y)
{
    acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4) * __shfl_sync(0xffffffff, frag_b, y * 4);
    acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4 + 1) * __shfl_sync(0xffffffff, frag_b, y * 4 + 1);
    acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4 + 2) * __shfl_sync(0xffffffff, frag_b, y * 4 + 2);
    acc[0] += __shfl_sync(0xffffffff, frag_a, x * 4 + 3) * __shfl_sync(0xffffffff, frag_b, y * 4 + 3);
    acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4) * __shfl_sync(0xffffffff, frag_b, y * 4 + 4);
    acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4 + 1) * __shfl_sync(0xffffffff, frag_b, y * 4 + 5);
    acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4 + 2) * __shfl_sync(0xffffffff, frag_b, y * 4 + 6);
    acc[1] += __shfl_sync(0xffffffff, frag_a, x * 4 + 3) * __shfl_sync(0xffffffff, frag_b, y * 4 + 7);
}

__global__ void test_GEMV_cc_gemm(double *matC, double *vecX, double *vecY, int M, int N)
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int wid = tid / WARP_SIZE + bid * WARP_NUM_PER_BLOCK;
    int laneid = tid % WARP_SIZE;

    int row = laneid / 4;
    int col = (laneid % 4) * 2;

    double a;
    double x;
    double y[2];
    y[0] = 0.0, y[1] = 0.0;

    for (int i = 0; i < N; i += MMA_K)
    {
        a = matC[(wid * MMA_M + row) * N + i + laneid % 4];
        x = vecX[i + laneid % 4];

        fp64_cuda_gemm(y, a, x, row, col);
    }
    __syncthreads();

    int groupID = laneid >> 2;
    int tID_in_group = 3 & laneid;

    int offset_y = wid * MMA_M;

    if (tID_in_group == (groupID >> 1))
    {
        vecY[offset_y + groupID] = y[1 & groupID];
    }
}

__global__ void test_GEMV_tc_cnt(double *matC, double *vecX, double *vecY, int M, int N, int *d_cnt)
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int wid = tid / WARP_SIZE + bid * WARP_NUM_PER_BLOCK;
    int laneid = tid % WARP_SIZE;

    double a;
    double x;
    double y[2];
    y[0] = 0.0, y[1] = 0.0;

    for (int i = 0; i < N; i += MMA_K)
    {
        a = matC[(wid * MMA_M + laneid / 4) * N + i + laneid % 4];
        x = vecX[i + laneid % 4];
        mma_m8n8k4(y, a, x);
        if (laneid == 0)
            atomicAdd(&d_cnt[0], 1);
    }
    __syncthreads();

    int groupID = laneid >> 2;
    int tID_in_group = 3 & laneid;
    int offset_y = wid * MMA_M;

    if (tID_in_group == (groupID >> 1))
    {
        vecY[offset_y + groupID] = y[1 & groupID];
    }
}

__global__ void test_GEMV_tc(double *matC, double *vecX, double *vecY, int M, int N)
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int wid = tid / WARP_SIZE + bid * WARP_NUM_PER_BLOCK;
    int laneid = tid % WARP_SIZE;

    double a;
    double x;
    double y[2];
    y[0] = 0.0, y[1] = 0.0;

    for (int i = 0; i < N; i += MMA_K)
    {
        a = matC[(wid * MMA_M + laneid / 4) * N + i + laneid % 4];
        x = vecX[i + laneid % 4];

        mma_m8n8k4(y, a, x);
    }
    __syncthreads();

    int groupID = laneid >> 2;
    int tID_in_group = 3 & laneid;

    int offset_y = wid * MMA_M;

    if (tID_in_group == (groupID >> 1))
    {
        vecY[offset_y + groupID] = y[1 & groupID];
    }
}

__global__ void test_GEMV_cc_ops(double *matC, double *vecX, double *vecY, int M, int N)
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int wid = tid / WARP_SIZE + bid * WARP_NUM_PER_BLOCK;
    int laneid = tid % WARP_SIZE;

    double res = 0.0;
    for (int i = 0; i < N / 2; i++)
    {
        int offset = laneid % 2 == 0 ? i : (i + N / 2);
        res += matC[(wid * MMA_M + laneid / 2) * N + offset] * vecX[offset];
    }
    __syncthreads();

    res += __shfl_sync(0xFFFFFFFF, res, (laneid + 1) % WARP_SIZE);
    if (laneid % 2 == 0)
        vecY[wid * MMA_M + laneid / 2] = res;
}

void transpose_inplace(double *A, int M, int N)
{
    double *temp = (double *)malloc(sizeof(double) * M * N);
    if (temp == NULL)
    {
        perror("Memory allocation failed");
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < M; i++)
    {
        for (int j = 0; j < N; j++)
        {
            temp[j * M + i] = A[i * N + j];
        }
    }

    for (int i = 0; i < M * N; i++)
    {
        A[i] = temp[i];
    }
    free(temp);
}

int main(int argc, char **argv)
{
    int M, N;
    M = atoi(argv[1]);
    N = atoi(argv[2]);

    struct timeval t1, t2;
    double time_gemv_cublas, time_gemv_tensor, time_gemv_cuda, time_gemv_cc_ops;

    double *A_h = (double *)malloc(sizeof(double) * M * N);
    double *A_h_cublas = (double *)malloc(sizeof(double) * M * N);
    double *x_h = (double *)malloc(sizeof(double) * N);
    double *y_h = (double *)malloc(sizeof(double) * M);
    double *y_h_cuda = (double *)malloc(sizeof(double) * M);
    initVec(A_h, M, N);
    initVec(A_h_cublas, M, N);
    initVec(x_h, N, 1);
    transpose_inplace(A_h_cublas, M, N);

    for (int i = 0; i < M; i++)
    {
        double sum = 0;
        for (int j = 0; j < N; j++)
        {
            sum += A_h[i * N + j] * x_h[j];
        }
        y_h[i] = sum;
    }

    double *A_d, *A_d_cublas;
    double *x_d, *y_d;

    cudaMalloc((void **)&A_d, sizeof(double) * M * N);
    cudaMalloc((void **)&A_d_cublas, sizeof(double) * M * N);
    cudaMalloc((void **)&x_d, sizeof(double) * N);
    cudaMalloc((void **)&y_d, sizeof(double) * M);
    cudaMemcpy(A_d, A_h, sizeof(double) * M * N, cudaMemcpyHostToDevice);
    cudaMemcpy(A_d_cublas, A_h_cublas, sizeof(double) * M * N, cudaMemcpyHostToDevice);
    cudaMemcpy(x_d, x_h, sizeof(double) * N, cudaMemcpyHostToDevice);
    cudaMemset(y_d, 0, sizeof(double) * M);

    int BlockNUM = (M + MMA_M * WARP_NUM_PER_BLOCK - 1) / (MMA_M * WARP_NUM_PER_BLOCK);
    int ThreadNUM = WARP_NUM_PER_BLOCK * WARP_SIZE;

    const double alpha = 1.0f;
    const double beta = 0.0f;

    const int row = M;
    const int col = N;
    int warm_time = 100;
    int excution_time = 1000;
#ifdef POWER
    warm_time = 10;
    excution_time = 6000000;
#endif

    // cuBLAS
    cublasHandle_t cublasHandle;
    cublasCreate(&cublasHandle);
    cudaDeviceSynchronize();
    for (int i = 0; i < warm_time; i++)
    {
        cublasDgemv(cublasHandle, CUBLAS_OP_N, row, col, &alpha, A_d_cublas, row, x_d, 1, &beta, y_d, 1);
    }
    cudaDeviceSynchronize();

    gettimeofday(&t1, NULL);
#ifdef POWER
    time_log("../../power/GEMV/time");
#endif
    for (int i = 0; i < excution_time; i++)
    {
        cublasDgemv(cublasHandle, CUBLAS_OP_N, row, col, &alpha, A_d_cublas, row, x_d, 1, &beta, y_d, 1);
    }
    cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
#ifdef POWER
    sleep(5);
    time_log("../../power/GEMV/time");
#endif
    time_gemv_cublas = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / excution_time;

    cudaMemcpy(y_h_cuda, y_d, sizeof(double) * M, cudaMemcpyDeviceToHost);
#ifdef PRECISION
    double max_error1, avg_relative_error1;
    calculate_errors(y_h_cuda, y_h, M, &max_error1, &avg_relative_error1);
#endif
    // Tensor Core
    for (int i = 0; i < warm_time; i++)
    {
        test_GEMV_tc<<<BlockNUM, ThreadNUM>>>(A_d, x_d, y_d, M, N);
    }
    cudaDeviceSynchronize();

    gettimeofday(&t1, NULL);
#ifdef POWER
    time_log("../../power/GEMV/time");
#endif
    for (int i = 0; i < excution_time; i++)
    {
        test_GEMV_tc<<<BlockNUM, ThreadNUM>>>(A_d, x_d, y_d, M, N);
    }
    cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
#ifdef POWER
    sleep(5);
    time_log("../../power/GEMV/time");
#endif
    time_gemv_tensor = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / excution_time;

    cudaMemcpy(y_h_cuda, y_d, sizeof(double) * M, cudaMemcpyDeviceToHost);
#ifdef PRECISION
    double max_error2, avg_relative_error2;
    calculate_errors(y_h_cuda, y_h, M, &max_error2, &avg_relative_error2);
#endif

    // Cuda Gemm
    for (int i = 0; i < warm_time; i++)
    {
        test_GEMV_cc_gemm<<<BlockNUM, ThreadNUM>>>(A_d, x_d, y_d, M, N);
    }
    cudaDeviceSynchronize();

    gettimeofday(&t1, NULL);
#ifdef POWER
    time_log("../../power/GEMV/time");
#endif
    for (int i = 0; i < excution_time; i++)
    {
        test_GEMV_cc_gemm<<<BlockNUM, ThreadNUM>>>(A_d, x_d, y_d, M, N);
    }
    cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
#ifdef POWER
    sleep(5);
    time_log("../../power/GEMV/time");
#endif
    time_gemv_cuda = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / excution_time;

    cudaMemcpy(y_h_cuda, y_d, sizeof(double) * M, cudaMemcpyDeviceToHost);
#ifdef PRECISION
    double max_error3, avg_relative_error3;
    calculate_errors(y_h_cuda, y_h, M, &max_error3, &avg_relative_error3);
#endif

    // cc ops
    for (int i = 0; i < warm_time; i++)
    {
        test_GEMV_cc_ops<<<BlockNUM, ThreadNUM>>>(A_d, x_d, y_d, M, N);
    }
    cudaDeviceSynchronize();

    gettimeofday(&t1, NULL);
#ifdef POWER
    time_log("../../power/GEMV/time");
#endif
    for (int i = 0; i < excution_time; i++)
    {
        test_GEMV_cc_ops<<<BlockNUM, ThreadNUM>>>(A_d, x_d, y_d, M, N);
    }
    cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
#ifdef POWER
    sleep(5);
    time_log("../../power/GEMV/time");
#endif
    time_gemv_cc_ops = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / excution_time;

    cudaMemcpy(y_h_cuda, y_d, sizeof(double) * M, cudaMemcpyDeviceToHost);
#ifdef PRECISION
    double max_error4, avg_relative_error4;
    calculate_errors(y_h_cuda, y_h, M, &max_error4, &avg_relative_error4);
#endif

    double perf_cublas = (M * N * 2) / (time_gemv_cublas * 1e6);
    double perf_tensor = (M * N * 2) / (time_gemv_tensor * 1e6);
    double perf_cuda = (M * N * 2) / (time_gemv_cuda * 1e6);
    double perf_cc_ops = (M * N * 2) / (time_gemv_cc_ops * 1e6);

    printf("=============(M * N)->(%d * %d)==============\n", M, N);
    printf("cublas GEMV: %lf ms, %.2lf Gflops\n", time_gemv_cublas, perf_cublas);
    printf("tensor GEMV: %lf ms, %.2lf Gflops\n", time_gemv_tensor, perf_tensor);
    printf("cudamm GEMV: %lf ms, %.2lf Gflops\n", time_gemv_cuda, perf_cuda);
    printf("cudamv GEMV: %lf ms, %.2lf Gflops\n", time_gemv_cc_ops, perf_cc_ops);

    FILE *perf_gemv = fopen("./data/perf_gemv.csv", "a");
    fprintf(perf_gemv, "%d,%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf\n", M, N, time_gemv_cublas * 1000, perf_cublas, time_gemv_tensor * 1000, perf_tensor, time_gemv_cuda * 1000, perf_cuda, time_gemv_cc_ops * 1000, perf_cc_ops);
    fclose(perf_gemv);

#ifdef PRECISION
    FILE *fout;
    fout = fopen("./data/error_gemv.csv", "a");
    fprintf(fout, "%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", M, N, max_error1, avg_relative_error1, max_error2, avg_relative_error2, max_error3, avg_relative_error3, max_error4, avg_relative_error4);
    fclose(fout);
#endif

    // check
    int error = 0;
    for (int i = 0; i < M; i++)
    {
        if (fabs(y_h_cuda[i] - y_h[i]) > 1e-6)
        {
            error++;
            if (error < 10)
                printf("i = %d, y_cuda = %f, y_ref = %f\n", i, y_h_cuda[i], y_h[i]);
            // break;
        }
        // if(i < 10) printf("i = %d, y_cuda = %f, y_ref = %f\n", i, y_h_cuda[i], y_h[i]);
    }
    if (error == 0)
        printf("compute correct!\n");
    else
        printf("wrong result! error = %d\n", error);

    cudaFree(A_d);
    cudaFree(x_d);
    cudaFree(y_d);
    free(A_h);
    free(x_h);
    free(y_h);
    free(y_h_cuda);

    return 0;
}