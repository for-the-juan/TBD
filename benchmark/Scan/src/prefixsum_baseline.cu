#include <iostream>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <time.h>
#include <stdlib.h>
#include <sys/time.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
using namespace cub;

// 默认线程块大小和每线程处理的元素数量
#ifndef THREADS_BLOCK
#define THREADS_BLOCK 256
#endif

#ifndef ITEMS_THREAD
#define ITEMS_THREAD 4
#endif

double random_double(double a, double b)
{
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0)
    {
        perror("open /dev/urandom failed");
        exit(EXIT_FAILURE);
    }
    uint64_t rand_bits;
    read(fd, &rand_bits, sizeof(rand_bits));
    close(fd);
    double normalized = (rand_bits >> 11) * (1.0 / (1ULL << 53)); // 只取 53 位用于 double 的尾数
    return a + (b - a) * normalized;
}

void initVec(double *a, int m, int n)
{
    int init = 1325;
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < n; j++)
        {
            init = 3125 * init % 65536;
            a[i * n + j] = (init - 32768.0) / 16383.0;
        }
    }
}

void calculate_errors(const double *result, const double *accurate, size_t n, int segment_size, int num_segments)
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
    printf("Maximum Absolute Error: %.17g\n", max_error);
    printf("Average Relative Error: %.17g\n", avg_relative_error);
    FILE *fout;
    fout = fopen("data/error_prefixsum.csv", "a");
    fprintf(fout, "baseline,%d,%d,%.17g,%.17g\n", segment_size, num_segments, max_error, avg_relative_error);
    fclose(fout);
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

template <BlockScanAlgorithm ALGORITHM>
__global__ void compute_cub_block_segmented_prefixsum(double *d_in, double *d_out, size_t num_elements)
{
    typedef BlockLoad<double, THREADS_BLOCK, ITEMS_THREAD, BLOCK_LOAD_WARP_TRANSPOSE> BlockLoadT;
    typedef BlockStore<double, THREADS_BLOCK, ITEMS_THREAD, BLOCK_STORE_WARP_TRANSPOSE> BlockStoreT;
    typedef BlockScan<double, THREADS_BLOCK, ALGORITHM> BlockScanT;

    __shared__ union TempStorage
    {
        typename BlockLoadT::TempStorage load;
        typename BlockStoreT::TempStorage store;
        typename BlockScanT::TempStorage scan;
    } temp_storage;
    double data[ITEMS_THREAD];
    int offset = blockIdx.x * THREADS_BLOCK * ITEMS_THREAD;
    BlockLoadT(temp_storage.load).Load(d_in + offset, data);
    __syncthreads();
    BlockScanT(temp_storage.scan).InclusiveSum(data, data);
    __syncthreads();
    BlockStoreT(temp_storage.store).Store(d_out + offset, data);
}

template <BlockScanAlgorithm ALGORITHM>
__global__ void compute_cub_block_segmented_prefixsum_v1(double *d_in, double *d_out, size_t num_elements)
{
    typedef BlockLoad<double, THREADS_BLOCK, ITEMS_THREAD, BLOCK_LOAD_WARP_TRANSPOSE> BlockLoadT;
    typedef BlockStore<double, THREADS_BLOCK, ITEMS_THREAD, BLOCK_STORE_WARP_TRANSPOSE> BlockStoreT;
    typedef BlockScan<double, THREADS_BLOCK, ALGORITHM> BlockScanT;
    int globalThreadIdx = blockIdx.x * THREADS_BLOCK + threadIdx.x;
    __shared__ double d_in_s[THREADS_BLOCK * ITEMS_THREAD];
#pragma unroll
    for (int idx = threadIdx.x; idx < THREADS_BLOCK * ITEMS_THREAD; idx += THREADS_BLOCK)
    {
        d_in_s[idx] = 1;
    }
    __shared__ union TempStorage
    {
        typename BlockLoadT::TempStorage load;
        typename BlockStoreT::TempStorage store;
        typename BlockScanT::TempStorage scan;
    } temp_storage;
    double data[ITEMS_THREAD];
    int offset = blockIdx.x * THREADS_BLOCK * ITEMS_THREAD;
    // BlockLoadT(temp_storage.load).Load(d_in + offset, data);
    BlockLoadT(temp_storage.load).Load(d_in_s, data);
    __syncthreads();
    BlockScanT(temp_storage.scan).InclusiveSum(data, data);
    __syncthreads();
    BlockStoreT(temp_storage.store).Store(d_out + offset, data);
    if (globalThreadIdx == 0)
    {
        d_out[0] = data[0];
    }
}

void verify_results(double *d_out, double *d_in, size_t num_segments, size_t segment_size)
{
    double *h_out = new double[num_segments * segment_size];
    double *h_in = new double[num_segments * segment_size];

    cudaMemcpy(h_out, d_out, num_segments * segment_size * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_in, d_in, num_segments * segment_size * sizeof(double), cudaMemcpyDeviceToHost);

    int errors = 0;
    for (int j = 0; j < num_segments; j++)
    {
        double correct_segment_sum = 0;
        for (int i = 0; i < segment_size; i++)
        {
            correct_segment_sum += h_in[j * segment_size + i];
            if (fabs(h_out[j * segment_size + i] - correct_segment_sum) > 0.001)
            {
                errors++;
                // printf("Expected %f, got %f\n", correct_segment_sum, h_out[j * segment_size + i]);
            }
        }
    }

    if (errors > 0)
    {
        printf("Errors detected: %d\n", errors);
    }
    else
    {
        printf("Results verified: they agree.\n");
    }

    delete[] h_out;
    delete[] h_in;
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " num_segments\n";
        return 1;
    }
    srand(time(NULL));
    const size_t num_segments = std::stoull(argv[1]);
    const size_t segment_size = THREADS_BLOCK * ITEMS_THREAD;
    const size_t num_elements = num_segments * segment_size;

    double *d_in = nullptr, *d_out = nullptr;
    cudaMalloc(&d_in, num_elements * sizeof(double));
    cudaMalloc(&d_out, num_elements * sizeof(double));

    // Generate random input data
    double *h_in = new double[num_elements];
    // for (size_t i = 0; i < num_elements; ++i)
    // {
    //     h_in[i] = random_double(1, 10);
    // }
    initVec(h_in, num_elements, 1);
    cudaMemcpy(d_in, h_in, num_elements * sizeof(double), cudaMemcpyHostToDevice);
    struct timeval t1, t2;
    int warmup_time = 100;
    int execute_time = 1000;
#ifdef POWER
    execute_time = 25000;
#endif
    for (int i = 0; i < warmup_time; ++i)
    {
        compute_cub_block_segmented_prefixsum_v1<BLOCK_SCAN_RAKING><<<num_segments, THREADS_BLOCK>>>(d_in, d_out, num_elements);
        cudaDeviceSynchronize();
    }

    gettimeofday(&t1, NULL);
#ifdef POWER
    time_log("../../power/Scan/time");
#endif
    // Execution phase
    for (int i = 0; i < execute_time; ++i)
    {
        compute_cub_block_segmented_prefixsum_v1<BLOCK_SCAN_RAKING><<<num_segments, THREADS_BLOCK>>>(d_in, d_out, num_elements);
    }
    cudaDeviceSynchronize();
#ifdef POWER
    sleep(5);
    time_log("../../power/Scan/time");
#endif
    gettimeofday(&t2, NULL);
    double avgElapsedTime = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / execute_time;
    printf("segment_size: %d, num_segments: %d, ITEMS_THREAD: %d\ncub Time: %f <ms>, BES %f\n", segment_size, num_segments, ITEMS_THREAD, avgElapsedTime, num_elements / (avgElapsedTime * 1e6));

    FILE *outFile = fopen("data/perf_prefixsum.csv", "a");

    // 检查文件是否成功打开
    if (outFile == NULL)
    {
        printf("Error opening file!\n");
        return 0;
    }
    fprintf(outFile, "baseline,%d,%d,%f,%f\n", segment_size, num_segments, avgElapsedTime, num_elements / (avgElapsedTime * 1e6));
    fclose(outFile);
    compute_cub_block_segmented_prefixsum<BLOCK_SCAN_RAKING><<<num_segments, THREADS_BLOCK>>>(d_in, d_out, num_elements);
    double *correct_segment_sum = (double *)malloc(num_elements * sizeof(double));
#ifdef PRECISION
    for (int j = 0; j < num_segments; j++)
    {
        for (int i = 0; i < segment_size; i++)
        {
            correct_segment_sum[j * segment_size + i] = h_in[j * segment_size + i];
        }
        for (int i = 1; i < segment_size; i++)
        {
            correct_segment_sum[j * segment_size + i] += correct_segment_sum[j * segment_size + i - 1];
        }
    }
    double *h_out = new double[num_segments * segment_size];
    cudaMemcpy(h_out, d_out, num_segments * segment_size * sizeof(double), cudaMemcpyDeviceToHost);
    calculate_errors(h_out, correct_segment_sum, num_elements, segment_size, num_segments);

    
    verify_results(d_out, d_in, num_segments, segment_size);
#endif
    cudaFree(d_in);
    cudaFree(d_out);
    delete[] h_in;

    return 0;
}
