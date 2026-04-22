#include <cstdio>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <time.h>
#include <sys/time.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
// 固定线程块大小和算法类型
#ifndef THREADS_BLOCK
#define THREADS_BLOCK 256 // 默认线程块大小
#endif

#ifndef ITEMS_THREAD
#define ITEMS_THREAD 4 // 默认每线程处理的元素数量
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
    fout = fopen("data/error_reduction.csv", "a");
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

// 内核函数
template <cub::BlockReduceAlgorithm ALGORITHM>
__global__ void compute_cub_block_segmented_reduction(double *d_in, double *d_out, int num_segments)
{
    typedef cub::BlockReduce<double, THREADS_BLOCK, ALGORITHM> BlockReduceT;
    __shared__ typename BlockReduceT::TempStorage temp_storage;
    double data[ITEMS_THREAD];
    cub::LoadDirectStriped<THREADS_BLOCK, double, ITEMS_THREAD>(threadIdx.x, d_in + blockIdx.x * THREADS_BLOCK * ITEMS_THREAD, data);
    double aggregate = BlockReduceT(temp_storage).Sum(data);
    if (threadIdx.x == 0)
    {
        d_out[blockIdx.x] = aggregate;
    }
}

template <cub::BlockReduceAlgorithm ALGORITHM>
__global__ void compute_cub_block_segmented_reduction_v1(double *d_in, double *d_out, int num_segments)
{
    int globalThreadIdx = blockIdx.x * THREADS_BLOCK + threadIdx.x;
    typedef cub::BlockReduce<double, THREADS_BLOCK, ALGORITHM> BlockReduceT;
    __shared__ typename BlockReduceT::TempStorage temp_storage;
    __shared__ double d_in_s[THREADS_BLOCK * ITEMS_THREAD];
#pragma unroll
    for (int idx = threadIdx.x; idx < THREADS_BLOCK * ITEMS_THREAD; idx += THREADS_BLOCK)
    {
        d_in_s[idx] = 1;
    }
    double data[ITEMS_THREAD];
    cub::LoadDirectStriped<THREADS_BLOCK, double, ITEMS_THREAD>(threadIdx.x, d_in_s, data);
    double aggregate = BlockReduceT(temp_storage).Sum(data);
    if (globalThreadIdx == 0)
    {
        d_out[0] = aggregate;
    }
}

// 主函数
int main(int argc, char **argv)
{
    if (argc != 2)
    {
        printf("Usage: %s <num_segments>\n", argv[0]);
        return 1;
    }
    srand(time(NULL));

    // 从命令行获取参数
    const int num_segments = atoi(argv[1]);
    const int segment_size = THREADS_BLOCK * ITEMS_THREAD;

    // 分配内存
    const size_t num_elements = num_segments * segment_size;
    double *h_in = new double[num_elements];
    double *h_out = new double[num_segments];

    initVec(h_in, num_elements, 1);
    // for (size_t i = 0; i < num_elements; i++)
    // {
    //     h_in[i] = random_double(1, 10); // 初始化为随机小数
    // }

    double *d_in, *d_out;
    cudaMalloc(&d_in, num_elements * sizeof(double));
    cudaMalloc(&d_out, num_segments * sizeof(double));
    cudaMemcpy(d_in, h_in, num_elements * sizeof(double), cudaMemcpyHostToDevice);

    struct timeval t1, t2;
    int warmup_time = 100;
    int execute_time = 1000;
#ifdef POWER
    execute_time = 50000;
#endif
    for (int i = 0; i < warmup_time; ++i)
    {
        compute_cub_block_segmented_reduction_v1<cub::BLOCK_REDUCE_RAKING><<<num_segments, THREADS_BLOCK>>>(d_in, d_out, num_segments);
        cudaDeviceSynchronize();
    }
    gettimeofday(&t1, NULL);
#ifdef POWER
    time_log("../../power/Reduction/time");
#endif
    for (int i = 0; i < execute_time; ++i)
    {
        compute_cub_block_segmented_reduction_v1<cub::BLOCK_REDUCE_RAKING><<<num_segments, THREADS_BLOCK>>>(d_in, d_out, num_segments);
    }
    cudaDeviceSynchronize();
    gettimeofday(&t2, NULL);
#ifdef POWER
    sleep(5);
    time_log("../../power/Reduction/time");
#endif
    double avgElapsedTime = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / execute_time;

    printf("segment_size: %d, num_segments: %d, ITEMS_THREAD: %d\ncub Time: %f <ms>, BES %f\n", segment_size, num_segments, ITEMS_THREAD, avgElapsedTime, num_elements / (avgElapsedTime * 1e6));

    FILE *outFile = fopen("data/perf_reduction.csv", "a");

    // 检查文件是否成功打开
    if (outFile == NULL)
    {
        printf("Error opening file!\n");
        return 0;
    }
    fprintf(outFile, "baseline,%d,%d,%f,%f\n", num_segments, segment_size, avgElapsedTime, num_elements / (avgElapsedTime * 1e6));
    compute_cub_block_segmented_reduction<cub::BLOCK_REDUCE_RAKING><<<num_segments, THREADS_BLOCK>>>(d_in, d_out, num_segments);
    // 检查结果
    cudaMemcpy(h_out, d_out, num_segments * sizeof(double), cudaMemcpyDeviceToHost);
    double *correct_segment_sum = (double *)malloc(num_segments * sizeof(double));
#ifdef PRECISION
    for (int j = 0; j < num_segments; j++)
    {
        correct_segment_sum[j] = 0.0;
        for (int i = 0; i < segment_size; i++)
        {
            correct_segment_sum[j] += h_in[j * segment_size + i];
        }
    }
    calculate_errors(h_out, correct_segment_sum, num_segments, segment_size, num_segments);
#endif
    // 清理内存
    delete[] h_in;
    delete[] h_out;
    cudaFree(d_in);
    cudaFree(d_out);

    return 0;
}
