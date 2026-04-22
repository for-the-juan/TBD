#include <unistd.h>
#include <cstring>
#include <cmath>
#include <sys/time.h>
#include <cstdio>
#include "doit_2d.h"
#include <stdio.h>
#include <sys/time.h>
#include <time.h>
#include <stdlib.h>
#include <getopt.h>
extern char *optarg;
extern int optopt;

double gettime()
{
    timeval tv;
    gettimeofday(&tv, 0);
    return tv.tv_usec * 1.0e-6 + tv.tv_sec;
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

int main(int argc, char *argv[])
{
    // 默认值
    int nx = 256, ny = 256, n_batch = 1, max_times = 1 << 30;
    double t_min = 4;

    // 定义长选项
    struct option long_options[] = {
        {"x", required_argument, 0, 'x'},
        {"y", required_argument, 0, 'y'},
        {"batch", required_argument, 0, 'b'},
        {"max-times", required_argument, 0, 'm'},
        {0, 0, 0, 0} // 结束标志
    };

    int opt_c = 0;
    while ((opt_c = getopt_long(argc, argv, "x:y:b:m:", long_options, NULL)) != -1)
    {
        switch (opt_c)
        {
        case 'x':
            nx = atoi(optarg); // 解析x
            break;
        case 'y':
            ny = atoi(optarg); // 解析y
            break;
        case 'b':
            n_batch = atoi(optarg); // 解析batch
            break;
        case 'm':
            max_times = atoi(optarg); // 解析max-times
            break;
        case '?':
            printf("Unknown option\n");
            break;
        default:
            break;
        }
    }

    // 初始化数据
    double *data = (double *)malloc(sizeof(double) * nx * ny * n_batch * 2);
    generate_data(data, nx * ny, n_batch);

    double *result = (double *)malloc(sizeof(double) * nx * ny * n_batch * 2);

    double run_time;
    int warmup_time = 1;
    int execute_time = 100;
    setup_2d(data, nx, ny, n_batch);
#ifdef POWER
    execute_time = 400;
#endif
    doit_2d(warmup_time);
    double t1;
    t1 = gettime();
#ifdef POWER
    time_log("../../power/FFT/time");
#endif
    doit_2d(execute_time);
    run_time = gettime() - t1;
#ifdef POWER
    sleep(5);
    time_log("../../power/FFT/time");
#endif

    finalize_2d(result);

    // 计算GFLOPS
    double flops = 5.0 * log2(nx) * nx * ny * n_batch * execute_time;
    double gflops = flops / (run_time * 1e9);

    // 输出结果
    printf("nx: %d, ny: %d, n_batch: %d, execute_time: %d, time per execute_time: %lf, GFLOPS: %lf\n", nx, ny, n_batch, execute_time, run_time / execute_time, gflops);
    char *kernelname;
#ifdef TC
    kernelname = "tc";
#elif defined(CC)
    kernelname = "cc";
#elif defined(BASELINE)
    kernelname = "baseline";
#endif

    // 写入文件
    FILE *file = fopen("data/perf_fft.csv", "a");
    if (file == NULL)
    {
        perror("Error opening file");
        return 1;
    }

    fprintf(file, "%s,%d,%d,%d,%d,%lf,%lf\n", kernelname, nx, ny, n_batch, execute_time, run_time / execute_time, gflops);

    fclose(file);

    return 0;
}