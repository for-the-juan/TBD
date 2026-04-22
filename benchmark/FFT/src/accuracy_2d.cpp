#include <fftw3.h>
#include <cstdio>
#include <unistd.h>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <cstdlib>
#include "doit_2d.h"

extern char *optarg;
extern int optopt;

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
    // printf("Maximum Absolute Error: %.17g\n", max_error);
    // printf("Average Relative Error: %.17g\n", avg_relative_error);
    // FILE *fout;
    // fout = fopen("data/error_spmv.csv", "a");
    // fprintf(fout, "%.17g,%.17g\n", max_error, avg_relative_error);
    // fclose(fout);
}

void fftw3_get_result_2d(double *data, double *result, int nx, int ny, int n_batch)
{
    fftw_complex *in = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * nx * ny);
    fftw_plan p = fftw_plan_dft_2d(nx, ny, in, in, FFTW_FORWARD, FFTW_ESTIMATE);
    for (int i = 0; i < n_batch; ++i)
    {
        memcpy(in, data + 2 * i * nx * ny, sizeof(fftw_complex) * nx * ny);
        fftw_execute(p);
        memcpy(result + 2 * i * nx * ny, in, sizeof(fftw_complex) * nx * ny);
    }
    fftw_destroy_plan(p);
    fftw_free(in);
}

// 计算总体平均相对误差
double get_error_2d(double *tested, double *standard, int nx, int ny, int n_batch)
{
    double error = 0;
    for (int i = 0; i < n_batch; ++i)
#pragma omp parallel for reduction(+ : error)
        for (int j = 0; j < nx * ny; ++j)
        {
            double tested_e = tested[0 + j * 2 + i * nx * ny * 2];
            double standard_e = standard[0 + j * 2 + i * nx * ny * 2];
            error += std::min(1.0, std::abs((tested_e - standard_e) / standard_e));
            tested_e = tested[1 + j * 2 + i * nx * ny * 2];
            standard_e = standard[1 + j * 2 + i * nx * ny * 2];
            error += std::min(1.0, std::abs((tested_e - standard_e) / standard_e));
        }
    return error / nx / ny / n_batch;
}

// 直接打印每个频点的误差分布到终端
void print_error_distribution(double *tested, double *standard, int nx, int ny, int n_batch)
{
    for (int b = 0; b < n_batch; ++b)
    {
        printf("Batch %d:\n", b);
        for (int j = 0; j < ny; ++j)
        {
            for (int i = 0; i < nx; ++i)
            {
                int idx = (b * nx * ny + j * nx + i) * 2;
                double tested_re = tested[idx];
                double standard_re = standard[idx];
                double err_re = std::min(1.0, std::abs((tested_re - standard_re) / standard_re));

                double tested_im = tested[idx + 1];
                double standard_im = standard[idx + 1];
                double err_im = std::min(1.0, std::abs((tested_im - standard_im) / standard_im));

                printf("(%3d, %3d): err_re = %e, err_im = %e\n", i, j, err_re, err_im);
            }
        }
        printf("\n");
    }
}

// 将每个频点的误差分布写入文件，文件中每行记录：batch, i, j, err_re, err_im
void write_error_distribution_to_file(double *tested, double *standard, int nx, int ny, int n_batch, const char *filename)
{
    std::ofstream fout(filename);
    if (!fout.is_open())
    {
        printf("Error opening file %s for writing.\n", filename);
        return;
    }
    for (int b = 0; b < n_batch; ++b)
    {
        for (int j = 0; j < ny; ++j)
        {
            for (int i = 0; i < nx; ++i)
            {
                int idx = (b * nx * ny + j * nx + i) * 2;
                double tested_re = tested[idx];
                double standard_re = standard[idx];
                double err_re = std::min(1.0, std::abs((tested_re - standard_re) / standard_re));

                double tested_im = tested[idx + 1];
                double standard_im = standard[idx + 1];
                double err_im = std::min(1.0, std::abs((tested_im - standard_im) / standard_im));

                fout << i << " " << j << " " << err_re << " " << err_im << "\n";
            }
        }
    }
    fout.close();
}

int main(int argc, char *argv[])
{
    int nx = 256, ny = 256, n_batch = 1, seed = 42;
    char opt_c = 0;
    while (EOF != (opt_c = getopt(argc, argv, "x:y:b:s:")))
    {
        switch (opt_c)
        {
        case 'x':
            nx = atoi(optarg);
            break;
        case 'y':
            ny = atoi(optarg);
            break;
        case 'b':
            n_batch = atoi(optarg);
            break;
        case 's':
            seed = atoi(optarg);
            break;
        case '?':
            printf("unknown option %c\n", optopt);
            break;
        default:
            break;
        }
    }
    char *kernelname;
#ifdef TC
    kernelname = "tc";
#elif defined(CC)
    kernelname = "cc";
#elif defined(BASELINE)
    kernelname = "baseline";
#endif
    // 分配数据缓冲区：数据以复数形式存储（实部和虚部分别存储）
    double *data = (double *)malloc(sizeof(double) * nx * ny * n_batch * 2);
    generate_data(data, nx * ny, n_batch, seed);

    // 用 FFTW3 计算标准 FFT 结果
    double *standard = (double *)malloc(sizeof(double) * nx * ny * n_batch * 2);
    fftw3_get_result_2d(data, standard, nx, ny, n_batch);

    // 调用你自己的 FFT 实现
    double *tested = (double *)malloc(sizeof(double) * nx * ny * n_batch * 2);
    setup_2d(data, nx, ny, n_batch);
    doit_2d(1);
    finalize_2d(tested);
    double max_error, avg_relative_error;
    calculate_errors(tested, standard, nx * ny * n_batch * 2, &max_error, &avg_relative_error);

    printf("Maximum Absolute Error: %.17g\n", max_error);
    printf("Average Relative Error: %.17g\n", avg_relative_error);
    FILE *fout;
    fout = fopen("data/error_fft.csv", "a");
    fprintf(fout, "%s,%d,%d,%d,%.17g,%.17g\n", kernelname, nx, ny, n_batch, max_error, avg_relative_error);
    fclose(fout);

    free(data);
    free(standard);
    free(tested);

    return 0;
}
