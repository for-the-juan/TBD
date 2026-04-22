#include <cuda_runtime.h>
#include <random>
#include <assert.h>
#include <math.h>
#include <algorithm>
#include <stdio.h>
#include <fstream>
#include <stdlib.h>
#include <string>
#include "cuda.h"
#include <cuda_profiler_api.h>
#include <iostream>
#include "../include/kernel_64n_tc.cuh"
#include "../include/args.hpp"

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
    fprintf(fout, "tc,%d,%d,%.17g,%.17g\n", segment_size, num_segments, max_error, avg_relative_error);
    fclose(fout);
}
int main(int argc, char *argv[])
{
  srand(time(NULL));
  int segment_size = atoi(argv[1]); // 512;
  int num_segments = atoi(argv[2]); // 131072;
  int num_elements = num_segments * segment_size;

  double *h_in = (double *)malloc(num_elements * sizeof(double));

  // for (int i = 0; i < num_elements; i++)
  // {
  //   h_in[i] = random_double(1, 10);
  // }
  initVec(h_in, num_elements, 1);
  double *d_in = NULL;
  double *d_out = NULL;

  cudaMalloc((void **)&d_in, num_elements * sizeof(double));
  cudaMalloc((void **)&d_out, num_elements * sizeof(double));

  cudaMemcpy(d_in, h_in, num_elements * sizeof(double), cudaMemcpyHostToDevice);

  dim3 gridDim, blockDim;
  blockDim.x = BLOCK_DIM;
  gridDim.x = (num_segments + BLOCK_WARPs - 1) / BLOCK_WARPs;

  wmma_prefixsum::prefixsum_64n(d_in, d_out, num_segments, gridDim, blockDim, segment_size);
  cudaError_t err = cudaGetLastError(); // 获取上一个错误
  if (err != cudaSuccess)
  {
    std::cerr << "CUDA Kernel launch error: " << cudaGetErrorString(err) << std::endl;
    return 0;
  }
  double *h_out = (double *)malloc(num_elements * sizeof(double));

  cudaMemcpy(h_out, d_out, num_elements * sizeof(double), cudaMemcpyDeviceToHost);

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
  calculate_errors(h_out, correct_segment_sum, num_elements, segment_size, num_segments);
#endif
  delete h_out;

  return 0;
}