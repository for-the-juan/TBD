#include <string.h>
#include <stdio.h>
#include <mma.h>
#include "../include/kernel_64n_cce.cuh"
#include "../include/args.hpp"

namespace wmma_prefixsum
{

  using namespace nvcuda;

#ifndef WARP_SIZE
#define WARP_SIZE (32)
#endif

  static const int M = 8;
  static const int N = 8;
  static const int K = 4;
  static const int WMMA_TILE_SIZE = (M * N);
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
  __global__ void compute_wmma_segmented_prefixsum_64n_v1(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
  {
    __shared__ double a_frag_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    __shared__ double res1_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    __shared__ double res2_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    __shared__ double out_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    int globalThreadIdx = blockIdx.x * BLOCK_DIM + threadIdx.x;
    const size_t globalWarpIdx = (globalThreadIdx) / WARP_SIZE;
    const int localWarpIdx = threadIdx.x / WARP_SIZE;
    const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
    const int laneid = threadIdx.x % WARP_SIZE;
    const int local_offset = localWarpIdx * WMMA_TILE_SIZE;
    const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;

    double *cur_a_frag_s = a_frag_s + local_offset;
    double *cur_res1 = res1_mat_s + local_offset;
    double *cur_res2 = res2_mat_s + local_offset;
    double *cur_out = out_mat_s + local_offset;

    for (int idx = threadIdx.x; idx < BLOCK_WARPs * WMMA_TILE_SIZE; idx += BLOCK_DIM)
    {
      a_frag_s[idx] = 1;
      res1_mat_s[idx] = 0.0;
      res2_mat_s[idx] = 0.0;
      out_mat_s[idx] = 0.0;
    }
    __syncthreads();

    for (size_t ii = 0; ii < num_wmma_tiles; ii++)
    {
      for (int i = laneid; i < WMMA_TILE_SIZE; i += WARP_SIZE)
      {
        int rowC = i / N;
        int colC = i % N;

        for (int j = 0; j <= colC; j++)
        {
          cur_res1[i] += cur_a_frag_s[rowC * N + j];
        }
        for (int j = 0; j < rowC; j++)
        {
          cur_res2[i] += cur_a_frag_s[j * N + colC];
        }
      }
      __syncthreads();

      for (int i = laneid; i < WMMA_TILE_SIZE; i += WARP_SIZE)
      {
        int rowC = i / N;
        int colC = i % N;

        cur_out[i] = cur_res1[i];

        for (int j = 0; j < 8; j++)
        {
          cur_out[i] += cur_res2[rowC * N + j];
        }
      }
      __syncthreads();

      if (ii != num_wmma_tiles - 1)
        for (int i = laneid; i < WMMA_TILE_SIZE; i += WARP_SIZE)
        {
          cur_res1[i] = cur_out[WMMA_TILE_SIZE - 1];
          cur_res2[i] = 0.0;
        }
      __syncthreads();
    }

    if (globalThreadIdx == 0)
      d_out[0] = cur_out[WMMA_TILE_SIZE - 1];
  }

  __global__ void compute_wmma_segmented_prefixsum_64n(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
  {

    __shared__ double res1_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    __shared__ double res2_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    int globalThreadIdx = blockIdx.x * BLOCK_DIM + threadIdx.x;
    const size_t globalWarpIdx = (globalThreadIdx) / WARP_SIZE;
    const int localWarpIdx = threadIdx.x / WARP_SIZE;
    const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
    const int laneid = threadIdx.x % WARP_SIZE;
    const int local_offset = localWarpIdx * WMMA_TILE_SIZE;
    const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;

    double *cur_res1 = res1_mat_s + local_offset;
    double *cur_res2 = res2_mat_s + local_offset;

    for (int idx = threadIdx.x; idx < BLOCK_WARPs * WMMA_TILE_SIZE; idx += BLOCK_DIM)
    {
      res1_mat_s[idx] = 0.0;
      res2_mat_s[idx] = 0.0;
    }
    __syncthreads();

    for (size_t ii = 0; ii < num_wmma_tiles; ii++)
    {
      size_t offset = global_offset + ii * WMMA_TILE_SIZE;
      for (int i = laneid; i < WMMA_TILE_SIZE; i += WARP_SIZE)
      {
        int rowC = i / N;
        int colC = i % N;

        for (int j = 0; j <= colC; j++)
        {
          cur_res1[i] += d_in[offset + rowC * N + j];
        }
        for (int j = 0; j < rowC; j++)
        {
          cur_res2[i] += d_in[offset + j * N + colC];
        }
      }
      __syncthreads();

      for (int i = laneid; i < WMMA_TILE_SIZE; i += WARP_SIZE)
      {
        int rowC = i / N;
        int colC = i % N;

        d_out[offset + i] = cur_res1[i];

        for (int j = 0; j < 8; j++)
        {
          d_out[offset + i] += cur_res2[rowC * N + j];
        }
      }
      __syncthreads();

      if (ii != num_wmma_tiles - 1)
        for (int i = laneid; i < WMMA_TILE_SIZE; i += WARP_SIZE)
        {
          cur_res1[i] = d_out[offset + WMMA_TILE_SIZE - 1];
          cur_res2[i] = 0.0;
        }
      __syncthreads();
    }
  }

  void prefixsum_64n(double *d_in, double *d_out, int num_segments, dim3 gridDim, dim3 blockDim, int segment_size)
  {
    int num = (num_segments * segment_size);

    struct timeval t1, t2;
    int warmup_time = 100;
    int execute_time = 1000;
#ifdef POWER
    execute_time = 25000;
#endif
    for (int i = 0; i < warmup_time; ++i)
    {
      wmma_prefixsum::compute_wmma_segmented_prefixsum_64n_v1<<<gridDim, blockDim>>>(d_in, d_out, num_segments, segment_size);
      cudaDeviceSynchronize();
    }

    gettimeofday(&t1, NULL);
#ifdef POWER
    time_log("../../power/Scan/time");
#endif
    for (int i = 0; i < execute_time; ++i)
    {
      wmma_prefixsum::compute_wmma_segmented_prefixsum_64n_v1<<<gridDim, blockDim>>>(d_in, d_out, num_segments, segment_size);
    }
    cudaDeviceSynchronize();
#ifdef POWER
    sleep(5);
    time_log("../../power/Scan/time");
#endif
    gettimeofday(&t2, NULL);
    double avgElapsedTime = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / execute_time;
    wmma_prefixsum::compute_wmma_segmented_prefixsum_64n<<<gridDim, blockDim>>>(d_in, d_out, num_segments, segment_size);
    FILE *outFile = fopen("data/perf_prefixsum.csv", "a");
    if (outFile == NULL)
    {
      printf("Error opening file!\n");
      return;
    }
    fprintf(outFile, "cce,%d,%d,%f,%f\n", segment_size, num_segments, avgElapsedTime, num / (avgElapsedTime * 1e6));
    fclose(outFile);

    printf("segment_size: %d, num_segments: %d, num: %d, 平均所用时间为: %f <ms>\n", segment_size, num_segments, num, avgElapsedTime);
  }

}
