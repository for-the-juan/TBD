#include <string.h>
#include <stdio.h>
#include <mma.h>
#include "../include/kernel_64n_tc.cuh"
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
  __device__ __forceinline__ void mma_m8n8k4(double *acc, double &frag_a, double &frag_b, double *frag_c)
  {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64"
        " { %0, %1 }, "
        " { %2 }, "
        " { %3 }, "
        " { %4, %5 };"
        : "+d"(acc[0]), "+d"(acc[1])
        : "d"(frag_a), "d"(frag_b), "d"(frag_c[0]), "d"(frag_c[1]));
  }

  __global__ void compute_wmma_segmented_prefixsum_64n_v1(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
  {

    __shared__ double u_frag_s[WMMA_TILE_SIZE];
    __shared__ double l_frag_s[WMMA_TILE_SIZE];
    __shared__ double la_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    __shared__ double a_frag_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    int globalThreadIdx = blockIdx.x * BLOCK_DIM + threadIdx.x;
    const size_t globalWarpIdx = (blockIdx.x * BLOCK_DIM + threadIdx.x) / WARP_SIZE;
    const int localWarpIdx = threadIdx.x / WARP_SIZE;
    const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
    const int local_offset = localWarpIdx * WMMA_TILE_SIZE;
    const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;
    const int laneid = threadIdx.x % WARP_SIZE;
    int rowid = laneid % 4 * 8 + laneid / 4;
    int x = laneid / 4;
    int y = (laneid % 4) * 2;
    int loadid = laneid / 4 * 8 + laneid % 4;
    double *cur_a_frag_s = a_frag_s + local_offset;
#pragma unroll
    for (int idx = threadIdx.x; idx < WMMA_TILE_SIZE; idx += BLOCK_DIM)
    {
      const auto ii = idx / N;
      const auto jj = idx % N;
      u_frag_s[idx] = ii <= jj ? 1.0 : 0.0;
      l_frag_s[idx] = ii <= jj ? 0.0 : 1.0;
    }
#pragma unroll
    for (int idx = threadIdx.x; idx < WMMA_TILE_SIZE; idx += WARP_SIZE)
    {
      cur_a_frag_s[idx] = 1;
    }
    __syncthreads();

    double a_frag, b_frag, u_frag_1, u_frag_2, l_frag_1, l_frag_2, o_frag, la_frag[2], la_mat_frag, au_frag[2], out_frag[2];

    o_frag = 1.0;
    out_frag[0] = 0.0, out_frag[1] = 0.0;
    u_frag_1 = u_frag_s[rowid];
    u_frag_2 = u_frag_s[rowid + N * K];
    l_frag_1 = l_frag_s[loadid];
    l_frag_2 = l_frag_s[loadid + 4];

#pragma unroll
    for (size_t ii = 0; ii < num_wmma_tiles; ii++)
    {
      const size_t offset = global_offset + ii * WMMA_TILE_SIZE;
      la_frag[0] = 0.0, la_frag[1] = 0.0;
      // wmma::fill_fragment(la_frag, 0.0);

      a_frag = cur_a_frag_s[loadid];
      mma_m8n8k4(au_frag, a_frag, u_frag_1, out_frag);
      a_frag = cur_a_frag_s[loadid + 4];
      mma_m8n8k4(au_frag, a_frag, u_frag_2, au_frag);

      b_frag = cur_a_frag_s[rowid];
      mma_m8n8k4(la_frag, l_frag_1, b_frag, la_frag);
      b_frag = cur_a_frag_s[rowid + N * K];
      mma_m8n8k4(la_frag, l_frag_2, b_frag, la_frag);

      la_mat_s[local_offset + 2 * laneid] = la_frag[0];
      la_mat_s[local_offset + 2 * laneid + 1] = la_frag[1];

      la_mat_frag = la_mat_s[local_offset + loadid];
      mma_m8n8k4(out_frag, la_mat_frag, o_frag, au_frag);
      la_mat_frag = la_mat_s[local_offset + loadid + 4];
      mma_m8n8k4(out_frag, la_mat_frag, o_frag, out_frag);

      // d_out[offset + 2 * laneid] = out_frag[0];
      // d_out[offset + 2 * laneid + 1] = out_frag[1];
      double a = __shfl_sync(0xFFFFFFFF, out_frag[1], 31);

      __threadfence_block();

      out_frag[0] = a;
      out_frag[1] = a;
    }
    if (globalThreadIdx == 0)
      d_out[0] = out_frag[0];
  }

  __global__ void compute_wmma_segmented_prefixsum_64n(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
  {

    __shared__ double u_frag_s[WMMA_TILE_SIZE];
    __shared__ double l_frag_s[WMMA_TILE_SIZE];
    __shared__ double la_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
    int globalThreadIdx = blockIdx.x * BLOCK_DIM + threadIdx.x;
    const size_t globalWarpIdx = (globalThreadIdx) / WARP_SIZE;
    const int localWarpIdx = threadIdx.x / WARP_SIZE;
    const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
    const int local_offset = localWarpIdx * WMMA_TILE_SIZE;
    const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;
    const int laneid = threadIdx.x % WARP_SIZE;
    int rowid = laneid % 4 * 8 + laneid / 4;
    int x = laneid / 4;
    int y = (laneid % 4) * 2;
    int loadid = laneid / 4 * 8 + laneid % 4;
#pragma unroll
    for (int idx = threadIdx.x; idx < WMMA_TILE_SIZE; idx += BLOCK_DIM)
    {
      const auto ii = idx / N;
      const auto jj = idx % N;
      u_frag_s[idx] = ii <= jj ? 1.0 : 0.0;
      l_frag_s[idx] = ii <= jj ? 0.0 : 1.0;
    }

    __syncthreads();

    double a_frag, b_frag, u_frag_1, u_frag_2, l_frag_1, l_frag_2, o_frag, la_frag[2], la_mat_frag, au_frag[2], out_frag[2];

    o_frag = 1.0;
    out_frag[0] = 0.0, out_frag[1] = 0.0;
    u_frag_1 = u_frag_s[rowid];
    u_frag_2 = u_frag_s[rowid + N * K];
    l_frag_1 = l_frag_s[loadid];
    l_frag_2 = l_frag_s[loadid + 4];

#pragma unroll
    for (size_t ii = 0; ii < num_wmma_tiles; ii++)
    {
      const size_t offset = global_offset + ii * WMMA_TILE_SIZE;
      la_frag[0] = 0.0, la_frag[1] = 0.0;
      // wmma::fill_fragment(la_frag, 0.0);

      a_frag = d_in[offset + loadid];
      mma_m8n8k4(au_frag, a_frag, u_frag_1, out_frag);
      a_frag = d_in[offset + loadid + 4];
      mma_m8n8k4(au_frag, a_frag, u_frag_2, au_frag);

      b_frag = d_in[offset + rowid];
      mma_m8n8k4(la_frag, l_frag_1, b_frag, la_frag);
      b_frag = d_in[offset + rowid + N * K];
      mma_m8n8k4(la_frag, l_frag_2, b_frag, la_frag);

      la_mat_s[local_offset + 2 * laneid] = la_frag[0];
      la_mat_s[local_offset + 2 * laneid + 1] = la_frag[1];

      la_mat_frag = la_mat_s[local_offset + loadid];
      mma_m8n8k4(out_frag, la_mat_frag, o_frag, au_frag);
      la_mat_frag = la_mat_s[local_offset + loadid + 4];
      mma_m8n8k4(out_frag, la_mat_frag, o_frag, out_frag);

      d_out[offset + 2 * laneid] = out_frag[0];
      d_out[offset + 2 * laneid + 1] = out_frag[1];

      __threadfence_block();

      out_frag[0] = d_out[offset + WMMA_TILE_SIZE - 1];
      out_frag[1] = d_out[offset + WMMA_TILE_SIZE - 1];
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
    fprintf(outFile, "tc,%d,%d,%f,%f\n", segment_size, num_segments, avgElapsedTime, num / (avgElapsedTime * 1e6));
    fclose(outFile);

    printf("segment_size: %d, num_segments: %d, num: %d, 平均所用时间为: %f <ms>\n", segment_size, num_segments, num, avgElapsedTime);
  }

}