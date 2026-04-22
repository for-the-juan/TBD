#include <string.h>
#include <stdio.h>
#include <mma.h>
#include "../include/kernel_64n_cce.cuh"
#include "../include/args.hpp"

namespace wmma_reduction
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

    __global__ void compute_wmma_segmented_reduction_64n(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
    {
        __shared__ double tmp_res[BLOCK_WARPs * N];
        const size_t globalWarpIdx = (blockIdx.x * BLOCK_DIM + threadIdx.x) / WARP_SIZE;
        const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
        const int laneid = threadIdx.x % WARP_SIZE;
        const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;
        const int localWarpIdx = threadIdx.x / WARP_SIZE;
        const int local_offset = localWarpIdx * WMMA_TILE_SIZE;

        for (int i = threadIdx.x; i < BLOCK_WARPs * N; i += BLOCK_DIM)
        {
            tmp_res[i] = 0;
        }
        __syncthreads();
// double out_frag = 0.0;
#pragma unroll
        for (size_t ii = 0; ii < num_wmma_tiles; ii++)
        {
            const size_t offset = global_offset + ii * WMMA_TILE_SIZE;
            atomicAdd(&tmp_res[localWarpIdx * N + laneid / 4], d_in[offset + laneid * 2] * 1 + d_in[offset + laneid * 2 + 1] * 1);
        }
        double out_frag = laneid < N ? tmp_res[localWarpIdx * N + laneid] : 0.0;

        out_frag += __shfl_down_sync(0xffffffff, out_frag, 4);
        out_frag += __shfl_down_sync(0xffffffff, out_frag, 2);
        out_frag += __shfl_down_sync(0xffffffff, out_frag, 1);

        if (laneid == 0)
        {
            d_out[globalWarpIdx] = out_frag;
        }
    }

    __global__ void compute_wmma_segmented_reduction_64n_v1(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
    {
        __shared__ double a_frag_s[BLOCK_WARPs * WMMA_TILE_SIZE];
        __shared__ double tmp_res[BLOCK_WARPs * N];
        int globalThreadIdx = blockIdx.x * BLOCK_DIM + threadIdx.x;
        const size_t globalWarpIdx = (blockIdx.x * BLOCK_DIM + threadIdx.x) / WARP_SIZE;
        const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
        const int laneid = threadIdx.x % WARP_SIZE;
        const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;
        const int localWarpIdx = threadIdx.x / WARP_SIZE;
        const int local_offset = localWarpIdx * WMMA_TILE_SIZE;
        double *cur_a_frag_s = a_frag_s + local_offset;
#pragma unroll
        for (int idx = threadIdx.x; idx < WMMA_TILE_SIZE; idx += WARP_SIZE)
        {
            cur_a_frag_s[idx] = 1;
        }

        for (int i = threadIdx.x; i < BLOCK_WARPs * N; i += BLOCK_DIM)
        {
            tmp_res[i] = 0;
        }

// double out_frag = 0.0;
#pragma unroll
        for (size_t ii = 0; ii < num_wmma_tiles; ii++)
        {
            const size_t offset = global_offset + ii * WMMA_TILE_SIZE;
            // out_frag += cur_a_frag_s[laneid];
            // out_frag += cur_a_frag_s[laneid + 32];
            tmp_res[localWarpIdx * N + laneid / 4];
            atomicAdd(&tmp_res[localWarpIdx * N + laneid / 4], cur_a_frag_s[laneid * 2] * 1 + cur_a_frag_s[laneid * 2 + 1] * 1);
        }
        double out_frag = laneid < N ? tmp_res[localWarpIdx * N + laneid] : 0.0;

        out_frag += __shfl_down_sync(0xffffffff, out_frag, 4);
        out_frag += __shfl_down_sync(0xffffffff, out_frag, 2);
        out_frag += __shfl_down_sync(0xffffffff, out_frag, 1);

        if (globalThreadIdx == 0)
        {
            d_out[0] = out_frag;
        }
    }

    void reduction_64n(double *d_in, double *d_out, int num_segments, dim3 gridDim, dim3 blockDim, int segment_size)
    {
        int num = (num_segments * segment_size);

        struct timeval t1, t2;

        int warmup_time = 100;
        int execute_time = 1000;
#ifdef POWER
        execute_time = 50000;
#endif
        // 热身阶段
        for (int i = 0; i < warmup_time; ++i)
        {
            wmma_reduction::compute_wmma_segmented_reduction_64n_v1<<<gridDim, blockDim>>>(d_in, d_out, num_segments, segment_size);
            cudaDeviceSynchronize();
        }

        // 测量执行时间
        gettimeofday(&t1, NULL);
#ifdef POWER
        time_log("../../power/Reduction/time");
#endif
        for (int i = 0; i < execute_time; ++i)
        {
            wmma_reduction::compute_wmma_segmented_reduction_64n_v1<<<gridDim, blockDim>>>(d_in, d_out, num_segments, segment_size);
            cudaDeviceSynchronize();
        }
        gettimeofday(&t2, NULL);
#ifdef POWER
        sleep(5);
        time_log("../../power/Reduction/time");
#endif
        wmma_reduction::compute_wmma_segmented_reduction_64n<<<gridDim, blockDim>>>(d_in, d_out, num_segments, segment_size);
        // 计算平均时间
        double avgElapsedTime = ((t2.tv_sec - t1.tv_sec) * 1000.0 + (t2.tv_usec - t1.tv_usec) / 1000.0) / execute_time;

        // 写入文件
        FILE *outFile = fopen("data/perf_reduction.csv", "a");
        if (outFile == NULL)
        {
            printf("Error opening file!\n");
            return;
        }
        fprintf(outFile, "cce,%d,%d,%f,%f,%d\n", num_segments, segment_size, avgElapsedTime, num / (avgElapsedTime * 1e6));
        fclose(outFile);

        // 控制台输出
        printf("segment_size: %d, num_segments: %d, num: %d, 平均所用时间为: %f <ms>\n", segment_size, num_segments, num, avgElapsedTime);
    }
}
