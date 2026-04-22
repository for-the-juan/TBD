#include <string.h>
#include <stdio.h>
#include <mma.h>
#include "../include/kernel_64n_cc.cuh"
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
    __global__ void compute_wmma_segmented_reduction_64n_v1(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
    {
        __shared__ double r_frag_s[WMMA_TILE_SIZE / 2];
        __shared__ double ra_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
        __shared__ double d_out_s[BLOCK_WARPs * WMMA_TILE_SIZE];
        __shared__ double a_frag_s[BLOCK_WARPs * WMMA_TILE_SIZE];
        int globalThreadIdx = blockIdx.x * BLOCK_DIM + threadIdx.x;
        const int laneid = threadIdx.x % WARP_SIZE;
        int x = laneid / 4;
        int y = (laneid % 4) * 2;
        int loadid = laneid / 4 * 8 + laneid % 4;
        const size_t globalWarpIdx = (blockIdx.x * BLOCK_DIM + threadIdx.x) / WARP_SIZE;
        const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
        const int localWarpIdx = threadIdx.x / WARP_SIZE;
        const int local_offset = localWarpIdx * WMMA_TILE_SIZE;
        const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;
        double *cur_a_frag_s = a_frag_s + local_offset;

        r_frag_s[laneid] = laneid / 4 == 0 ? 1.0 : 0.0;
#pragma unroll
        for (int idx = threadIdx.x; idx < WMMA_TILE_SIZE; idx += WARP_SIZE)
        {
            cur_a_frag_s[idx] = 1;
        }

        __syncthreads();

        double a_frag, r_frag, r_t_frag, ra_mat_frag, ra_frag[2], out_frag[2];

        r_frag = r_frag_s[loadid];
        out_frag[0] = 0.0, out_frag[1] = 0.0;
        ra_frag[0] = 0.0, ra_frag[1] = 0.0;

#pragma unroll
        for (size_t ii = 0; ii < num_wmma_tiles; ii++)
        {
            // const size_t offset = global_offset + ii * WMMA_TILE_SIZE;
            // a_frag = cur_a_frag_s[offset + laneid];
            a_frag = cur_a_frag_s[laneid];
            fp64_cuda_gemm(ra_frag, r_frag, a_frag, x, y);
            // a_frag = cur_a_frag_s[offset + laneid + 32];
            a_frag = cur_a_frag_s[laneid + 32];
            fp64_cuda_gemm(ra_frag, r_frag, a_frag, x, y);
        }
        ra_mat_s[local_offset + laneid * 2] = ra_frag[0];
        ra_mat_s[local_offset + laneid * 2 + 1] = ra_frag[1];

        ra_mat_frag = ra_mat_s[local_offset + loadid];
        fp64_cuda_gemm(out_frag, ra_mat_frag, r_frag, x, y);
        ra_mat_frag = ra_mat_s[local_offset + loadid + 4];
        fp64_cuda_gemm(out_frag, ra_mat_frag, r_frag, x, y);

        d_out_s[local_offset + laneid * 2] = out_frag[0];
        d_out_s[local_offset + laneid * 2 + 1] = out_frag[1];

        if (globalThreadIdx == 0)
        {
            d_out[0] = d_out_s[0];
        }
    }
    __global__ void compute_wmma_segmented_reduction_64n(double *d_in, double *d_out, int num_segments, int SEGMENT_SIZE)
    {
        __shared__ double r_frag_s[WMMA_TILE_SIZE / 2];
        __shared__ double ra_mat_s[BLOCK_WARPs * WMMA_TILE_SIZE];
        __shared__ double d_out_s[BLOCK_WARPs * WMMA_TILE_SIZE];
        const int laneid = threadIdx.x % WARP_SIZE;
        int x = laneid / 4;
        int y = (laneid % 4) * 2;
        int loadid = laneid / 4 * 8 + laneid % 4;
        const size_t globalWarpIdx = (blockIdx.x * BLOCK_DIM + threadIdx.x) / WARP_SIZE;
        const size_t global_offset = globalWarpIdx * SEGMENT_SIZE;
        const int localWarpIdx = threadIdx.x / WARP_SIZE;
        const int local_offset = localWarpIdx * WMMA_TILE_SIZE;
        const size_t num_wmma_tiles = (SEGMENT_SIZE + WMMA_TILE_SIZE - 1) / WMMA_TILE_SIZE;

        r_frag_s[laneid] = laneid / 4 == 0 ? 1.0 : 0.0;
        __syncthreads();

        double a_frag, r_frag, ra_mat_frag, ra_frag[2], out_frag[2];

        r_frag = r_frag_s[loadid];
        out_frag[0] = 0.0, out_frag[1] = 0.0;
        ra_frag[0] = 0.0, ra_frag[1] = 0.0;

#pragma unroll
        for (size_t ii = 0; ii < num_wmma_tiles; ii++)
        {
            const size_t offset = global_offset + ii * WMMA_TILE_SIZE;
            a_frag = d_in[offset + laneid];
            fp64_cuda_gemm(ra_frag, r_frag, a_frag, x, y);
            a_frag = d_in[offset + laneid + 32];
            fp64_cuda_gemm(ra_frag, r_frag, a_frag, x, y);
        }
        ra_mat_s[local_offset + laneid * 2] = ra_frag[0];
        ra_mat_s[local_offset + laneid * 2 + 1] = ra_frag[1];

        ra_mat_frag = ra_mat_s[local_offset + loadid];
        fp64_cuda_gemm(out_frag, ra_mat_frag, r_frag, x, y);
        ra_mat_frag = ra_mat_s[local_offset + loadid + 4];
        fp64_cuda_gemm(out_frag, ra_mat_frag, r_frag, x, y);

        d_out_s[local_offset + laneid * 2] = out_frag[0];
        d_out_s[local_offset + laneid * 2 + 1] = out_frag[1];

        if (laneid == 0)
        {
            d_out[globalWarpIdx] = d_out_s[local_offset];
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
        fprintf(outFile, "cc,%d,%d,%f,%f,%d\n", num_segments, segment_size, avgElapsedTime, num / (avgElapsedTime * 1e6));
        fclose(outFile);

        // 控制台输出
        printf("segment_size: %d, num_segments: %d, num: %d, 平均所用时间为: %f <ms>\n", segment_size, num_segments, num, avgElapsedTime);
    }
}
