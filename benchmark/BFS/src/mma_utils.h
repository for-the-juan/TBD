#ifndef MMA_UTILS_H
#define MMA_UTILS_H

#include "common.h"

__device__ __forceinline__ void mma_m8n8k128(uint32_t *acc, const uint32_t &frag_a, const uint32_t &frag_b)
{
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc"
        " { %0, %1 }, "
        " { %2 }, "
        " { %3 }, "
        " { %4, %5 };"
        : "+r"(acc[0]), "+r"(acc[1])
        : "r"(frag_a), "r"(frag_b), "r"(acc[0]), "r"(acc[1]));
}

__device__ __forceinline__ void bit_88128_cuda_gemm_ptx(uint32_t *acc, const uint32_t &frag_a, const uint32_t &frag_b, int x, int y)
{
    acc[0] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4) & __shfl_sync(0xffffffff, frag_b, y * 4));
    acc[0] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4 + 1) & __shfl_sync(0xffffffff, frag_b, y * 4 + 1));
    acc[0] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4 + 2) & __shfl_sync(0xffffffff, frag_b, y * 4 + 2));
    acc[0] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4 + 3) & __shfl_sync(0xffffffff, frag_b, y * 4 + 3));
    acc[1] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4) & __shfl_sync(0xffffffff, frag_b, y * 4 + 4));
    acc[1] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4 + 1) & __shfl_sync(0xffffffff, frag_b, y * 4 + 5));
    acc[1] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4 + 2) & __shfl_sync(0xffffffff, frag_b, y * 4 + 6));
    acc[1] += __builtin_popcount(__shfl_sync(0xffffffff, frag_a, x * 4 + 3) & __shfl_sync(0xffffffff, frag_b, y * 4 + 7));
}


#endif
