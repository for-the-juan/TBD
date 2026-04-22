#ifndef BIT_BFS_GPU_KERNEL_H
#define BIT_BFS_GPU_KERNEL_H

#include "common.h"

__device__ int get_bit_cuda(const MASK_TYPE *mask_res, const int mask_type_size, int row_idx)
{
    return (mask_res[row_idx / mask_type_size] & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) != 0;
}

__device__ unsigned char atomicOrChar(unsigned char *addr, unsigned char val)
{
    // Calculate the aligned address and shift
    unsigned int *base_addr = (unsigned int *)((char *)addr - ((size_t)addr & 3));
    unsigned int int_val = (unsigned int)val;
    unsigned int shift = ((size_t)addr & 3) * 8;
    unsigned int mask = 0xFF << shift;
    unsigned int old = *base_addr, assumed;

    do
    {
        assumed = old;
        old = atomicCAS(base_addr, assumed, (assumed & ~mask) | (((assumed >> shift) | int_val) << shift));
    } while (assumed != old);

    return (unsigned char)((old >> shift) & 0xFF);
}

__device__ unsigned short atomicOrShort(unsigned short *addr, unsigned short val)
{
    // Calculate the aligned address and shift
    unsigned int *base_addr = (unsigned int *)((char *)addr - ((size_t)addr & 2));
    unsigned int int_val = (unsigned int)val;
    unsigned int shift = ((size_t)addr & 2) * 8; // 2 bytes per short, so multiply by 8 to get bit shift
    unsigned int mask = 0xFFFF << shift;
    unsigned int old = *base_addr, assumed;

    do
    {
        assumed = old;
        old = atomicCAS(base_addr, assumed, (assumed & ~mask) | (((assumed >> shift) | int_val) << shift));
    } while (assumed != old);

    return (unsigned short)((old >> shift) & 0xFFFF);
}

// __global__ void bit_spmv_gpu_kernel(const int nslices,
//                                     const int mask_type_size,
//                                     const int slice_size,
//                                     const int *d_bit_matrix_slice_length_offset,
//                                     const int *d_bit_matrix_row_id,
//                                     const MASK_TYPE *d_bit_matrix_slice_mask,
//                                     const MASK_TYPE *d_mask_x,
//                                     MASK_TYPE *d_mask_y,
//                                     int *d_nnzy,
//                                     MASK_TYPE *d_mask_res)
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
//     int global_warp_id = global_id >> 5;                   // global warp id
//     int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

//     if (global_warp_id < nslices)
//     {
//         int slice_idx = global_warp_id;
//         // if (d_mask_x[slice_idx])
//         {
//             int row_start = d_bit_matrix_slice_length_offset[slice_idx];
//             int row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];

//             for (int rid = row_start + lane_id; rid < row_end; rid += WARP_SIZE)
//             {
//                 int row_idx = d_bit_matrix_row_id[rid];
//                 MASK_TYPE row_mask = d_bit_matrix_slice_mask[rid];

//                 if ((row_mask & d_mask_x[slice_idx]))
//                 {
//                     // atomicAdd(d_nnzy, 1);
//                     // atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE) 1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                     // atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                     atomicOrChar(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                     // atomicOrShort(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                 }
//             }
//         }
//     }
// }

// __global__ void bit_spmv_gpu_kernel_v2(const int nslices,
//                                        const int mask_type_size,
//                                        const int slice_size,
//                                        const int *d_bit_matrix_slice_length_offset,
//                                        const int *d_bit_matrix_row_id,
//                                        const MASK_TYPE *d_bit_matrix_slice_mask,
//                                        const MASK_TYPE *d_mask_x,
//                                        MASK_TYPE *d_mask_y,
//                                        int *d_nnzy,
//                                        MASK_TYPE *d_mask_res)
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
//     int global_warp_id = global_id >> 5;                   // global warp id
//     int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

//     if (global_warp_id < nslices)
//     {
//         int slice_idx = global_warp_id;
//         if (d_mask_x[slice_idx])
//         {
//             int row_start = d_bit_matrix_slice_length_offset[slice_idx];
//             int row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];

//             for (int rid = row_start + lane_id; rid < row_end; rid += WARP_SIZE)
//             {
//                 int row_idx = d_bit_matrix_row_id[rid];
//                 MASK_TYPE row_mask = d_bit_matrix_slice_mask[rid];

//                 if ((row_mask & d_mask_x[slice_idx]))
//                 {
//                     atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                 }
//             }
//         }
//     }
// }

// __global__ void bit_filter_kernel(const int nrows,
//                                   const int mask_type_size,
//                                   const MASK_TYPE *d_mask_y,
//                                   MASK_TYPE *d_mask_res,
//                                   MASK_TYPE *d_mask_x,
//                                   int *d_colidx_x,
//                                   int *d_nnzx)
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
//     int idx = global_id >> 5;                              // which integer in the mask array
//     int lane_id = threadIdx.x & (WARP_SIZE - 1);           // which bit in the integer

//     if (idx < nrows / mask_type_size)
//     {
//         MASK_TYPE mask = ((MASK_TYPE)1) << (mask_type_size - 1 - lane_id);
//         if ((d_mask_y[idx] & mask) && !(d_mask_res[idx] & mask))
//         {
//             atomicOr(&d_mask_x[idx], mask);
//             atomicOr(&d_mask_res[idx], mask); // Set mask_res to 1
//             atomicAdd(d_nnzx, 1);
//             // d_colidx_x[pos] = idx * mask_type_size + lane_id;
//         }
//     }
// }

__global__ void bit_spmv_gpu_kernel_v3(const int nslices,
                                       const int mask_type_size,
                                       const int slice_size,
                                       const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                       const int *d_bit_matrix_row_id,
                                       const MASK_TYPE *d_bit_matrix_slice_mask,
                                       const unsigned int *d_mask_x,
                                       unsigned int *d_mask_y,
                                       int *d_nnzy,
                                       unsigned int *d_mask_res)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

    if (global_warp_id < nslices)
    {
        int slice_idx = global_warp_id;
        if (d_mask_x[slice_idx])
        {
            EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
            EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];

            for (EDGE_TYPE rid = row_start + lane_id; rid < row_end; rid += WARP_SIZE)
            {
                int row_idx = d_bit_matrix_row_id[rid];
                MASK_TYPE row_mask = d_bit_matrix_slice_mask[rid];

                if (row_mask & d_mask_x[slice_idx])
                {
                    int pos = row_idx / mask_type_size;
                    unsigned int shift_bit = ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size));
                    unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
                    // MASK_TYPE old_mask_res = atomicOrChar(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                    // MASK_TYPE old_mask_res = atomicOrShort(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                    if ((old_mask_res & shift_bit) == 0)
                    {
                        atomicAdd(d_nnzy, 1);
                        atomicOr(&d_mask_y[pos], shift_bit);
                        // atomicOrChar(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                        // atomicOrShort(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                        // atomicAdd(d_atomic_cnt, 3);
                    }
                }
            }
        }
    }
}


__global__ void bit_spmv_gpu_kernel_balanced(const int nslices,
                                       const int mask_type_size,
                                       const int slice_size,
                                       const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                       const int *d_bit_matrix_row_id,
                                       const MASK_TYPE *d_bit_matrix_slice_mask,
                                       const int *d_bit_matrix_slice_idx,
                                       const unsigned int *d_mask_x,
                                       unsigned int *d_mask_y,
                                       int *d_nnzy,
                                       unsigned int *d_mask_res)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

    if (global_warp_id < nslices)
    {
        int slice_idx = d_bit_matrix_slice_idx[global_warp_id];
        if (d_mask_x[slice_idx])
        {
            EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[global_warp_id];
            EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[global_warp_id + 1];

            for (EDGE_TYPE rid = row_start + lane_id; rid < row_end; rid += WARP_SIZE)
            {
                int row_idx = d_bit_matrix_row_id[rid];
                MASK_TYPE row_mask = d_bit_matrix_slice_mask[rid];

                if (row_mask & d_mask_x[slice_idx])
                {
                    int pos = row_idx / mask_type_size;
                    unsigned int shift_bit = ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size));
                    unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
                    // MASK_TYPE old_mask_res = atomicOrChar(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                    // MASK_TYPE old_mask_res = atomicOrShort(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                    if ((old_mask_res & shift_bit) == 0)
                    {
                        atomicAdd(d_nnzy, 1);
                        atomicOr(&d_mask_y[pos], shift_bit);
                        // atomicOrChar(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                        // atomicOrShort(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                        // atomicAdd(d_atomic_cnt, 3);
                    }
                }
            }
        }
    }
}




__global__ void bit_spmspv_gpu_kernel(const int slice_size,
                                      const int mask_type_size,
                                      const EDGE_TYPE *d_bit_matrix_slice_length_offset,
                                      const int *d_bit_matrix_row_id,
                                      const MASK_TYPE *d_bit_matrix_slice_mask,
                                      const unsigned int *d_mask_x,
                                      const int *d_colidx_x,
                                      const int *d_nnzx,
                                      unsigned int *d_mask_y,
                                      int *d_colidx_y,
                                      int *d_nnzy,
                                      unsigned int *d_mask_res,
                                      int *d_seg_nnz_x,
                                      int *d_seg_nnz_y)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

    // if (global_warp_id < (*d_nnzx))
    if (global_warp_id < (*d_seg_nnz_x))
    {
        // int x_col = d_colidx_x[global_warp_id];
        int slice_idx = d_colidx_x[global_warp_id]; // x_col / SLICE_SIZE;
        EDGE_TYPE row_start = d_bit_matrix_slice_length_offset[slice_idx];
        EDGE_TYPE row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];

        for (EDGE_TYPE rid = row_start + lane_id; rid < row_end; rid += WARP_SIZE)
        {
            int row_idx = d_bit_matrix_row_id[rid];
            MASK_TYPE row_mask = d_bit_matrix_slice_mask[rid];
            if (row_mask & d_mask_x[slice_idx])
            {
                MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
                {
                    MASK_TYPE old_mask_y = atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
                    atomicAdd(d_nnzy, 1);
                    if (old_mask_y == 0)
                    {
                        int pos = atomicAdd(d_seg_nnz_y, 1);
                        d_colidx_y[pos] = row_idx / mask_type_size;
                    }
                }
            }
        }
    }
}

__global__ void copy_dense_y_to_sparse_x_kernel(int mask_size,
                                                unsigned int *d_mask_y,
                                                int *d_colidx_x,
                                                int *d_counter)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < mask_size)
    {
        if (d_mask_y[index])
        {
            int pos = atomicAdd(d_counter, 1);
            d_colidx_x[pos] = index;
        }
    }
}

// __global__ void bit_spmspv_gpu_kernel_v2(const int mask_size,
//                                          const int mask_type_size,
//                                          const int *d_bit_matrix_slice_length_offset,
//                                          const int *d_bit_matrix_row_id,
//                                          const MASK_TYPE *d_bit_matrix_slice_mask,
//                                          const MASK_TYPE *d_mask_x,
//                                          const int *d_colidx_x,
//                                          const int *d_nnzx,
//                                          const int *d_seg_x_nnz,
//                                          MASK_TYPE *d_mask_y,
//                                          int *d_colidx_y,
//                                          int *d_nnzy,
//                                          int *d_seg_y_nnz,
//                                          int *d_temp_y,
//                                          int *d_temp_nnzy,
//                                          MASK_TYPE *d_mask_res)
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
//     int global_warp_id = global_id >> 5;                   // global warp id
//     int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

//     if (global_warp_id < (*d_seg_x_nnz))
//     {
//         // int x_col = d_colidx_x[global_warp_id];
//         int slice_idx = d_colidx_x[global_warp_id]; // x_col / SLICE_SIZE;
//         int row_start = d_bit_matrix_slice_length_offset[slice_idx];
//         int row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];

//         for (int rid = row_start + lane_id; rid < row_end; rid += WARP_SIZE)
//         {
//             int row_idx = d_bit_matrix_row_id[rid];
//             MASK_TYPE row_mask = d_bit_matrix_slice_mask[rid];
//             if (row_mask & d_mask_x[slice_idx])
//             {
//                 MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                 if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
//                 {
//                     atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                     // int pos = atomicAdd(d_nnzy, 1);
//                     // d_colidx_y[pos] = row_idx / SLICE_SIZE;
//                     // atomicAdd(d_nnzy, 1);
//                 }
//             }
//         }
//     }

//     // __syncthreads();

//     // // if (global_id < mask_size)
//     // // {
//     //     for (int i = global_id; i < mask_size; i += gridDim.x * blockDim.x)
//     //     {
//     //         if (d_mask_y[i])
//     //         {
//     //             int pos = atomicAdd(d_seg_y_nnz, 1);
//     //             d_colidx_y[pos] = i;
//     //         }
//     //     }
//     // // }
// }

// __global__ void bit_spmspv_gpu_kernel_v3(const int slice_size,
//                                          const int mask_type_size,
//                                          const int *d_bit_matrix_slice_length_offset,
//                                          const int *d_bit_matrix_row_id,
//                                          const MASK_TYPE *d_bit_matrix_slice_mask,
//                                          const MASK_TYPE *d_mask_x,
//                                          const int *d_colidx_x,
//                                          const int *d_nnzx,
//                                          MASK_TYPE *d_mask_y,
//                                          int *d_colidx_y,
//                                          int *d_nnzy,
//                                          MASK_TYPE *d_mask_res)
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id

//     if (global_id < (*d_nnzx))
//     {
//         // int x_col = d_colidx_x[global_id];
//         int slice_idx = d_colidx_x[global_id]; // x_col / slice_size;
//         int row_start = d_bit_matrix_slice_length_offset[slice_idx];
//         int row_end = d_bit_matrix_slice_length_offset[slice_idx + 1];

//         for (int rid = row_start; rid < row_end; ++rid)
//         {
//             int row_idx = d_bit_matrix_row_id[rid];
//             MASK_TYPE row_mask = d_bit_matrix_slice_mask[rid];
//             if (row_mask & d_mask_x[slice_idx])
//             {
//                 MASK_TYPE old_mask_res = atomicOr(&d_mask_res[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                 if ((old_mask_res & (((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)))) == 0)
//                 {
//                     atomicOr(&d_mask_y[row_idx / mask_type_size], ((MASK_TYPE)1) << (mask_type_size - 1 - (row_idx % mask_type_size)));
//                     int pos = atomicAdd(d_nnzy, 1);
//                     d_colidx_y[pos] = row_idx / mask_type_size;
//                 }
//             }
//         }
//     }
// }

// __global__ void write_colidx_y_seg(const int mask_size,
//                                    const int mask_type_size,
//                                    const MASK_TYPE *d_mask_y,
//                                    int *d_colidx_y,
//                                    int *d_nnzy)
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
//     if (global_id < mask_size)
//     {
//         if (d_mask_y[global_id])
//         {
//             int pos = atomicAdd(d_nnzy, 1);
//             d_colidx_y[pos] = global_id;
//         }
//     }
// }

// __global__ void csc_spmv_cuda_kernel(int nrows,
//                                      int ncolumns,
//                                      const int *d_row_indices,
//                                      const int *d_column_pointers,
//                                      const MASK_TYPE *d_mask_x,
//                                      MASK_TYPE *d_mask_y)
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
//     int global_warp_id = global_id >> 5;                   // global warp id
//     int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

//     int column = global_warp_id;
//     if (column < ncolumns)
//     {
//         int column_start = d_column_pointers[column];
//         int column_end = d_column_pointers[column + 1];
//         for (int i = column_start + lane_id; i < column_end; i += WARP_SIZE)
//         {
//             int row_id = d_row_indices[i];
//             atomicOr(&d_mask_y[row_id / (sizeof(MASK_TYPE) * 8)], 1U << ((sizeof(MASK_TYPE) * 8) - 1  - (row_id % (sizeof(MASK_TYPE) * 8))));
//         }
//     }

// }

#endif