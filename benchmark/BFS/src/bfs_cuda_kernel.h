#ifndef SPMV_CUDA_KERNEL_H
#define SPMV_CUDA_KERNEL_H

#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
#include "utils.h"

__global__ void sellcs_spmv_cuda_kernel(int nrows,
                                        int nslices,
                                        int slice_size,
                                        elem_t *d_sellcs_matrix_Val,
                                        int *d_sellcs_matrix_Colidx,
                                        int *d_sellcs_matrix_row_order,
                                        int *d_sellcs_matrix_slice_pointers,
                                        int *d_sellcs_matrix_slice_widths,
                                        int *d_sellcs_matrix_slice_widths_pointers,
                                        uint8_t *d_sellcs_matrix_vop_lengths,
                                        int *d_sellcs_matrix_vop_pointers,
                                        elem_t *d_bfs_x,
                                        int *d_nnzx,
                                        elem_t *d_bfs_y,
                                        int *d_nnzy,
                                        unsigned int *d_mask)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int local_warp_id = threadIdx.x >> 5;                  // local warp id in one block
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_warp_id < nslices)
    {
        int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
        int slice_idx = global_warp_id;
        int row_idx = slice_idx << 5;
        int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;

        int offset = d_sellcs_matrix_slice_pointers[slice_idx];
        elem_t *Value_local = &d_sellcs_matrix_Val[offset];
        int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
        int *row_order_local = &d_sellcs_matrix_row_order[row_idx];
        // unsigned int *mask_pos = &d_mask[slice_idx];

        elem_t sum = 0.0;
        if (lane_id < max_lanes)
        {
            for (int i = 0; i < swidth; i++)
            {
                elem_t val = Value_local[lane_id];
                int colidx = Colidx_local[lane_id];
                elem_t val_x = colidx >= 0 ? d_bfs_x[colidx] : 0;
                sum += val * val_x;
                // printf("width = %i, colidx = %i\n", i, colidx);
                Value_local += max_lanes;
                Colidx_local += max_lanes;
            }
            unsigned int bit = 1 << (31 - (lane_id % 32));
            if ((d_mask[slice_idx] & bit) >> (31 - (lane_id % 32)) == 0 && sum != 0)
            {
                atomicOr(&d_mask[slice_idx], bit);
                int row_in_slice = row_order_local[lane_id];
                d_bfs_y[row_in_slice] = sum;
                atomicAdd(d_nnzy, 1);
            }
        }
    }
}
__global__ void sellcs_spmv_cuda_kernel_mask(int nrows,
                                             int nslices,
                                             int slice_size,
                                             int *d_sellcs_matrix_Colidx,
                                             int *d_sellcs_matrix_row_order,
                                             int *d_sellcs_matrix_slice_pointers,
                                             int *d_sellcs_matrix_slice_widths,
                                             int *d_sellcs_matrix_slice_widths_pointers,
                                             uint8_t *d_sellcs_matrix_vop_lengths,
                                             int *d_sellcs_matrix_vop_pointers,
                                             unsigned int *d_x_mask,
                                             int *d_nnzx,
                                             unsigned int *d_y_mask,
                                             int *d_nnzy,
                                             unsigned int *d_mask)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int local_warp_id = threadIdx.x >> 5;                  // local warp id in one block
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_warp_id < nslices)
    {
        int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
        int slice_idx = global_warp_id;
        int row_idx = slice_idx << 5;
        int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;
        unsigned int full_visited = ((1U << max_lanes) - 1) << (32 - max_lanes);

        if (d_mask[slice_idx] != full_visited)
        {
            int offset = d_sellcs_matrix_slice_pointers[slice_idx];
            int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
            int *row_order_local = &d_sellcs_matrix_row_order[row_idx];
            // unsigned int *mask_pos = &d_mask[slice_idx];

            char sum = 0;
            if (lane_id < max_lanes)
            {
                for (int i = 0; i < swidth; i++)
                {
                    int colidx = Colidx_local[lane_id];
                    unsigned int x_bit = 1 << (31 - (colidx % 32));
                    unsigned int tmp = colidx >= 0 ? (d_x_mask[colidx / 32] & x_bit) >> (31 - (colidx % 32)) : 0;
                    sum |= tmp;
                    Colidx_local += max_lanes;
                }
                unsigned int bit = 1 << (31 - (lane_id % 32));
                if ((d_mask[slice_idx] & bit) >> (31 - (lane_id % 32)) == 0 && sum != 0)
                {
                    atomicOr(&d_mask[slice_idx], bit);
                    int row_in_slice = row_order_local[lane_id];
                    unsigned int y_bit = 1 << (31 - (row_in_slice % 32));
                    atomicOr(&d_y_mask[row_in_slice / 32], y_bit);
                    atomicAdd(d_nnzy, 1);
                }
            }
        }
    }
}

__global__ void sellcs_spmv_cuda_kernel_mask_nonvisited(int nrows,
                                                        int nslices,
                                                        int slice_size,
                                                        int *d_sellcs_matrix_Colidx,
                                                        int *d_sellcs_matrix_row_order,
                                                        int *d_sellcs_matrix_slice_pointers,
                                                        int *d_sellcs_matrix_slice_widths,
                                                        int *d_sellcs_matrix_slice_widths_pointers,
                                                        uint8_t *d_sellcs_matrix_vop_lengths,
                                                        int *d_sellcs_matrix_vop_pointers,
                                                        unsigned int *d_x_mask,
                                                        int *d_nnzx,
                                                        unsigned int *d_y_mask,
                                                        int *d_nnzy,
                                                        unsigned int *d_mask)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int local_warp_id = threadIdx.x >> 5;                  // local warp id in one block
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_warp_id < nslices)
    {
        int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
        int slice_idx = global_warp_id;
        int row_idx = slice_idx << 5;
        int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;
        unsigned int full_visited = ((1U << max_lanes) - 1) << (32 - max_lanes);

        if (d_mask[slice_idx] != full_visited)
        {
            int offset = d_sellcs_matrix_slice_pointers[slice_idx];
            int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
            int *row_order_local = &d_sellcs_matrix_row_order[row_idx];
            // unsigned int *mask_pos = &d_mask[slice_idx];

            char sum = 0;
            if (lane_id < max_lanes)
            {
                for (int i = 0; i < swidth; i++)
                {
                    int colidx = Colidx_local[lane_id];
                    unsigned int x_bit = 1 << (31 - (colidx % 32));
                    unsigned int tmp = colidx >= 0 ? (d_x_mask[colidx / 32] & x_bit) >> (31 - (colidx % 32)) : 0;
                    sum |= tmp;
                    Colidx_local += max_lanes;
                }
                unsigned int bit = 1 << (31 - (lane_id % 32));
                if (sum != 0)
                {
                    // atomicOr(&d_mask[slice_idx], bit);
                    int row_in_slice = row_order_local[lane_id];
                    unsigned int y_bit = 1 << (31 - (row_in_slice % 32));
                    atomicOr(&d_y_mask[row_in_slice / 32], y_bit);
                    atomicAdd(d_nnzy, 1);
                }
            }
        }
    }
}

__global__ void sellcs_spmspv_cuda_kernel(int nrows,
                                          int nslices,
                                          int slice_size,
                                          elem_t *d_sellcs_matrix_Val,
                                          int *d_sellcs_matrix_Colidx,
                                          int *d_sellcs_matrix_row_order,
                                          int *d_sellcs_matrix_slice_pointers,
                                          int *d_sellcs_matrix_slice_widths,
                                          int *d_sellcs_matrix_slice_widths_pointers,
                                          uint8_t *d_sellcs_matrix_vop_lengths,
                                          int *d_sellcs_matrix_vop_pointers,
                                          int *d_bucket,
                                          elem_t *d_bfs_x,
                                          int *d_colidx_x,
                                          int *d_nnzx,
                                          elem_t *d_bfs_y,
                                          int *d_colidx_y,
                                          int *d_nnzy,
                                          unsigned int *d_mask)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_id < (*d_nnzx))
    {
        int pos = d_colidx_x[global_id];
        d_bucket[pos] = global_id;
    }
    __syncthreads();

    if (global_warp_id < nslices)
    {
        int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
        int slice_idx = global_warp_id;
        int row_idx = slice_idx << 5;
        int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;

        int offset = d_sellcs_matrix_slice_pointers[slice_idx];
        elem_t *Value_local = &d_sellcs_matrix_Val[offset];
        int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
        int *row_order_local = &d_sellcs_matrix_row_order[row_idx];
        unsigned int *mask_pos = &d_mask[slice_idx];

        elem_t sum = 0.0;
        if (lane_id < max_lanes)
        {
            for (int i = 0; i < swidth; i++)
            {
                int colidx = Colidx_local[lane_id];

                int bucket_tmp = colidx >= 0 ? d_bucket[colidx] : 0;
                int colidx_x = d_colidx_x[bucket_tmp];
                if (colidx == colidx_x)
                {
                    elem_t val = Value_local[lane_id];
                    elem_t val_x = d_bfs_x[bucket_tmp];
                    sum += val * val_x;
                }
                Value_local += max_lanes;
                Colidx_local += max_lanes;
            }
            unsigned int bit = 1 << (31 - (lane_id % 32));
            if (((*mask_pos) & bit) >> (31 - (lane_id % 32)) == 0 && sum != 0)
            {
                atomicOr(mask_pos, bit);
                int nnzy_idx = atomicAdd(d_nnzy, 1);
                d_bfs_y[nnzy_idx] = sum;
                int row_in_slice = row_order_local[lane_id];
                d_colidx_y[nnzy_idx] = row_in_slice;
            }
        }
    }
}

__global__ void sellcs_spmspv_cuda_kernel_mask(int nrows,
                                               int nslices,
                                               int slice_size,
                                               int *d_sellcs_matrix_Colidx,
                                               int *d_sellcs_matrix_row_order,
                                               int *d_sellcs_matrix_slice_pointers,
                                               int *d_sellcs_matrix_slice_widths,
                                               int *d_sellcs_matrix_slice_widths_pointers,
                                               uint8_t *d_sellcs_matrix_vop_lengths,
                                               int *d_sellcs_matrix_vop_pointers,
                                               int *d_bucket,
                                               int *d_colidx_x,
                                               int *d_nnzx,
                                               int *d_colidx_y,
                                               int *d_nnzy,
                                               unsigned int *d_mask)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_id < (*d_nnzx))
    {
        int pos = d_colidx_x[global_id];
        d_bucket[pos] = global_id;
    }
    __syncthreads();

    if (global_warp_id < nslices)
    {
        int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
        int slice_idx = global_warp_id;
        int row_idx = slice_idx << 5;
        int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;

        int offset = d_sellcs_matrix_slice_pointers[slice_idx];
        int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
        int *row_order_local = &d_sellcs_matrix_row_order[row_idx];
        unsigned int *mask_pos = &d_mask[slice_idx];

        if (lane_id < max_lanes)
        {
            for (int i = 0; i < swidth; i++)
            {
                int colidx = Colidx_local[lane_id];
                int bucket_tmp = colidx >= 0 ? d_bucket[colidx] : 0;
                int colidx_x = d_colidx_x[bucket_tmp];
                if (colidx == colidx_x)
                {
                    unsigned int bit = 1 << (31 - (lane_id % 32));
                    if (((*mask_pos) & bit) >> (31 - (lane_id % 32)) == 0)
                    {
                        atomicOr(mask_pos, bit);
                        int nnzy_idx = atomicAdd(d_nnzy, 1);
                        int row_in_slice = row_order_local[lane_id];
                        d_colidx_y[nnzy_idx] = row_in_slice;
                    }
                }
                Colidx_local += max_lanes;
            }
        }
    }
}

__global__ void find_max_min_cuda_kernel(int *d_colidx_x,
                                         int *d_nnzx,
                                         int *d_x_max,
                                         int *d_x_min)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int loacal_warp_id = threadIdx.x >> 5;
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;
    (*d_x_max) = 0;
    (*d_x_min) = INT_MAX;

    int max_val = (global_id < *d_nnzx) ? d_colidx_x[global_id] : INT_MIN;
    int min_val = (global_id < *d_nnzx) ? d_colidx_x[global_id] : INT_MAX;

    // Perform warp-level reduction for max and min values
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    {
        max_val = max(max_val, __shfl_down_sync(0xffffffff, max_val, offset));
        min_val = min(min_val, __shfl_down_sync(0xffffffff, min_val, offset));
    }

    if (lane_id == 0)
    {
        // Use atomic operations to update global max and min values
        atomicMax(d_x_max, max_val);
        atomicMin(d_x_min, min_val);
    }
}

__global__ void sellcs_spmspv_bypass_cuda_kernel_mask(int nrows,
                                                      int nslices,
                                                      int slice_size,
                                                      int *d_sellcs_matrix_Colidx,
                                                      int *d_sellcs_matrix_row_order,
                                                      int *d_sellcs_matrix_slice_pointers,
                                                      int *d_sellcs_matrix_slice_widths,
                                                      int *d_sellcs_matrix_slice_widths_pointers,
                                                      uint8_t *d_sellcs_matrix_vop_lengths,
                                                      int *d_sellcs_matrix_vop_pointers,
                                                      int *d_bucket,
                                                      int *d_sellcs_matrix_vop_max_index,
                                                      int *d_sellcs_matrix_vop_min_index,
                                                      int *d_sellcs_matrix_slice_max_index,
                                                      int *d_sellcs_matrix_slice_min_index,
                                                      int *d_colidx_x,
                                                      int *d_nnzx,
                                                      int *d_x_max,
                                                      int *d_x_min,
                                                      int *d_colidx_y,
                                                      int *d_nnzy,
                                                      unsigned int *d_mask)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int local_warp_id = threadIdx.x >> 5;
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_id < (*d_nnzx))
    {
        int pos = d_colidx_x[global_id];
        d_bucket[pos] = global_id;
    }
    __syncthreads();

    if (global_warp_id < nslices)
    {
        if (!(d_sellcs_matrix_slice_max_index[global_warp_id] < (*d_x_min) || (d_sellcs_matrix_slice_min_index[global_warp_id] > (*d_x_max))))
        {

            int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
            int slice_idx = global_warp_id;
            int row_idx = slice_idx << 5;
            int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;
            unsigned int full_visited = ((1U << max_lanes) - 1) << (32 - max_lanes);
            unsigned int *mask_pos = &d_mask[slice_idx];

            if (d_mask[slice_idx] != full_visited)
            {
                int offset = d_sellcs_matrix_slice_pointers[slice_idx];
                int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
                int *row_order_local = &d_sellcs_matrix_row_order[row_idx];

                if (lane_id < max_lanes)
                {
                    for (int i = 0; i < swidth; i++)
                    {
                        int vop_id = d_sellcs_matrix_slice_widths_pointers[slice_idx] + i;
                        if (!(d_sellcs_matrix_vop_max_index[vop_id] < (*d_x_min) || (d_sellcs_matrix_vop_min_index[vop_id] > (*d_x_max))))
                        {
                            int colidx = Colidx_local[lane_id];
                            int bucket_tmp = colidx >= 0 ? d_bucket[colidx] : 0;
                            int colidx_x = d_colidx_x[bucket_tmp];
                            if (colidx == colidx_x)
                            {
                                unsigned int bit = 1 << (31 - (lane_id % 32));
                                if (((*mask_pos) & bit) >> (31 - (lane_id % 32)) == 0)
                                {
                                    atomicOr(mask_pos, bit);
                                    int nnzy_idx = atomicAdd(d_nnzy, 1);
                                    int row_in_slice = row_order_local[lane_id];
                                    d_colidx_y[nnzy_idx] = row_in_slice;
                                }
                            }
                        }
                        Colidx_local += max_lanes;
                    }
                }
            }
        }
    }
}

__global__ void copy_sparse_y_to_dense_x_kernel(elem_t *d_bfs_x,
                                                int *d_colidx_x,
                                                unsigned int *d_x_mask,
                                                elem_t *d_bfs_y,
                                                int *d_colidx_y,
                                                unsigned int *d_y_mask,
                                                int *d_nnzx,
                                                int *d_nnzy,
                                                const int switch_to_spmv)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    // copy sparse y to dense x
    if (global_id < (*d_nnzy))
    {
#if ISMASK
        int pos = d_colidx_y[global_id];
        unsigned int bit = 1 << (31 - (pos % 32));
        atomicOr(&d_x_mask[pos / 32], bit);
#else
        int pos = d_colidx_y[global_id];
        d_bfs_x[pos] = d_bfs_y[global_id];
#endif
    }
}

__global__ void copy_dense_y_to_sparse_x_kernel(elem_t *d_bfs_x,
                                                int *d_colidx_x,
                                                unsigned int *d_x_mask,
                                                elem_t *d_bfs_y,
                                                int *d_colidx_y,
                                                unsigned int *d_y_mask,
                                                int *d_nnzx,
                                                int *d_nnzy,
                                                int nrows)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_id == 0)
    {
        *d_nnzx = 0;
    }
    __syncthreads();

 // Copy dense y to sparse x
    if (global_id < nrows)
    {
#if ISMASK
        unsigned int bit = 1 << (31 - (global_id % 32));
        if ((d_y_mask[global_id / 32] & bit) >> (31 - (global_id % 32)) == 1)
        {
            int x_idx = atomicAdd(d_nnzx, 1);
            d_colidx_x[x_idx] = global_id;
        }
#else
        if (d_bfs_y[global_id] != 0)
        {
            int x_idx = atomicAdd(d_nnzx, 1);
            d_bfs_x[x_idx] = d_bfs_y[global_id];
            d_colidx_x[x_idx] = global_id;
        }
#endif
    }
}

#endif
