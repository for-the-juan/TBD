#ifndef SPMV_CUDA_H
#define SPMV_CUDA_H

#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
#include "utils.h"

// __global__ void sellcs_spmv_kernel(int nrows,
//                                    int nslices,
//                                    int slice_size,
//                                    elem_t *d_sellcs_matrix_Val,
//                                    int *d_sellcs_matrix_Colidx,
//                                    int *d_sellcs_matrix_row_order,
//                                    int *d_sellcs_matrix_slice_pointers,
//                                    int *d_sellcs_matrix_slice_widths,
//                                    //    int *d_sellcs_matrix_slice_widths_pointers,
//                                    //    uint8_t *d_sellcs_matrix_vop_lengths,
//                                    //    int *d_sellcs_matrix_vop_pointers,
//                                    elem_t *d_bfs_x,
//                                    //    int *d_nnzx,
//                                    elem_t *d_bfs_y
//                                    //    int *d_nnzy,
//                                    //    unsigned int *d_mask
// )
// {
//     int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
//     int global_warp_id = global_id >> 5;                   // global warp id
//     int local_warp_id = threadIdx.x >> 5;                  // local warp id in one block
//     int lane_id = (WARP_SIZE - 1) & threadIdx.x;

//     // int block_id = global_id >> 8;
//     // if (block_id < nslices)
//     // {
//     //     int swidth = d_sellcs_matrix_slice_widths[block_id];
//     //     int slice_idx = block_id;
//     //     int row_idx = slice_idx << 8;
//     //     int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;
//     //     int offset = d_sellcs_matrix_slice_pointers[slice_idx];
//     //     elem_t *Value_local = &d_sellcs_matrix_Val[offset];
//     //     int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
//     //     int *row_order_local = &d_sellcs_matrix_row_order[row_idx];
//     //     // unsigned int *mask_pos = &d_mask[slice_idx];

//     //     elem_t sum = 0.0;
//     //     if (threadIdx.x < max_lanes)
//     //     {
//     //         for (int i = 0; i < swidth; i++)
//     //         {
//     //             elem_t val = Value_local[threadIdx.x];
//     //             int colidx = Colidx_local[threadIdx.x];
//     //             elem_t val_x = colidx >= 0 ? d_bfs_x[colidx] : 0;
//     //             sum += val * val_x;
//     //             Value_local += max_lanes;
//     //             Colidx_local += max_lanes;
//     //         }
//     //         int row_in_slice = row_order_local[threadIdx.x];
//     //         d_bfs_y[row_in_slice] = sum;
//     //     }

//     // }

//     if (global_warp_id < nslices)
//     {
//         int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
//         int slice_idx = global_warp_id;
//         int row_idx = slice_idx << 5;
//         int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;
//         int offset = d_sellcs_matrix_slice_pointers[slice_idx];
//         elem_t *Value_local = &d_sellcs_matrix_Val[offset];
//         int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
//         int *row_order_local = &d_sellcs_matrix_row_order[row_idx];
//         // unsigned int *mask_pos = &d_mask[slice_idx];

//         elem_t sum = 0.0;
//         if (lane_id < max_lanes)
//         {
//             for (int i = 0; i < swidth; i++)
//             {
//                 elem_t val = Value_local[lane_id];
//                 int colidx = Colidx_local[lane_id];
//                 if (colidx >= 0)
//                 {
//                     elem_t val_x = d_bfs_x[colidx];
//                     sum += val * val_x;
//                 }
//                 Value_local += max_lanes;
//                 Colidx_local += max_lanes;
//             }
//             int row_in_slice = row_order_local[lane_id];
//             d_bfs_y[row_in_slice] = sum;
//         }
//     }
// }

__global__ void sellcs_spmv_kernel_v2(int nrows,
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
                elem_t val = Value_local[i * max_lanes + lane_id];
                int colidx = Colidx_local[i * max_lanes + lane_id];
                if (colidx >= 0)
                {
                    sum += val * d_bfs_x[colidx];
                }
            }
            int row_in_slice = row_order_local[lane_id];
            d_bfs_y[row_in_slice] = sum;
        }
    }
}

__global__ void sellcs_spmv_kernel_v3(int nrows,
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

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const auto slice_id = row / slice_size;
    const auto row_in_slice = row % slice_size;
    int swidth = d_sellcs_matrix_slice_widths[slice_id];

    elem_t val = 0;

    if (row < nrows)
    {
        for (auto i = d_sellcs_matrix_slice_widths_pointers[slice_id]; i < d_sellcs_matrix_slice_widths_pointers[slice_id + 1]; i++)
        {
            const int ind = row_in_slice + i * slice_size;
            const int col = d_sellcs_matrix_Colidx[ind];
            if (col != -1)
            {
                val += d_sellcs_matrix_Val[ind] * d_bfs_x[col];
            }
        }
        int row_idx = d_sellcs_matrix_row_order[row];
        d_bfs_y[row_idx] = val;
    }
}

__global__ void csr_spmv_kernel(int nrows,
                                int *d_csr_ptr,
                                elem_t *d_csr_val,
                                int *d_csr_colidx,
                                elem_t *d_x,
                                elem_t *d_y)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int local_warp_id = threadIdx.x >> 5;                  // local warp id in one block
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    int row = global_warp_id;

    if (row < nrows)
    {
        const int row_start = d_csr_ptr[row];   // same as: row_start = Ap[row];
        const int row_end = d_csr_ptr[row + 1]; // same as: row_end   = Ap[row+1];
        elem_t sum = 0.0;
        for (int jj = row_start + lane_id; jj < row_end; jj += WARP_SIZE)
        {
            sum += d_csr_val[jj] * d_x[d_csr_colidx[jj]];
        }

        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
        }
        if (lane_id == 0)
        {
            d_y[row] = sum;
        }
    }
}

__global__ void sellp_spmv_kernel(int nrows,
                                  int slice_size,
                                  elem_t *d_sellp_val,
                                  int *d_sellp_colidx,
                                  size_t *d_sellp_slice_sets,
                                  elem_t *d_x,
                                  elem_t *d_y)
{
    const int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = global_id;
    const auto slice_id = row / slice_size;
    const auto row_in_slice = row % slice_size;
    elem_t val = 0;
    if (row < nrows)
    {
        for (auto i = d_sellp_slice_sets[slice_id]; i < d_sellp_slice_sets[slice_id + 1]; i++)
        {
            const int ind = row_in_slice + i * slice_size;
            const int col = d_sellp_colidx[ind];
            if (col != -1)
            {
                val += d_sellp_val[ind] * d_x[col];
            }
        }
        d_y[row] = val;
    }
}

__global__ void sellcs_spmv_kernel(int nrows,
                                   int slice_size,
                                   elem_t *d_sellcs_val,
                                   int *d_sellcs_colidx,
                                   int *d_sellcs_slice_widths,
                                   int *d_sellcs_slice_pointers,
                                   int *d_sellcs_slice_widths_pointers,
                                   int *d_sellcs_row_order,
                                   elem_t *d_x,
                                   elem_t *d_y)

{
    const int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = global_id;
    const auto slice_id = row / slice_size;
    const auto row_in_slice = row % slice_size;
    elem_t val = 0;
    if (row < nrows)
    {
        for (auto i = d_sellcs_slice_widths_pointers[slice_id]; i < d_sellcs_slice_widths_pointers[slice_id + 1]; i++)
        {
            const int ind = row_in_slice + i * slice_size;
            const int col = d_sellcs_colidx[ind];
            if (col != -1)
            {
                val += d_sellcs_val[ind] * d_x[col];
            }
        }
        int row_idx = d_sellcs_row_order[row];
        d_y[row_idx] = val;
    }
}

__global__ void sellcs_spmv_kernel_v2(int nrows,
                                   int slice_size,
                                   int nslices,
                                   elem_t *d_sellcs_val,
                                   int *d_sellcs_colidx,
                                   int *d_sellcs_slice_widths,
                                   int *d_sellcs_slice_pointers,
                                   int *d_sellcs_slice_widths_pointers,
                                   int *d_sellcs_row_order,
                                   elem_t *d_x,
                                   elem_t *d_y)

{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int local_warp_id = threadIdx.x >> 5;                  // local warp id in one block
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_warp_id < nslices)
    {
        int swidth = d_sellcs_slice_widths[global_warp_id];
        int slice_idx = global_warp_id;
        int row_idx = slice_idx << 5;
        int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;

        int offset = d_sellcs_slice_pointers[slice_idx];
        elem_t *Value_local = &d_sellcs_val[offset];
        int *Colidx_local = &d_sellcs_colidx[offset];
        int *row_order_local = &d_sellcs_row_order[row_idx];

        elem_t sum = 0.0;
        if (lane_id < max_lanes)
        {
            for (int i = 0; i < swidth; i++)
            {
                elem_t val = Value_local[lane_id];
                int colidx = Colidx_local[lane_id];
                elem_t val_x = colidx >= 0 ? d_x[colidx] : 0;
                sum += val * val_x;
                // printf("width = %i, colidx = %i\n", i, colidx);
                Value_local += max_lanes;
                Colidx_local += max_lanes;
            }
            int row_idx = row_order_local[lane_id];
            d_y[row_idx] = sum;

        }
    }
}


#endif