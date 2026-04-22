#ifndef SPMSPV_CUDA_H
#define SPMSPV_CUDA_H

#include "common.h"
#include "sparse_matrix.h"
#include "sorting_utils.h"
#include "utils.h"

__global__ void csc_spmspv_kernel(int nrows,
                                  int *d_csc_ptr,
                                  elem_t *d_csc_val,
                                  int *d_csc_rowidx,
                                  elem_t *d_x,
                                  int *d_colidx_x,
                                  int nnzx,
                                  elem_t *d_y)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int local_warp_id = threadIdx.x >> 5;                  // local warp id in one block
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    int index = global_warp_id;
    if (index < nnzx)
    {
        int col = d_colidx_x[index];
        elem_t val_x = d_x[index];

        const int start = d_csc_ptr[col];   // same as: row_start = Ap[row];
        const int end = d_csc_ptr[col + 1]; // same as: row_end   = Ap[row+1];

        for (int j = start + lane_id; j < end; j += WARP_SIZE)
        {
            int row = d_csc_rowidx[j];
            elem_t val = d_csc_val[j];
            atomicAdd(&d_y[row], val * val_x);
        }
    }
}

__global__ void sellcs_spmspv_kernel(int nrows,
                                     int nslices,
                                     int slice_size,
                                     elem_t *d_sellcs_matrix_Val,
                                     int *d_sellcs_matrix_Colidx,
                                     int *d_sellcs_matrix_slice_pointers,
                                     int *d_sellcs_matrix_slice_widths,
                                     int *d_sellcs_matrix_slice_widths_pointers,
                                     int *d_sellcs_matrix_row_order,
                                     int *d_bucket,
                                     int *d_sellcs_matrix_vop_max_index,
                                     int *d_sellcs_matrix_vop_min_index,
                                     int *d_sellcs_matrix_slice_max_index,
                                     int *d_sellcs_matrix_slice_min_index,
                                     elem_t *d_x,
                                     int *d_colidx_x,
                                     int nnzx,
                                     elem_t *d_y)
{
    int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
    int global_warp_id = global_id >> 5;                   // global warp id
    int lane_id = (WARP_SIZE - 1) & threadIdx.x;

    if (global_id < (nnzx))
    {
        int pos = d_colidx_x[global_id];
        d_bucket[pos] = global_id;
    }
    __syncthreads();

    if (global_warp_id < nslices)
    {
        int x_min = d_colidx_x[0];
        int x_max = d_colidx_x[nnzx - 1];
        if (!(d_sellcs_matrix_slice_max_index[global_warp_id] < x_min || (d_sellcs_matrix_slice_min_index[global_warp_id] > x_max))){
            int swidth = d_sellcs_matrix_slice_widths[global_warp_id];
            int slice_idx = global_warp_id;
            int row_idx = slice_idx << 5;
            int max_lanes = slice_idx == nslices - 1 ? nrows - (nslices - 1) * slice_size : slice_size;

            int offset = d_sellcs_matrix_slice_pointers[slice_idx];
            elem_t *Value_local = &d_sellcs_matrix_Val[offset];
            int *Colidx_local = &d_sellcs_matrix_Colidx[offset];
            int *row_order_local = &d_sellcs_matrix_row_order[row_idx];

            elem_t sum = 0.0;
            if (lane_id < max_lanes)
            {
                for (int i = 0; i < swidth; i++)
                {
                    int vop_id = d_sellcs_matrix_slice_widths_pointers[slice_idx] + i;
                    if (!(d_sellcs_matrix_vop_max_index[vop_id] < x_min || (d_sellcs_matrix_vop_min_index[vop_id] > x_max))){
                        int colidx = Colidx_local[lane_id];
                        int bucket_tmp = colidx >= 0 ? d_bucket[colidx] : 0;
                        int colidx_x = d_colidx_x[bucket_tmp];
                        if (colidx == colidx_x)
                        {
                            elem_t val = Value_local[lane_id];
                            elem_t val_x = d_x[bucket_tmp];
                            sum += val * val_x;
                            // printf("index = %i, val = %.2f, val_x = %.2f\n", colidx, val, val_x);
                        }
                    }
                    Value_local += max_lanes;
                    Colidx_local += max_lanes;
                }
                int row_in_slice = row_order_local[lane_id];
                // printf("row in slice = %i, lane_id = %i, sum = %.2f\n", row_in_slice, lane_id, sum);
                d_y[row_in_slice] = sum;
            }
        }
    }
}

#endif