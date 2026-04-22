#ifndef GROUP_BIT_BFS_KERNEL_H
#define GROUP_BIT_BFS_KERNEL_H

#include "common.h"
#include "sparse_matrix.h"

__global__ void group_bit_spmv_gpu_kernel_block8_unsorted_v2(const int ncolumns,
                                                             const int nslices,
                                                             const int ngroups,
                                                             const int x_type_size,
                                                             const int slice_size,
                                                             const int *d_bit_matrix_row_id,
                                                             const unsigned int *d_bit_matrix_slice_mask,
                                                             const int *d_bit_matrix_reordered_slice_idx,
                                                             const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                             const int slice_per_group,
                                                             const unsigned int *d_mask_x,
                                                             unsigned int *d_mask_y,
                                                             int *d_nnzy,
                                                             unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

  if (global_warp_id < ngroups)
  {
    int group_idx = global_warp_id;
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
      {
        unsigned int mask = local_slice_mask[rid];
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
        int4 local_row_id = local_row_id_int4[0];
        // round 1
        // int slice_idx = group_idx * slice_per_group;
        unsigned int mask_x_seg = (mask_x >> 24) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 24) & 0x000000FF;
          int row_idx = local_row_id.x;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 2
        // slice_idx = slice_idx + 1;
        mask_x_seg = (mask_x >> 16) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 16) & 0x000000FF;
          int row_idx = local_row_id.y;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 3
        // slice_idx = slice_idx + 1;
        mask_x_seg = (mask_x >> 8) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 8) & 0x000000FF;
          int row_idx = local_row_id.z;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 4
        // slice_idx = slice_idx + 1;
        mask_x_seg = (mask_x) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask) & 0x000000FF;
          int row_idx = local_row_id.w;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
      }
    }
  }
}

__global__ void balanced_group_bit_spmv_gpu_kernel_block8_v2(const int ncolumns,
                                                             const int nslices,
                                                             const int ngroups,
                                                             const int x_type_size,
                                                             const int slice_size,
                                                             const int *d_bit_matrix_row_id,
                                                             const unsigned int *d_bit_matrix_slice_mask,
                                                             const int *d_bit_matrix_reordered_slice_idx,
                                                             const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                             const int *d_bit_matrix_group_idx,
                                                             const int slice_per_group,
                                                             const unsigned int *d_mask_x,
                                                             unsigned int *d_mask_y,
                                                             int *d_nnzy,
                                                             unsigned int *d_mask_res)
{
  EDGE_TYPE global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  EDGE_TYPE global_warp_id = global_id >> 5;                   // global warp id
  EDGE_TYPE lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

  if (global_warp_id < ngroups)
  {
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[global_warp_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[global_warp_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    int group_idx = d_bit_matrix_group_idx[global_warp_id];
    
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
      {
        unsigned int mask = local_slice_mask[rid];
        const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
        int4 local_row_id = local_row_id_int4[0];
        // round 1
        // int slice_idx = group_idx * slice_per_group;
        unsigned int mask_x_seg = (mask_x >> 24) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 24) & 0x000000FF;
          int row_idx = local_row_id.x;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 2
        // slice_idx = slice_idx + 1;
        mask_x_seg = (mask_x >> 16) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 16) & 0x000000FF;
          int row_idx = local_row_id.y;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 3
        // slice_idx = slice_idx + 1;
        mask_x_seg = (mask_x >> 8) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 8) & 0x000000FF;
          int row_idx = local_row_id.z;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 4
        // slice_idx = slice_idx + 1;
        mask_x_seg = (mask_x) & 0x000000FF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask) & 0x000000FF;
          int row_idx = local_row_id.w;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
      }
    }
  }
}
__global__ void group_bit_spmspv_gpu_kernel_block8_unsorted(const int ncolumns,
                                                            const int nslices,
                                                            const int ngroups,
                                                            const int x_type_size,
                                                            const int slice_size,
                                                            const int *d_bit_matrix_row_id,
                                                            const unsigned int *d_bit_matrix_slice_mask,
                                                            const int *d_bit_matrix_reordered_slice_idx,
                                                            const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                            const int slice_per_group,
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

  if (global_warp_id < (*d_seg_nnz_x))
  // if (global_warp_id < (*d_nnzx))
  {
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    unsigned int mask_x = d_mask_x[group_idx];
    for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
    {
      unsigned int mask = local_slice_mask[rid];
      const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
      int4 local_row_id = local_row_id_int4[0];
      // round 1
      unsigned int mask_x_seg = (mask_x >> 24) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 24) & 0x000000FF;
        int row_idx = local_row_id.x;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = pos;
            }
          }
        }
      }
      // round 2
      mask_x_seg = (mask_x >> 16) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 16) & 0x000000FF;
        int row_idx = local_row_id.y;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = pos;
            }
          }
        }
      }
      // round 3
      mask_x_seg = (mask_x >> 8) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 8) & 0x000000FF;
        int row_idx = local_row_id.z;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = pos;
            }
          }
        }
      }
      // round 4
      mask_x_seg = (mask_x) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask) & 0x000000FF;
        int row_idx = local_row_id.w;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = pos;
            }
          }
        }
      }
    }
  }
}

__global__ void balanced_group_bit_spmspv_gpu_kernel_block8_unsorted(const int ncolumns,
                                                                     const int nslices,
                                                                     const int ngroups,
                                                                     const int total_groups,
                                                                     const int x_type_size,
                                                                     const int slice_size,
                                                                     const int *d_bit_matrix_row_id,
                                                                     const unsigned int *d_bit_matrix_slice_mask,
                                                                     const int *d_bit_matrix_reordered_slice_idx,
                                                                     const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                     const int *d_long_group_idx,
                                                                     const int *d_long_group_id,
                                                                     const int slice_per_group,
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

  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    unsigned int mask_x = d_mask_x[group_idx];
    for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
    {
      unsigned int mask = local_slice_mask[rid];
      const int4 *local_row_id_int4 = reinterpret_cast<const int4 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
      int4 local_row_id = local_row_id_int4[0];
      // round 1
      // int slice_idx = group_idx * slice_per_group;
      unsigned int mask_x_seg = (mask_x >> 24) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 24) & 0x000000FF;
        int row_idx = local_row_id.x;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
      // round 2
      // slice_idx = slice_idx + 1;
      mask_x_seg = (mask_x >> 16) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 16) & 0x000000FF;
        int row_idx = local_row_id.y;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
      // round 3
      // slice_idx = slice_idx + 1;
      mask_x_seg = (mask_x >> 8) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 8) & 0x000000FF;
        int row_idx = local_row_id.z;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
      // round 4
      // slice_idx = slice_idx + 1;
      mask_x_seg = (mask_x) & 0x000000FF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask) & 0x000000FF;
        int row_idx = local_row_id.w;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
    }
  }
}


__global__ void group_bit_spmv_gpu_kernel_block16_unsorted_v2(const int ncolumns,
                                                              const int nslices,
                                                              const int ngroups,
                                                              const int x_type_size,
                                                              const int slice_size,
                                                              const int *d_bit_matrix_row_id,
                                                              const unsigned int *d_bit_matrix_slice_mask,
                                                              const int *d_bit_matrix_reordered_slice_idx,
                                                              const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                              const int slice_per_group,
                                                              const unsigned int *d_mask_x,
                                                              unsigned int *d_mask_y,
                                                              int *d_nnzy,
                                                              unsigned int *d_mask_res)
{
  // __shared__ int block_nnzy; // Shared memory counter for this block

  // if (threadIdx.x == 0)
  // {
  //     block_nnzy = 0; // Initialize block counter
  // }
  // __syncthreads();

  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

  if (global_warp_id < ngroups)
  {
    int group_idx = global_warp_id;
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
      {
        unsigned int mask = local_slice_mask[rid];
        const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
        int2 local_row_id = local_row_id_int2[0];
        // round 1
        int slice_idx = group_idx * slice_per_group;
        unsigned int mask_x_seg = (mask_x >> 16) & 0x0000FFFF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 16) & 0x0000FFFF;
          int row_idx = local_row_id.x;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              // atomicAdd(&block_nnzy, 1);
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 2
        slice_idx = slice_idx + 1;
        mask_x_seg = mask_x & 0x0000FFFF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = mask & 0x0000FFFF;
          int row_idx = local_row_id.y;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              // atomicAdd(&block_nnzy, 1);
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
      }
    }
  }
  // __syncthreads();
  // // Write block results to global memory
  // if (threadIdx.x == 0)
  // {
  //     atomicAdd(d_nnzy, block_nnzy);
  // }
}

__global__ void group_bit_spmspv_gpu_kernel_block16_unsorted(const int ncolumns,
                                                             const int nslices,
                                                             const int ngroups,
                                                             const int x_type_size,
                                                             const int slice_size,
                                                             const int *d_bit_matrix_row_id,
                                                             const unsigned int *d_bit_matrix_slice_mask,
                                                             const int *d_bit_matrix_reordered_slice_idx,
                                                             const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                             const int slice_per_group,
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
    int group_idx = d_colidx_x[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_idx];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_idx + 1];
    EDGE_TYPE group_length = group_end - group_start;
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    unsigned int mask_x = d_mask_x[group_idx];
    for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
    {
      unsigned int mask = local_slice_mask[rid];
      const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
      int2 local_row_id = local_row_id_int2[0];
      // round 1
      int slice_idx = group_idx * slice_per_group;
      unsigned int mask_x_seg = (mask_x >> 16) & 0x0000FFFF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 16) & 0x0000FFFF;
        int row_idx = local_row_id.x;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
      // round 2
      slice_idx = slice_idx + 1;
      mask_x_seg = mask_x & 0x0000FFFF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = mask & 0x0000FFFF;
        int row_idx = local_row_id.y;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
    }
  }
}

__global__ void process_long_group(const int *colidx_x,
                                   const int *d_bit_matrix_long_group_offset,
                                   const int *d_bit_matrix_group_idx,
                                   int *d_long_group_idx,
                                   int *d_long_group_id,
                                   int *d_total_group,
                                   const int *d_nnzx)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < (*d_nnzx))
  {
    int col = colidx_x[idx];
    for (int j = d_bit_matrix_long_group_offset[col]; j < d_bit_matrix_long_group_offset[col + 1]; j++)
    {
      int group_id = d_bit_matrix_group_idx[j];
      int pos = atomicAdd(d_total_group, 1);
      d_long_group_idx[pos] = group_id;
      d_long_group_id[pos] = j;
    }
  }
}

__global__ void balanced_group_bit_spmspv_gpu_kernel_block16_unsorted(const int ncolumns,
                                                                      const int nslices,
                                                                      const int ngroups,
                                                                      const int total_groups,
                                                                      const int x_type_size,
                                                                      const int slice_size,
                                                                      const int *d_bit_matrix_row_id,
                                                                      const unsigned int *d_bit_matrix_slice_mask,
                                                                      const int *d_bit_matrix_reordered_slice_idx,
                                                                      const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                                      const int *d_long_group_idx,
                                                                      const int *d_long_group_id,
                                                                      const int slice_per_group,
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

  if (global_warp_id < total_groups)
  {
    int group_id = d_long_group_id[global_warp_id];
    int group_idx = d_long_group_idx[global_warp_id];
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    unsigned int mask_x = d_mask_x[group_idx];
    for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
    {
      unsigned int mask = local_slice_mask[rid];
      const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
      int2 local_row_id = local_row_id_int2[0];
      // round 1
      int slice_idx = group_idx * slice_per_group;
      unsigned int mask_x_seg = (mask_x >> 16) & 0x0000FFFF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = (mask >> 16) & 0x0000FFFF;
        int row_idx = local_row_id.x;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (31 - (row_idx % 32));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
      // round 2
      slice_idx = slice_idx + 1;
      mask_x_seg = mask_x & 0x0000FFFF;
      if (mask_x_seg)
      {
        unsigned int mask_seg = mask & 0x0000FFFF;
        int row_idx = local_row_id.y;
        if (mask_seg & mask_x_seg)
        {
          int pos = row_idx >> 5;
          unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
          unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
          if ((old_mask_res & shift_bit) == 0)
          {
            unsigned int old_mask_y = atomicOr(&d_mask_y[pos], shift_bit);
            atomicAdd(d_nnzy, 1);
            if (old_mask_y == 0)
            {
              int nnz_tmp = atomicAdd(d_seg_nnz_y, 1);
              d_colidx_y[nnz_tmp] = (row_idx >> 5);
            }
          }
        }
      }
    }
  }
}


__global__ void balanced_group_bit_spmv_gpu_kernel_block16_v2(const int ncolumns,
                                                              const int nslices,
                                                              const int ngroups,
                                                              const int x_type_size,
                                                              const int slice_size,
                                                              const int *d_bit_matrix_row_id,
                                                              const unsigned int *d_bit_matrix_slice_mask,
                                                              const int *d_bit_matrix_reordered_slice_idx,
                                                              const EDGE_TYPE *d_bit_matrix_group_size_offset,
                                                              const int *d_bit_matrix_group_idx,
                                                              const int slice_per_group,
                                                              const unsigned int *d_mask_x,
                                                              unsigned int *d_mask_y,
                                                              int *d_nnzy,
                                                              unsigned int *d_mask_res)
{
  int global_id = blockIdx.x * blockDim.x + threadIdx.x; // global thread id
  int global_warp_id = global_id >> 5;                   // global warp id
  int lane_id = threadIdx.x & (WARP_SIZE - 1);           // lane id within the warp

  if (global_warp_id < ngroups)
  {
    int group_id = global_warp_id;
    EDGE_TYPE group_start = d_bit_matrix_group_size_offset[group_id];
    EDGE_TYPE group_end = d_bit_matrix_group_size_offset[group_id + 1];
    EDGE_TYPE group_length = group_end - group_start;
    int group_idx = d_bit_matrix_group_idx[group_id];
    const unsigned int *local_slice_mask = &d_bit_matrix_slice_mask[group_start];
    unsigned int mask_x = d_mask_x[group_idx];
    if (mask_x)
    {
      for (EDGE_TYPE rid = lane_id; rid < group_length; rid += WARP_SIZE)
      {
        unsigned int mask = local_slice_mask[rid];
        const int2 *local_row_id_int2 = reinterpret_cast<const int2 *>(&d_bit_matrix_row_id[(group_start + rid) * slice_per_group]);
        int2 local_row_id = local_row_id_int2[0];
        // round 1
        //  int slice_idx = group_idx * slice_per_group;
        unsigned int mask_x_seg = (mask_x >> 16) & 0x0000FFFF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = (mask >> 16) & 0x0000FFFF;
          int row_idx = local_row_id.x;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
        // round 2
        //  slice_idx = slice_idx + 1;
        mask_x_seg = mask_x & 0x0000FFFF;
        if (mask_x_seg)
        {
          unsigned int mask_seg = mask & 0x0000FFFF;
          int row_idx = local_row_id.y;
          if (mask_seg & mask_x_seg)
          {
            int pos = row_idx >> 5;
            unsigned int shift_bit = ((unsigned int)1) << (x_type_size - 1 - (row_idx % x_type_size));
            unsigned int old_mask_res = atomicOr(&d_mask_res[pos], shift_bit);
            if ((old_mask_res & shift_bit) == 0)
            {
              atomicAdd(d_nnzy, 1);
              atomicOr(&d_mask_y[pos], shift_bit);
            }
          }
        }
      }
    }
  }
}

#endif
